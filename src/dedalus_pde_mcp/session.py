"""Session state: Dedalus objects built step by step, recorded as replayable code.

Every mutating tool call is turned into a short snippet of plain Dedalus Python, executed in
the session namespace and appended to an operation log. The log is the single source of truth:

* ``export_script`` concatenates the snippets into a standalone script that reproduces the session;
* removing an equation or object re-executes the remaining log in a fresh namespace;
* resolution studies and the eigenvalue drift filter re-execute the log with basis sizes scaled.

Snippets are generated only from validated pieces: identifiers checked against a pattern,
numbers formatted with ``repr``, and expression strings checked by :mod:`safe_expr`.
"""

from __future__ import annotations

import builtins
import contextlib
import keyword
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import safe_expr
from .dedalus_env import d3, parseables, timesteppers
from .errors import ToolFailure, from_exception

IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")

SAFE_BUILTINS: dict[str, Any] = {
    name: getattr(builtins, name)
    for name in (
        "abs",
        "min",
        "max",
        "len",
        "range",
        "float",
        "int",
        "complex",
        "tuple",
        "list",
        "dict",
        "sum",
        "round",
        "enumerate",
        "zip",
        "isinstance",
        "print",
        "Exception",
        "ValueError",
        "locals",
    )
}

INTERNAL_NAMES = {
    "np",
    "d3",
    "dist",
    "coords",
    "problem",
    "solver",
    "CFL",
    "flow",
    "t",
    "pi",
    "OUTPUT_DIR",
    "pert_norm",
    "newton_iter",
    "logger",
    "logging",
}

COORD_DEFAULTS = {
    "cartesian": None,
    "polar": ("phi", "r"),
    "s2": ("phi", "theta"),
    "spherical": ("phi", "theta", "r"),
}
COORD_CLASSES = {
    "cartesian": "CartesianCoordinates",
    "polar": "PolarCoordinates",
    "s2": "S2Coordinates",
    "spherical": "SphericalCoordinates",
}

# kind -> (Dedalus class, coordinate system kind or None for 1D, number of shape entries, size keyword)
BASIS_1D = {
    "realfourier": "RealFourier",
    "complexfourier": "ComplexFourier",
    "chebyshev": "ChebyshevT",
    "chebyshevt": "ChebyshevT",
    "chebyshevu": "ChebyshevU",
    "legendre": "Legendre",
    "jacobi": "Jacobi",
}
BASIS_CURVILINEAR = {
    "disk": ("DiskBasis", "polar", 2, "radius"),
    "annulus": ("AnnulusBasis", "polar", 2, "radii"),
    "sphere": ("SphereBasis", "s2", 2, "radius"),
    "shell": ("ShellBasis", "spherical", 3, "radii"),
    "ball": ("BallBasis", "spherical", 3, "radius"),
}
PERIODIC = {"RealFourier", "ComplexFourier"}
BOUNDED_1D = {"ChebyshevT", "ChebyshevU", "Legendre", "Jacobi"}
BASIS_ATTRS = {
    "edge",
    "surface",
    "outer_edge",
    "inner_edge",
    "outer_surface",
    "inner_surface",
    "radial_basis",
    "S2_basis()",
}
BASIS_REF = re.compile(
    r"^([A-Za-z][A-Za-z0-9_]*)(?:\.(edge|surface|outer_edge|inner_edge|outer_surface|inner_surface|radial_basis|S2_basis\(\)))?$"
)

# parseable names that wrap arbitrary Python callables
UNSAFE_PARSEABLES = {"GeneralFunction", "UnaryGridFunction"}


def fmt_num(value: Any) -> str:
    """Format a number as Python source."""
    if isinstance(value, bool):
        raise ToolFailure("INVALID_ARGUMENT", "expected a number, got a boolean")
    if isinstance(value, int):
        return repr(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ToolFailure("INVALID_ARGUMENT", f"non-finite number {value}")
        return repr(value)
    if isinstance(value, complex):
        return repr(value)
    raise ToolFailure("INVALID_ARGUMENT", f"expected a number, got {value!r}")


@dataclass
class Op:
    tool: str
    args: dict[str, Any]
    code: str
    kind: str = "setup"  # setup | problem | solver | solve | output
    target: str | None = None


@dataclass
class FieldInfo:
    tensor: str
    bases: list[str]
    role: str = "field"  # field | tau | eigenvalue | vector_helper


@dataclass
class ProblemInfo:
    kind: str
    variables: list[str]
    eigenvalue: str | None = None
    equations: list[str] = field(default_factory=list)


class Session:
    """All Dedalus state for one client connection."""

    def __init__(
        self,
        workspace: Path,
        max_modes: int = 4_000_000,
        max_dense_size: int = 6000,
        max_wall_seconds: float = 600.0,
        check_cancelled: Callable[[], None] | None = None,
    ):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.output_dir = self.workspace / "session_outputs"
        self.max_modes = int(max_modes)
        self.max_dense_size = int(max_dense_size)
        self.max_wall_seconds = float(max_wall_seconds)
        self.check_cancelled: Callable[[], None] = check_cancelled or (lambda: None)
        self.reset()

    # ------------------------------------------------------------------ basics
    def reset(self) -> None:
        self.ns: dict[str, Any] = self._fresh_namespace()
        self.ops: list[Op] = []
        self.domain: dict[str, Any] | None = None
        self.bases: dict[str, dict[str, Any]] = {}
        self.fields: dict[str, FieldInfo] = {}
        self.params: dict[str, Any] = {}
        self.substitutions: dict[str, dict[str, Any]] = {}
        self.helpers: dict[str, str] = {}  # unit vectors, derivative and lift helpers
        self.problem: ProblemInfo | None = None
        self.solver_kind: str | None = None
        self.solver_args: dict[str, Any] = {}
        self.ivp: dict[str, Any] = self._fresh_ivp()
        self.evp: dict[str, Any] | None = None
        self.nlbvp_history: list[dict[str, Any]] = []
        self.notes: list[str] = []

    def _fresh_namespace(self) -> dict[str, Any]:
        mod = d3()
        from dedalus.core.problems import parseables as ops_map

        ns = {k: v for k, v in ops_map.items() if k not in UNSAFE_PARSEABLES and k != "abs"}
        ns.update(
            {
                "__builtins__": SAFE_BUILTINS,
                "np": np,
                "d3": mod,
                "OUTPUT_DIR": str(self.output_dir),
                "pi": np.pi,
            }
        )
        return ns

    @staticmethod
    def _fresh_ivp() -> dict[str, Any]:
        return {
            "stop": {},
            "cfl": None,
            "flow": [],
            "outputs": {},
            "fixed_dt": None,
            "history": [],
            "steps_taken": 0,
            "wall_time": 0.0,
        }

    def require_domain(self) -> None:
        if self.domain is None:
            raise ToolFailure("NO_DOMAIN", "no domain yet")

    def require_problem(self) -> ProblemInfo:
        if self.problem is None:
            raise ToolFailure("NO_PROBLEM", "no problem yet")
        return self.problem

    def require_solver(self, kind: str | None = None) -> Any:
        solver = self.ns.get("solver")
        if solver is None or self.solver_kind is None:
            raise ToolFailure("NO_SOLVER", "no solver has been built")
        if kind and self.solver_kind != kind:
            raise ToolFailure("WRONG_PROBLEM_TYPE", f"the current solver is for a {self.solver_kind}, not a {kind}")
        return solver

    def all_names(self) -> set[str]:
        names = set(self.bases) | set(self.fields) | set(self.params) | set(self.substitutions) | set(self.helpers)
        if self.domain:
            names |= set(self.domain["names"])
        return names

    def check_new_name(self, name: str, allow_shadow_parseable: bool = False) -> str:
        if not isinstance(name, str) or not IDENT.match(name):
            raise ToolFailure("INVALID_NAME", f"invalid name {name!r}")
        if keyword.iskeyword(name) or name in INTERNAL_NAMES or name in SAFE_BUILTINS:
            raise ToolFailure("RESERVED_NAME", f"{name!r} is reserved")
        if name in self.all_names():
            raise ToolFailure("NAME_IN_USE", f"{name!r} already exists")
        if not allow_shadow_parseable and name in parseables():
            raise ToolFailure("RESERVED_NAME", f"{name!r} is a Dedalus operator name")
        return name

    # ------------------------------------------------------------------ code execution
    def _exec(self, code: str, context: str, ns: dict[str, Any] | None = None) -> None:
        target = self.ns if ns is None else ns
        before = set(target)
        try:
            exec(compile(code, f"<{context}>", "exec"), target)
        except ToolFailure:
            raise
        except Exception as exc:  # map Dedalus errors to structured codes
            if ns is None:
                for k in set(target) - before:
                    target.pop(k, None)
            fail = from_exception(exc, context)
            if type(exc).__name__ == "UnsupportedEquationError" and fail.code == "DEDALUS_ERROR":
                fail = ToolFailure("EQUATION_ERROR", f"{context}: {exc}")
            raise fail from None

    def record(self, tool: str, args: dict[str, Any], code: str, kind: str = "setup", target: str | None = None) -> Op:
        op = Op(tool=tool, args=dict(args), code=code, kind=kind, target=target)
        self.ops.append(op)
        return op

    def run_op(self, tool: str, args: dict[str, Any], code: str, kind: str = "setup", target: str | None = None) -> Op:
        self._exec(code, tool)
        return self.record(tool, args, code, kind, target)

    # ------------------------------------------------------------------ expression contexts
    def operator_names(self, extra: set[str] | None = None) -> set[str]:
        names = (
            (set(parseables()) - UNSAFE_PARSEABLES)
            | set(self.fields)
            | set(self.params)
            | set(self.substitutions)
            | set(self.helpers)
        )
        if self.problem and self.problem.kind == "IVP":
            names.add("t")
        if extra:
            names |= extra
        return names

    def op_ctx(self, kind: str, extra: set[str] | None = None) -> safe_expr.ExprContext:
        return safe_expr.ExprContext(names=self.operator_names(extra), kind=kind)

    def param_ctx(self) -> safe_expr.ExprContext:
        return safe_expr.ExprContext(names=set(self.params) | {"pi"}, allow_d3=False, kind="parameter value")

    def grid_ctx(self, coord_names: set[str]) -> safe_expr.ExprContext:
        return safe_expr.ExprContext(
            names=set(self.params) | coord_names | {"pi"},
            allow_compare=True,
            allow_d3=False,
            kind="grid expression",
        )

    def num_or_param(self, value: Any, what: str) -> str:
        """A number, or an expression of parameters, as Python source."""
        if isinstance(value, str):
            return safe_expr.check(value, self.param_ctx())
        return fmt_num(value)

    # ------------------------------------------------------------------ domain
    def create_domain(self, kind: str, names: list[str] | None, dtype: str) -> dict[str, Any]:
        kind = (kind or "").lower()
        if kind not in COORD_CLASSES:
            raise ToolFailure("INVALID_ARGUMENT", f"coordinate kind must be one of {sorted(COORD_CLASSES)}")
        if dtype not in ("float64", "complex128"):
            raise ToolFailure("INVALID_ARGUMENT", "dtype must be 'float64' (real) or 'complex128'")
        if kind == "cartesian":
            if not names or not 1 <= len(names) <= 3:
                raise ToolFailure("INVALID_ARGUMENT", "cartesian domains need 1 to 3 coordinate names, e.g. ['x', 'z']")
        else:
            names = list(names or COORD_DEFAULTS[kind])
            if len(names) != len(COORD_DEFAULTS[kind]):
                raise ToolFailure(
                    "INVALID_ARGUMENT",
                    f"{kind} coordinates need {len(COORD_DEFAULTS[kind])} names, e.g. {COORD_DEFAULTS[kind]}",
                )
        names = list(names)
        for n in names:
            if not IDENT.match(n) or keyword.iskeyword(n) or n in INTERNAL_NAMES or n in parseables():
                raise ToolFailure("INVALID_NAME", f"invalid coordinate name {n!r}")
        if len(set(names)) != len(names):
            raise ToolFailure("INVALID_ARGUMENT", "coordinate names must be distinct")
        replaced = self.domain is not None
        self.reset()
        args = {"kind": kind, "names": names, "dtype": dtype}
        quoted = ", ".join(repr(n) for n in names)
        lines = [
            f"coords = d3.{COORD_CLASSES[kind]}({quoted})",
            f"dist = d3.Distributor(coords, dtype=np.{dtype})",
        ]
        helpers: dict[str, str] = {}
        if kind == "cartesian":
            unit = [f"e{n}" for n in names]
            lines.append(f"{', '.join(unit)}{',' if len(unit) == 1 else ''} = coords.unit_vector_fields(dist)")
            for n in names:
                helpers[f"e{n}"] = f"unit vector field along {n}"
                lines.append(f"d{n} = lambda A: d3.Differentiate(A, coords[{n!r}])")
                helpers[f"d{n}"] = f"partial derivative along {n}: d{n}(A)"
        for h in helpers:
            if h in names or h in INTERNAL_NAMES:
                raise ToolFailure("INVALID_NAME", f"coordinate names produce a clashing helper name {h!r}")
        code = "\n".join(lines)
        self.run_op("create_domain", args, code)
        self.domain = {"kind": kind, "names": names, "dtype": dtype}
        self.helpers.update(helpers)
        out = {
            "coordinates": kind,
            "coordinate_names": names,
            "dtype": dtype,
            "helpers": helpers,
            "next": "add_basis for each coordinate (cartesian) or one curvilinear basis.",
        }
        if replaced:
            out["note"] = "previous session state was cleared"
        return out

    def add_basis(
        self,
        name: str,
        kind: str,
        coordinate: str | None,
        size: int | None,
        shape: list[int] | None,
        bounds: list[Any] | None,
        radius: Any,
        radii: list[Any] | None,
        dealias: float,
        a: float | None,
        b: float | None,
        _scale: float = 1.0,
    ) -> dict[str, Any]:
        self.require_domain()
        self.check_new_name(name)
        (kind or "").lower().replace("basis", "")
        args = {
            "name": name,
            "kind": kind,
            "coordinate": coordinate,
            "size": size,
            "shape": shape,
            "bounds": bounds,
            "radius": radius,
            "radii": radii,
            "dealias": dealias,
            "a": a,
            "b": b,
        }
        code, info = self._basis_code(args, scale=1.0)
        modes = int(np.prod(info["shape"])) if "shape" in info else int(info["size"])
        if self.total_modes() * modes > self.max_modes:
            raise ToolFailure(
                "RESOURCE_LIMIT",
                f"{self.total_modes() * modes} modes exceed the server limit of {self.max_modes}",
                "Use fewer modes, or raise --max-modes when starting the server.",
            )
        self.run_op("add_basis", args, code, target=name)
        self.bases[name] = info
        return {"basis": name, **info, "total_modes": self.total_modes()}

    def _basis_code(self, args: dict[str, Any], scale: float) -> tuple[str, dict[str, Any]]:
        assert self.domain is not None
        name = args["name"]
        key = (args["kind"] or "").lower().replace("basis", "")
        dealias = args.get("dealias", 1.5)
        if dealias is None:
            dealias = 1.5
        if not isinstance(dealias, (int, float)) or not 1.0 <= float(dealias) <= 3.0:
            raise ToolFailure(
                "INVALID_ARGUMENT", "dealias must be a number between 1 and 3 (3/2 for quadratic nonlinearities)"
            )
        dk = self.domain["kind"]
        if key in BASIS_1D:
            cls = BASIS_1D[key]
            if dk != "cartesian":
                raise ToolFailure(
                    "INVALID_ARGUMENT",
                    f"{cls} needs a cartesian domain; use "
                    f"{', '.join(k for k, v in BASIS_CURVILINEAR.items() if v[1] == dk)} on a {dk} domain",
                )
            coord = args.get("coordinate")
            if coord not in self.domain["names"]:
                raise ToolFailure("INVALID_ARGUMENT", f"coordinate must be one of {self.domain['names']}")
            if any(info.get("coordinate") == coord for n, info in self.bases.items() if n != name):
                raise ToolFailure("INVALID_ARGUMENT", f"coordinate {coord!r} already has a basis")
            size = args.get("size")
            if not isinstance(size, int) or size < 2 or size > 16384:
                raise ToolFailure("INVALID_ARGUMENT", "size must be an integer between 2 and 16384")
            if cls in PERIODIC and self.domain["dtype"] == "complex128" and cls == "RealFourier":
                raise ToolFailure("INVALID_ARGUMENT", "use ComplexFourier with a complex128 domain")
            if cls == "ComplexFourier" and self.domain["dtype"] == "float64":
                raise ToolFailure(
                    "INVALID_ARGUMENT", "use RealFourier with a float64 domain (or make the domain complex128)"
                )
            if cls not in PERIODIC and scale != 1.0:
                size = max(2, round(size * scale))
            bounds = args.get("bounds")
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ToolFailure("INVALID_ARGUMENT", "bounds must be [lower, upper]")
            lo = self.num_or_param(bounds[0], "bounds")
            hi = self.num_or_param(bounds[1], "bounds")
            extra = ""
            if cls == "Jacobi":
                if args.get("a") is None or args.get("b") is None:
                    raise ToolFailure("INVALID_ARGUMENT", "Jacobi bases need parameters a and b")
                extra = f", a={fmt_num(float(args['a']))}, b={fmt_num(float(args['b']))}"
            code = (
                f"{name} = d3.{cls}(coords[{coord!r}], size={size}, bounds=({lo}, {hi}), "
                f"dealias={fmt_num(float(dealias))}{extra})"
            )
            info = {
                "kind": cls,
                "coordinate": coord,
                "size": size,
                "bounds": [lo, hi],
                "dealias": float(dealias),
                "periodic": cls in PERIODIC,
            }
            return code, info
        if key in BASIS_CURVILINEAR:
            cls, need_kind, nshape, sizekw = BASIS_CURVILINEAR[key]
            if dk != need_kind:
                raise ToolFailure(
                    "INVALID_ARGUMENT", f"{cls} needs a {need_kind} domain (create_domain kind={need_kind!r})"
                )
            if self.bases:
                raise ToolFailure("INVALID_ARGUMENT", "a curvilinear domain takes exactly one basis")
            shape = args.get("shape")
            if (
                not isinstance(shape, (list, tuple))
                or len(shape) != nshape
                or not all(isinstance(s, int) and s >= 1 for s in shape)
            ):
                raise ToolFailure(
                    "INVALID_ARGUMENT",
                    f"{cls} needs shape with {nshape} positive integers, e.g. {[64, 32, 32][:nshape]} "
                    "(azimuth first, radius last)",
                )
            shape = list(shape)
            if scale != 1.0 and key != "sphere":
                shape[-1] = max(2, round(shape[-1] * scale))
            if sizekw == "radius":
                rad = args.get("radius")
                if rad is None:
                    raise ToolFailure("INVALID_ARGUMENT", f"{cls} needs radius")
                geo = f"radius={self.num_or_param(rad, 'radius')}"
                geo_info: Any = self.num_or_param(rad, "radius")
            else:
                radii = args.get("radii")
                if not isinstance(radii, (list, tuple)) or len(radii) != 2:
                    raise ToolFailure("INVALID_ARGUMENT", f"{cls} needs radii [inner, outer]")
                ri, ro = (self.num_or_param(r, "radii") for r in radii)
                geo = f"radii=({ri}, {ro})"
                geo_info = [ri, ro]
            code = (
                f"{name} = d3.{cls}(coords, shape={tuple(shape)}, {geo}, "
                f"dealias={fmt_num(float(dealias))}, dtype=np.{self.domain['dtype']})"
            )
            info = {"kind": cls, "shape": shape, sizekw: geo_info, "dealias": float(dealias), "periodic": False}
            return code, info
        raise ToolFailure(
            "INVALID_ARGUMENT",
            f"unknown basis kind {args['kind']!r}; use one of "
            "RealFourier, ComplexFourier, ChebyshevT, ChebyshevU, Legendre, Jacobi, Disk, Annulus, Sphere, Shell, Ball",
        )

    def total_modes(self) -> int:
        total = 1
        for info in self.bases.values():
            if "size" in info:
                total *= info["size"]
            else:
                total *= int(np.prod(info["shape"]))
        return total

    # ------------------------------------------------------------------ fields
    def resolve_basis_refs(self, refs: list[str] | None) -> list[str]:
        out = []
        for ref in refs or []:
            m = BASIS_REF.match(ref or "")
            if not m or m.group(1) not in self.bases:
                raise ToolFailure(
                    "OBJECT_NOT_FOUND",
                    f"unknown basis {ref!r}; bases: {sorted(self.bases)} "
                    "(curvilinear sub-bases: <basis>.edge, .surface, .outer_edge, .outer_surface, "
                    ".radial_basis, .S2_basis())",
                )
            out.append(ref)
        if len({BASIS_REF.match(r).group(1) for r in out}) != len(out):  # type: ignore[union-attr]
            raise ToolFailure("INVALID_ARGUMENT", "each basis may appear once per field")
        return out

    def create_field(self, name: str, bases: list[str] | None, tensor: str, role: str = "field") -> dict[str, Any]:
        self.require_domain()
        self.check_new_name(name)
        refs = self.resolve_basis_refs(bases)
        code = self._field_code(name, refs, tensor)
        args = {"name": name, "bases": refs, "tensor": tensor}
        self.run_op("create_field", args, code, target=name)
        self.fields[name] = FieldInfo(tensor=tensor, bases=refs, role=role)
        f = self.ns[name]
        return {"field": name, "tensor": tensor, "bases": refs, "grid_shape": list(f["g"].shape)}

    @staticmethod
    def _field_code(name: str, refs: list[str], tensor: str) -> str:
        if refs:
            b = refs[0] if len(refs) == 1 else "(" + ", ".join(refs) + ")"
            bases_arg = f", bases={b}"
        else:
            bases_arg = ""
        if tensor == "scalar":
            return f"{name} = dist.Field(name={name!r}{bases_arg})"
        if tensor == "vector":
            return f"{name} = dist.VectorField(coords, name={name!r}{bases_arg})"
        if tensor == "tensor":
            return f"{name} = dist.TensorField((coords, coords), name={name!r}{bases_arg})"
        raise ToolFailure("INVALID_ARGUMENT", "tensor must be 'scalar', 'vector' or 'tensor'")

    def set_parameter(self, name: str, value: Any) -> dict[str, Any]:
        if name in self.params:
            # re-assignment of a parameter is allowed before a problem uses it
            if self.problem is not None:
                raise ToolFailure(
                    "NAME_IN_USE", f"parameter {name!r} already set and a problem exists; reset or remove_object first"
                )
            self.ops = [op for op in self.ops if not (op.tool == "set_parameter" and op.target == name)]
            del self.params[name]
        else:
            self.check_new_name(name)
        src = self.num_or_param(value, "value")
        code = f"{name} = {src}"
        self._exec(code, "set_parameter")
        val = self.ns[name]
        if not isinstance(val, (int, float, complex, np.number)):
            self.ns.pop(name, None)
            raise ToolFailure("INVALID_ARGUMENT", f"parameter {name!r} must evaluate to a number")
        self.record("set_parameter", {"name": name, "value": value}, code, target=name)
        self.params[name] = val.item() if isinstance(val, np.generic) else val
        return {"parameter": name, "value": jsonable(self.params[name])}

    def define_substitution(self, name: str, expression: str, args: list[str] | None) -> dict[str, Any]:
        self.require_domain()
        self.check_new_name(name, allow_shadow_parseable=True)
        args = list(args or [])
        for a in args:
            if not IDENT.match(a) or keyword.iskeyword(a):
                raise ToolFailure("INVALID_NAME", f"invalid argument name {a!r}")
        expr = safe_expr.check(expression, self.op_ctx("substitution", set(args)))
        code = f"{name} = lambda {', '.join(args)}: {expr}" if args else f"{name} = {expr}"
        self.run_op("define_substitution", {"name": name, "expression": expression, "args": args}, code, target=name)
        self.substitutions[name] = {"expression": expr, "args": args}
        out: dict[str, Any] = {"substitution": name, "code": code}
        if not args:
            obj = self.ns[name]
            out["type"] = type(obj).__name__
            ts = getattr(obj, "tensorsig", None)
            if ts is not None:
                out["tensor_rank"] = len(ts)
        return out

    def add_taus(self, variable: str, basis: str, count: int | None, formulation: str) -> dict[str, Any]:
        """Create tau fields and lift helpers for one variable along one non-periodic basis."""
        self.require_domain()
        assert self.domain is not None
        if variable not in self.fields:
            raise ToolFailure("OBJECT_NOT_FOUND", f"unknown field {variable!r}")
        if basis not in self.bases:
            raise ToolFailure("OBJECT_NOT_FOUND", f"unknown basis {basis!r}")
        finfo = self.fields[variable]
        binfo = self.bases[basis]
        kind = binfo["kind"]
        if formulation == "gauge":
            tau = f"tau_{variable}"
            self.check_new_name(tau)
            code = self._field_code(tau, [], "scalar")
            self.run_op(
                "add_taus",
                {"variable": variable, "basis": basis, "count": 0, "formulation": formulation},
                code,
                target=tau,
            )
            self.fields[tau] = FieldInfo("scalar", [], role="tau")
            return {
                "taus": [tau],
                "use": f"add '+ {tau}' to the constraint equation (e.g. 'trace(grad_u) + {tau} = 0') "
                f"and add the gauge equation 'integ({variable}) = 0'",
            }
        if basis not in [BASIS_REF.match(r).group(1) for r in finfo.bases]:  # type: ignore[union-attr]
            raise ToolFailure("INVALID_ARGUMENT", f"{variable!r} does not use basis {basis!r}")
        if kind in PERIODIC:
            raise ToolFailure("INVALID_ARGUMENT", f"{basis!r} is periodic and needs no tau terms")
        cart = self.domain["kind"] == "cartesian"
        single_boundary = kind in ("DiskBasis", "BallBasis")
        if kind == "SphereBasis":
            raise ToolFailure("INVALID_ARGUMENT", "a sphere surface has no boundary and needs no tau terms")
        if count is None:
            count = 1 if single_boundary else 2
        if count not in (1, 2):
            raise ToolFailure("INVALID_ARGUMENT", "count must be 1 or 2 (one tau per boundary condition)")
        if single_boundary and count != 1:
            raise ToolFailure("INVALID_ARGUMENT", f"{kind} has one boundary: use count=1")
        if formulation not in ("first_order", "second_order", "plain"):
            raise ToolFailure("INVALID_ARGUMENT", "formulation must be first_order, second_order, plain or gauge")
        # tau field bases
        if cart:
            tau_bases = [r for r in finfo.bases if BASIS_REF.match(r).group(1) != basis]  # type: ignore[union-attr]
        else:
            sub = {
                "DiskBasis": "edge",
                "BallBasis": "surface",
                "AnnulusBasis": "outer_edge",
                "ShellBasis": "outer_surface",
            }[kind]
            tau_bases = [f"{basis}.{sub}"]
        names = [f"tau_{variable}{i}" if count > 1 else f"tau_{variable}" for i in range(1, count + 1)]
        for n in names:
            self.check_new_name(n)
        lines = [self._field_code(n, tau_bases, finfo.tensor) for n in names]
        created_helpers: dict[str, str] = {}
        use: list[str] = []
        if formulation == "second_order":
            lift = f"lift2_{basis}"
            if lift not in self.helpers:
                lines.append(f"{lift} = lambda A, n: d3.Lift(A, {basis}.derivative_basis(2), n)")
                created_helpers[lift] = f"second-order lift onto {basis}: {lift}(tau, -1), {lift}(tau, -2)"
            terms = " + ".join(f"{lift}({n}, {-(i + 1)})" for i, n in enumerate(names))
            use.append(f"add '+ {terms}' to the equation of {variable}")
        else:
            lift = f"lift_{basis}"
            if lift not in self.helpers:
                lift_basis = (
                    f"{basis}"
                    if kind == "BallBasis"
                    else (f"{basis}.derivative_basis(2)" if kind == "DiskBasis" else f"{basis}.derivative_basis(1)")
                )
                lines.append(f"{lift} = lambda A: d3.Lift(A, {lift_basis}, -1)")
                created_helpers[lift] = f"lift onto {basis}: {lift}(tau)"
            if formulation == "first_order" and count == 2:
                grad_name = f"grad_{variable}"
                self.check_new_name(grad_name)
                if cart:
                    direction = f"e{binfo['coordinate']}"
                else:
                    direction = f"rvec_{basis}"
                    if direction not in self.helpers:
                        comp = 1 if self.domain["kind"] == "polar" else 2
                        r_name = self.domain["names"][-1]
                        lines.append(f"{direction} = dist.VectorField(coords, bases={basis}.radial_basis)")
                        lines.append(f"{r_name} = dist.local_grids({basis})[-1]")
                        lines.append(f"{direction}['g'][{comp}] = {r_name}")
                        created_helpers[direction] = f"radial position vector r*e_r on {basis}"
                lines.append(f"{grad_name} = d3.grad({variable}) + {direction}*{lift}({names[0]})")
                created_helpers[grad_name] = f"first-order reduced gradient of {variable} (includes {names[0]})"
                use.append(
                    f"write the Laplacian of {variable} as div({grad_name}) (or trace({grad_name}) for a divergence) "
                    f"and add '+ {lift}({names[1]})' to the equation of {variable}"
                )
            else:
                terms = " + ".join(f"{lift}({n})" for n in names)
                use.append(f"add '+ {terms}' to the equation of {variable}")
        use.append(f"add {count} boundary condition equation(s) for {variable} along {basis}")
        code = "\n".join(lines)
        args = {"variable": variable, "basis": basis, "count": count, "formulation": formulation}
        self.run_op("add_taus", args, code, target=variable)
        for n in names:
            self.fields[n] = FieldInfo(finfo.tensor, tau_bases, role="tau")
        self.helpers.update(created_helpers)
        return {"taus": names, "tau_bases": tau_bases, "helpers": created_helpers, "use": use, "code": code}

    def _grid_line(self, name: str, scales: float | None) -> tuple[str, set[str]]:
        """Code assigning coordinate grid arrays for the bases of field ``name``.

        Returns the code line and the coordinate names an expression for this field may use.
        Radial sub-bases have no grids of their own, so the parent basis grids are used and
        only the radius is allowed.
        """
        refs = self.fields[name].bases if name in self.fields else []
        if not refs:
            return "", set()
        dist = self.ns["dist"]
        grid_refs: list[str] = []
        names: list[str] = []
        allowed: set[str] = set()
        for ref in refs:
            parent, _, attr = ref.partition(".")
            if attr == "radial_basis":
                obj = self.ns[parent]
                n = len(dist.local_grids(obj))
                cn = _coord_names(obj)[:n]
                grid_refs.append(parent)
                names += cn
                allowed.add(cn[-1])
                continue
            obj = eval(ref, self.ns)
            n = len(dist.local_grids(obj))
            cn = _coord_names(obj)[:n]
            grid_refs.append(ref)
            names += cn
            allowed |= set(cn)
        if len(set(names)) != len(names):
            raise ToolFailure("INVALID_ARGUMENT", f"cannot build grids for bases {refs}")
        sc = "" if not scales or scales == 1 else f", scales={fmt_num(float(scales))}"
        targets = ", ".join(names) + ("," if len(names) == 1 else "")
        return f"{targets} = dist.local_grids({', '.join(grid_refs)}{sc})", allowed

    def set_field(
        self, name: str, expression: str, operation: str, component: int | str | None, scales: float | None
    ) -> dict[str, Any]:
        self.require_domain()
        if name not in self.fields:
            raise ToolFailure("OBJECT_NOT_FOUND", f"unknown field {name!r}")
        if operation not in ("set", "add", "multiply"):
            raise ToolFailure("INVALID_ARGUMENT", "operation must be set, add or multiply")
        grid_line, coord_names = self._grid_line(name, scales)
        expr = safe_expr.check(expression, self.grid_ctx(coord_names))
        used = safe_expr.names_in(expr)
        foreign = used & (set(self.domain["names"]) - coord_names) if self.domain else set()
        if foreign:
            raise ToolFailure(
                "INVALID_ARGUMENT",
                f"field {name!r} is constant along {sorted(foreign)}; "
                f"the expression may only use {sorted(coord_names)}",
            )
        idx = self._component_index(name, component)
        target = f"{name}['g']" + (f"[{idx}]" if idx is not None else "")
        opsym = {"set": "=", "add": "+=", "multiply": "*="}[operation]
        lines = [f"{name}.change_scales({fmt_num(float(scales or 1))})"]
        if grid_line:
            lines.append(grid_line)
        lines.append("pi = np.pi")
        lines.append(f"{target} {opsym} {expr}")
        code = "\n".join(lines)
        args = {
            "name": name,
            "expression": expression,
            "operation": operation,
            "component": component,
            "scales": scales,
        }
        self.run_op("set_field", args, code, target=name)
        data = np.asarray(self.ns[name]["g"])
        return {"field": name, **stats(data)}

    def _component_index(self, name: str, component: int | str | None) -> int | None:
        info = self.fields[name]
        if info.tensor == "scalar":
            if component not in (None, ""):
                raise ToolFailure("INVALID_ARGUMENT", f"{name!r} is a scalar field; omit component")
            return None
        if component is None:
            if info.tensor == "vector":
                raise ToolFailure(
                    "INVALID_ARGUMENT", f"{name!r} is a vector field; give component (index or coordinate name)"
                )
            raise ToolFailure("INVALID_ARGUMENT", "tensor fields need a component index")
        assert self.domain is not None
        if isinstance(component, str):
            if component not in self.domain["names"]:
                raise ToolFailure("INVALID_ARGUMENT", f"component must be an index or one of {self.domain['names']}")
            return self.domain["names"].index(component)
        if not isinstance(component, int) or not 0 <= component < len(self.domain["names"]):
            raise ToolFailure("INVALID_ARGUMENT", "component index out of range")
        return component

    def fill_random(
        self, name: str, scale: float, seed: int, distribution: str, low_pass_scales: float | None
    ) -> dict[str, Any]:
        if name not in self.fields:
            raise ToolFailure("OBJECT_NOT_FOUND", f"unknown field {name!r}")
        if distribution not in ("normal", "uniform", "standard_normal"):
            raise ToolFailure("INVALID_ARGUMENT", "distribution must be normal or uniform")
        lines = [
            f"{name}.fill_random('g', seed={int(seed)}, distribution={distribution!r}, scale={fmt_num(float(scale))})"
        ]
        if low_pass_scales:
            lines.append(f"{name}.low_pass_filter(scales={fmt_num(float(low_pass_scales))})")
        code = "\n".join(lines)
        args = {
            "name": name,
            "scale": scale,
            "seed": seed,
            "distribution": distribution,
            "low_pass_scales": low_pass_scales,
        }
        self.run_op("fill_random", args, code, target=name)
        return {"field": name, **stats(np.asarray(self.ns[name]["g"]))}

    # ------------------------------------------------------------------ problem
    def create_problem(self, kind: str, variables: list[str], eigenvalue: str | None) -> dict[str, Any]:
        self.require_domain()
        kind = (kind or "").upper()
        if kind not in ("IVP", "LBVP", "NLBVP", "EVP"):
            raise ToolFailure("INVALID_ARGUMENT", "kind must be IVP, LBVP, NLBVP or EVP")
        if not variables:
            raise ToolFailure("INVALID_ARGUMENT", "list the problem variables, tau fields included")
        missing = [v for v in variables if v not in self.fields]
        if missing:
            raise ToolFailure("OBJECT_NOT_FOUND", f"unknown fields {missing}")
        if len(set(variables)) != len(variables):
            raise ToolFailure("INVALID_ARGUMENT", "variables must be distinct")
        lines = []
        ev_created = False
        if kind == "EVP":
            if not eigenvalue:
                raise ToolFailure("INVALID_ARGUMENT", "an EVP needs an eigenvalue name, e.g. 'sigma'")
            if eigenvalue not in self.fields:
                self.check_new_name(eigenvalue)
                lines.append(f"{eigenvalue} = dist.Field(name={eigenvalue!r})")
                ev_created = True
            evarg = f", eigenvalue={eigenvalue}"
        else:
            evarg = ""
        lines.append(f"problem = d3.{kind}([{', '.join(variables)}]{evarg}, namespace=locals())")
        if kind == "IVP":
            lines.append("t = problem.time")
        # a new problem invalidates the previous solver
        self.ns.pop("solver", None)
        self.solver_kind = None
        self.ivp = self._fresh_ivp()
        self.evp = None
        args = {"kind": kind, "variables": list(variables), "eigenvalue": eigenvalue}
        self.run_op("create_problem", args, "\n".join(lines), kind="problem")
        if ev_created and eigenvalue:
            self.fields[eigenvalue] = FieldInfo("scalar", [], role="eigenvalue")
        self.problem = ProblemInfo(kind=kind, variables=list(variables), eigenvalue=eigenvalue)
        return {
            "problem": kind,
            "variables": variables,
            "eigenvalue": eigenvalue,
            "next": "add_equation once per variable (PDEs, boundary conditions, gauge conditions).",
        }

    def add_equation(self, equation: str) -> dict[str, Any]:
        prob = self.require_problem()
        if not isinstance(equation, str):
            raise ToolFailure("INVALID_ARGUMENT", "equation must be a string 'LHS = RHS'")
        lhs, rhs = safe_expr.split_equation(equation)
        extra = {prob.eigenvalue} if prob.eigenvalue else set()
        safe_expr.check(lhs, self.op_ctx("equation left-hand side", extra))
        safe_expr.check(rhs, self.op_ctx("equation right-hand side", extra))
        text = f"{lhs} = {rhs}"
        code = f"problem.add_equation({text!r})"
        if self.solver_kind is not None:
            self._drop_solver_ops()
        self.run_op("add_equation", {"equation": text}, code, kind="problem")
        prob.equations.append(text)
        return {"index": len(prob.equations) - 1, "equation": text, **self.count_summary()}

    def count_summary(self) -> dict[str, Any]:
        prob = self.problem
        if prob is None:
            return {}
        nvar = len(prob.variables)
        neq = len(prob.equations)
        out: dict[str, Any] = {"n_equations": neq, "n_variables": nvar}
        if neq < nvar:
            out["status"] = f"{nvar - neq} more equation(s) needed"
        elif neq > nvar:
            out["status"] = f"{neq - nvar} equation(s) too many"
        else:
            out["status"] = "equation count matches variable count"
        return out

    def remove_equation(self, index: int) -> dict[str, Any]:
        prob = self.require_problem()
        if not isinstance(index, int) or not 0 <= index < len(prob.equations):
            raise ToolFailure("INVALID_ARGUMENT", f"index must be between 0 and {len(prob.equations) - 1}")
        # find the matching op: equations of the current problem in order
        start = max(i for i, op in enumerate(self.ops) if op.tool == "create_problem")
        eq_ops = [i for i in range(start, len(self.ops)) if self.ops[i].tool == "add_equation"]
        removed = prob.equations[index]
        del self.ops[eq_ops[index]]
        self._drop_solver_ops()
        self.replay_into_self()
        return {"removed": removed, "equations": self.problem.equations if self.problem else [], **self.count_summary()}

    def _drop_solver_ops(self) -> None:
        """Forget solver-related ops of the current problem (equations changed)."""
        if not any(op.tool == "create_problem" for op in self.ops):
            return
        start = max(i for i, op in enumerate(self.ops) if op.tool == "create_problem")
        keep = self.ops[:start] + [op for op in self.ops[start:] if op.kind not in ("solver", "solve", "output")]
        changed = len(keep) != len(self.ops)
        self.ops = keep
        self.ns.pop("solver", None)
        self.solver_kind = None
        self.ivp = self._fresh_ivp()
        self.evp = None
        if changed:
            self.notes.append("solver settings were cleared because the problem changed; rebuild the solver")

    # ------------------------------------------------------------------ replay
    def replay_into_self(self) -> None:
        """Re-execute the op log in a fresh namespace and rebuild bookkeeping."""
        ops = list(self.ops)
        self.reset()
        for op in ops:
            self._apply_op_bookkeeping_exec(op)

    def _apply_op_bookkeeping_exec(self, op: Op) -> None:
        """Re-run one op through the public method so bookkeeping stays consistent."""
        a = op.args
        t = op.tool
        if t == "create_domain":
            self.create_domain(a["kind"], a["names"], a["dtype"])
        elif t == "add_basis":
            self.add_basis(**a)
        elif t == "create_field":
            self.create_field(a["name"], a["bases"], a["tensor"])
        elif t == "set_parameter":
            self.set_parameter(a["name"], a["value"])
        elif t == "define_substitution":
            self.define_substitution(a["name"], a["expression"], a["args"])
        elif t == "add_taus":
            self.add_taus(a["variable"], a["basis"], a["count"], a["formulation"])
        elif t == "set_field":
            self.set_field(a["name"], a["expression"], a["operation"], a["component"], a["scales"])
        elif t == "fill_random":
            self.fill_random(a["name"], a["scale"], a["seed"], a["distribution"], a["low_pass_scales"])
        elif t == "create_problem":
            self.create_problem(a["kind"], a["variables"], a["eigenvalue"])
        elif t == "add_equation":
            self.add_equation(a["equation"])
        else:
            # solver / solve / output ops re-run their recorded code
            self.run_op(t, a, op.code, kind=op.kind, target=op.target)
            if t == "build_solver":
                self.solver_kind = a.get("kind")
                self.solver_args = a
            elif t == "configure_ivp":
                self.ivp["stop"] = a
            elif t == "configure_cfl":
                self.ivp["cfl"] = a
            elif t == "add_flow_property":
                self.ivp["flow"].append(a)
            elif t == "add_output":
                self.ivp["outputs"][a["handler"]] = a
            elif t in ("solve_lbvp", "solve_nlbvp"):
                self.solver_kind = "LBVP" if t == "solve_lbvp" else "NLBVP"

    def replay_scaled(self, scale: float, stop_before_tool: str | None = None) -> dict[str, Any]:
        """Execute the op log in a new namespace with non-periodic resolutions multiplied by ``scale``.

        Output handlers are skipped (no files are written). Returns the new namespace.
        """
        ns = self._fresh_namespace()
        for op in self.ops:
            if stop_before_tool and op.tool == stop_before_tool:
                break
            if op.kind == "output" or op.tool in ("solve_evp",):
                continue
            code = op.code
            if op.tool == "add_basis":
                code, _ = self._basis_code(op.args, scale=scale)
            self._exec(code, f"replay:{op.tool}", ns=ns)
        return ns

    # ------------------------------------------------------------------ solvers
    def _resolve_timestepper(self, name: str | None) -> str:
        names = timesteppers()
        if not name:
            return "RK222"
        if name not in names:
            raise ToolFailure("INVALID_ARGUMENT", f"timestepper must be one of {list(names)}")
        return name

    def build_solver(
        self, timestepper: str | None, ncc_cutoff: float | None, entry_cutoff: float | None, record: bool = True
    ) -> dict[str, Any]:
        prob = self.require_problem()
        if len(prob.equations) != len(prob.variables):
            s = self.count_summary()
            raise ToolFailure(
                "EQUATION_COUNT_MISMATCH",
                f"{s['n_equations']} equations for {s['n_variables']} variables ({s['status']})",
            )
        kw = []
        if ncc_cutoff is not None:
            kw.append(f"ncc_cutoff={fmt_num(float(ncc_cutoff))}")
        if entry_cutoff is not None:
            kw.append(f"entry_cutoff={fmt_num(float(entry_cutoff))}")
        ts = None
        if prob.kind == "IVP":
            ts = self._resolve_timestepper(timestepper)
            pos = [f"d3.{ts}"]
        else:
            if timestepper:
                raise ToolFailure("INVALID_ARGUMENT", f"timestepper only applies to IVPs (this is a {prob.kind})")
            pos = []
        code = f"solver = problem.build_solver({', '.join(pos + kw)})"
        if self.solver_kind is not None:
            self._drop_solver_ops()
        t0 = time.time()
        args = {"kind": prob.kind, "timestepper": ts, "ncc_cutoff": ncc_cutoff, "entry_cutoff": entry_cutoff}
        self.run_op("build_solver", args, code, kind="solver")
        self.solver_kind = prob.kind
        self.solver_args = args
        solver = self.ns["solver"]
        out = {
            "solver": prob.kind,
            "timestepper": ts,
            "build_seconds": round(time.time() - t0, 3),
            "n_subproblems": len(getattr(solver, "subproblems", [])),
        }
        if prob.kind == "IVP":
            out["next"] = "configure_ivp (stop time), configure_cfl or a fixed dt, add_output, then advance."
        return out

    def _variable_stats(self) -> dict[str, Any]:
        prob = self.require_problem()
        out = {}
        for v in prob.variables:
            if self.fields.get(v) and self.fields[v].role == "tau":
                continue
            f = self.ns[v]
            f.change_scales(1)
            out[v] = stats(np.asarray(f["g"]))
        return out

    def solve_lbvp(self) -> dict[str, Any]:
        prob = self.require_problem()
        if prob.kind != "LBVP":
            raise ToolFailure("WRONG_PROBLEM_TYPE", f"solve_lbvp needs an LBVP, the problem is a {prob.kind}")
        if self.solver_kind != "LBVP":
            self.build_solver(None, None, None)
        t0 = time.time()
        self.run_op("solve_lbvp", {}, "solver.solve()", kind="solve")
        return {"solved": True, "seconds": round(time.time() - t0, 3), "variables": self._variable_stats()}

    def solve_nlbvp(
        self, tolerance: float, max_iterations: int, damping: float, ncc_cutoff: float | None
    ) -> dict[str, Any]:
        prob = self.require_problem()
        if prob.kind != "NLBVP":
            raise ToolFailure("WRONG_PROBLEM_TYPE", f"solve_nlbvp needs an NLBVP, the problem is a {prob.kind}")
        if self.solver_kind != "NLBVP" or (ncc_cutoff is not None and self.solver_args.get("ncc_cutoff") != ncc_cutoff):
            self.build_solver(None, ncc_cutoff, None)
        solver = self.ns["solver"]
        history = []
        t0 = time.time()
        pert_norm = math.inf
        try:
            while pert_norm > tolerance and len(history) < max_iterations:
                self.check_cancelled()
                solver.newton_iteration(damping=damping)
                pert_norm = float(sum(p.allreduce_data_norm("c", 2) for p in solver.perturbations))
                history.append({"iteration": len(history) + 1, "perturbation_norm": pert_norm})
                if not math.isfinite(pert_norm):
                    break
        except Exception as exc:
            raise from_exception(exc, "newton iteration") from None
        code = (
            f"pert_norm = np.inf\n"
            f"newton_iter = 0\n"
            f"while pert_norm > {fmt_num(float(tolerance))} and newton_iter < {int(max_iterations)}:\n"
            f"    solver.newton_iteration(damping={fmt_num(float(damping))})\n"
            f"    pert_norm = sum(pert.allreduce_data_norm('c', 2) for pert in solver.perturbations)\n"
            f"    newton_iter += 1"
        )
        self.record(
            "solve_nlbvp",
            {"tolerance": tolerance, "max_iterations": max_iterations, "damping": damping, "ncc_cutoff": ncc_cutoff},
            code,
            kind="solve",
        )
        self.nlbvp_history = history
        result = {
            "converged": pert_norm <= tolerance,
            "iterations": len(history),
            "final_perturbation_norm": pert_norm,
            "history": history,
            "seconds": round(time.time() - t0, 3),
            "variables": self._variable_stats(),
        }
        if not math.isfinite(pert_norm):
            raise ToolFailure(
                "NOT_CONVERGED", "Newton iteration diverged (non-finite perturbation norm)", history=history
            )
        if pert_norm > tolerance:
            raise ToolFailure(
                "NOT_CONVERGED",
                f"perturbation norm {pert_norm:.3e} > tolerance {tolerance:.1e} after {len(history)} iterations",
                history=history,
            )
        return result

    def _evp_subproblem(self, solver: Any, subproblem: int | None, group: list[Any] | None) -> tuple[Any, str]:
        sps = solver.subproblems
        if group is not None:
            key = tuple(None if g is None else int(g) for g in group)
            try:
                return solver.subproblems_by_group[key], f"solver.subproblems_by_group[{key!r}]"
            except KeyError:
                keys = list(solver.subproblems_by_group)[:20]
                raise ToolFailure("INVALID_ARGUMENT", f"no subproblem group {key}; first groups: {keys}") from None
        if subproblem is None:
            if len(sps) == 1:
                return sps[0], "solver.subproblems[0]"
            groups = [sp.group for sp in sps[:20]]
            raise ToolFailure(
                "INVALID_ARGUMENT",
                f"{len(sps)} subproblems: give subproblem (index) or group (e.g. Fourier mode numbers). "
                f"First groups: {groups}",
            )
        if not 0 <= subproblem < len(sps):
            raise ToolFailure("INVALID_ARGUMENT", f"subproblem must be between 0 and {len(sps) - 1}")
        return sps[subproblem], f"solver.subproblems[{int(subproblem)}]"

    def solve_evp(
        self,
        subproblem: int | None,
        group: list[Any] | None,
        sparse: bool,
        n_modes: int,
        target: complex | float,
        sort: str,
        n_report: int,
        entry_cutoff: float | None,
    ) -> dict[str, Any]:
        prob = self.require_problem()
        if prob.kind != "EVP":
            raise ToolFailure("WRONG_PROBLEM_TYPE", f"solve_evp needs an EVP, the problem is a {prob.kind}")
        if self.solver_kind != "EVP" or (
            entry_cutoff is not None and self.solver_args.get("entry_cutoff") != entry_cutoff
        ):
            self.build_solver(None, None, entry_cutoff)
        solver = self.ns["solver"]
        sp, sp_code = self._evp_subproblem(solver, subproblem, group)
        size = _subproblem_size(sp)
        if not sparse and size is not None and size > self.max_dense_size:
            raise ToolFailure(
                "RESOURCE_LIMIT",
                f"dense eigenvalue solve of size {size} exceeds the limit of {self.max_dense_size}",
                "Use sparse=True with n_modes and a target, or lower resolution.",
            )
        if sparse:
            tgt = fmt_num(complex(target) if isinstance(target, complex) else float(target))
            call = f"solver.solve_sparse(sp, {int(n_modes)}, target={tgt})"
        else:
            call = "solver.solve_dense(sp)"
        code = f"sp = {sp_code}\n{call}"
        t0 = time.time()
        self.run_op(
            "solve_evp",
            {
                "subproblem": subproblem,
                "group": group,
                "sparse": sparse,
                "n_modes": n_modes,
                "target": target,
                "sort": sort,
                "entry_cutoff": entry_cutoff,
            },
            code,
            kind="solve",
        )
        evals = np.asarray(solver.eigenvalues)
        order = _sort_eigs(evals, sort)
        report = [{"index": int(i), "value": cplx(evals[i])} for i in order[:n_report]]
        self.evp = {
            "sp_code": sp_code,
            "order": [int(i) for i in order],
            "sort": sort,
            "subproblem": subproblem,
            "group": group,
            "sparse": sparse,
            "n_modes": n_modes,
            "target": target,
        }
        return {
            "n_eigenvalues": int(evals.size),
            "n_finite": int(np.isfinite(evals).sum()),
            "sort": sort,
            "eigenvalues": report,
            "seconds": round(time.time() - t0, 3),
            "note": "index refers to solver.eigenvalues; use plot_eigenmode(index), "
            "or evp_drift_filter to drop spurious modes",
        }

    def evp_drift_filter(self, factor: float, rel_tol: float, n_report: int) -> dict[str, Any]:
        if self.evp is None:
            raise ToolFailure("NO_SOLVER", "run solve_evp first")
        solver = self.require_solver("EVP")
        lo = np.asarray(solver.eigenvalues)
        ns = self.replay_scaled(factor, stop_before_tool="solve_evp")
        hi_solver = ns["solver"]
        e = self.evp
        sp_hi, _ = self._evp_subproblem(hi_solver, e["subproblem"], e["group"])
        try:
            if e["sparse"]:
                hi_solver.solve_sparse(sp_hi, int(e["n_modes"]) * 2, target=e["target"])
            else:
                hi_solver.solve_dense(sp_hi)
        except Exception as exc:
            raise from_exception(exc, "high-resolution eigenvalue solve") from None
        hi = np.asarray(hi_solver.eigenvalues)
        hi = hi[np.isfinite(hi)]
        good = []
        for i in _sort_eigs(lo, e["sort"]):
            lam = lo[i]
            if not np.isfinite(lam) or hi.size == 0:
                continue
            d = np.min(np.abs(hi - lam))
            rel = d / max(abs(lam), 1e-300)
            if rel < rel_tol:
                good.append({"index": int(i), "value": cplx(lam), "relative_drift": float(rel)})
        return {
            "resolution_factor": factor,
            "rel_tol": rel_tol,
            "n_converged": len(good),
            "n_low_resolution": int(np.isfinite(lo).sum()),
            "converged_eigenvalues": good[:n_report],
        }

    def set_eigenmode(self, index: int) -> None:
        solver = self.require_solver("EVP")
        if self.evp is None:
            raise ToolFailure("NO_SOLVER", "run solve_evp first")
        n = len(solver.eigenvalues)
        if not 0 <= index < n:
            raise ToolFailure("INVALID_ARGUMENT", f"index must be between 0 and {n - 1}")
        sp = eval(self.evp["sp_code"], self.ns)
        solver.set_state(index, sp.subsystems[0])

    # ------------------------------------------------------------------ IVP
    def configure_ivp(
        self, stop_sim_time: float | None, stop_iteration: int | None, stop_wall_time: float | None
    ) -> dict[str, Any]:
        self.require_solver("IVP")
        lines = []
        if stop_sim_time is not None:
            lines.append(f"solver.stop_sim_time = {fmt_num(float(stop_sim_time))}")
        if stop_iteration is not None:
            lines.append(f"solver.stop_iteration = {int(stop_iteration)}")
        if stop_wall_time is not None:
            lines.append(f"solver.stop_wall_time = {fmt_num(float(stop_wall_time))}")
        if not lines:
            raise ToolFailure("INVALID_ARGUMENT", "give at least one of stop_sim_time, stop_iteration, stop_wall_time")
        args = {"stop_sim_time": stop_sim_time, "stop_iteration": stop_iteration, "stop_wall_time": stop_wall_time}
        self.ops = [op for op in self.ops if op.tool != "configure_ivp"]
        self.run_op("configure_ivp", args, "\n".join(lines), kind="solver")
        self.ivp["stop"] = args
        return {"stop_conditions": args}

    def configure_cfl(
        self,
        velocity: str,
        initial_dt: float,
        safety: float,
        threshold: float,
        cadence: int,
        max_change: float,
        min_change: float,
        max_dt: float | None,
        min_dt: float | None,
    ) -> dict[str, Any]:
        self.require_solver("IVP")
        vel = safe_expr.check(velocity, self.op_ctx("velocity"))
        kw = [
            f"initial_dt={fmt_num(float(initial_dt))}",
            f"cadence={int(cadence)}",
            f"safety={fmt_num(float(safety))}",
            f"threshold={fmt_num(float(threshold))}",
            f"max_change={fmt_num(float(max_change))}",
            f"min_change={fmt_num(float(min_change))}",
        ]
        if max_dt is not None:
            kw.append(f"max_dt={fmt_num(float(max_dt))}")
        if min_dt is not None:
            kw.append(f"min_dt={fmt_num(float(min_dt))}")
        code = f"CFL = d3.CFL(solver, {', '.join(kw)})\nCFL.add_velocity({vel})"
        args = {
            "velocity": vel,
            "initial_dt": initial_dt,
            "safety": safety,
            "threshold": threshold,
            "cadence": cadence,
            "max_change": max_change,
            "min_change": min_change,
            "max_dt": max_dt,
            "min_dt": min_dt,
        }
        self.ops = [op for op in self.ops if op.tool != "configure_cfl"]
        self.run_op("configure_cfl", args, code, kind="solver")
        self.ivp["cfl"] = args
        return {"cfl": args}

    def add_flow_property(self, expression: str, name: str, cadence: int) -> dict[str, Any]:
        self.require_solver("IVP")
        if not IDENT.match(name or ""):
            raise ToolFailure("INVALID_NAME", f"invalid property name {name!r}")
        if any(p["name"] == name for p in self.ivp["flow"]):
            raise ToolFailure("NAME_IN_USE", f"flow property {name!r} exists")
        expr = safe_expr.check(expression, self.op_ctx("flow property"))
        lines = []
        if "flow" not in self.ns:
            lines.append(f"flow = d3.GlobalFlowProperty(solver, cadence={int(cadence)})")
        lines.append(f"flow.add_property({expr}, name={name!r})")
        args = {"expression": expr, "name": name, "cadence": cadence}
        self.run_op("add_flow_property", args, "\n".join(lines), kind="solver")
        self.ivp["flow"].append(args)
        return {"flow_properties": [p["name"] for p in self.ivp["flow"]]}

    def add_output(
        self,
        handler: str,
        tasks: list[dict[str, Any]],
        sim_dt: float | None,
        iter: int | None,
        wall_dt: float | None,
        max_writes: int | None,
    ) -> dict[str, Any]:
        self.require_solver("IVP")
        if not IDENT.match(handler or ""):
            raise ToolFailure("INVALID_NAME", f"invalid handler name {handler!r}")
        if handler in self.ivp["outputs"]:
            raise ToolFailure("NAME_IN_USE", f"output handler {handler!r} exists")
        if handler in self.all_names() or handler in INTERNAL_NAMES:
            raise ToolFailure("NAME_IN_USE", f"{handler!r} clashes with a session name")
        if not tasks:
            raise ToolFailure("INVALID_ARGUMENT", "give at least one task {'expression': ..., 'name': ...}")
        cad = []
        if sim_dt is not None:
            cad.append(f"sim_dt={fmt_num(float(sim_dt))}")
        if iter is not None:
            cad.append(f"iter={int(iter)}")
        if wall_dt is not None:
            cad.append(f"wall_dt={fmt_num(float(wall_dt))}")
        if not cad:
            raise ToolFailure("INVALID_ARGUMENT", "give a cadence: sim_dt, iter or wall_dt")
        if max_writes is not None:
            cad.append(f"max_writes={int(max_writes)}")
        lines = [f"{handler} = solver.evaluator.add_file_handler(OUTPUT_DIR + '/{handler}', {', '.join(cad)})"]
        clean_tasks = []
        for task in tasks:
            if not isinstance(task, dict) or "expression" not in task:
                raise ToolFailure(
                    "INVALID_ARGUMENT", "each task needs an 'expression' (and optionally 'name', 'layout', 'scales')"
                )
            expr = safe_expr.check(task["expression"], self.op_ctx("output task"))
            tname = task.get("name") or expr
            if not isinstance(tname, str) or len(tname) > 80 or "'" in tname or "\\" in tname:
                raise ToolFailure("INVALID_ARGUMENT", f"invalid task name {tname!r}")
            kw = [f"name={tname!r}"]
            layout = task.get("layout")
            if layout is not None:
                if layout not in ("g", "c"):
                    raise ToolFailure("INVALID_ARGUMENT", "layout must be 'g' (grid) or 'c' (coefficients)")
                kw.append(f"layout={layout!r}")
            if task.get("scales") is not None:
                kw.append(f"scales={fmt_num(float(task['scales']))}")
            lines.append(f"{handler}.add_task({expr}, {', '.join(kw)})")
            clean_tasks.append({"expression": expr, "name": tname, "layout": layout, "scales": task.get("scales")})
        args = {
            "handler": handler,
            "tasks": clean_tasks,
            "sim_dt": sim_dt,
            "iter": iter,
            "wall_dt": wall_dt,
            "max_writes": max_writes,
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_op("add_output", args, "\n".join(lines), kind="output", target=handler)
        self.ivp["outputs"][handler] = args
        return {"handler": handler, "path": str(self.output_dir / handler), "tasks": [t["name"] for t in clean_tasks]}

    def advance(
        self,
        steps: int | None,
        until_sim_time: float | None,
        dt: float | None,
        max_wall_seconds: float,
        record_every: int,
    ) -> dict[str, Any]:
        solver = self.require_solver("IVP")
        cfl = self.ns.get("CFL") if self.ivp["cfl"] else None
        if dt is None and cfl is None:
            dt = self.ivp.get("fixed_dt")
            if dt is None:
                raise ToolFailure("INVALID_ARGUMENT", "give dt or call configure_cfl first")
        if dt is not None:
            self.ivp["fixed_dt"] = float(dt)
        max_wall_seconds = min(float(max_wall_seconds), self.max_wall_seconds)
        if steps is None and until_sim_time is None and not any(v is not None for v in self.ivp["stop"].values()):
            steps = 100  # no stop condition configured: take a bounded number of steps
        record_every = max(1, int(record_every))
        flow = self.ns.get("flow")
        t0 = time.time()
        n = 0
        status = "paused"
        last_dt = None
        try:
            while solver.proceed:
                if steps is not None and n >= steps:
                    break
                if until_sim_time is not None and solver.sim_time >= until_sim_time:
                    break
                if time.time() - t0 > max_wall_seconds:
                    status = "wall_budget_reached"
                    break
                self.check_cancelled()
                if dt is None:
                    assert cfl is not None  # checked above: no dt means a CFL is configured
                    step_dt = cfl.compute_timestep()
                else:
                    step_dt = float(dt)
                if until_sim_time is not None:
                    step_dt = (
                        min(step_dt, max(until_sim_time - solver.sim_time, 1e-300)) if cfl is not None else step_dt
                    )
                solver.step(step_dt)
                last_dt = step_dt
                n += 1
                if n % record_every == 0:
                    rec = {"iteration": int(solver.iteration), "sim_time": float(solver.sim_time), "dt": float(step_dt)}
                    if flow is not None:
                        for p in self.ivp["flow"]:
                            with contextlib.suppress(Exception):  # property not evaluated yet (cadence)
                                rec[f"max_{p['name']}"] = float(np.real(flow.max(p["name"])))
                    self.ivp["history"].append(rec)
                    if not self._state_finite(solver):
                        raise ToolFailure(
                            "BLOWUP_NAN",
                            f"non-finite values at iteration {solver.iteration}, sim_time {solver.sim_time:.6g}",
                            last_dt=step_dt,
                        )
            else:
                status = "stop_condition_reached"
        except ToolFailure:
            raise
        except Exception as exc:
            raise from_exception(exc, f"time step at iteration {solver.iteration}") from None
        if not self._state_finite(solver):
            raise ToolFailure("BLOWUP_NAN", f"non-finite values at iteration {solver.iteration}")
        wall = time.time() - t0
        self.ivp["steps_taken"] += n
        self.ivp["wall_time"] += wall
        out = {
            "status": status,
            "steps": n,
            "iteration": int(solver.iteration),
            "sim_time": float(solver.sim_time),
            "last_dt": last_dt,
            "wall_seconds": round(wall, 3),
            "seconds_per_step": round(wall / n, 6) if n else None,
            "proceed": bool(solver.proceed),
        }
        if flow is not None:
            out["flow"] = {}
            for p in self.ivp["flow"]:
                try:
                    out["flow"][p["name"]] = {
                        "max": float(np.real(flow.max(p["name"]))),
                        "average": float(np.real(flow.grid_average(p["name"]))),
                    }
                except Exception as exc:  # property cadence not reached yet
                    out["flow"][p["name"]] = f"unavailable: {exc}"
        if self.ivp["history"]:
            out["recent_history"] = self.ivp["history"][-5:]
        return out

    @staticmethod
    def _state_finite(solver: Any) -> bool:
        for f in solver.state:
            data = f.data
            if data.size and not np.all(np.isfinite(data)):
                return False
        return True

    def solver_status(self) -> dict[str, Any]:
        solver = self.require_solver()
        out: dict[str, Any] = {"solver": self.solver_kind}
        if self.solver_kind == "IVP":
            out.update(
                {
                    "iteration": int(solver.iteration),
                    "sim_time": float(solver.sim_time),
                    "proceed": bool(solver.proceed),
                    "stop": self.ivp["stop"],
                    "cfl": self.ivp["cfl"],
                    "fixed_dt": self.ivp["fixed_dt"],
                    "steps_taken_in_session": self.ivp["steps_taken"],
                    "wall_seconds": round(self.ivp["wall_time"], 3),
                    "finite": self._state_finite(solver),
                    "outputs": list(self.ivp["outputs"]),
                    "flow_properties": [p["name"] for p in self.ivp["flow"]],
                }
            )
        elif self.solver_kind == "EVP" and self.evp:
            out["last_solve"] = {k: v for k, v in self.evp.items() if k != "order"}
        elif self.solver_kind == "NLBVP":
            out["newton_history"] = self.nlbvp_history
        return out

    # ------------------------------------------------------------------ evaluation helpers
    def evaluate_field(self, expression: str) -> Any:
        """Evaluate an operator expression to a Dedalus Field."""
        self.require_domain()
        extra = {self.problem.eigenvalue} if self.problem and self.problem.eigenvalue else set()
        expr = safe_expr.check(expression, self.op_ctx("expression", extra))
        try:
            obj = eval(compile(expr, "<expression>", "eval"), self.ns)
            mod = d3()
            if isinstance(obj, (int, float, complex, np.number)):
                return obj
            if not isinstance(obj, mod.Field):
                obj = obj.evaluate()
            return obj
        except ToolFailure:
            raise
        except Exception as exc:
            raise from_exception(exc, f"evaluating {expr!r}") from None

    def auto_scales(self, target: int = 96, max_points: int = 4_000_000) -> tuple[float, ...]:
        """Per-axis grid scales so every axis has about ``target`` points (spectral interpolation for plots)."""
        _names, grids = self.domain_grids(1)
        sizes = [g.shape[i] for i, g in enumerate(grids)]
        scales = tuple(1.0 if n == 1 else float(min(8, max(1, math.ceil(target / n)))) for n in sizes)
        if np.prod([n * sc for n, sc in zip(sizes, scales, strict=False)]) > max_points:
            return tuple(1.0 for _ in sizes)
        return scales

    def field_grid(self, expression: str, scales: Any = 1.0) -> tuple[np.ndarray, list[str], list[np.ndarray], Any]:
        """Grid data, coordinate names and broadcastable coordinate grids for an expression."""
        f = self.evaluate_field(expression)
        if not hasattr(f, "change_scales"):
            raise ToolFailure("INVALID_ARGUMENT", f"{expression!r} evaluates to a constant {f!r}")
        f.change_scales(scales)
        data = np.array(f["g"])
        names, grids = self.domain_grids(scales)
        return data, names, grids, f

    def domain_grids(self, scales: Any = 1.0) -> tuple[list[str], list[np.ndarray]]:
        """Coordinate names and grids of the full domain (all coordinates, in order)."""
        assert self.domain is not None
        dist = self.ns["dist"]
        names = list(self.domain["names"])
        if self.domain["kind"] == "cartesian":
            by_coord = {info["coordinate"]: n for n, info in self.bases.items()}
            missing = [c for c in names if c not in by_coord]
            if missing:
                raise ToolFailure("INVALID_ARGUMENT", f"coordinates {missing} have no basis; add_basis first")
            objs = [self.ns[by_coord[c]] for c in names]
        else:
            if not self.bases:
                raise ToolFailure("INVALID_ARGUMENT", "add a basis first")
            objs = [self.ns[next(iter(self.bases))]]
        grids = [np.asarray(g) for g in dist.local_grids(*objs, scales=scales)]
        return names, grids

    def export_code(self, for_run: bool = False, run_cfg: dict[str, Any] | None = None) -> str:
        """Standalone script reproducing the session (and a main loop for IVPs)."""
        lines = [
            '"""Generated Dedalus script (dedalus-pde-mcp session export)."""',
            "",
            "import json",
            "import logging",
            "import time",
            "import numpy as np",
            "import dedalus.public as d3",
            "from dedalus.core.problems import parseables as dedalus_operators",
            "",
            "# bare operator names (grad, lap, integ, ...) as used in equation strings",
            "globals().update({k: v for k, v in dedalus_operators.items() if k != 'abs'})",
            "logger = logging.getLogger(__name__)",
            "OUTPUT_DIR = '.'",
            "pi = np.pi",
            "",
        ]
        for op in self.ops:
            lines.append(f"# {op.tool}")
            lines.append(op.code)
            lines.append("")
        if self.solver_kind == "IVP":
            lines += self._main_loop_code(for_run, run_cfg or {})
        elif self.solver_kind == "EVP" and self.evp:
            lines += [
                "evals = solver.eigenvalues[np.isfinite(solver.eigenvalues)]",
                "logger.info('finite eigenvalues: %d', evals.size)",
                "print(np.sort_complex(evals)[:20])",
            ]
        return "\n".join(lines) + "\n"

    def _main_loop_code(self, for_run: bool, cfg: dict[str, Any]) -> list[str]:
        cfl = self.ivp["cfl"] is not None
        dt = self.ivp.get("fixed_dt")
        if not cfl and dt is None:
            dt_line = "        timestep = DT  # set a fixed time step"
            pre = ["DT = 1e-3  # no time step was chosen in the session"]
        elif cfl:
            pre, dt_line = [], "        timestep = CFL.compute_timestep()"
        else:
            assert dt is not None
            pre, dt_line = [f"DT = {fmt_num(float(dt))}"], "        timestep = DT"
        log_every = int(cfg.get("log_every", 10))
        flow_names = [p["name"] for p in self.ivp["flow"]]
        flow_expr = ", ".join(f"{n!r}: float(np.real(flow.max({n!r})))" for n in flow_names)
        status = (
            [
                "def write_status(state, timestep):",
                "    # flow.max is collective: evaluate on every rank, write on rank 0 only",
                f"    flow_max = {{{flow_expr}}}" if flow_names else "    flow_max = {}",
                "    if dist.comm.rank != 0:",
                "        return",
                "    info = {'state': state, 'iteration': int(solver.iteration), 'sim_time': float(solver.sim_time),",
                "            'dt': float(timestep), 'wall_time': time.time() - START, 'flow_max': flow_max}",
                "    with open('status.json.tmp', 'w') as fh:",
                "        json.dump(info, fh)",
                "    import os",
                "    os.replace('status.json.tmp', 'status.json')",
                "",
            ]
            if for_run
            else []
        )
        body = [
            *pre,
            "START = time.time()",
            *status,
            "timestep = 0.0",
            "try:",
            "    logger.info('Starting main loop')",
            "    while solver.proceed:",
            dt_line,
            "        solver.step(timestep)",
            f"        if (solver.iteration - 1) % {log_every} == 0:",
        ]
        if flow_names:
            body.append(
                "            logger.info('Iteration=%i, Time=%e, dt=%e, "
                + ", ".join(f"max({n})=%e" for n in flow_names)
                + "' % (solver.iteration, solver.sim_time, timestep, "
                + ", ".join(f"flow.max({n!r})" for n in flow_names)
                + "))"
            )
        else:
            body.append(
                "            logger.info('Iteration=%i, Time=%e, dt=%e' "
                "% (solver.iteration, solver.sim_time, timestep))"
            )
        if for_run:
            body.append("            write_status('running', timestep)")
            body.append("            if not np.all([np.all(np.isfinite(f.data)) for f in solver.state]):")
            body.append("                raise FloatingPointError('non-finite values in solver state')")
        body += [
            "except BaseException:",
            "    logger.error('Exception raised, triggering end of main loop.')",
        ]
        if for_run:
            body.append("    if dist.comm.rank == 0:")
            body.append("        with open('status.json', 'w') as fh:")
            body.append(
                "            json.dump({'state': 'failed', 'iteration': int(solver.iteration), "
                "'sim_time': float(solver.sim_time)}, fh)"
            )
        body += ["    raise"]
        if for_run:
            body += ["else:", "    write_status('finished', timestep)"]
        body += ["finally:", "    solver.log_stats()"]
        return body

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "domain": self.domain,
            "bases": self.bases,
            "fields": {n: {"tensor": f.tensor, "bases": f.bases, "role": f.role} for n, f in self.fields.items()},
            "parameters": {k: jsonable(v) for k, v in self.params.items()},
            "substitutions": self.substitutions,
            "helpers": self.helpers,
            "problem": None,
            "solver": self.solver_kind,
            "n_operations": len(self.ops),
            "total_modes": self.total_modes() if self.bases else 0,
        }
        if self.problem:
            out["problem"] = {
                "kind": self.problem.kind,
                "variables": self.problem.variables,
                "eigenvalue": self.problem.eigenvalue,
                "equations": list(enumerate(self.problem.equations)),
                **self.count_summary(),
            }
        if self.solver_kind == "IVP":
            solver = self.ns["solver"]
            out["ivp"] = {
                "iteration": int(solver.iteration),
                "sim_time": float(solver.sim_time),
                "outputs": list(self.ivp["outputs"]),
                "flow": [p["name"] for p in self.ivp["flow"]],
                "cfl": bool(self.ivp["cfl"]),
                "fixed_dt": self.ivp["fixed_dt"],
            }
        if self.notes:
            out["notes"] = self.notes[-5:]
        return out

    def remove_object(self, name: str) -> dict[str, Any]:
        if name not in self.all_names():
            raise ToolFailure("OBJECT_NOT_FOUND", f"unknown object {name!r}")
        if self.domain and name in self.domain["names"]:
            raise ToolFailure("INVALID_ARGUMENT", "coordinates cannot be removed; use create_domain to start over")
        # refuse if another op refers to it
        users = []
        pat = re.compile(rf"\b{re.escape(name)}\b")
        for op in self.ops:
            if op.target == name:
                continue
            if pat.search(op.code):
                users.append(op.tool + (f"({op.target})" if op.target else ""))
        if users:
            raise ToolFailure(
                "INVALID_ARGUMENT", f"{name!r} is used by: {', '.join(users[:10])}; remove those first or reset_session"
            )
        self.ops = [op for op in self.ops if op.target != name]
        self.replay_into_self()
        return {"removed": name}


def _subproblem_size(sp: Any) -> int | None:
    """Matrix dimension of an eigenvalue subproblem, if Dedalus exposes it."""
    for attr in ("L_min", "M_min", "L_exp"):
        mat = getattr(sp, attr, None)
        if mat is not None and hasattr(mat, "shape"):
            return int(mat.shape[0])
    return None


def _coord_names(basis: Any) -> list[str]:
    cs = basis.coords
    return [c.name for c in getattr(cs, "coords", (cs,))]


def _sort_eigs(evals: np.ndarray, sort: str) -> list[int]:
    idx = np.flatnonzero(np.isfinite(evals))
    vals = evals[idx]
    if sort == "real":
        order = np.argsort(-np.real(vals))
    elif sort == "imag":
        order = np.argsort(-np.imag(vals))
    elif sort == "abs":
        order = np.argsort(np.abs(vals))
    elif sort == "real_ascending":
        order = np.argsort(np.real(vals))
    else:
        raise ToolFailure("INVALID_ARGUMENT", "sort must be real, imag, abs or real_ascending")
    return [int(i) for i in idx[order]]


def cplx(z: Any) -> Any:
    z = complex(z)
    if z.imag == 0:
        return z.real
    return {"real": z.real, "imag": z.imag}


def jsonable(v: Any) -> Any:
    if isinstance(v, complex):
        return {"real": v.real, "imag": v.imag}
    if isinstance(v, np.generic):
        return v.item()
    return v


def stats(data: np.ndarray) -> dict[str, Any]:
    if data.size == 0:
        return {"shape": list(data.shape)}
    if np.iscomplexobj(data):
        mag = np.abs(data)
        return {
            "shape": list(data.shape),
            "max_abs": float(mag.max()),
            "rms_abs": float(np.sqrt(np.mean(mag**2))),
            "finite": bool(np.all(np.isfinite(data))),
        }
    return {
        "shape": list(data.shape),
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": float(data.mean()),
        "rms": float(np.sqrt(np.mean(data**2))),
        "finite": bool(np.all(np.isfinite(data))),
    }
