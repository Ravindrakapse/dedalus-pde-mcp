"""Toolset 'core': domain, bases, fields, tau terms, problem definition, session and templates."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from .. import templates
from ..app import ServerState, tool
from ..errors import ToolFailure

Name = Annotated[
    str,
    Field(
        description="Identifier: a letter, then letters, digits or underscores.",
        pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$",
    ),
]
Expr = Annotated[str, Field(max_length=4000)]

# ---------------------------------------------------------------------------------------------- domain


@tool("core", "Create domain", destructive=True)
def create_domain(
    st: ServerState,
    coordinates: Annotated[
        Literal["cartesian", "polar", "s2", "spherical"],
        Field(
            description="Coordinate system: cartesian (1-3 names), polar (phi, r), s2 (sphere surface: phi, theta), "
            "spherical (phi, theta, r)."
        ),
    ],
    names: Annotated[
        list[str] | None,
        Field(
            description="Coordinate names. Required for cartesian, e.g. ['x', 'z']; optional otherwise.", max_length=3
        ),
    ] = None,
    dtype: Annotated[
        Literal["float64", "complex128"],
        Field(description="float64 for real problems; complex128 for eigenvalue problems and complex fields."),
    ] = "float64",
) -> dict[str, Any]:
    """Start a new problem domain. Clears the current session (background runs are kept).

    Cartesian domains also define unit vectors e<name> (e.g. ex, ez) and derivative helpers d<name>(A) (dx, dz).
    """
    return st.session.create_domain(coordinates, names, dtype)


@tool("core", "Add spectral basis")
def add_basis(
    st: ServerState,
    name: Name,
    kind: Annotated[
        str,
        Field(
            description="RealFourier, ComplexFourier, ChebyshevT, ChebyshevU, Legendre, Jacobi "
            "(cartesian) or Disk, Annulus (polar), Sphere (s2), Ball, Shell (spherical)."
        ),
    ],
    coordinate: Annotated[str | None, Field(description="Cartesian coordinate this basis spans.")] = None,
    size: Annotated[int | None, Field(description="Number of modes (cartesian bases).", ge=2, le=16384)] = None,
    bounds: Annotated[
        list[float | str] | None,
        Field(
            description="Interval [lower, upper]; numbers or parameter expressions such as 'Lx' or '2*pi/kx'.",
            min_length=2,
            max_length=2,
        ),
    ] = None,
    shape: Annotated[
        list[int] | None,
        Field(
            description="Curvilinear resolution, azimuthal first and radial last: [Nphi, Nr] (disk, annulus), "
            "[Nphi, Ntheta] (sphere), [Nphi, Ntheta, Nr] (ball, shell).",
            min_length=2,
            max_length=3,
        ),
    ] = None,
    radius: Annotated[float | str | None, Field(description="Radius of a disk, sphere or ball.")] = None,
    radii: Annotated[
        list[float | str] | None,
        Field(description="[inner, outer] radii of an annulus or shell.", min_length=2, max_length=2),
    ] = None,
    dealias: Annotated[
        float,
        Field(
            description="Dealiasing factor: 1.5 for quadratic nonlinearities, 1 for linear problems, 2 for cubic.",
            ge=1.0,
            le=3.0,
        ),
    ] = 1.5,
    a: Annotated[float | None, Field(description="Jacobi parameter a.")] = None,
    b: Annotated[float | None, Field(description="Jacobi parameter b.")] = None,
) -> dict[str, Any]:
    """Add a spectral basis: one per cartesian coordinate, or a single curvilinear basis."""
    return st.session.add_basis(name, kind, coordinate, size, shape, bounds, radius, radii, dealias, a, b)


@tool("core", "Show domain", read_only=True)
def get_domain_info(st: ServerState) -> dict[str, Any]:
    """Bases, sizes, total number of modes, helpers and a rough memory estimate."""
    s = st.session
    s.require_domain()
    total = s.total_modes()
    dealias = max([info.get("dealias", 1.0) for info in s.bases.values()] or [1.0])
    ndim = len(s.domain["names"])
    n_fields = sum(1 for f in s.fields.values() if f.role == "field")
    est = total * (dealias**ndim) * 8 * 16 * max(n_fields, 1)
    return {
        "domain": s.domain,
        "bases": s.bases,
        "total_modes": total,
        "max_modes": st.config.max_modes,
        "helpers": s.helpers,
        "rough_memory_mb": round(est / 1e6, 1),
        "advice": "in-process time stepping suits up to ~1e5-1e6 modes; use start_run (MPI) for larger runs",
    }


@tool("core", "Set parameter")
def set_parameter(
    st: ServerState,
    name: Name,
    value: Annotated[
        float | str,
        Field(description="A number or an expression of earlier parameters, e.g. '(Rayleigh*Prandtl)**(-1/2)'."),
    ],
) -> dict[str, Any]:
    """Define a named constant for use in bases, equations and expressions."""
    return st.session.set_parameter(name, value)


# ---------------------------------------------------------------------------------------------- fields


@tool("core", "Create field")
def create_field(
    st: ServerState,
    name: Name,
    bases: Annotated[
        list[str] | None,
        Field(
            description="Bases the field depends on ([] for a constant). Curvilinear sub-bases are allowed: "
            "'disk.edge', 'ball.surface', 'annulus.outer_edge', 'shell.outer_surface', 'disk.radial_basis'."
        ),
    ] = None,
    tensor: Annotated[Literal["scalar", "vector", "tensor"], Field(description="Tensor rank of the field.")] = "scalar",
) -> dict[str, Any]:
    """Create a field (an unknown, a forcing, or a non-constant coefficient)."""
    return st.session.create_field(name, bases, tensor)


@tool("core", "Add tau terms")
def add_taus(
    st: ServerState,
    variable: Annotated[str, Field(description="Field that needs boundary conditions.")],
    basis: Annotated[str, Field(description="Bounded basis (Chebyshev/Legendre/curvilinear) along which they apply.")],
    count: Annotated[
        int | None,
        Field(
            description="Number of boundary conditions (taus): usually 2 for a second-order equation, 1 for disk/ball.",
            ge=1,
            le=2,
        ),
    ] = None,
    formulation: Annotated[
        Literal["first_order", "second_order", "plain", "gauge"],
        Field(
            description="first_order: taus + lift + grad_<v> (use div(grad_<v>)); second_order: lift2_<basis>(tau, n); "
            "plain: taus + lift_<basis>; gauge: constant tau for pressure-like variables."
        ),
    ] = "first_order",
) -> dict[str, Any]:
    """Create the tau fields and lift helpers that impose boundary conditions, and return exactly how to use them.

    See the dedalus://tau-guide resource. All created taus must be listed as problem variables.
    """
    return st.session.add_taus(variable, basis, count, formulation)


@tool("core", "Define substitution")
def define_substitution(
    st: ServerState,
    name: Name,
    expression: Annotated[Expr, Field(description="Operator expression, e.g. '-div(skew(u))' or '-1j*omega*A'.")],
    args: Annotated[
        list[str] | None, Field(description="Argument names to make a function, e.g. ['A'].", max_length=4)
    ] = None,
) -> dict[str, Any]:
    """Name an operator expression for use in equations, or define a function of arguments.

    Example: ('dt', '-1j*omega*A', ['A']) turns d/dt into a multiplication in an eigenvalue problem.
    """
    return st.session.define_substitution(name, expression, args)


@tool("core", "Set field values")
def set_field(
    st: ServerState,
    name: Annotated[str, Field(description="Field to set.")],
    expression: Annotated[
        Expr,
        Field(
            description="Grid expression of the coordinates (x, z, r, theta, phi ...), "
            "parameters, pi and numpy functions, e.g. 'np.sin(2*pi*x/Lx)*z*(1-z)'."
        ),
    ],
    operation: Annotated[
        Literal["set", "add", "multiply"], Field(description="Replace, add to or multiply the current values.")
    ] = "set",
    component: Annotated[
        int | str | None, Field(description="Vector component (index or coordinate name); required for vector fields.")
    ] = None,
    scales: Annotated[float | None, Field(description="Grid scale to evaluate on (default 1).", gt=0, le=8)] = None,
) -> dict[str, Any]:
    """Set a field's grid values from an expression (initial conditions, forcing, coefficients)."""
    return st.session.set_field(name, expression, operation, component, scales)


@tool("core", "Fill with random noise")
def fill_random(
    st: ServerState,
    name: Annotated[str, Field(description="Field to fill.")],
    scale: Annotated[float, Field(description="Noise amplitude.", gt=0)] = 1e-3,
    seed: Annotated[int, Field(description="Random seed (reproducible).", ge=0)] = 42,
    distribution: Annotated[Literal["normal", "uniform"], Field(description="Noise distribution.")] = "normal",
    low_pass_scales: Annotated[
        float | None, Field(description="Keep only this fraction of modes, e.g. 0.25.", gt=0, le=1)
    ] = None,
) -> dict[str, Any]:
    """Fill a field with reproducible random noise. Combine with set_field(operation='multiply'/'add') to damp
    noise near walls and add a background state."""
    return st.session.fill_random(name, scale, seed, distribution, low_pass_scales)


# ---------------------------------------------------------------------------------------------- problem


@tool("core", "Create problem")
def create_problem(
    st: ServerState,
    kind: Annotated[
        Literal["IVP", "LBVP", "NLBVP", "EVP"],
        Field(description="IVP: time stepping; LBVP/NLBVP: linear/nonlinear boundary value problem; EVP: eigenvalues."),
    ],
    variables: Annotated[list[str], Field(description="All unknowns INCLUDING tau fields.", min_length=1)],
    eigenvalue: Annotated[str | None, Field(description="Eigenvalue name for an EVP (created as a constant).")] = None,
) -> dict[str, Any]:
    """Create the problem. IVP equations may use dt(...) and t. Replaces any previous problem and solver."""
    return st.session.create_problem(kind, variables, eigenvalue)


@tool("core", "Add equation")
def add_equation(
    st: ServerState,
    equation: Annotated[
        str,
        Field(
            description="'LHS = RHS'. Linear terms in the variables go left, nonlinear terms "
            "right. Boundary conditions: 'u(z=0) = 0', 'dz(b)(z=Lz) = 0'; gauges: "
            "'integ(p) = 0'.",
            max_length=4000,
        ),
    ],
) -> dict[str, Any]:
    """Add one equation and report whether the equation count matches the variable count."""
    return st.session.add_equation(equation)


@tool("core", "Remove equation", destructive=True)
def remove_equation(
    st: ServerState,
    index: Annotated[int, Field(description="Equation index from get_problem_info.", ge=0)],
) -> dict[str, Any]:
    """Remove an equation. The session is rebuilt and any solver is cleared."""
    return st.session.remove_equation(index)


@tool("core", "Show problem", read_only=True)
def get_problem_info(st: ServerState) -> dict[str, Any]:
    """Problem kind, variables, numbered equations and whether the equation count matches."""
    s = st.session
    p = s.require_problem()
    return {
        "kind": p.kind,
        "variables": p.variables,
        "eigenvalue": p.eigenvalue,
        "equations": [{"index": i, "equation": e} for i, e in enumerate(p.equations)],
        "solver": s.solver_kind,
        **s.count_summary(),
    }


# ---------------------------------------------------------------------------------------------- session


@tool("core", "Show session", read_only=True)
def get_session_state(st: ServerState) -> dict[str, Any]:
    """Everything defined so far: domain, bases, fields, parameters, substitutions, helpers, problem, solver."""
    out = st.session.state()
    out["server"] = st.config.describe()
    return out


@tool("core", "Reset session", destructive=True, idempotent=True)
def reset_session(st: ServerState) -> dict[str, Any]:
    """Clear the session. Background runs and workspace files are kept."""
    st.session.reset()
    return {"reset": True}


@tool("core", "Remove object", destructive=True)
def remove_object(
    st: ServerState,
    name: Annotated[str, Field(description="Field, parameter, substitution or basis that nothing else uses.")],
) -> dict[str, Any]:
    """Remove an unused object; the session is rebuilt from its recorded steps."""
    return st.session.remove_object(name)


@tool("core", "Export script")
def export_script(
    st: ServerState,
    filename: Annotated[
        str | None, Field(description="File name in the workspace 'scripts' folder.", pattern=r"^[A-Za-z0-9_.-]{1,80}$")
    ] = None,
) -> dict[str, Any]:
    """Write a standalone Dedalus script that reproduces the session (with a main loop for IVPs) and return it."""
    code = st.session.export_code()
    scripts = st.workspace / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    if filename:
        if ".." in filename:
            raise ToolFailure("INVALID_ARGUMENT", "filename may not contain '..'")
        name = filename if filename.endswith(".py") else filename + ".py"
    else:
        name = f"session_{len(list(scripts.glob('*.py'))) + 1:03d}.py"
    path = scripts / name
    path.write_text(code, encoding="utf-8")
    return {"path": str(path), "lines": code.count("\n"), "script": code}


@tool("core", "List templates", read_only=True, idempotent=True)
def list_templates(st: ServerState) -> dict[str, Any]:
    """Worked examples that load_template can build."""
    return {"templates": templates.list_templates()}


@tool("core", "Load template", destructive=True)
def load_template(
    st: ServerState,
    name: Annotated[str, Field(description="Template name from list_templates.")],
) -> dict[str, Any]:
    """Reset the session and build a worked example by replaying its tool calls. Returns the calls, so the pattern
    can be adapted with the same tools."""
    t = templates.TEMPLATES.get(name)
    if t is None:
        raise ToolFailure("INVALID_ARGUMENT", f"unknown template {name!r}; available: {sorted(templates.TEMPLATES)}")
    st.session.reset()
    done = []
    for tool_name, args in t["steps"]:
        st.call(tool_name, **args)
        done.append({"tool": tool_name, "arguments": args})
    return {"template": name, "description": t["description"], "calls": done, "next": t["next"]}
