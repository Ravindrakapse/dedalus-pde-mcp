"""Toolset 'analysis': evaluation, error norms, resolution checks and plots."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from mcp.server.mcpserver import Image
from mcp.types import TextContent
from pydantic import Field

from .. import plotting, safe_expr
from ..app import ServerState, tool
from ..errors import ToolFailure, from_exception
from ..session import Session, cplx, fmt_num, stats

Expr = Annotated[str, Field(max_length=4000)]
Part = Annotated[Literal["real", "imag", "abs"], Field(description="Part of complex data to plot.")]
Component = Annotated[
    int | str | None,
    Field(description="Vector component (index or coordinate name) or 'magnitude' (default for vectors)."),
]
SliceSpec = Annotated[
    dict[str, float] | None,
    Field(description="Fix coordinates for 3D data, e.g. {'z': 0.5}, {'r': 1.0} or {'phi': 0}."),
]
Filename = Annotated[
    str | None, Field(description="PNG file name in the workspace 'plots' folder.", pattern=r"^[A-Za-z0-9_.-]{1,80}$")
]
CMAPS = ("RdBu_r", "viridis", "magma", "inferno", "plasma", "coolwarm", "cividis", "turbo", "Greys")


def plot_path(st: ServerState, filename: str | None, stem: str) -> Path:
    plots = st.workspace / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    if filename:
        if ".." in filename:
            raise ToolFailure("INVALID_ARGUMENT", "filename may not contain '..'")
        return plots / (filename if filename.endswith(".png") else filename + ".png")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")[:40] or "plot"
    n = len(list(plots.glob("*.png"))) + 1
    return plots / f"{n:03d}_{slug}.png"


def image_result(info: dict[str, Any]) -> list[Image | TextContent]:
    return [Image(path=info["png"]), TextContent(type="text", text=json.dumps(info, default=str))]


def axis_labels(s: Session) -> list[str]:
    kind = s.domain["kind"] if s.domain else "cartesian"
    if kind == "cartesian":
        return list(s.domain["names"]) if s.domain else []
    return {
        "polar": ["m (azimuthal)", "n (radial)"],
        "s2": ["m (azimuthal)", "ell (degree)"],
        "spherical": ["m (azimuthal)", "ell (degree)", "n (radial)"],
    }[kind]


@tool("analysis", "Evaluate expression", read_only=True)
def evaluate(
    st: ServerState,
    expression: Annotated[
        Expr, Field(description="Operator expression of the current fields, e.g. 'integ(b)', 'f(r=0)', 'u@u'.")
    ],
) -> dict[str, Any]:
    """Evaluate an expression: a scalar comes back as a number, a field as min/max/mean/rms."""
    s = st.session
    f = s.evaluate_field(expression)
    if isinstance(f, (int, float, complex, np.number)):
        return {"expression": expression, "value": cplx(f)}
    f.change_scales(1)
    data = np.asarray(f["g"])
    if data.size == 1:
        return {"expression": expression, "value": cplx(data.ravel()[0])}
    return {"expression": expression, "tensor_rank": len(f.tensorsig), **stats(data)}


@tool("analysis", "Values at points", read_only=True)
def point_values(
    st: ServerState,
    expression: Expr,
    points: Annotated[
        list[dict[str, float]],
        Field(description="Points as {coordinate: value}, e.g. [{'x': 1.0, 'z': 0.5}].", min_length=1, max_length=200),
    ],
) -> dict[str, Any]:
    """Spectrally interpolate an expression at points. Give every coordinate the expression varies in."""
    s = st.session
    s.require_domain()
    expr = safe_expr.check(expression, s.op_ctx("expression"))
    vals = []
    for pt in points:
        if not pt:
            raise ToolFailure("INVALID_ARGUMENT", "each point is a dict {coordinate: value}")
        for k in pt:
            if k not in s.domain["names"]:
                raise ToolFailure("INVALID_ARGUMENT", f"unknown coordinate {k!r}")
        args = ", ".join(f"{k}={fmt_num(float(v))}" for k, v in pt.items())
        f = s.evaluate_field(f"({expr})({args})")
        data = np.asarray(f["g"] if hasattr(f, "change_scales") else f)
        if data.size > len(s.domain["names"]) ** 2:
            raise ToolFailure(
                "INVALID_ARGUMENT", "the expression still varies after interpolation: give all coordinates"
            )
        flat = data.ravel()
        vals.append({"point": pt, "value": [cplx(v) for v in flat] if flat.size > 1 else cplx(flat[0])})
    return {"expression": expr, "values": vals}


@tool("analysis", "Error against exact solution", read_only=True)
def compute_error(
    st: ServerState,
    expression: Annotated[Expr, Field(description="Expression of the fields, e.g. 'u'.")],
    exact: Annotated[Expr, Field(description="Grid expression of the coordinates, e.g. 'np.sin(x)*np.sin(pi*y)'.")],
    scales: Annotated[float, Field(description="Grid scale for the comparison.", gt=0, le=8)] = 1.0,
) -> dict[str, Any]:
    """Compare with an exact solution: maximum (L-infinity), RMS over grid points and relative errors."""
    s = st.session
    data, names, grids, _ = s.field_grid(expression, scales)
    ex = safe_expr.check(exact, s.grid_ctx(set(names)))
    env: dict[str, Any] = {"__builtins__": {}, "np": np, "pi": np.pi, **dict(s.params)}
    env.update(dict(zip(names, grids, strict=True)))
    try:
        ref = eval(compile(ex, "<exact>", "eval"), env)
    except Exception as exc:
        raise from_exception(exc, "evaluating the exact solution") from None
    ref = np.broadcast_to(np.asarray(ref, dtype=complex if np.iscomplexobj(data) else float), data.shape)
    diff = np.abs(data - ref)
    linf = float(diff.max())
    scale_ref = float(np.abs(ref).max()) or 1.0
    return {
        "expression": expression,
        "exact": ex,
        "linf_error": linf,
        "rms_error": float(np.sqrt(np.mean(diff**2))),
        "relative_linf_error": linf / scale_ref,
        "grid_shape": list(data.shape),
    }


@tool("analysis", "Check spectral resolution")
def check_resolution(
    st: ServerState,
    expression: Annotated[Expr, Field(description="Field or expression to check, e.g. 'b'.")],
    plot: Annotated[bool, Field(description="Also return the coefficient spectrum as an image.")] = False,
) -> list[Image | TextContent] | dict[str, Any]:
    """Measure how far the spectral coefficients decay along each axis. Tail-to-peak below 1e-6 is resolved; above
    1e-3 is under-resolved."""
    s = st.session
    f = s.evaluate_field(expression)
    if not hasattr(f, "change_scales"):
        raise ToolFailure("INVALID_ARGUMENT", "expression is a constant")
    coeffs = np.array(f["c"])
    rank = len(f.tensorsig)
    report = plotting.resolution_report(coeffs, rank, axis_labels(s))
    report["expression"] = expression
    if plot:
        info = plotting.plot_spectrum(
            coeffs,
            rank,
            axis_labels(s),
            plot_path(st, None, f"spectrum_{expression}"),
            f"coefficient spectrum: {expression}",
        )
        report["png"] = info["png"]
        return image_result(report)
    return report


@tool("analysis", "Plot field")
def plot_field(
    st: ServerState,
    expression: Annotated[Expr, Field(description="Field or expression to plot, e.g. 'b' or '-div(skew(u))'.")],
    component: Component = None,
    part: Part = "real",
    slice: SliceSpec = None,
    scales: Annotated[
        float | None,
        Field(
            description="Grid refinement; default interpolates to about 96 points per axis, 1 is the native grid.",
            gt=0,
            le=8,
        ),
    ] = None,
    title: Annotated[str | None, Field(max_length=200)] = None,
    cmap: Annotated[
        Literal["RdBu_r", "viridis", "magma", "inferno", "plasma", "coolwarm", "cividis", "turbo", "Greys"],
        Field(description="Colour map."),
    ] = "RdBu_r",
    filename: Filename = None,
) -> list[Image | TextContent]:
    """Plot a field on its grid as a PNG: a line in 1D; a colour map in 2D (disks in the plane, spheres as
    latitude-longitude maps); 3D data needs a slice."""
    s = st.session
    data, names, grids, f = s.field_grid(expression, scales if scales else s.auto_scales())
    arr, clabel = plotting.select_component(data, len(f.tensorsig), component, s.domain["names"])
    arr = plotting.take_part(arr, part)
    t = title or f"{expression} {clabel}".strip()
    info = plotting.plot_array(arr, names, grids, s.domain["kind"], plot_path(st, filename, expression), t, cmap, slice)
    if s.solver_kind == "IVP":
        info["sim_time"] = float(s.ns["solver"].sim_time)
    return image_result(info)


@tool("analysis", "Plot coefficient spectrum")
def plot_spectrum(
    st: ServerState,
    expression: Annotated[Expr, Field(description="Field or expression.")],
    filename: Filename = None,
) -> list[Image | TextContent]:
    """Plot coefficient magnitude against mode index along each axis (log scale), with the resolution report."""
    s = st.session
    f = s.evaluate_field(expression)
    if not hasattr(f, "change_scales"):
        raise ToolFailure("INVALID_ARGUMENT", "expression is a constant")
    coeffs = np.array(f["c"])
    info = plotting.plot_spectrum(
        coeffs,
        len(f.tensorsig),
        axis_labels(s),
        plot_path(st, filename, f"spectrum_{expression}"),
        f"coefficient spectrum: {expression}",
    )
    info.update(plotting.resolution_report(coeffs, len(f.tensorsig), axis_labels(s)))
    return image_result(info)


@tool("analysis", "Plot eigenmode")
def plot_eigenmode(
    st: ServerState,
    index: Annotated[int, Field(description="Eigenvalue index from solve_evp.", ge=0)],
    variable: Annotated[str, Field(description="Variable to plot, e.g. 'b'.")],
    component: Component = None,
    part: Part = "real",
    slice: SliceSpec = None,
    scales: Annotated[float | None, Field(description="Grid refinement (default automatic).", gt=0, le=8)] = None,
    filename: Filename = None,
) -> list[Image | TextContent]:
    """Load an eigenmode into the fields and plot one variable (phase normalised so the peak is real)."""
    s = st.session
    s.set_eigenmode(index)
    data, names, grids, f = s.field_grid(variable, scales if scales else s.auto_scales())
    arr, clabel = plotting.select_component(data, len(f.tensorsig), component, s.domain["names"])
    flat = arr.ravel()
    if np.iscomplexobj(flat) and flat.size:
        k = int(np.argmax(np.abs(flat)))
        if flat[k] != 0:
            arr = arr * (abs(flat[k]) / flat[k])
    arr = plotting.take_part(arr, part)
    zero_mode = bool(arr.size and np.max(np.abs(arr)) == 0)
    lam = s.ns["solver"].eigenvalues[index]
    t = f"eigenmode {index}: {variable} {clabel} | eigenvalue {complex(lam):.6g}"
    info = plotting.plot_array(
        arr, names, grids, s.domain["kind"], plot_path(st, filename, f"mode{index}_{variable}"), t, "RdBu_r", slice
    )
    info["eigenvalue"] = cplx(lam)
    if zero_mode:
        info["warning"] = (
            "this variable is zero on the grid for this mode; for a Fourier Nyquist mode (e.g. "
            "ComplexFourier size 2) use size >= 4 and select the mode with group=[1, None]"
        )
    return image_result(info)


@tool("analysis", "Plot eigenvalues")
def plot_eigenvalues(
    st: ServerState,
    n_highlight: Annotated[int, Field(description="Leading eigenvalues to highlight.", ge=0, le=200)] = 10,
    filename: Filename = None,
) -> list[Image | TextContent]:
    """Plot the finite eigenvalues of the last solve_evp in the complex plane."""
    s = st.session
    solver = s.require_solver("EVP")
    if s.evp is None:
        raise ToolFailure("NO_SOLVER", "run solve_evp first")
    evals = np.asarray(solver.eigenvalues)
    info = plotting.plot_eigenvalues(
        evals,
        s.evp["order"][:n_highlight],
        plot_path(st, filename, "eigenvalues"),
        f"eigenvalues (sorted by {s.evp['sort']})",
    )
    info["n_finite"] = int(np.isfinite(evals).sum())
    return image_result(info)


@tool("analysis", "Plot time history")
def plot_history(
    st: ServerState,
    names: Annotated[list[str] | None, Field(description="Series to include (default: all).")] = None,
    logy: Annotated[bool, Field(description="Logarithmic y axis.")] = False,
    filename: Filename = None,
) -> list[Image | TextContent]:
    """Plot the series recorded by advance (dt and the maximum of each flow property) against simulation time."""
    s = st.session
    hist = s.ivp["history"]
    if not hist:
        raise ToolFailure("INVALID_ARGUMENT", "no history yet: call advance first")
    keys = [k for k in hist[-1] if k not in ("iteration", "sim_time")]
    if names:
        keys = [k for k in keys if k in names or k.removeprefix("max_") in names]
    t = np.array([h["sim_time"] for h in hist])
    series = {k: (t, np.array([h.get(k, np.nan) for h in hist], dtype=float)) for k in keys}
    info = plotting.plot_series(series, plot_path(st, filename, "history"), "time series", logy=logy)
    info["n_points"] = len(hist)
    return image_result(info)
