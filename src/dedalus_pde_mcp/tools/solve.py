"""Toolset 'solve': boundary value, eigenvalue and initial value solvers, time stepping and outputs."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from ..app import ServerState, tool

Expr = Annotated[str, Field(max_length=4000)]


@tool("solve", "Build solver")
def build_solver(
    st: ServerState,
    timestepper: Annotated[
        str | None,
        Field(description="IVP only: RK222 (default), RK443, RK111, SBDF1-4, CNAB1-2, MCNAB2, CNLF2, RKSMR, RKGFY."),
    ] = None,
    ncc_cutoff: Annotated[
        float | None, Field(description="Truncation for non-constant coefficient expansions.", gt=0)
    ] = None,
    entry_cutoff: Annotated[float | None, Field(description="Matrix entries below this are dropped.", ge=0)] = None,
) -> dict[str, Any]:
    """Assemble the solver matrices (checks the problem is well posed). Needed before time stepping; the solve_*
    tools build their own solver when missing."""
    return st.session.build_solver(timestepper, ncc_cutoff, entry_cutoff)


@tool("solve", "Solve linear BVP")
def solve_lbvp(st: ServerState) -> dict[str, Any]:
    """Solve the linear boundary value problem; returns min/max/rms of each variable."""
    return st.session.solve_lbvp()


@tool("solve", "Solve nonlinear BVP")
def solve_nlbvp(
    st: ServerState,
    tolerance: Annotated[
        float, Field(description="Stop when the Newton perturbation norm is below this.", gt=0)
    ] = 1e-10,
    max_iterations: Annotated[int, Field(description="Maximum Newton iterations.", ge=1, le=500)] = 30,
    damping: Annotated[float, Field(description="Newton step damping (1 = full step).", gt=0, le=1)] = 1.0,
    ncc_cutoff: Annotated[
        float | None, Field(description="Truncation for non-constant coefficients, e.g. 1e-3.", gt=0)
    ] = None,
) -> dict[str, Any]:
    """Solve a nonlinear boundary value problem by Newton iteration from the current field values (the initial
    guess)."""
    return st.session.solve_nlbvp(tolerance, max_iterations, damping, ncc_cutoff)


@tool("solve", "Solve eigenvalue problem")
def solve_evp(
    st: ServerState,
    subproblem: Annotated[int | None, Field(description="Subproblem index (when not using group).", ge=0)] = None,
    group: Annotated[
        list[int | None] | None,
        Field(description="Mode numbers per axis, None for coupled axes, e.g. [1, None] or [5, None]."),
    ] = None,
    sparse: Annotated[
        bool, Field(description="Sparse solve for n_modes eigenvalues near target (large problems).")
    ] = False,
    n_modes: Annotated[int, Field(description="Eigenvalues to compute in a sparse solve.", ge=1, le=500)] = 10,
    target: Annotated[float, Field(description="Real part of the sparse-solve target.")] = 0.0,
    target_imag: Annotated[float, Field(description="Imaginary part of the sparse-solve target.")] = 0.0,
    sort: Annotated[
        Literal["real", "imag", "abs", "real_ascending"],
        Field(
            description="real: largest real part first (growth of exp(s t)); imag: largest imaginary part first "
            "(growth of exp(-i omega t)); abs: smallest magnitude first."
        ),
    ] = "real",
    n_report: Annotated[int, Field(description="Eigenvalues to return.", ge=1, le=200)] = 10,
    entry_cutoff: Annotated[float | None, Field(description="Matrix entry cutoff (0 keeps all entries).", ge=0)] = None,
) -> dict[str, Any]:
    """Solve the eigenvalue problem for one subproblem (one set of Fourier/azimuthal mode numbers).

    Dense solves return every eigenvalue; confirm physical ones with evp_drift_filter.
    """
    tgt: float | complex = complex(target, target_imag) if target_imag else float(target)
    return st.session.solve_evp(subproblem, group, sparse, n_modes, tgt, sort, n_report, entry_cutoff)


@tool("solve", "Filter spurious eigenvalues")
def evp_drift_filter(
    st: ServerState,
    resolution_factor: Annotated[
        float, Field(description="Resolution multiplier for the comparison solve.", gt=1, le=3)
    ] = 1.5,
    rel_tol: Annotated[float, Field(description="Relative agreement required to keep an eigenvalue.", gt=0)] = 1e-6,
    n_report: Annotated[int, Field(description="Eigenvalues to return.", ge=1, le=200)] = 20,
) -> dict[str, Any]:
    """Re-solve the last eigenvalue problem at higher resolution and keep only eigenvalues that agree: spurious
    (unresolved) modes drift between resolutions and are discarded."""
    return st.session.evp_drift_filter(resolution_factor, rel_tol, n_report)


@tool("solve", "Set stop conditions")
def configure_ivp(
    st: ServerState,
    stop_sim_time: Annotated[float | None, Field(description="Stop at this simulation time.", gt=0)] = None,
    stop_iteration: Annotated[int | None, Field(description="Stop after this many iterations.", ge=1)] = None,
    stop_wall_time: Annotated[float | None, Field(description="Stop after this many wall-clock seconds.", gt=0)] = None,
) -> dict[str, Any]:
    """Set stop conditions for time stepping (after build_solver). Required before start_run."""
    return st.session.configure_ivp(stop_sim_time, stop_iteration, stop_wall_time)


@tool("solve", "Configure adaptive time step")
def configure_cfl(
    st: ServerState,
    velocity: Annotated[Expr, Field(description="Velocity field expression, usually 'u'.")],
    initial_dt: Annotated[float, Field(description="First time step.", gt=0)],
    safety: Annotated[float, Field(description="CFL safety factor.", gt=0, le=5)] = 0.5,
    threshold: Annotated[float, Field(description="Relative change needed before dt is updated.", ge=0)] = 0.05,
    cadence: Annotated[int, Field(description="Iterations between dt updates.", ge=1)] = 10,
    max_change: Annotated[float, Field(description="Largest factor dt may grow by per update.", ge=1)] = 1.5,
    min_change: Annotated[float, Field(description="Smallest factor dt may shrink to per update.", gt=0, le=1)] = 0.5,
    max_dt: Annotated[float | None, Field(description="Upper bound on dt.", gt=0)] = None,
    min_dt: Annotated[float | None, Field(description="Lower bound on dt.", gt=0)] = None,
) -> dict[str, Any]:
    """Use an adaptive time step from the advective CFL condition of a velocity field."""
    return st.session.configure_cfl(
        velocity, initial_dt, safety, threshold, cadence, max_change, min_change, max_dt, min_dt
    )


@tool("solve", "Track flow property")
def add_flow_property(
    st: ServerState,
    expression: Annotated[Expr, Field(description="Diagnostic expression, e.g. 'np.sqrt(u@u)/nu'.")],
    name: Annotated[str, Field(description="Property name, e.g. 'Re'.", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")],
    cadence: Annotated[int, Field(description="Iterations between evaluations.", ge=1)] = 10,
) -> dict[str, Any]:
    """Track a global diagnostic during time stepping; its maximum and average are reported by advance."""
    return st.session.add_flow_property(expression, name, cadence)


@tool("solve", "Add HDF5 output")
def add_output(
    st: ServerState,
    handler: Annotated[
        str, Field(description="Output name (also the folder name).", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
    ],
    tasks: Annotated[
        list[dict[str, Any]],
        Field(
            description="Items {'expression': 'b', 'name': 'buoyancy'}; optional 'layout' ('g' grid, 'c' coefficients) "
            "and 'scales'. Example: [{'expression': 'integ(0.5*u@u)', 'name': 'KE'}].",
            min_length=1,
            max_length=50,
        ),
    ],
    sim_dt: Annotated[float | None, Field(description="Write every sim_dt of simulation time.", gt=0)] = None,
    iter: Annotated[int | None, Field(description="Write every iter iterations.", ge=1)] = None,
    wall_dt: Annotated[float | None, Field(description="Write every wall_dt seconds.", gt=0)] = None,
    max_writes: Annotated[int | None, Field(description="Writes per file before a new file is started.", ge=1)] = None,
) -> dict[str, Any]:
    """Write fields or diagnostics to HDF5 during time stepping (also used by start_run)."""
    return st.session.add_output(handler, tasks, sim_dt, iter, wall_dt, max_writes)


@tool("solve", "Advance in time")
def advance(
    st: ServerState,
    steps: Annotated[int | None, Field(description="Number of time steps.", ge=1)] = None,
    until_sim_time: Annotated[float | None, Field(description="Advance up to this simulation time.")] = None,
    dt: Annotated[float | None, Field(description="Fixed time step (otherwise the CFL step).", gt=0)] = None,
    max_wall_seconds: Annotated[
        float, Field(description="Wall-clock budget for this call; call again to continue.", gt=0)
    ] = 120.0,
    record_every: Annotated[int, Field(description="Iterations between history records.", ge=1)] = 10,
) -> dict[str, Any]:
    """Time-step the IVP in this process by a number of steps, up to a time, or until the stop conditions,
    within a wall-clock budget. Detects blow-up (NaN/Inf). Use start_run for long runs."""
    return st.session.advance(steps, until_sim_time, dt, max_wall_seconds, record_every)


@tool("solve", "Show solver status", read_only=True)
def get_solver_status(st: ServerState) -> dict[str, Any]:
    """Iteration, simulation time, stop conditions, time step settings, outputs and health of the solver."""
    return st.session.solver_status()
