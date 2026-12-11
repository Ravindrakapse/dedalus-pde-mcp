"""Toolset 'runs': background MPI runs of the current IVP set-up."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from ..app import ServerState, tool
from ..errors import ToolFailure

RunId = Annotated[str, Field(description="Run id returned by start_run.", pattern=r"^[0-9A-Za-z-]{1,64}$")]


@tool("runs", "Start background run")
def start_run(
    st: ServerState,
    n_procs: Annotated[int, Field(description="MPI processes (1 for 1D problems).", ge=1)] = 1,
    label: Annotated[str | None, Field(description="Free-text label.", max_length=80, pattern=r"^[\w .:+-]*$")] = None,
    log_every: Annotated[int, Field(description="Iterations between log lines and status updates.", ge=1)] = 10,
) -> dict[str, Any]:
    """Run the current IVP set-up (domain, initial conditions, equations, solver, CFL, outputs, stop conditions)
    as a separate MPI job, from its initial state. Poll get_run_status; read results with plot_output(source=run_id)."""
    s = st.session
    s.require_solver("IVP")
    if not any(v is not None for v in s.ivp["stop"].values()):
        raise ToolFailure("INVALID_ARGUMENT", "set a stop condition with configure_ivp first")
    script = s.export_code(for_run=True, run_cfg={"log_every": log_every})
    dim = len(s.domain["names"]) if s.domain else 1
    return st.runs.start(script, int(n_procs), label, dim)


@tool("runs", "Get run status", read_only=True)
def get_run_status(st: ServerState, run_id: RunId) -> dict[str, Any]:
    """State (waiting_or_starting, running, finished, failed, cancelled, lost), progress and outputs of a run."""
    return st.runs.status(run_id)


@tool("runs", "Read run log", read_only=True)
def tail_run_log(
    st: ServerState,
    run_id: RunId,
    lines: Annotated[int, Field(description="Number of lines from the end.", ge=1, le=500)] = 40,
) -> dict[str, Any]:
    """Last lines of a run's log."""
    return st.runs.tail(run_id, lines)


@tool("runs", "Cancel run", destructive=True, idempotent=True)
def cancel_run(st: ServerState, run_id: RunId) -> dict[str, Any]:
    """Stop a background run and all of its MPI processes."""
    return st.runs.cancel(run_id)


@tool("runs", "List runs", read_only=True)
def list_runs(st: ServerState) -> dict[str, Any]:
    """All background runs with their state."""
    return {"runs": st.runs.list(), "max_concurrent_runs": st.config.max_runs, "max_procs": st.config.max_procs}
