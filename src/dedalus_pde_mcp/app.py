"""Server assembly: per-server state, the tool registry and ``create_server``.

Tools are plain functions whose first parameter is the :class:`ServerState`. ``create_server`` binds them
to one state object, hides that parameter from the published schema, serialises calls with a lock,
converts failures into structured tool errors and registers only the enabled toolsets.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import PROJECT_URL, __version__
from .config import ServerConfig
from .errors import ToolFailure, from_exception

logger = logging.getLogger("dedalus_pde_mcp")
audit_logger = logging.getLogger("dedalus_pde_mcp.audit")

INSTRUCTIONS = """\
Dedalus spectral PDE solver, driven step by step. Build a domain (create_domain, add_basis), fields
(create_field, add_taus, set_field), a problem (create_problem, add_equation), then solve (solve_lbvp,
solve_nlbvp, solve_evp, or build_solver + advance / start_run for time stepping) and inspect results
(check_resolution, evaluate, plot_field, plot_output). Read the dedalus://workflow and dedalus://tau-guide
resources first; load_template builds complete worked examples. Expressions may only use Dedalus operators,
session names, numbers and numpy functions. Errors are JSON objects {error, message, suggestion}.
"""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[..., Any]
    toolset: str
    title: str
    read_only: bool = False
    destructive: bool = False
    idempotent: bool = False
    open_world: bool = False


REGISTRY: dict[str, ToolSpec] = {}


def tool(
    toolset: str,
    title: str,
    *,
    read_only: bool = False,
    destructive: bool = False,
    idempotent: bool = False,
    open_world: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a tool implementation ``fn(state, **arguments)`` in a toolset."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        if fn.__name__ in REGISTRY:
            raise RuntimeError(f"duplicate tool {fn.__name__}")
        REGISTRY[fn.__name__] = ToolSpec(
            fn.__name__, fn, toolset, title, read_only, destructive, idempotent, open_world
        )
        return fn

    return deco


@dataclass
class ServerState:
    """Mutable state of one server: the Dedalus session, background runs and the call lock."""

    config: ServerConfig
    lock: threading.RLock = field(default_factory=threading.RLock)
    _session: Any = None
    _runs: Any = None

    @property
    def workspace(self) -> Path:
        return self.config.workspace

    @property
    def session(self) -> Any:
        if self._session is None:
            from .session import Session

            self._session = Session(
                self.config.workspace,
                max_modes=self.config.max_modes,
                max_dense_size=self.config.max_dense_size,
                max_wall_seconds=self.config.max_wall_seconds,
                check_cancelled=check_cancelled,
            )
        return self._session

    @property
    def runs(self) -> Any:
        if self._runs is None:
            from .runner import RunManager

            self._runs = RunManager(
                self.config.workspace,
                mpiexec=self.config.mpiexec,
                wrapper=self.config.run_wrapper,
                max_procs=self.config.max_procs,
                max_runs=self.config.max_runs,
            )
        return self._runs

    def call(self, tool_name: str, /, **arguments: Any) -> Any:
        """Call another tool implementation directly (used by templates)."""
        return REGISTRY[tool_name].fn(self, **arguments)

    def audit(self, name: str, arguments: dict[str, Any], outcome: str, seconds: float) -> None:
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tool": name,
            "outcome": outcome,
            "seconds": round(seconds, 3),
            "arguments": _truncate(arguments),
        }
        line = json.dumps(record, default=str)
        audit_logger.info(line)
        if self.config.audit_log is not None:
            self.config.audit_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config.audit_log, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def _truncate(value: Any, limit: int = 2000) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "...[truncated]"
    if isinstance(value, dict):
        return {k: _truncate(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_truncate(v, limit) for v in value[:200]]
    return value


def check_cancelled() -> None:
    """Raise if the client cancelled the current request (only inside SDK worker threads)."""
    try:
        import anyio.from_thread

        anyio.from_thread.check_cancelled()
    except RuntimeError:
        return  # not running in an anyio worker thread (tests, direct calls)


def _bind(spec: ToolSpec, state: ServerState) -> Callable[..., Any]:
    fn = spec.fn
    sig = inspect.signature(fn, eval_str=True)
    params = list(sig.parameters.values())[1:]  # drop the state parameter
    public_sig = sig.replace(parameters=params)

    def wrapper(**kwargs: Any) -> Any:
        t0 = time.time()
        with state.lock:
            try:
                result = fn(state, **kwargs)
            except ToolFailure as exc:
                state.audit(spec.name, kwargs, exc.code, time.time() - t0)
                raise ToolError(exc.to_json()) from None
            except ToolError:
                state.audit(spec.name, kwargs, "tool_error", time.time() - t0)
                raise
            except Exception as exc:
                logger.exception("tool %s failed unexpectedly", spec.name)
                failure = from_exception(exc, spec.name)
                state.audit(spec.name, kwargs, failure.code, time.time() - t0)
                raise ToolError(failure.to_json()) from None
            state.audit(spec.name, kwargs, "ok", time.time() - t0)
            session = state._session
            if session is not None and session.notes and isinstance(result, dict):
                result["notes"] = list(session.notes)
                session.notes.clear()
            return result

    functools.update_wrapper(wrapper, fn, assigned=("__module__", "__name__", "__qualname__"), updated=())
    wrapper.__doc__ = inspect.cleandoc(fn.__doc__ or "")
    wrapper.__signature__ = public_sig  # type: ignore[attr-defined]
    wrapper.__annotations__ = {p.name: p.annotation for p in params}
    wrapper.__annotations__["return"] = sig.return_annotation
    return wrapper


def create_server(config: ServerConfig | None = None) -> MCPServer:
    """Build an MCP server with its own state, registering the enabled toolsets."""
    from . import prompts, resources, tools  # noqa: F401  (import registers the tool implementations)

    config = config or ServerConfig.from_sources()
    config.workspace.mkdir(parents=True, exist_ok=True)
    # Import Dedalus (and so initialise MPI) here, in the main thread, not lazily in a worker thread
    # during the first tool call: MPI expects to be initialised by the thread that owns the process.
    from .dedalus_env import d3

    d3()
    state = ServerState(config)
    server = MCPServer(
        "dedalus-pde",
        title="Dedalus spectral PDE solver",
        description="Build, solve and analyse PDEs with the Dedalus spectral framework, step by step.",
        instructions=INSTRUCTIONS,
        version=__version__,
        website_url=PROJECT_URL,
    )
    for spec in REGISTRY.values():
        if spec.toolset not in config.toolsets:
            continue
        if spec.toolset == "custom" and not config.allow_custom_code:
            continue
        annotations = ToolAnnotations(
            title=spec.title,
            read_only_hint=spec.read_only,
            destructive_hint=None if spec.read_only else spec.destructive,
            idempotent_hint=None if spec.read_only else spec.idempotent,
            open_world_hint=spec.open_world,
        )
        server.add_tool(_bind(spec, state), name=spec.name, title=spec.title, annotations=annotations)
    resources.register(server, state)
    prompts.register(server)
    server._dedalus_state = state  # type: ignore[attr-defined]  # for tests and introspection
    return server
