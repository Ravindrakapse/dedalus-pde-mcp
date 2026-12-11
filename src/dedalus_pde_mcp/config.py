"""Server configuration: command-line flags, then ``DEDALUS_MCP_*`` environment variables, then defaults."""

from __future__ import annotations

import os
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENV_PREFIX = "DEDALUS_MCP_"

#: Tool groups that can be enabled independently (see ``--toolsets``).
TOOLSETS: dict[str, str] = {
    "core": "Domain, bases, fields, tau terms, problem definition, session management and templates.",
    "solve": "Solvers for boundary value, eigenvalue and initial value problems, time stepping and outputs.",
    "analysis": "Evaluation, error norms, resolution checks and plots of fields, spectra and eigenmodes.",
    "outputs": "Reading and plotting HDF5 output and workspace files.",
    "runs": "Background MPI runs: start, monitor, cancel.",
    "custom": "Arbitrary Python in the session namespace (also needs --allow-custom-code).",
}
DEFAULT_TOOLSETS: frozenset[str] = frozenset({"core", "solve", "analysis", "outputs", "runs"})


def default_workspace() -> Path:
    """Per-user data directory (XDG on Linux, Application Support on macOS)."""
    home = Path.home()
    if os.uname().sysname == "Darwin":
        base = home / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share")
    return base / "dedalus-pde-mcp" / "workspace"


def parse_toolsets(value: str | None, allow_custom_code: bool) -> frozenset[str]:
    """Parse a comma-separated toolset list; 'default' and 'all' are accepted."""
    if not value:
        names = set(DEFAULT_TOOLSETS)
    else:
        names = set()
        for item in (v.strip().lower() for v in value.split(",")):
            if not item:
                continue
            if item == "default":
                names |= DEFAULT_TOOLSETS
            elif item == "all":
                names |= set(TOOLSETS)
            elif item in TOOLSETS:
                names.add(item)
            else:
                raise ValueError(f"unknown toolset {item!r}; choose from {', '.join(TOOLSETS)}, default, all")
    if not allow_custom_code:
        names.discard("custom")
    return frozenset(names)


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServerConfig:
    """Everything that changes how the server behaves. Immutable once the server starts."""

    workspace: Path = field(default_factory=default_workspace)
    toolsets: frozenset[str] = DEFAULT_TOOLSETS
    allow_custom_code: bool = False
    max_procs: int = 8
    max_runs: int = 2
    max_modes: int = 4_000_000
    max_dense_size: int = 6000
    max_wall_seconds: float = 600.0
    mpiexec: str = "mpiexec"
    run_wrapper: tuple[str, ...] = ()
    audit_log: Path | None = None
    log_level: str = "WARNING"

    @classmethod
    def from_sources(cls, cli: Mapping[str, Any] | None = None, env: Mapping[str, str] | None = None) -> ServerConfig:
        """Build a configuration; ``cli`` values (if not None) win over ``env`` values, which win over defaults."""
        cli = dict(cli or {})
        env = dict(os.environ if env is None else env)

        def pick(key: str) -> Any:
            if cli.get(key) is not None:
                return cli[key]
            return env.get(ENV_PREFIX + key.upper())

        allow_custom = bool(cli.get("allow_custom_code")) or _truthy(env.get(ENV_PREFIX + "ALLOW_CUSTOM_CODE"))
        kwargs: dict[str, Any] = {"allow_custom_code": allow_custom}
        ws = pick("workspace")
        if ws:
            kwargs["workspace"] = Path(ws).expanduser().resolve()
        kwargs["toolsets"] = parse_toolsets(pick("toolsets"), allow_custom)
        for key, conv in (
            ("max_procs", int),
            ("max_runs", int),
            ("max_modes", int),
            ("max_dense_size", int),
            ("max_wall_seconds", float),
        ):
            v = pick(key)
            if v is not None and v != "":
                val = conv(v)
                if val <= 0:
                    raise ValueError(f"{key} must be positive")
                kwargs[key] = val
        if pick("mpiexec"):
            kwargs["mpiexec"] = str(pick("mpiexec"))
        wrapper = pick("run_wrapper")
        if wrapper:
            kwargs["run_wrapper"] = tuple(shlex.split(str(wrapper)))
        audit = pick("audit_log")
        if audit:
            kwargs["audit_log"] = Path(audit).expanduser().resolve()
        level = pick("log_level")
        if level:
            level = str(level).upper()
            if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
                raise ValueError("log level must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
            kwargs["log_level"] = level
        return cls(**kwargs)

    def describe(self) -> dict[str, Any]:
        return {
            "workspace": str(self.workspace),
            "toolsets": sorted(self.toolsets),
            "allow_custom_code": self.allow_custom_code,
            "max_procs": self.max_procs,
            "max_runs": self.max_runs,
            "max_modes": self.max_modes,
            "max_dense_size": self.max_dense_size,
            "max_wall_seconds": self.max_wall_seconds,
            "mpiexec": self.mpiexec,
            "run_wrapper": " ".join(self.run_wrapper) or None,
        }
