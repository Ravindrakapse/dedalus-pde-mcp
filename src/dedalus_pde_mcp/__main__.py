"""Command line: ``dedalus-pde-mcp [options]`` (or ``python -m dedalus_pde_mcp``)."""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import sys
from typing import Any

from . import __version__
from .config import ENV_PREFIX, TOOLSETS, ServerConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dedalus-pde-mcp",
        description="MCP server for the Dedalus spectral PDE framework. Every option can also be set with an "
        f"environment variable {ENV_PREFIX}<OPTION> (e.g. {ENV_PREFIX}WORKSPACE); flags take precedence.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="HTTP port (default 8000)")
    p.add_argument(
        "--allowed-hosts",
        default=None,
        help="comma-separated Host header values accepted over HTTP (default: localhost only)",
    )
    p.add_argument("--workspace", help="directory for plots, scripts, outputs and runs")
    p.add_argument("--toolsets", help=f"comma-separated toolsets ({', '.join(TOOLSETS)}, default, all)")
    p.add_argument(
        "--allow-custom-code",
        action="store_true",
        default=None,
        help="enable the run_custom_code tool (arbitrary Python; use only in an isolated environment)",
    )
    p.add_argument("--max-procs", type=int, help="maximum MPI processes per background run (default 8)")
    p.add_argument("--max-runs", type=int, help="maximum concurrent background runs (default 2)")
    p.add_argument("--max-modes", type=int, help="maximum total spectral modes in a session (default 4000000)")
    p.add_argument("--max-dense-size", type=int, help="largest dense eigenvalue solve (default 6000)")
    p.add_argument("--max-wall-seconds", type=float, help="cap on in-process time stepping per call (default 600)")
    p.add_argument("--mpiexec", help="MPI launcher for background runs (default: mpiexec next to Python)")
    p.add_argument("--run-wrapper", help="command prefixed to background runs, e.g. 'nice -n 19'")
    p.add_argument("--audit-log", help="append a JSON line per tool call to this file")
    p.add_argument("--log-level", help="DEBUG, INFO, WARNING (default), ERROR")
    p.add_argument("--list-tools", action="store_true", help="print the enabled tools and exit")
    return p


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cli: dict[str, Any] = {
        k: getattr(args, k)
        for k in (
            "workspace",
            "toolsets",
            "allow_custom_code",
            "max_procs",
            "max_runs",
            "max_modes",
            "max_dense_size",
            "max_wall_seconds",
            "mpiexec",
            "run_wrapper",
            "audit_log",
            "log_level",
        )
    }
    try:
        config = ServerConfig.from_sources(cli)
    except ValueError as exc:
        sys.exit(f"dedalus-pde-mcp: {exc}")
    logging.basicConfig(
        stream=sys.stderr, level=config.log_level, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    os.environ.setdefault(ENV_PREFIX + "LOG_LEVEL", config.log_level)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    from .app import create_server

    server = create_server(config)
    if args.list_tools:
        from .app import REGISTRY

        for spec in REGISTRY.values():
            if spec.toolset in config.toolsets:
                print(f"{spec.toolset:9s} {spec.name:24s} {spec.title}")
        return
    if args.transport == "stdio":
        server.run("stdio")
        return
    _run_http(server, args)


def _run_http(server: Any, args: argparse.Namespace) -> None:
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    from .http_auth import BearerTokenMiddleware

    token = os.environ.get(ENV_PREFIX + "HTTP_TOKEN")
    if not _is_loopback(args.host) and not token:
        sys.exit(
            f"dedalus-pde-mcp: binding to {args.host} needs {ENV_PREFIX}HTTP_TOKEN (a bearer token of at least "
            "16 characters); without it only loopback addresses are allowed"
        )
    security = None
    if args.allowed_hosts:
        hosts = [h.strip() for h in args.allowed_hosts.split(",") if h.strip()]
        security = TransportSecuritySettings(allowed_hosts=hosts)
    app: Any = server.streamable_http_app(transport_security=security, host=args.host)
    if token:
        app = BearerTokenMiddleware(app, token)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
