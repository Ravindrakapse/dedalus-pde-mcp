"""MCP resources: reference text, capabilities and templates."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError

from . import __version__, docs, templates

if TYPE_CHECKING:
    from .app import ServerState


def register(server: MCPServer, state: ServerState) -> None:
    @server.resource("dedalus://workflow", title="Workflow", mime_type="text/markdown")
    def workflow() -> str:
        """Step-by-step workflow for building and solving a problem."""
        return docs.WORKFLOW

    @server.resource("dedalus://tau-guide", title="Boundary conditions (tau method)", mime_type="text/markdown")
    def tau_guide() -> str:
        """How boundary conditions work in Dedalus and how add_taus sets them up."""
        return docs.TAU_GUIDE

    @server.resource("dedalus://operators", title="Operators", mime_type="text/markdown")
    def operators() -> str:
        """Operators and functions allowed in equations and expressions."""
        return docs.OPERATORS

    @server.resource("dedalus://bases", title="Choosing bases", mime_type="text/markdown")
    def bases() -> str:
        """Which basis to use for which geometry."""
        return docs.BASES

    @server.resource("dedalus://timesteppers", title="Timesteppers", mime_type="text/markdown")
    def timesteppers() -> str:
        """Available time-stepping schemes."""
        return docs.TIMESTEPPERS

    @server.resource("dedalus://capabilities", title="Capabilities", mime_type="application/json")
    def capabilities() -> str:
        """Server version, Dedalus version, enabled toolsets, limits and templates (JSON)."""
        from .dedalus_env import timesteppers as ts
        from .dedalus_env import version

        return json.dumps(
            {
                "server_version": __version__,
                "dedalus_version": version(),
                "config": state.config.describe(),
                "templates": sorted(templates.TEMPLATES),
                "timesteppers": list(ts()),
                "coordinates": ["cartesian", "polar", "s2", "spherical"],
                "bases": [
                    "RealFourier",
                    "ComplexFourier",
                    "ChebyshevT",
                    "ChebyshevU",
                    "Legendre",
                    "Jacobi",
                    "Disk",
                    "Annulus",
                    "Sphere",
                    "Shell",
                    "Ball",
                ],
                "problems": ["IVP", "LBVP", "NLBVP", "EVP"],
            },
            indent=2,
        )

    @server.resource("dedalus://templates/{name}", title="Template", mime_type="application/json")
    def template(name: str) -> str:
        """A worked example as the exact list of tool calls."""
        t = templates.TEMPLATES.get(name)
        if t is None:
            raise ResourceNotFoundError(f"unknown template {name!r}")
        return json.dumps(
            {
                "name": name,
                "description": t["description"],
                "calls": [{"tool": a, "arguments": b} for a, b in t["steps"]],
                "next": t["next"],
            },
            indent=2,
        )
