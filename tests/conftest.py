"""Shared fixtures: an isolated workspace, a server and an in-memory MCP client per test."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from dedalus_pde_mcp.app import create_server
from dedalus_pde_mcp.config import TOOLSETS, ServerConfig
from dedalus_pde_mcp.dedalus_env import d3

d3()  # initialise Dedalus and MPI once, in the main thread, before any test runs


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def config(tmp_path: Path) -> ServerConfig:
    return ServerConfig(
        workspace=tmp_path / "workspace", toolsets=frozenset(TOOLSETS), allow_custom_code=False, max_procs=4, max_runs=2
    )


@pytest.fixture
def server(config: ServerConfig) -> Any:
    return create_server(config)


@pytest.fixture
async def client(server: Any) -> AsyncIterator[Client]:
    async with Client(server) as c:
        yield c


def payload(result: Any) -> Any:
    """Structured content of a successful tool result (or the parsed JSON text block)."""
    assert not result.is_error, result.content
    if result.structured_content is not None:
        return result.structured_content
    for block in result.content:
        if getattr(block, "type", "") == "text":
            try:
                return json.loads(block.text)
            except json.JSONDecodeError:
                return block.text
    return None


def error(result: Any) -> dict[str, Any]:
    """Structured error of a failed tool result (the SDK prefixes 'Error executing tool <name>: ')."""
    assert result.is_error, result.content
    text = result.content[0].text
    return json.loads(text[text.index("{") :])
