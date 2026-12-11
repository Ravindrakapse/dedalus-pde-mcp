"""Helpers shared by the example scripts: start the server over stdio and unpack tool results."""

from __future__ import annotations

import json
import os
import shutil
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters


def server_params(workspace: Path) -> StdioServerParameters:
    """Launch ``dedalus-pde-mcp`` (or ``python -m dedalus_pde_mcp``) with its own workspace."""
    exe = shutil.which("dedalus-pde-mcp")
    command, args = (exe, []) if exe else (sys.executable, ["-m", "dedalus_pde_mcp"])
    return StdioServerParameters(command=command, args=[*args, "--workspace", str(workspace)], env=dict(os.environ))


@asynccontextmanager
async def connect(workspace: Path):
    async with Client(server_params(workspace)) as client:
        yield client


async def call(client: Client, tool: str, **arguments: Any) -> Any:
    """Call a tool; return its structured result, or raise with the server's structured error."""
    result = await client.call_tool(tool, arguments)
    if result.is_error:
        raise RuntimeError(result.content[0].text)
    if result.structured_content is not None:
        return result.structured_content
    for block in result.content:
        if getattr(block, "type", "") == "text":
            try:
                return json.loads(block.text)
            except json.JSONDecodeError:
                return block.text
    return None
