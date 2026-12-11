"""Toolset 'custom': arbitrary Python in the session namespace. Only registered with --allow-custom-code."""

from __future__ import annotations

import builtins
import contextlib
import io
from typing import Annotated, Any

from pydantic import Field

from ..app import ServerState, tool
from ..errors import ToolFailure, from_exception


@tool("custom", "Run custom Python", destructive=True, open_world=True)
def run_custom_code(
    st: ServerState,
    code: Annotated[
        str,
        Field(
            description="Python source run in the session namespace (d3, np, dist, coords, fields, problem, solver).",
            max_length=100_000,
        ),
    ],
) -> dict[str, Any]:
    """Run arbitrary Python with full privileges of the server process. Isolation (container, no network) is the
    operator's responsibility. The code is recorded and included in export_script."""
    if not st.config.allow_custom_code:
        raise ToolFailure("CUSTOM_CODE_DISABLED", "run_custom_code is disabled on this server")
    s = st.session
    saved = s.ns.get("__builtins__")
    buf = io.StringIO()
    s.ns["__builtins__"] = builtins
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<custom>", "exec"), s.ns)
    except Exception as exc:
        raise from_exception(exc, "custom code") from None
    finally:
        s.ns["__builtins__"] = saved
    s.record("run_custom_code", {"code": code}, code, kind="solve")
    return {"stdout": buf.getvalue()[-20000:]}
