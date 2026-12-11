"""Fast unit tests: expression validation, configuration, toolsets, annotations, HTTP auth, limits, paths."""

from __future__ import annotations

from pathlib import Path

import pytest
from mcp import Client

from conftest import error, payload
from dedalus_pde_mcp import safe_expr
from dedalus_pde_mcp.app import create_server
from dedalus_pde_mcp.config import DEFAULT_TOOLSETS, ServerConfig, parse_toolsets
from dedalus_pde_mcp.errors import ToolFailure
from dedalus_pde_mcp.http_auth import BearerTokenMiddleware

# ------------------------------------------------------------------ expression validation

OPS = safe_expr.ExprContext(names={"u", "b", "nu", "dx", "grad", "lap", "integ", "dt", "ez", "lift"})
GRID = safe_expr.ExprContext(names={"x", "z", "Lz", "pi"}, allow_compare=True, allow_d3=False)


@pytest.mark.parametrize(
    "expr",
    [
        "dt(u) - nu*lap(u)",
        "u*dx(u)",
        "-u@grad(b)",
        "b(z=0)",
        "integ(b)",
        "np.sqrt(u@u)/nu",
        "lift(u, -1)",
        "d3.grad(u) + ez*lift(u)",
        "1e-3*u",
        "(1+2j)*u",
        "u**2",
        "(u**2)**0.5",
        "u**(-1/2)",
        "(u**2 + b**2)**0.5",
    ],
)
def test_operator_expressions_accepted(expr: str) -> None:
    assert safe_expr.check(expr, OPS) == expr


@pytest.mark.parametrize(
    ("expr", "code"),
    [
        ("__import__('os')", "DISALLOWED_EXPRESSION"),
        ("u.__class__", "DISALLOWED_EXPRESSION"),
        ("open('f')", "DISALLOWED_EXPRESSION"),
        ("open(u)", "UNKNOWN_SYMBOL"),
        ("u.evaluate()", "DISALLOWED_EXPRESSION"),
        ("[i for i in u]", "DISALLOWED_EXPRESSION"),
        ("lambda: 1", "DISALLOWED_EXPRESSION"),
        ("'text'", "DISALLOWED_EXPRESSION"),
        ("u[0]", "DISALLOWED_EXPRESSION"),
        ("np.load('x')", "DISALLOWED_EXPRESSION"),
        ("d3.Field", "DISALLOWED_EXPRESSION"),
        ("2**10**10", "DISALLOWED_EXPRESSION"),
        ("((u**64)**64)**64", "DISALLOWED_EXPRESSION"),
        ("u**(nu**2)", "DISALLOWED_EXPRESSION"),
        ("u**-100", "DISALLOWED_EXPRESSION"),
        ("_private", "DISALLOWED_EXPRESSION"),
        ("u if b else nu", "DISALLOWED_EXPRESSION"),
        ("u(**{'z': 0})", "DISALLOWED_EXPRESSION"),
        ("u < b", "DISALLOWED_EXPRESSION"),
        ("unknown_name", "UNKNOWN_SYMBOL"),
        ("", "INVALID_ARGUMENT"),
        ("u +", "DISALLOWED_EXPRESSION"),
    ],
)
def test_operator_expressions_rejected(expr: str, code: str) -> None:
    with pytest.raises(ToolFailure) as info:
        safe_expr.check(expr, OPS)
    assert info.value.code == code


def test_grid_expressions_allow_masks() -> None:
    assert safe_expr.check("np.where((x > 0.5)*(z < Lz), 1, 0)", GRID)
    with pytest.raises(ToolFailure):
        safe_expr.check("d3.grad(x)", GRID)


def test_expression_size_limits() -> None:
    with pytest.raises(ToolFailure):
        safe_expr.check("u+" * 3000 + "u", OPS)


@pytest.mark.parametrize(
    ("eq", "lhs", "rhs"),
    [
        ("dt(u) = -u*dx(u)", "dt(u)", "-u*dx(u)"),
        ("u(z=0) = 0", "u(z=0)", "0"),
        ("b(z=Lz) = 0", "b(z=Lz)", "0"),
    ],
)
def test_split_equation(eq: str, lhs: str, rhs: str) -> None:
    assert safe_expr.split_equation(eq) == (lhs, rhs)


@pytest.mark.parametrize("eq", ["dt(u)", "a = b = c", "u == 0"])
def test_split_equation_rejects(eq: str) -> None:
    with pytest.raises(ToolFailure):
        safe_expr.split_equation(eq)


# ------------------------------------------------------------------ configuration


def test_toolset_parsing() -> None:
    assert parse_toolsets(None, False) == DEFAULT_TOOLSETS
    assert parse_toolsets("core,solve", False) == {"core", "solve"}
    assert "custom" not in parse_toolsets("all", False)
    assert "custom" in parse_toolsets("all", True)
    assert parse_toolsets("default,custom", True) == DEFAULT_TOOLSETS | {"custom"}
    with pytest.raises(ValueError):
        parse_toolsets("core,nope", False)


def test_config_precedence(tmp_path: Path) -> None:
    env = {
        "DEDALUS_MCP_MAX_PROCS": "3",
        "DEDALUS_MCP_WORKSPACE": str(tmp_path / "env"),
        "DEDALUS_MCP_RUN_WRAPPER": "nice -n 19",
        "DEDALUS_MCP_TOOLSETS": "core",
    }
    cfg = ServerConfig.from_sources({"max_procs": 5}, env)
    assert cfg.max_procs == 5  # flag wins
    assert cfg.workspace == (tmp_path / "env").resolve()
    assert cfg.run_wrapper == ("nice", "-n", "19")
    assert cfg.toolsets == {"core"}
    with pytest.raises(ValueError):
        ServerConfig.from_sources({"max_runs": 0}, {})
    with pytest.raises(ValueError):
        ServerConfig.from_sources({"log_level": "LOUD"}, {})


# ------------------------------------------------------------------ toolsets and annotations


@pytest.mark.anyio
async def test_toolset_filtering(tmp_path: Path) -> None:
    server = create_server(ServerConfig(workspace=tmp_path, toolsets=frozenset({"core"})))
    async with Client(server) as c:
        names = {t.name for t in (await c.list_tools()).tools}
    assert "create_domain" in names and "solve_evp" not in names and "start_run" not in names


@pytest.mark.anyio
async def test_annotations_titles_and_schemas(client: Client) -> None:
    tools = {t.name: t for t in (await client.list_tools()).tools}
    assert len(tools) == 49
    for t in tools.values():
        assert t.title, t.name
        assert t.annotations is not None and t.annotations.read_only_hint is not None, t.name
        assert t.description and len(t.description) > 20, t.name
        assert "st" not in t.input_schema.get("properties", {}), t.name
        for pname, prop in t.input_schema.get("properties", {}).items():
            assert prop.get("description") or prop.get("anyOf") or "$ref" in prop or pname in ("expression", "name"), (
                t.name,
                pname,
            )
    assert tools["evaluate"].annotations.read_only_hint is True
    assert tools["reset_session"].annotations.destructive_hint is True
    assert tools["create_domain"].annotations.destructive_hint is True
    assert tools["add_basis"].input_schema["properties"]["dealias"]["maximum"] == 3.0


@pytest.mark.anyio
async def test_schema_validation_happens_before_the_tool(client: Client) -> None:
    r = await client.call_tool("create_domain", {"coordinates": "toroidal"})
    assert r.is_error
    r = await client.call_tool("add_basis", {"name": "1bad", "kind": "RealFourier"})
    assert r.is_error


# ------------------------------------------------------------------ limits and paths


@pytest.mark.anyio
async def test_mode_limit(tmp_path: Path) -> None:
    server = create_server(ServerConfig(workspace=tmp_path, max_modes=1000))
    async with Client(server) as c:
        payload(await c.call_tool("create_domain", {"coordinates": "cartesian", "names": ["x", "z"]}))
        payload(
            await c.call_tool(
                "add_basis", {"name": "xb", "kind": "RealFourier", "coordinate": "x", "size": 64, "bounds": [0, 1]}
            )
        )
        r = await c.call_tool(
            "add_basis", {"name": "zb", "kind": "ChebyshevT", "coordinate": "z", "size": 64, "bounds": [0, 1]}
        )
        assert error(r)["error"] == "RESOURCE_LIMIT"


@pytest.mark.anyio
async def test_workspace_path_containment(client: Client, config: ServerConfig) -> None:
    outside = config.workspace.parent / "secret.txt"
    outside.write_text("secret")
    for path in ("../secret.txt", "/etc/passwd", "plots/../../secret.txt"):
        r = await client.call_tool("read_workspace_file", {"path": path})
        assert error(r)["error"] == "FILE_IO_ERROR", path
    (config.workspace / "link.txt").symlink_to(outside)
    r = await client.call_tool("read_workspace_file", {"path": "link.txt"})
    assert error(r)["error"] == "FILE_IO_ERROR"
    r = await client.call_tool("list_workspace_files", {"pattern": "../*"})
    assert r.is_error


@pytest.mark.anyio
async def test_run_id_validation(client: Client) -> None:
    r = await client.call_tool("get_run_status", {"run_id": "../../etc"})
    assert r.is_error
    r = await client.call_tool("get_run_status", {"run_id": "20990101-000000-abcdef"})
    assert error(r)["error"] == "RUN_NOT_FOUND"


@pytest.mark.anyio
async def test_custom_code_only_when_enabled(tmp_path: Path) -> None:
    server = create_server(
        ServerConfig.from_sources({"workspace": str(tmp_path), "toolsets": "all", "allow_custom_code": True}, {})
    )
    async with Client(server) as c:
        payload(await c.call_tool("create_domain", {"coordinates": "cartesian", "names": ["x"]}))
        out = payload(await c.call_tool("run_custom_code", {"code": "print(type(dist).__name__)"}))
    assert out["stdout"].strip() == "Distributor"


# ------------------------------------------------------------------ HTTP bearer token


@pytest.mark.anyio
async def test_bearer_token_middleware() -> None:
    calls: list[str] = []

    async def app(scope, receive, send):  # type: ignore[no-untyped-def]
        calls.append(scope["type"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = BearerTokenMiddleware(app, "s" * 32)
    sent: list[dict] = []

    async def send(msg):  # type: ignore[no-untyped-def]
        sent.append(msg)

    async def receive():  # type: ignore[no-untyped-def]
        return {"type": "http.request"}

    await mw({"type": "http", "headers": []}, receive, send)
    assert sent[0]["status"] == 401 and not calls
    sent.clear()
    await mw({"type": "http", "headers": [(b"authorization", b"Bearer " + b"s" * 32)]}, receive, send)
    assert sent[0]["status"] == 200 and calls == ["http"]
    await mw({"type": "lifespan"}, receive, send)
    assert calls[-1] == "lifespan"
    with pytest.raises(ValueError):
        BearerTokenMiddleware(app, "short")
