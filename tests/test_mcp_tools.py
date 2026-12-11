"""Drive the server through an in-memory MCP client, the way a real client would."""

from __future__ import annotations

import json

import pytest

from conftest import error as _err
from conftest import payload as _payload


@pytest.mark.anyio
async def test_tool_listing_and_resources(client):
    tools = await client.list_tools()
    names = {t.name for t in tools.tools}
    for expected in (
        "create_domain",
        "add_basis",
        "add_taus",
        "add_equation",
        "solve_evp",
        "advance",
        "start_run",
        "plot_field",
        "check_resolution",
        "export_script",
        "load_template",
    ):
        assert expected in names
    assert len(names) >= 40
    res = await client.read_resource("dedalus://tau-guide")
    assert "tau" in res.contents[0].text
    tpl = await client.read_resource("dedalus://templates/kdv_burgers")
    assert "create_domain" in tpl.contents[0].text


@pytest.mark.anyio
async def test_kdv_template_advance_and_plot(client):
    r = await client.call_tool("load_template", {"name": "kdv_burgers"})
    assert not r.is_error, r.content
    r = await client.call_tool("advance", {"dt": 2e-3, "until_sim_time": 0.5})
    assert not r.is_error, r.content
    p = _payload(r)
    assert abs(p["sim_time"] - 0.5) < 1e-6
    r = await client.call_tool("plot_field", {"expression": "u"})
    assert not r.is_error, r.content
    kinds = [b.type for b in r.content]
    assert "image" in kinds
    r = await client.call_tool("check_resolution", {"expression": "u"})
    assert not r.is_error
    assert "verdict" in _payload(r)
    r = await client.call_tool("list_outputs", {"source": "session"})
    assert "snapshots" in _payload(r)["handlers"]
    r = await client.call_tool("plot_output", {"handler": "snapshots", "task": "u"})
    assert not r.is_error, r.content
    r = await client.call_tool("export_script", {"filename": "kdv_test"})
    assert "solver.step(timestep)" in _payload(r)["script"]


@pytest.mark.anyio
async def test_structured_errors(client):
    await client.call_tool("reset_session", {})
    r = await client.call_tool(
        "add_basis", {"name": "xb", "kind": "RealFourier", "coordinate": "x", "size": 8, "bounds": [0, 1]}
    )
    assert r.is_error
    err = _err(r)
    assert err["error"] == "NO_DOMAIN" and err["suggestion"]
    await client.call_tool("create_domain", {"coordinates": "cartesian", "names": ["x"]})
    await client.call_tool(
        "add_basis", {"name": "xb", "kind": "RealFourier", "coordinate": "x", "size": 8, "bounds": [0, 1]}
    )
    await client.call_tool("create_field", {"name": "u", "bases": ["xb"]})
    await client.call_tool("create_problem", {"kind": "IVP", "variables": ["u"]})
    r = await client.call_tool("add_equation", {"equation": "dt(u) = __import__('os')"})
    assert r.is_error and _err(r)["error"] == "DISALLOWED_EXPRESSION"
    r = await client.call_tool("add_equation", {"equation": "dt(u) + u*u = 0"})
    assert r.is_error
    assert _err(r)["error"] in ("NONLINEAR_LHS", "EQUATION_ERROR")
    names = {t.name for t in (await client.list_tools()).tools}
    assert "run_custom_code" not in names  # only registered with --allow-custom-code


@pytest.mark.anyio
async def test_eigen_templates(client):
    r = await client.call_tool("load_template", {"name": "rayleigh_benard_onset"})
    assert not r.is_error, r.content
    r = await client.call_tool(
        "solve_evp",
        {
            "group": [1, None],
            "sparse": True,
            "n_modes": 10,
            "target": 0,
            "sort": "imag",
            "n_report": 3,
            "entry_cutoff": 0,
        },
    )
    assert not r.is_error, r.content
    top = _payload(r)["eigenvalues"][0]["value"]
    assert abs(top["imag"] if isinstance(top, dict) else 0.0) < 1e-4
    r = await client.call_tool("plot_eigenmode", {"index": _payload(r)["eigenvalues"][0]["index"], "variable": "b"})
    assert not r.is_error, r.content
    r = await client.call_tool("load_template", {"name": "pipe_flow"})
    assert not r.is_error, r.content
    r = await client.call_tool("solve_evp", {"group": [5, None], "sort": "real", "n_report": 3})
    assert not r.is_error, r.content
    lead = _payload(r)["eigenvalues"][0]["value"]
    # official example: slowest decaying mode has negative real part (pipe flow is linearly stable)
    assert (lead["real"] if isinstance(lead, dict) else lead) < 0
    r = await client.call_tool("plot_eigenmode", {"index": _payload(r)["eigenvalues"][0]["index"], "variable": "w"})
    assert not r.is_error, r.content


@pytest.mark.anyio
async def test_lane_emden_and_poisson_templates(client):
    r = await client.call_tool("load_template", {"name": "lane_emden_ball"})
    assert not r.is_error, r.content
    r = await client.call_tool("solve_nlbvp", {"tolerance": 1e-10, "ncc_cutoff": 1e-3})
    assert not r.is_error, r.content
    r = await client.call_tool("evaluate", {"expression": "f(r=0)"})
    f0 = _payload(r)["value"]
    assert abs(f0 - 6.896848619376960) < 1e-6  # n = 3: R = f(0)^((n-1)/2) = f(0)
    r = await client.call_tool("plot_field", {"expression": "f"})
    assert not r.is_error, r.content
    r = await client.call_tool("load_template", {"name": "poisson_2d"})
    assert not r.is_error, r.content
    r = await client.call_tool("solve_lbvp", {})
    assert not r.is_error, r.content
    r = await client.call_tool("point_values", {"expression": "u", "points": [{"x": 1.0, "y": 0.0}]})
    assert not r.is_error, r.content
    v = _payload(r)["values"][0]["value"]
    assert abs(v - 0.025 * __import__("math").sin(8.0)) < 1e-8


@pytest.mark.anyio
async def test_rb_eigenmode_is_nonzero(client):
    await client.call_tool("load_template", {"name": "rayleigh_benard_onset"})
    r = await client.call_tool(
        "solve_evp",
        {
            "group": [1, None],
            "sparse": True,
            "n_modes": 10,
            "target": 0,
            "sort": "imag",
            "n_report": 1,
            "entry_cutoff": 0,
        },
    )
    idx = _payload(r)["eigenvalues"][0]["index"]
    r = await client.call_tool("plot_eigenmode", {"index": idx, "variable": "b"})
    info = json.loads(next(b for b in r.content if b.type == "text").text)
    assert "warning" not in info and info["max"] > 0, info
