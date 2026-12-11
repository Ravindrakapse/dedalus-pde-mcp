"""Slower end-to-end checks: background MPI run, sphere and annulus problems, exported script, stdio launch."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from conftest import payload as _p

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


@pytest.mark.mpi
@pytest.mark.anyio
async def test_background_mpi_run(client):
    c = client
    _p(await c.call_tool("load_template", {"name": "rayleigh_benard_2d"}))
    # smaller and shorter than the official run
    _p(await c.call_tool("create_domain", {"coordinates": "cartesian", "names": ["x", "z"]}))
    tpl = json.loads((await c.read_resource("dedalus://templates/rayleigh_benard_2d")).contents[0].text)
    for call in tpl["calls"]:
        args = dict(call["arguments"])
        if call["tool"] == "add_basis":
            args["size"] = 64 if args["coordinate"] == "x" else 32
        if call["tool"] == "configure_ivp":
            args["stop_sim_time"] = 3
        await c.call_tool(call["tool"], args)
    st = _p(await c.call_tool("get_session_state", {}))
    assert st["solver"] == "IVP"
    run = _p(await c.call_tool("start_run", {"n_procs": 4, "label": "rbc test"}))
    rid = run["run_id"]
    for _ in range(150):
        s = _p(await c.call_tool("get_run_status", {"run_id": rid}))
        if s["state"] in ("finished", "failed", "lost", "cancelled"):
            break
        await asyncio.sleep(2)
    assert s["state"] == "finished", (s, _p(await c.call_tool("tail_run_log", {"run_id": rid, "lines": 30})))
    assert s["progress"]["sim_time"] >= 3 - 1e-9
    outs = _p(await c.call_tool("list_outputs", {"source": rid}))
    assert "snapshots" in outs["handlers"] and "scalars" in outs["handlers"]
    r = await c.call_tool("plot_output", {"source": rid, "handler": "snapshots", "task": "buoyancy"})
    assert not r.is_error, r.content
    r = await c.call_tool("plot_output_series", {"source": rid, "handler": "scalars", "tasks": ["KE"]})
    assert not r.is_error, r.content
    # a long run is cancelled cleanly, MPI ranks included
    _p(await c.call_tool("configure_ivp", {"stop_sim_time": 1e6}))
    long = _p(await c.call_tool("start_run", {"n_procs": 2, "label": "cancel test"}))
    for _ in range(120):
        s = _p(await c.call_tool("get_run_status", {"run_id": long["run_id"]}))
        if s["state"] == "running":
            break
        await asyncio.sleep(1)
    assert s["state"] == "running", s
    out = _p(await c.call_tool("cancel_run", {"run_id": long["run_id"]}))
    assert out["state"] == "cancelled"
    await asyncio.sleep(2)
    left = subprocess.run(["pgrep", "-f", long["directory"]], capture_output=True, text=True).stdout.strip()
    assert not left
    s = _p(await c.call_tool("get_run_status", {"run_id": long["run_id"]}))
    assert s["state"] == "cancelled", s


@pytest.mark.anyio
async def test_shallow_water_sphere_steps(client):
    c = client
    _p(await c.call_tool("load_template", {"name": "shallow_water_sphere"}))
    out = _p(await c.call_tool("advance", {"steps": 20, "dt": 600 / 3600}))
    assert out["steps"] == 20
    r = await c.call_tool("plot_field", {"expression": "-div(skew(u))", "title": "vorticity"})
    assert not r.is_error, r.content
    res = _p(await c.call_tool("check_resolution", {"expression": "h"}))
    assert "verdict" in res


@pytest.mark.anyio
async def test_annulus_convection_curvilinear_taus(client):
    c = client
    calls = [
        ("create_domain", {"coordinates": "polar", "names": ["phi", "r"]}),
        ("set_parameter", {"name": "Ri", "value": 0.5}),
        ("set_parameter", {"name": "Ro", "value": 1.5}),
        ("set_parameter", {"name": "kappa", "value": "1e6**(-1/2)"}),
        ("set_parameter", {"name": "nu", "value": "1e6**(-1/2)"}),
        ("add_basis", {"name": "annulus", "kind": "Annulus", "shape": [64, 24], "radii": ["Ri", "Ro"]}),
        ("create_field", {"name": "p", "bases": ["annulus"]}),
        ("create_field", {"name": "b", "bases": ["annulus"]}),
        ("create_field", {"name": "u", "bases": ["annulus"], "tensor": "vector"}),
        ("add_taus", {"variable": "p", "basis": "annulus", "formulation": "gauge"}),
        ("add_taus", {"variable": "b", "basis": "annulus", "count": 2}),
        ("add_taus", {"variable": "u", "basis": "annulus", "count": 2}),
        ("define_substitution", {"name": "g", "expression": "rvec_annulus"}),
        (
            "create_problem",
            {"kind": "IVP", "variables": ["p", "b", "u", "tau_p", "tau_b1", "tau_b2", "tau_u1", "tau_u2"]},
        ),
        ("add_equation", {"equation": "trace(grad_u) + tau_p = 0"}),
        ("add_equation", {"equation": "dt(b) - kappa*div(grad_b) + lift_annulus(tau_b2) = - u@grad(b)"}),
        ("add_equation", {"equation": "dt(u) - nu*div(grad_u) + grad(p) + b*g + lift_annulus(tau_u2) = - u@grad(u)"}),
        ("add_equation", {"equation": "b(r=Ri) = 0"}),
        ("add_equation", {"equation": "u(r=Ri) = 0"}),
        ("add_equation", {"equation": "b(r=Ro) = 1"}),
        ("add_equation", {"equation": "u(r=Ro) = 0"}),
        ("add_equation", {"equation": "integ(p) = 0"}),
        ("fill_random", {"name": "b", "scale": 1e-3}),
        ("set_field", {"name": "b", "expression": "(r - Ri)*(Ro - r)", "operation": "multiply"}),
        ("set_field", {"name": "b", "expression": "np.log(r/Ri)/np.log(Ro/Ri)", "operation": "add"}),
        ("build_solver", {"timestepper": "RK222"}),
        ("configure_cfl", {"velocity": "u", "initial_dt": 0.05, "max_dt": 0.05}),
        ("add_flow_property", {"expression": "np.sqrt(u@u)/nu", "name": "Re"}),
    ]
    for name, args in calls:
        _p(await c.call_tool(name, args))
    out = _p(await c.call_tool("advance", {"steps": 30}))
    assert out["steps"] == 30
    r = await c.call_tool("plot_field", {"expression": "b"})
    assert not r.is_error, r.content
    r = await c.call_tool("plot_history", {})
    assert not r.is_error, r.content


def test_exported_script_runs_standalone(tmp_path, server):
    async def build():
        async with Client(server) as c:
            _p(await c.call_tool("load_template", {"name": "kdv_burgers"}))
            _p(await c.call_tool("configure_ivp", {"stop_sim_time": 0.2}))
            _p(await c.call_tool("advance", {"dt": 2e-3, "steps": 1}))
            return _p(await c.call_tool("export_script", {"filename": "kdv_export_test"}))["script"]

    code = asyncio.run(build())
    script = tmp_path / "kdv.py"
    script.write_text(code)
    proc = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (tmp_path / "snapshots").exists()


def test_stdio_launch_is_clean(tmp_path):
    """A real stdio server process: Dedalus log output must not corrupt the protocol stream."""

    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "dedalus_pde_mcp", "--workspace", str(tmp_path / "ws")],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "DEDALUS_MCP_LOG_LEVEL": "INFO"},
        )
        async with Client(params) as c:
            _p(await c.call_tool("load_template", {"name": "waves_on_a_string"}))
            return _p(await c.call_tool("solve_evp", {"sort": "abs", "n_report": 3}))

    out = asyncio.run(run())
    assert len(out["eigenvalues"]) == 3


def test_example_01_runs(tmp_path):
    """The first example script runs end to end against an installed server."""
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'examples'}"}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "01_poisson_exact_solution.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "well resolved" in proc.stdout


@pytest.mark.anyio
async def test_drift_filter_after_sparse_group_solve(client):
    _p(await client.call_tool("load_template", {"name": "rayleigh_benard_onset"}))
    _p(
        await client.call_tool(
            "solve_evp",
            {"group": [1, None], "sparse": True, "n_modes": 10, "target": 0, "sort": "imag", "entry_cutoff": 0},
        )
    )
    out = _p(await client.call_tool("evp_drift_filter", {}))
    assert out["n_converged"] >= 1
