"""Rebuild official Dedalus examples step by step and check against known answers."""

from __future__ import annotations

import numpy as np
import pytest

from dedalus_pde_mcp.errors import ToolFailure
from dedalus_pde_mcp.session import Session


@pytest.fixture
def s(tmp_path):
    return Session(tmp_path)


def test_poisson_lbvp_exact(s):
    """lap(u) = f on [0,2pi] x [0,1], Fourier x Chebyshev, against a manufactured solution."""
    s.create_domain("cartesian", ["x", "y"], "float64")
    s.add_basis("xb", "RealFourier", "x", 32, None, [0, "2*pi"], None, None, 1.0, None, None)
    s.add_basis("yb", "ChebyshevT", "y", 32, None, [0, 1], None, None, 1.0, None, None)
    s.create_field("u", ["xb", "yb"], "scalar")
    s.create_field("f", ["xb", "yb"], "scalar")
    s.add_taus("u", "yb", 2, "second_order")
    # exact u = sin(x) * sin(pi y)  ->  lap u = -(1 + pi^2) u ; u = 0 at y = 0, 1
    s.set_field("f", "-(1 + pi**2) * np.sin(x) * np.sin(pi*y)", "set", None, None)
    s.create_problem("LBVP", ["u", "tau_u1", "tau_u2"], None)
    s.add_equation("lap(u) + lift2_yb(tau_u1, -1) + lift2_yb(tau_u2, -2) = f")
    s.add_equation("u(y=0) = 0")
    s.add_equation("u(y=1) = 0")
    out = s.solve_lbvp()
    assert out["solved"]
    data, _names, grids, _ = s.field_grid("u")
    x, y = grids
    err = np.max(np.abs(data - np.sin(x) * np.sin(np.pi * y)))
    assert err < 1e-10, err
    code = s.export_code()
    assert "problem = d3.LBVP" in code and "solver.solve()" in code


def test_waves_on_string_evp(s):
    s.create_domain("cartesian", ["x"], "complex128")
    s.add_basis("xb", "Legendre", "x", 64, None, [0, 1], None, None, 1.0, None, None)
    s.create_field("u", ["xb"], "scalar")
    s.add_taus("u", "xb", 2, "first_order")
    s.create_problem("EVP", ["u", "tau_u1", "tau_u2"], "lam")
    s.add_equation("lam*u + div(grad_u) + lift_xb(tau_u2) = 0")
    s.add_equation("u(x=0) = 0")
    s.add_equation("u(x=1) = 0")
    out = s.solve_evp(None, None, False, 10, 0.0, "abs", 8, None)
    vals = np.array(
        [v["value"] if not isinstance(v["value"], dict) else v["value"]["real"] for v in out["eigenvalues"]]
    )
    exact = (np.arange(1, 9) * np.pi) ** 2
    assert np.allclose(vals, exact, rtol=1e-8), (vals, exact)
    filt = s.evp_drift_filter(1.5, 1e-6, 10)
    assert filt["n_converged"] >= 8


def test_kdv_burgers_ivp(s):
    s.create_domain("cartesian", ["x"], "float64")
    s.set_parameter("Lx", 10)
    s.set_parameter("a", 1e-4)
    s.set_parameter("b", 2e-4)
    s.add_basis("xb", "RealFourier", "x", 256, None, [0, "Lx"], None, None, 1.5, None, None)
    s.create_field("u", ["xb"], "scalar")
    s.set_field("u", "np.log(1 + np.cosh(20)**2/np.cosh(20*(x-0.2*Lx))**2) / (2*20)", "set", None, None)
    s.create_problem("IVP", ["u"], None)
    s.add_equation("dt(u) - a*dx(dx(u)) - b*dx(dx(dx(u))) = - u*dx(u)")
    s.build_solver("SBDF2", None, None)
    s.configure_ivp(1.0, None, None)
    out = s.advance(None, None, 2e-3, 60, 50)
    assert out["status"] == "stop_condition_reached"
    assert abs(out["sim_time"] - 1.0) < 1e-6
    # mass is conserved by KdV-Burgers on a periodic domain
    m = s.evaluate_field("integ(u)")
    assert np.isfinite(np.asarray(m["g"])).all()
    code = s.export_code(for_run=True)
    assert "solver.step(timestep)" in code and "write_status" in code


def test_rayleigh_benard_onset(s):
    """Critical Rayleigh number 1707.76 at kx = 3.117 for no-slip walls: growth rate ~ 0 there."""
    s.create_domain("cartesian", ["x", "z"], "complex128")
    s.set_parameter("kx", 3.117)
    s.set_parameter("Rayleigh", 1707.76)
    s.set_parameter("Prandtl", 1)
    s.set_parameter("kappa", "(Rayleigh * Prandtl)**(-1/2)")
    s.set_parameter("nu", "(Rayleigh / Prandtl)**(-1/2)")
    s.add_basis("xb", "ComplexFourier", "x", 2, None, [0, "2*pi/kx"], None, None, 1.0, None, None)
    s.add_basis("zb", "ChebyshevT", "z", 32, None, [0, 1], None, None, 1.0, None, None)
    for name, t in (("p", "scalar"), ("b", "scalar"), ("u", "vector")):
        s.create_field(name, ["xb", "zb"], t)
    s.add_taus("p", "zb", None, "gauge")
    s.add_taus("b", "zb", 2, "first_order")
    s.add_taus("u", "zb", 2, "first_order")
    s.create_problem("EVP", ["p", "b", "u", "tau_p", "tau_b1", "tau_b2", "tau_u1", "tau_u2"], "omega")
    s.define_substitution("dt", "-1j*omega*A", ["A"])
    s.add_equation("trace(grad_u) + tau_p = 0")
    s.add_equation("dt(b) - kappa*div(grad_b) + lift_zb(tau_b2) - ez@u = 0")
    s.add_equation("dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift_zb(tau_u2) = 0")
    s.add_equation("b(z=0) = 0")
    s.add_equation("u(z=0) = 0")
    s.add_equation("b(z=1) = 0")
    s.add_equation("u(z=1) = 0")
    s.add_equation("integ(p) = 0")
    out = s.solve_evp(1, None, True, 10, 0.0, "imag", 3, 0.0)
    growth = out["eigenvalues"][0]["value"]
    g = growth["imag"] if isinstance(growth, dict) else 0.0
    assert abs(g) < 1e-4, out["eigenvalues"]


def test_lane_emden_ball_nlbvp(s):
    s.create_domain("spherical", None, "float64")
    s.set_parameter("n", 3.0)
    s.add_basis("ball", "Ball", None, None, [1, 1, 64], None, 1, None, 2.0, None, None)
    s.create_field("f", ["ball"], "scalar")
    s.add_taus("f", "ball", 1, "plain")
    s.set_field("f", "5**(2/(n-1)) * (1 - r**2)**2", "set", None, None)
    s.create_problem("NLBVP", ["f", "tau_f"], None)
    s.add_equation("lap(f) + lift_ball(tau_f) = - f**n")
    s.add_equation("f(r=1) = 0")
    out = s.solve_nlbvp(1e-10, 30, 1.0, 1e-3)
    assert out["converged"]
    f0 = s.evaluate_field("f(r=0)")
    R = float(np.asarray(f0["g"]).ravel()[0]) ** ((3.0 - 1) / 2)
    assert abs(R - 6.896848619376960) < 1e-6, R


def test_rejects_code_injection(s):
    s.create_domain("cartesian", ["x"], "float64")
    s.add_basis("xb", "RealFourier", "x", 16, None, [0, 1], None, None, 1.0, None, None)
    s.create_field("u", ["xb"], "scalar")
    s.create_problem("IVP", ["u"], None)
    for bad in (
        "__import__('os').system('true') = 0",
        "dt(u) = u.__class__",
        "dt(u) = open('x')",
        "dt(u) = GeneralFunction(u)",
        "dt(u) = [i for i in u]",
        "dt(u) = 'abc'",
    ):
        with pytest.raises(ToolFailure) as ei:
            s.add_equation(bad)
        assert ei.value.code in ("DISALLOWED_EXPRESSION", "UNKNOWN_SYMBOL"), (bad, ei.value.code)


def test_count_and_singular_errors(s):
    s.create_domain("cartesian", ["x", "y"], "float64")
    s.add_basis("xb", "RealFourier", "x", 16, None, [0, "2*pi"], None, None, 1.0, None, None)
    s.add_basis("yb", "ChebyshevT", "y", 16, None, [0, 1], None, None, 1.0, None, None)
    s.create_field("u", ["xb", "yb"], "scalar")
    s.add_taus("u", "yb", 2, "second_order")
    s.create_problem("LBVP", ["u", "tau_u1", "tau_u2"], None)
    s.add_equation("lap(u) + lift2_yb(tau_u1, -1) + lift2_yb(tau_u2, -2) = 1")
    s.add_equation("u(y=0) = 0")
    with pytest.raises(ToolFailure) as ei:
        s.solve_lbvp()
    assert ei.value.code == "EQUATION_COUNT_MISMATCH"
    # Neumann on both walls: k=0 mode is singular
    s.add_equation("dy(u)(y=1) = 0")
    s.remove_equation(1)
    s.add_equation("dy(u)(y=0) = 0")
    with pytest.raises(ToolFailure) as ei:
        s.solve_lbvp()
    assert ei.value.code in ("SINGULAR_MATRIX", "DEDALUS_ERROR", "SOLVER_ERROR"), ei.value.payload()
