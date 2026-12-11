"""Solve a Poisson problem through the MCP server and check it against the exact solution.

    lap(u) = -(1 + pi^2) sin(x) sin(pi y),   0 <= x < 2 pi (periodic),   u(y=0) = u(y=1) = 0
    exact: u = sin(x) sin(pi y)

Run:  python examples/01_poisson_exact_solution.py
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from _common import call, connect

WORKSPACE = Path(__file__).resolve().parent / "output" / "poisson"


async def main() -> None:
    async with connect(WORKSPACE) as c:
        await call(c, "create_domain", coordinates="cartesian", names=["x", "y"])
        await call(
            c, "add_basis", name="xb", kind="RealFourier", coordinate="x", size=32, bounds=[0, "2*pi"], dealias=1
        )
        await call(c, "add_basis", name="yb", kind="ChebyshevT", coordinate="y", size=32, bounds=[0, 1], dealias=1)
        await call(c, "create_field", name="u", bases=["xb", "yb"])
        await call(c, "create_field", name="f", bases=["xb", "yb"])
        taus = await call(c, "add_taus", variable="u", basis="yb", count=2, formulation="second_order")
        print("add_taus says:", taus["use"][0])
        await call(c, "set_field", name="f", expression="-(1 + pi**2)*np.sin(x)*np.sin(pi*y)")
        await call(c, "create_problem", kind="LBVP", variables=["u", "tau_u1", "tau_u2"])
        await call(c, "add_equation", equation="lap(u) + lift2_yb(tau_u1, -1) + lift2_yb(tau_u2, -2) = f")
        await call(c, "add_equation", equation="u(y=0) = 0")
        await call(c, "add_equation", equation="u(y=1) = 0")
        await call(c, "solve_lbvp")
        err = await call(c, "compute_error", expression="u", exact="np.sin(x)*np.sin(pi*y)")
        res = await call(c, "check_resolution", expression="u")
        await call(c, "plot_field", expression="u", filename="poisson_u")
        script = await call(c, "export_script", filename="poisson")
    print(f"max error against the exact solution: {err['linf_error']:.2e}")
    print(f"resolution verdict: {res['verdict']}")
    print(f"plot: {WORKSPACE / 'plots' / 'poisson_u.png'}")
    print(f"standalone Dedalus script: {script['path']}")
    assert err["linf_error"] < 1e-10


if __name__ == "__main__":
    asyncio.run(main())
