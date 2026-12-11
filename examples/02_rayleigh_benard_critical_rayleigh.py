"""Find the critical Rayleigh number of Rayleigh-Benard convection (no-slip walls) with eigenvalue solves.

For each Rayleigh number the script rebuilds the linear stability problem at kx = 3.117, solves for the leading
growth rate and brackets the sign change. The classical answer is Ra_c = 1707.76.

Run:  python examples/02_rayleigh_benard_critical_rayleigh.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from _common import call, connect

WORKSPACE = Path(__file__).resolve().parent / "output" / "rb_onset"


async def growth_rate(c, calls: list[dict], rayleigh: float) -> float:
    for step in calls:
        args = dict(step["arguments"])
        if step["tool"] == "set_parameter" and args["name"] == "Rayleigh":
            args["value"] = rayleigh
        await call(c, step["tool"], **args)
    out = await call(
        c, "solve_evp", group=[1, None], sparse=True, n_modes=10, target=0, sort="imag", n_report=1, entry_cutoff=0
    )
    top = out["eigenvalues"][0]["value"]
    return top["imag"] if isinstance(top, dict) else 0.0


async def main() -> None:
    async with connect(WORKSPACE) as c:
        template = json.loads((await c.read_resource("dedalus://templates/rayleigh_benard_onset")).contents[0].text)
        calls = template["calls"]
        lo, hi = 1600.0, 1800.0
        g_lo, g_hi = await growth_rate(c, calls, lo), await growth_rate(c, calls, hi)
        print(f"Ra = {lo:7.2f}  growth = {g_lo:+.3e}\nRa = {hi:7.2f}  growth = {g_hi:+.3e}")
        for _ in range(12):  # bisection on the sign of the growth rate
            mid = 0.5 * (lo + hi)
            g = await growth_rate(c, calls, mid)
            print(f"Ra = {mid:7.2f}  growth = {g:+.3e}")
            lo, hi = (mid, hi) if g < 0 else (lo, mid)
        await call(c, "plot_eigenmode", index=0, variable="b", filename="critical_mode_b")
    ra_c = 0.5 * (lo + hi)
    print(f"critical Rayleigh number: {ra_c:.2f} (classical value 1707.76)")
    assert abs(ra_c - 1707.76) < 1.0


if __name__ == "__main__":
    asyncio.run(main())
