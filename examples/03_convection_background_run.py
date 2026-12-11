"""Rayleigh-Benard convection: a short in-process check, then a background MPI run, then plots of its output.

Run:  python examples/03_convection_background_run.py [n_procs]
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from _common import call, connect

WORKSPACE = Path(__file__).resolve().parent / "output" / "convection"


async def main(n_procs: int) -> None:
    async with connect(WORKSPACE) as c:
        template = json.loads((await c.read_resource("dedalus://templates/rayleigh_benard_2d")).contents[0].text)
        for step in template["calls"]:
            args = dict(step["arguments"])
            if step["tool"] == "add_basis":  # a lighter version of the official run
                args["size"] = 128 if args["coordinate"] == "x" else 32
            if step["tool"] == "configure_ivp":
                args["stop_sim_time"] = 25
            await call(c, step["tool"], **args)
        quick = await call(c, "advance", steps=50)
        print(f"in-process check: {quick['steps']} steps, dt = {quick['last_dt']:.3g}, status = {quick['status']}")
        run = await call(c, "start_run", n_procs=n_procs, label="convection example")
        print(f"started run {run['run_id']} with {n_procs} process(es)")
        while True:
            status = await call(c, "get_run_status", run_id=run["run_id"])
            progress = status.get("progress", {})
            print(
                f"  {status['state']:<20} t = {progress.get('sim_time', 0):6.2f}  max Re = "
                f"{progress.get('flow_max', {}).get('Re', 0):7.1f}"
            )
            if status["state"] in ("finished", "failed", "cancelled", "lost"):
                break
            await asyncio.sleep(5)
        await call(c, "plot_output", source=run["run_id"], handler="snapshots", task="buoyancy", filename="buoyancy")
        await call(
            c, "plot_output_series", source=run["run_id"], handler="scalars", tasks=["KE"], filename="kinetic_energy"
        )
    print(f"plots in {WORKSPACE / 'plots'}")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 2))
