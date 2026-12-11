# Examples

Each script starts `dedalus-pde-mcp` over stdio with its own workspace, drives it through the
[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) client, and checks the result. They show
exactly what any MCP client sends and receives. Run them from an environment with the server installed
([installation](../docs/installation.md)):

```bash
python examples/01_poisson_exact_solution.py
python examples/02_rayleigh_benard_critical_rayleigh.py
python examples/03_convection_background_run.py 4      # number of MPI processes
```

Outputs (plots, exported scripts, HDF5 files, run logs) go to `examples/output/`.

| Example | What it shows | Result |
|---|---|---|
| [`01_poisson_exact_solution.py`](01_poisson_exact_solution.py) | Building an LBVP step by step, tau terms, `compute_error`, `check_resolution`, `export_script` | Max error against the exact solution 7.8e-16, "well resolved" |
| [`02_rayleigh_benard_critical_rayleigh.py`](02_rayleigh_benard_critical_rayleigh.py) | Replaying a template with a changed parameter, sparse eigenvalue solves, bisection on the growth rate | Ra_c = 1707.74 (classical value 1707.76) |
| [`03_convection_background_run.py`](03_convection_background_run.py) | IVP set-up, in-process check, `start_run` with MPI, polling, plotting HDF5 output of the run | Convection develops at t ≈ 12 and saturates |
| [`client_configs/`](client_configs/) | Client configuration for a local install, Docker, a remote machine over ssh, and HTTP | |
| [`exported_scripts/poisson_lbvp.py`](exported_scripts/poisson_lbvp.py) | The standalone Dedalus script that `export_script` wrote for example 01 | Runs with `python poisson_lbvp.py` |

## Sample output

Example 01:

```text
add_taus says: add '+ lift2_yb(tau_u1, -1) + lift2_yb(tau_u2, -2)' to the equation of u
max error against the exact solution: 7.77e-16
resolution verdict: well resolved
```

Example 02 (last bisection steps):

```text
Ra = 1707.62  growth = -2.666e-05
Ra = 1707.71  growth = -8.667e-06
Ra = 1707.76  growth = +3.277e-07
critical Rayleigh number: 1707.74 (classical value 1707.76)
```

<p align="center">
  <img src="../docs/images/rb_critical_mode.png" alt="Buoyancy of the critical Rayleigh-Benard eigenmode" width="430">
</p>

Example 03 (run status while polling):

```text
started run 20261211-131028-70e4eb06dcc0 with 4 process(es)
  waiting_or_starting  t =   0.00  max Re =     0.0
  running              t =   5.12  max Re =     2.9
  running              t =  13.15  max Re =  1134.0
  running              t =  18.23  max Re =   871.2
  finished             t =  25.01  max Re =   823.5
```

<p align="center">
  <img src="../docs/images/convection_kinetic_energy.png" alt="Kinetic energy against time in the background run" width="430">
  <img src="../docs/images/convection_run_buoyancy.png" alt="Buoyancy at the end of the background run" width="430">
</p>

## Tool-call transcripts

The same workflows written as plain tool calls are in [docs/tutorials.md](../docs/tutorials.md), and every
template can be read as an exact call list from the `dedalus://templates/{name}` resource.
