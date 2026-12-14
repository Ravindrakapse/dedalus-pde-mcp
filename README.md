<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ravindrakapse/dedalus-pde-mcp/main/docs/images/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Ravindrakapse/dedalus-pde-mcp/main/docs/images/banner-light.svg">
    <img alt="dedalus-pde-mcp: solve PDEs with spectral methods from any MCP client" src="https://raw.githubusercontent.com/Ravindrakapse/dedalus-pde-mcp/main/docs/images/banner-light.svg" width="760">
  </picture>
</p>

<!-- mcp-name: io.github.Ravindrakapse/dedalus-pde-mcp -->

<p align="center">
  <a href="https://github.com/Ravindrakapse/dedalus-pde-mcp/actions/workflows/ci.yml"><img src="https://github.com/Ravindrakapse/dedalus-pde-mcp/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/dedalus-pde-mcp/"><img src="https://img.shields.io/pypi/v/dedalus-pde-mcp?label=PyPI" alt="PyPI"></a>
  <a href="https://pypi.org/project/dedalus-pde-mcp/"><img src="https://img.shields.io/pypi/pyversions/dedalus-pde-mcp?label=Python" alt="Python versions"></a>
  <a href="https://github.com/Ravindrakapse/dedalus-pde-mcp/pkgs/container/dedalus-pde-mcp"><img src="https://img.shields.io/badge/docker-ghcr.io-blue" alt="Docker image"></a>
  <a href="https://mcprush.com/to/dedalus-spectral-pde-solver-mcp?ref=badge"><img src="https://mcprush.com/badge/dedalus-spectral-pde-solver-mcp/compact.svg" alt="Dedalus spectral PDE solver MCP on mcprush"></a>
  <a href="https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue" alt="License"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/badge/code%20style-ruff-261230" alt="Ruff"></a>
  <a href="https://microsoft.github.io/pyright/"><img src="https://img.shields.io/badge/types-pyright-informational" alt="Pyright"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/Ravindrakapse/dedalus-pde-mcp/main/docs/images/convection.gif" alt="Rayleigh-Benard convection evolving, set up and run through the server's tools" width="760">
</p>
<p align="center">
  <em>Rayleigh–Bénard convection at Ra = 2×10⁶, built and run through the tools.</em>
  &nbsp;·&nbsp; <a href="https://ravindrakapse.github.io/dedalus-pde-mcp/">▶ watch the 19s launch video</a>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/Ravindrakapse/dedalus-pde-mcp/main/docs/images/shallow_water.png" alt="Vorticity of an unstable jet in a shallow-water model on the sphere" width="375">
  <img src="https://raw.githubusercontent.com/Ravindrakapse/dedalus-pde-mcp/main/docs/images/pipe_flow_mode.png" alt="Axial velocity of a pipe-flow eigenmode" width="375">
</p>

---

## Contents

- [Why](#why)
- [Features](#features)
- [Quick start](#quick-start)
- [Example](#example)
- [How it works](#how-it-works)
- [Tools](#tools)
- [Configuration](#configuration)
- [Examples and documentation](#examples-and-documentation)
- [Security](#security)
- [FAQ](#faq)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Citing](#citing)
- [License and acknowledgements](#license-and-acknowledgements)

## Why

Dedalus solves a remarkable range of PDEs with spectral accuracy. Using it well still means knowing its
conventions: tau terms for boundary conditions, dealiasing, subproblems in eigenvalue solves, and MPI for large
runs. dedalus-pde-mcp turns these conventions into tools with clear arguments and immediate feedback:

- Every step is checked as it is made, so a mistake surfaces where it happens, with a structured error and a
  suggestion.
- Tau terms are generated for you, with the exact lift terms to add to each equation.
- Results come with spectral resolution diagnostics, not just pictures.
- The whole session can be exported as an ordinary Dedalus script that runs without the server.

## Features

| | |
|---|---|
| **Problems** | Initial value (in-process or background MPI runs), linear and nonlinear boundary value (Newton), eigenvalue (dense or sparse, with a drift filter for spurious modes) |
| **Geometries** | Periodic and bounded boxes in 1-3D (Fourier, Chebyshev, Legendre, Jacobi), disk, annulus, sphere, spherical shell, ball |
| **Boundary conditions** | `add_taus`: tau fields and lift operators for first-order, second-order, plain and gauge formulations |
| **Diagnostics** | Coefficient-decay resolution check, error against exact solutions, spectral point interpolation, flow properties, NaN detection |
| **Plots** | Fields, spectra, eigenmodes, eigenvalues, time series and HDF5 output, returned as images (disks in the plane, spheres as maps) |
| **Reproducibility** | `export_script` writes a standalone Dedalus script; background runs execute exactly that script |
| **Client experience** | 50 tools in toggleable toolsets, with titles, annotations and parameter descriptions; JSON errors with suggestions; reference resources, prompts and 8 templates mirroring the official Dedalus examples |
| **Safety** | Whitelisted expressions, workspace confinement, resource limits, audit log, token-protected HTTP, non-root Docker image |

## Quick start

**1. Install.** Dedalus needs MPI, FFTW and HDF5, so it comes from conda-forge; the server comes from PyPI.

```bash
micromamba create -n dedalus-mcp -c conda-forge python=3.12 dedalus mpich
micromamba activate dedalus-mcp
pip install dedalus-pde-mcp
```

Or use the image, with nothing else to install:

```bash
docker pull ghcr.io/ravindrakapse/dedalus-pde-mcp:0.1.0
```

**2. Connect your MCP client.** Add the server to the client's MCP configuration:

```json
{
  "mcpServers": {
    "dedalus": {
      "command": "dedalus-pde-mcp",
      "args": ["--workspace", "/absolute/path/to/workspace"]
    }
  }
}
```

Docker, remote-machine and HTTP variants are in
[examples/client_configs](https://github.com/Ravindrakapse/dedalus-pde-mcp/tree/main/examples/client_configs).

**3. Check it.**

```bash
dedalus-pde-mcp --list-tools
npx @modelcontextprotocol/inspector dedalus-pde-mcp     # interactive check in the MCP Inspector
```

## Example

The calls a client makes to find the onset of Rayleigh-Bénard convection:

```text
load_template(name="rayleigh_benard_onset")      # domain, fields, taus, equations; Ra = 1707.76, kx = 3.117
solve_evp(group=[1, None], sparse=True, n_modes=10, target=0, sort="imag", entry_cutoff=0)
                                                 # leading growth rate Im(omega) ~ 0: the critical point
evp_drift_filter()                               # keep only eigenvalues converged in resolution
plot_eigenmode(index=0, variable="b")            # the convection roll
export_script(filename="rb_onset")               # standalone Dedalus script of the session
```

The same from Python with the MCP SDK client (complete scripts are in
[examples/](https://github.com/Ravindrakapse/dedalus-pde-mcp/tree/main/examples)):

```python
import asyncio
from mcp import Client, StdioServerParameters

async def main():
    server = StdioServerParameters(command="dedalus-pde-mcp", args=["--workspace", "./workspace"])
    async with Client(server) as client:
        await client.call_tool("create_domain", {"coordinates": "cartesian", "names": ["x", "y"]})
        await client.call_tool("add_basis", {"name": "xb", "kind": "RealFourier", "coordinate": "x",
                                             "size": 32, "bounds": [0, "2*pi"]})
        await client.call_tool("add_basis", {"name": "yb", "kind": "ChebyshevT", "coordinate": "y",
                                             "size": 32, "bounds": [0, 1]})
        await client.call_tool("create_field", {"name": "u", "bases": ["xb", "yb"]})
        taus = await client.call_tool("add_taus", {"variable": "u", "basis": "yb", "formulation": "second_order"})
        print(taus.structured_content["use"])    # the exact lift terms to add to the equation
        ...

asyncio.run(main())
```

Results from the examples: the Poisson solve matches the exact solution to 7.8e-16, and a bisection over
eigenvalue solves finds the critical Rayleigh number 1707.74 (classical value 1707.76).

## How it works

```mermaid
flowchart LR
    C[MCP client] -- tool call --> V[Validate arguments<br/>and expressions]
    V --> G[Generate a Dedalus<br/>code snippet]
    G --> X[Execute in the<br/>session namespace]
    X --> L[(Operation log)]
    X -- result, image or<br/>structured error --> C
    L --> E[export_script:<br/>standalone script]
    L --> R[Replay: remove steps,<br/>scale resolution]
    E --> M[start_run:<br/>mpiexec background job]
```

Each tool call becomes a short snippet of ordinary Dedalus Python. The snippet is checked, executed and recorded,
so the session is always equivalent to a script. That makes export exact, lets `evp_drift_filter` replay the
problem at higher resolution, and lets background MPI runs execute the very same code. More is in
[docs/concepts.md](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/concepts.md).

## Tools

| Toolset | Tools |
|---|---|
| `core` | `create_domain`, `add_basis`, `get_domain_info`, `set_parameter`, `create_field`, `add_taus`, `define_substitution`, `set_field`, `fill_random`, `create_problem`, `add_equation`, `remove_equation`, `get_problem_info`, `get_session_state`, `reset_session`, `remove_object`, `export_script`, `list_templates`, `load_template` |
| `solve` | `build_solver`, `solve_lbvp`, `solve_nlbvp`, `solve_evp`, `evp_drift_filter`, `configure_ivp`, `configure_cfl`, `add_flow_property`, `add_output`, `advance`, `get_solver_status` |
| `analysis` | `evaluate`, `point_values`, `compute_error`, `check_resolution`, `plot_field`, `plot_spectrum`, `plot_eigenmode`, `plot_eigenvalues`, `plot_history` |
| `outputs` | `list_outputs`, `plot_output`, `plot_output_series`, `list_workspace_files`, `read_workspace_file` |
| `runs` | `start_run`, `get_run_status`, `tail_run_log`, `cancel_run`, `list_runs` |
| `custom` | `run_custom_code`: only with `--allow-custom-code` |

Every parameter is documented in the
[tool reference](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/tools.md).

**Resources:**

- `dedalus://workflow`
- `dedalus://tau-guide`
- `dedalus://operators`
- `dedalus://bases`
- `dedalus://timesteppers`
- `dedalus://capabilities`
- `dedalus://templates/{name}`

**Prompts:**

- `setup_convection`
- `setup_linear_stability`
- `setup_poisson`
- `debug_blowup`
- `resolution_study`

**Templates:**

- `poisson_2d`
- `waves_on_a_string`
- `kdv_burgers`
- `rayleigh_benard_2d`
- `rayleigh_benard_onset`
- `lane_emden_ball`
- `pipe_flow`
- `shallow_water_sphere`

## Configuration

Every option is a flag or a `DEDALUS_MCP_*` environment variable:

| Option | Default | Purpose |
|---|---|---|
| `--workspace` | per-user data directory | Plots, scripts, HDF5 output, runs |
| `--toolsets` | `core,solve,analysis,outputs,runs` | Tools to expose (fewer tools for clients with limits) |
| `--max-procs`, `--max-runs` | 8, 2 | MPI processes per run, concurrent runs |
| `--max-modes`, `--max-dense-size`, `--max-wall-seconds` | 4e6, 6000, 600 | Problem-size and time limits |
| `--run-wrapper` | none | Prefix for background runs, e.g. `nice -n 19` or a scheduler wrapper |
| `--transport streamable-http` | stdio | HTTP on 127.0.0.1; other addresses require `DEDALUS_MCP_HTTP_TOKEN` |

The full list is in [docs/configuration.md](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/configuration.md).

## Examples and documentation

| | |
|---|---|
| [Examples](https://github.com/Ravindrakapse/dedalus-pde-mcp/tree/main/examples) | Runnable client scripts with their real output, client configurations, an exported script |
| [Installation](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/installation.md) | conda-forge and pip, Docker, from source |
| [Configuration](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/configuration.md) | Flags, environment variables, toolsets, client set-up, HTTP |
| [Concepts](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/concepts.md) | Sessions as recorded code, solving, errors, workspace |
| [Tutorials](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/tutorials.md) | Worked problems as tool-call sequences |
| [Tool reference](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/tools.md) | Every tool and parameter (generated) |
| [Security model](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/security.md) | What the server enforces and what is left to the operator |

## Security

Dedalus evaluates equation strings with Python `eval`, so every expression a client sends is parsed and checked
against a whitelist first:

- Only numbers, session names, Dedalus operators and `np.` functions are accepted.
- Imports, attribute access, string literals and oversized powers are rejected.

Other protections:

- Files stay inside the workspace.
- Problem sizes, run counts and time per call are capped.
- HTTP binds to localhost unless a token is set.
- Arbitrary code execution is off by default.

For untrusted clients, run the Docker image with `--network none`. Details are in the
[security model](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/docs/security.md). Report
vulnerabilities privately, as described in
[SECURITY.md](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/SECURITY.md).

## FAQ

**Which clients work?** Any MCP client that can launch a stdio server or connect to a streamable HTTP endpoint.

**Do I need a GPU?** No. Dedalus runs on CPUs and parallelises with MPI; use `start_run(n_procs=...)` for large
runs.

**Windows?** Dedalus is published on conda-forge for Linux and macOS. On Windows, use WSL2 or the Docker image.

**How large can problems be?** In-process solves are meant for interactive sizes (up to about a million modes).
Background runs use MPI and are limited by the machine and `--max-procs`. Limits are configurable.

**Can I keep the code?** Yes. `export_script` writes a plain Dedalus script that runs with `python` or `mpiexec`,
without the server.

**Is this the official Dedalus project?** No. It is an independent project built on Dedalus and is not affiliated
with or endorsed by the Dedalus Project.

## Roadmap

- MCP Tasks extension for long runs, once the Python SDK supports it.
- Restart from checkpoints and continuation of background runs.
- Parameter scans as a single tool, with an eigenvalue tracking helper.
- Plotting of 3D curvilinear slices on arbitrary planes.
- A conda-forge package.

Ideas and requests are welcome in
[issues](https://github.com/Ravindrakapse/dedalus-pde-mcp/issues).

## Contributing

Contributions are welcome. See
[CONTRIBUTING.md](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/CONTRIBUTING.md) for the development
set-up and the checks CI runs, and the
[Code of Conduct](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/CODE_OF_CONDUCT.md).

## Citing

If you use this software in research, please cite it (see
[CITATION.cff](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/CITATION.cff); GitHub's "Cite this
repository" button gives BibTeX). Please also cite Dedalus:

> K. J. Burns, G. M. Vasil, J. S. Oishi, D. Lecoanet, B. P. Brown, *Dedalus: A flexible framework for numerical
> simulations with spectral methods*, Phys. Rev. Research **2**, 023068 (2020).
> [doi:10.1103/PhysRevResearch.2.023068](https://doi.org/10.1103/PhysRevResearch.2.023068)

## License and acknowledgements

Licensed under GPL-3.0-or-later (see
[LICENSE](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/LICENSE)), compatible with Dedalus, which is
distributed under the GPL v3.

Built on [Dedalus](https://github.com/DedalusProject/dedalus) by Keaton Burns, Geoffrey Vasil, Jeffrey Oishi,
Daniel Lecoanet, Benjamin Brown and contributors, and on the
[Model Context Protocol](https://modelcontextprotocol.io) Python SDK. The templates follow the official Dedalus
examples.

Launch-video music: "Happy Beats / Business Moves, Vol. 10" by Sascha Ende, [ende.app](https://ende.app/en),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
