# dedalus-pde-mcp

![dedalus-pde-mcp](images/banner-light.svg#only-light){ width="760" }
![dedalus-pde-mcp](images/banner-dark.svg#only-dark){ width="760" }

**Solve partial differential equations with spectral methods from any MCP client.**
An [MCP](https://modelcontextprotocol.io) server for the [Dedalus](https://dedalus-project.org) framework: build,
solve, check and plot, one validated step at a time.

<figure markdown="span">
  <video src="brag.mp4" poster="images/brag-poster.jpg" controls muted playsinline width="900"></video>
  <figcaption>19-second launch video. Music: Sascha Ende, ende.app (CC BY 4.0).</figcaption>
</figure>

<figure markdown="span">
  ![Rayleigh-Benard convection evolving at Ra = 2e6](images/convection.gif){ width="900" }
  <figcaption>2D Rayleigh-Bénard convection at Ra = 2e6, set up and run entirely through the server's tools.</figcaption>
</figure>

<div class="grid" markdown>

<figure markdown="span">
  ![Vorticity of an unstable jet in a shallow-water model on the sphere](images/shallow_water.png)
  <figcaption>Shallow water on the sphere: an unstable jet after 144 h.</figcaption>
</figure>

<figure markdown="span">
  ![Axial velocity of a pipe-flow eigenmode](images/pipe_flow_mode.png)
  <figcaption>Pipe flow: least stable eigenmode for azimuthal wavenumber 5.</figcaption>
</figure>

<figure markdown="span">
  ![Buoyancy of the critical Rayleigh-Benard eigenmode](images/rb_critical_mode.png)
  <figcaption>Onset of convection: critical mode, found at Ra = 1707.74 (classical value 1707.76).</figcaption>
</figure>

<figure markdown="span">
  ![Kinetic energy against time in a background MPI run](images/convection_kinetic_energy.png)
  <figcaption>Kinetic energy of a 4-process background MPI run.</figcaption>
</figure>

</div>

## What it does

- **Problems:** initial value (in-process or background MPI runs), linear and nonlinear boundary value, and
  eigenvalue problems with a drift filter for spurious modes.
- **Geometries:** periodic and bounded boxes (Fourier, Chebyshev, Legendre, Jacobi), disk, annulus, sphere,
  spherical shell and ball.
- **Boundary conditions:** `add_taus` creates the tau fields and lift terms and returns the exact terms for each
  equation.
- **Checks:** coefficient-decay resolution reports, errors against exact solutions, spectral point values.
- **Reproducible:** every session exports to a standalone Dedalus script.

## Quick start

```bash
micromamba create -n dedalus-mcp -c conda-forge python=3.12 dedalus mpich
micromamba activate dedalus-mcp
pip install dedalus-pde-mcp
```

Then add it to your MCP client:

```json
{ "mcpServers": { "dedalus": { "command": "dedalus-pde-mcp", "args": ["--workspace", "/absolute/path/to/workspace"] } } }
```

## Documentation

<div class="grid cards" markdown>

-   **[Installation](installation.md)**

    conda-forge and pip, Docker, from source.

-   **[Configuration](configuration.md)**

    Flags, environment variables, toolsets, client set-up, HTTP mode.

-   **[Concepts](concepts.md)**

    Sessions as recorded code, solving, errors, workspace layout.

-   **[Tutorials](tutorials.md)**

    Convection, linear stability, Poisson, nonlinear boundary value problems.

-   **[Tool reference](tools.md)**

    Every tool and parameter, generated from the tool schemas.

-   **[Security model](security.md)**

    What the server enforces and what is left to the operator.

</div>

Runnable client scripts with their real output are in the
[examples folder](https://github.com/Ravindrakapse/dedalus-pde-mcp/tree/main/examples) on GitHub.

This project is independent and is not affiliated with or endorsed by the Dedalus Project.
