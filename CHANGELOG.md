# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-11

### Added

- MCP server for Dedalus 3 with 50 step-by-step tools in six toolsets (`core`, `solve`, `analysis`, `outputs`,
  `runs`, `custom`), each with a title, annotations and parameter descriptions.
- Cartesian domains (Fourier, Chebyshev, Legendre, Jacobi) and curvilinear domains (disk, annulus, sphere, shell,
  ball).
- `add_taus` for the generalized tau method (first-order, second-order, plain and gauge formulations).
- Solvers for LBVP, NLBVP (Newton), EVP (dense or sparse, drift filter for spurious modes) and IVP (in-process
  stepping with CFL, flow properties and HDF5 output).
- Background MPI runs with status, log, cancellation of the whole process tree, concurrency limit and an optional
  command wrapper.
- Spectral resolution report, error norms against exact solutions, spectral point interpolation, and PNG plots of
  fields, spectra, eigenmodes, eigenvalues, time series and HDF5 output.
- Session export to a standalone Dedalus script; replay for removal and resolution scaling.
- Eight templates mirroring the official Dedalus examples; resources and prompts.
- Whitelist validation of every expression, workspace path confinement, resource limits, audit log, bearer-token
  protected HTTP transport.
- Docker image, MCP Registry metadata (`server.json`), CITATION.cff and documentation.
- Defaults MPICH's UCX transports to `self,sm,tcp` (unless `UCX_TLS` is set), so MPI starts on cloud VMs whose RDMA
  adapters fail UCX probing; Dedalus and MPI are initialised in the main thread when the server is created.
- Runnable examples: Poisson against an exact solution, the critical Rayleigh number by bisection over eigenvalue
  solves, and a convection run as a background MPI job; client configurations for local, Docker, ssh and HTTP.

[Unreleased]: https://github.com/Ravindrakapse/dedalus-pde-mcp/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Ravindrakapse/dedalus-pde-mcp/releases/tag/v0.1.0
