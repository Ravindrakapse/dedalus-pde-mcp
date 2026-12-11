# Installation

Dedalus needs compiled MPI, FFTW and HDF5 libraries, so the recommended route is conda-forge for Dedalus and
pip for this package. Linux and macOS (Intel and Apple Silicon) are supported; on Windows use WSL2 or Docker.

## conda-forge + pip (recommended)

```bash
micromamba create -n dedalus-mcp -c conda-forge python=3.12 dedalus mpich
micromamba activate dedalus-mcp
pip install dedalus-pde-mcp
dedalus-pde-mcp --version
```

(`conda` or `mamba` work the same way.) The environment file in the repository does the same:

```bash
micromamba create -n dedalus-mcp -f environment.yml
micromamba activate dedalus-mcp
pip install --no-deps dedalus-pde-mcp
```

## Docker

The image bundles Dedalus, MPICH and the server and runs as a non-root user:

```bash
docker run --rm -i --network none -v "$HOME/dedalus-workspace:/workspace" ghcr.io/ravindrakapse/dedalus-pde-mcp:0.1.0
```

`--network none` is recommended: the server needs no network access. Plots, scripts and outputs appear in the
mounted directory.

## From source

```bash
git clone https://github.com/Ravindrakapse/dedalus-pde-mcp
cd dedalus-pde-mcp
micromamba create -n dedalus-mcp -f environment.yml
micromamba activate dedalus-mcp
pip install --no-deps -e .
```

## Check the installation

```bash
dedalus-pde-mcp --list-tools
npx @modelcontextprotocol/inspector dedalus-pde-mcp   # interactive check with the MCP Inspector
```
