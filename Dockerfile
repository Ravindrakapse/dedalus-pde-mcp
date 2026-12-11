# syntax=docker/dockerfile:1.7
# Image for dedalus-pde-mcp: Dedalus (conda-forge, MPICH) + the MCP server, running as a non-root user.
#   docker build -t dedalus-pde-mcp .
#   docker run --rm -i --network none -v "$PWD/workspace:/workspace" dedalus-pde-mcp
FROM mambaorg/micromamba:2.10.0-debian13-slim

LABEL org.opencontainers.image.title="dedalus-pde-mcp" \
      org.opencontainers.image.description="MCP server for the Dedalus spectral PDE framework" \
      org.opencontainers.image.source="https://github.com/Ravindrakapse/dedalus-pde-mcp" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      io.modelcontextprotocol.server.name="io.github.Ravindrakapse/dedalus-pde-mcp"

COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml && micromamba clean --all --yes

COPY --chown=$MAMBA_USER:$MAMBA_USER pyproject.toml README.md LICENSE /opt/app/
COPY --chown=$MAMBA_USER:$MAMBA_USER src /opt/app/src
ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN python -m pip install --no-cache-dir --no-deps /opt/app && python -c "import dedalus_pde_mcp, dedalus"

USER root
RUN mkdir -p /workspace && chown $MAMBA_USER:$MAMBA_USER /workspace
USER $MAMBA_USER

ENV DEDALUS_MCP_WORKSPACE=/workspace \
    OMP_NUM_THREADS=1 \
    NUMEXPR_MAX_THREADS=1 \
    UCX_LOG_LEVEL=error \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONUNBUFFERED=1
VOLUME ["/workspace"]
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "dedalus-pde-mcp"]
