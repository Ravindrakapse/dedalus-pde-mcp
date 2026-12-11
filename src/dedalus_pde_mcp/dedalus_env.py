"""Import Dedalus once, with its log output kept off stdout.

The stdio MCP transport owns stdout: any stray print or log line there corrupts the
JSON-RPC stream. Dedalus installs a stdout log handler at import time, so after importing
it every handler that writes to stdout is redirected to stderr.
"""

from __future__ import annotations

import logging
import os
import sys
from functools import lru_cache

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
# MPICH's UCX transport probes RDMA devices at MPI_Init. On some cloud VMs (for example Azure hosts with
# MANA adapters) opening the device fails and MPI_Init aborts with "Other MPI error". The server and its
# single-node background runs only need shared memory (plus TCP as a fallback), so use those unless the
# operator chose transports explicitly (set UCX_TLS, e.g. UCX_TLS=all for multi-node InfiniBand runs).
os.environ.setdefault("UCX_TLS", "self,sm,tcp")


def _redirect_stdout_handlers() -> None:
    loggers = [logging.getLogger()] + [logging.getLogger(name) for name in list(logging.root.manager.loggerDict)]
    for lg in loggers:
        for h in list(getattr(lg, "handlers", [])):
            stream = getattr(h, "stream", None)
            if stream is sys.stdout or stream is sys.__stdout__:
                h.setStream(sys.stderr)


@lru_cache(maxsize=1)
def d3():
    """Return ``dedalus.public`` (imported lazily, logging redirected to stderr)."""
    import dedalus.public as _d3

    _redirect_stdout_handlers()
    level = os.environ.get("DEDALUS_MCP_LOG_LEVEL", "WARNING").upper()
    logging.getLogger().setLevel(getattr(logging, level, logging.WARNING))
    return _d3


@lru_cache(maxsize=1)
def parseables() -> frozenset[str]:
    """Names Dedalus itself makes available inside equation strings."""
    d3()
    from dedalus.core.problems import parseables as _p

    return frozenset(k for k in _p if not k.startswith("_"))


@lru_cache(maxsize=1)
def timesteppers() -> tuple[str, ...]:
    mod = d3()
    from dedalus.core import timesteppers as ts

    names = []
    for name in getattr(ts, "__all__", []):
        if hasattr(mod, name):
            names.append(name)
    return tuple(sorted(names))


def version() -> str:
    d3()
    import dedalus

    return getattr(dedalus, "__version__", "unknown")
