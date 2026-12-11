# Configuration

Every option can be given as a command-line flag or as an environment variable `DEDALUS_MCP_<OPTION>`
(upper case, dashes as underscores). Flags take precedence over environment variables.

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--workspace` | `DEDALUS_MCP_WORKSPACE` | `~/.local/share/dedalus-pde-mcp/workspace` (Linux), `~/Library/Application Support/dedalus-pde-mcp/workspace` (macOS) | Plots, exported scripts, HDF5 output and background runs |
| `--toolsets` | `DEDALUS_MCP_TOOLSETS` | `core,solve,analysis,outputs,runs` | Tool groups to enable; also `default`, `all` |
| `--allow-custom-code` | `DEDALUS_MCP_ALLOW_CUSTOM_CODE=1` | off | Enables `run_custom_code` (arbitrary Python) |
| `--max-procs` | `DEDALUS_MCP_MAX_PROCS` | 8 | MPI processes per background run |
| `--max-runs` | `DEDALUS_MCP_MAX_RUNS` | 2 | Concurrent background runs |
| `--max-modes` | `DEDALUS_MCP_MAX_MODES` | 4000000 | Total spectral modes in a session |
| `--max-dense-size` | `DEDALUS_MCP_MAX_DENSE_SIZE` | 6000 | Largest dense eigenvalue solve |
| `--max-wall-seconds` | `DEDALUS_MCP_MAX_WALL_SECONDS` | 600 | Cap on in-process time stepping per call |
| `--mpiexec` | `DEDALUS_MCP_MPIEXEC` | `mpiexec` next to Python | MPI launcher for background runs |
| `--run-wrapper` | `DEDALUS_MCP_RUN_WRAPPER` | none | Command prefixed to background runs, e.g. `nice -n 19` or a job-gating script |
| `--audit-log` | `DEDALUS_MCP_AUDIT_LOG` | none | Append one JSON line per tool call |
| `--log-level` | `DEDALUS_MCP_LOG_LEVEL` | `WARNING` | Server and Dedalus log level (logs go to stderr) |
| `--transport` |  | `stdio` | `stdio` or `streamable-http` |
| `--host`, `--port` |  | `127.0.0.1`, `8000` | HTTP bind address and port |
| `--allowed-hosts` |  | localhost | Host header values accepted over HTTP |
|  | `DEDALUS_MCP_HTTP_TOKEN` | none | Bearer token required on every HTTP request (16+ characters) |

## Toolsets

| Toolset | Tools | Purpose |
|---|---|---|
| `core` | 19 | Domain, bases, fields, tau terms, problem, session, templates |
| `solve` | 11 | Boundary value, eigenvalue and initial value solvers, time stepping, outputs |
| `analysis` | 9 | Evaluation, errors, resolution checks, plots |
| `outputs` | 5 | HDF5 output and workspace files |
| `runs` | 5 | Background MPI runs |
| `custom` | 1 | `run_custom_code` (needs `--allow-custom-code`) |

Some clients limit the number of tools they load. `--toolsets core,solve,analysis` (39 tools) covers interactive
work without background runs.

## Client configuration

Most MCP clients read a JSON block like this (the file location depends on the client):

```json
{
  "mcpServers": {
    "dedalus": {
      "command": "dedalus-pde-mcp",
      "args": ["--workspace", "/path/to/workspace"],
      "env": { "DEDALUS_MCP_MAX_PROCS": "4" }
    }
  }
}
```

If the server lives in a conda environment that is not on the client's `PATH`, use the absolute path of
`dedalus-pde-mcp` inside the environment (`micromamba run -n dedalus-mcp which dedalus-pde-mcp`).

With Docker:

```json
{
  "mcpServers": {
    "dedalus": {
      "command": "docker",
      "args": ["run", "--rm", "-i", "--network", "none", "-v", "/path/to/workspace:/workspace",
               "ghcr.io/ravindrakapse/dedalus-pde-mcp:0.1.0"]
    }
  }
}
```

On a cluster, run the server on a compute node over ssh, which forwards stdio:

```json
{ "mcpServers": { "dedalus": { "command": "ssh", "args": ["-T", "compute-node", "/path/to/env/bin/dedalus-pde-mcp"] } } }
```

## HTTP mode

```bash
dedalus-pde-mcp --transport streamable-http --port 8000          # http://127.0.0.1:8000/mcp
DEDALUS_MCP_HTTP_TOKEN=$(openssl rand -hex 24) \
  dedalus-pde-mcp --transport streamable-http --host 0.0.0.0 --allowed-hosts myhost:8000
```

Binding to anything other than a loopback address requires `DEDALUS_MCP_HTTP_TOKEN`; clients then send
`Authorization: Bearer <token>`. Over HTTP all clients share one session, so prefer one server per user.

## MPI transports

MPI starts inside the server process when it launches. MPICH's UCX transport probes RDMA devices at start-up, and
on some cloud machines (for example Azure VMs with MANA network adapters) that probe fails and MPI aborts with
`Other MPI error` (exit status 15). The server therefore defaults to `UCX_TLS=self,sm,tcp` (shared memory and TCP),
which is all a single-node server and its local background runs need. Set `UCX_TLS` yourself to override it, for
example `UCX_TLS=all` for multi-node runs over InfiniBand launched through `--run-wrapper`.
