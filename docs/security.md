# Security model

dedalus-pde-mcp runs numerical code chosen by an MCP client, which is usually driven by a language model. Treat
everything a client sends as untrusted input.

## What the server enforces

- **Expression whitelist.** Dedalus evaluates equation strings with Python `eval`, and the server evaluates
  initial conditions and diagnostics. Every expression is parsed with `ast` and checked node by node before
  evaluation:
  - allowed: numbers, names defined in the session, Dedalus operators, `np.<whitelisted function>`, arithmetic,
    and calls with keyword arguments (interpolation such as `b(z=0)`);
  - rejected: imports, names starting with an underscore, attribute access other than `np.`/`d3.` whitelists,
    string literals, lambdas, comprehensions, subscripts, conditional expressions and `**kwargs`;
  - rejected: exponents containing powers, exponents above 64 and powers nested more than two deep (to prevent
    huge-integer denial of service);
  - rejected: the Dedalus operators that wrap arbitrary Python callables (`GeneralFunction`, `UnaryGridFunction`).
  Validated pieces are assembled into code that runs with a reduced set of builtins.
- **Workspace confinement.** File tools only read and write inside the workspace; paths are resolved (including
  symbolic links) and anything outside is refused. Run ids are validated before they are used as paths.
- **Resource limits.** Total spectral modes, dense eigenvalue size, wall time of in-process stepping, MPI
  processes per run and concurrent runs are all capped (see [Configuration](configuration.md)). Long loops honour
  client cancellation.
- **No network use.** The server makes no outbound connections; run it with `--network none` in Docker.
- **HTTP transport.** Binds to 127.0.0.1 by default with DNS-rebinding protection (Host and Origin checks from the
  MCP SDK). Binding to another address requires a bearer token (`DEDALUS_MCP_HTTP_TOKEN`), compared in constant
  time.
- **Random run ids.** Background run ids carry 48 random bits; they are references, not credentials.
- **Opt-in custom code.** `run_custom_code` executes arbitrary Python. It is not registered unless the operator
  starts the server with `--allow-custom-code`.
- **Audit trail.** `--audit-log` appends one JSON line per tool call (tool, arguments, outcome, duration).

## What it does not enforce

A local stdio server is an ordinary process with the privileges of the user who starts it. The expression
whitelist and path checks are guardrails, not an operating-system sandbox. For untrusted clients, run the server
in the Docker image with `--network none`, as a non-root user, with only the workspace mounted, and do not enable
`--allow-custom-code` outside such an isolated environment.

Tool outputs (logs, file contents, solver messages) are data. Clients should not treat them as instructions.

## Reporting vulnerabilities

See [SECURITY.md](https://github.com/Ravindrakapse/dedalus-pde-mcp/blob/main/SECURITY.md).
