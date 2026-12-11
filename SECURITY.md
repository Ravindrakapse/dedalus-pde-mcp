# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/Ravindrakapse/dedalus-pde-mcp/security/advisories/new)
("Report a vulnerability" on the Security tab). Do not open a public issue.

Include the version, how the server was started (flags, transport, Docker or not), the tool calls or inputs that
trigger the problem and its impact. You can expect an acknowledgement within seven days and a fix or mitigation
plan within thirty days for confirmed issues. Credit is given in the release notes unless you prefer otherwise.

## Scope

In scope: bypasses of the expression whitelist, file access outside the workspace, bypasses of the HTTP token or
host checks, ways to exceed the configured resource limits, and denial of service through crafted tool arguments.

Out of scope: anything that requires `--allow-custom-code` (which runs arbitrary Python by design), and the
privileges a local stdio server inherits from the user who starts it. See [docs/security.md](docs/security.md) for
the security model.
