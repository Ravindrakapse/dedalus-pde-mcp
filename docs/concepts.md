# Concepts

## A session is a recorded Dedalus script

Each server process holds one session. Every tool that changes it (`create_domain`, `add_basis`, `create_field`,
`add_taus`, `set_field`, `create_problem`, `add_equation`, `build_solver`, ...) is turned into a short snippet of
ordinary Dedalus Python, executed immediately and appended to an operation log. This gives three guarantees:

- **Immediate feedback.** A mistake (an unknown name, a nonlinear term on the left-hand side, a missing gauge)
  fails at the step that caused it, with a structured error.
- **Reproducibility.** `export_script` concatenates the log into a standalone script that reproduces the session
  exactly, with a main loop for initial value problems. Background runs execute that same script.
- **Replay.** Removing an equation or object re-executes the remaining log in a fresh namespace.
  `evp_drift_filter` re-executes it with bounded-direction resolutions scaled up, to separate converged
  eigenvalues from spurious ones.

## Boundary conditions

Dedalus imposes boundary conditions with the generalized tau method: extra unknowns (tau fields) are lifted into
the equations. `add_taus` creates the tau fields, the lift helper and (in the first-order formulation) the reduced
gradient `grad_<v>`, and returns the exact terms to add to each equation. The `dedalus://tau-guide` resource
explains the rules; the templates show them in use.

## Expressions

Equation strings, initial conditions, diagnostics and output tasks are parsed and checked before evaluation:
only numbers, session names, Dedalus operators, `np.<function>` and arithmetic are accepted. See
[Security model](security.md) for the full rules.

## Solving

| Problem | Tools |
|---|---|
| LBVP | `solve_lbvp` |
| NLBVP | set an initial guess with `set_field`, then `solve_nlbvp` (Newton iteration) |
| EVP | `solve_evp` (dense or sparse, one subproblem at a time), `evp_drift_filter`, `plot_eigenmode` |
| IVP, interactive | `build_solver`, `configure_ivp`, `configure_cfl` or a fixed `dt`, `add_output`, `advance` |
| IVP, long or parallel | the same set-up, then `start_run(n_procs=...)`, `get_run_status`, `plot_output(source=run_id)` |

`advance` runs inside the server with a wall-clock budget per call and checks for NaN/Inf. `start_run` launches
the exported script with `mpiexec` as a detached process; it keeps running if the server stops, and its status is
read back from files in `workspace/runs/<run_id>/`.

## Checking results

`check_resolution` measures how far spectral coefficients decay along each axis. The tail-to-peak ratio is the
spectral analogue of a mesh-convergence check: below 1e-6 is resolved, above 1e-3 is not. `compute_error`
compares with an exact solution, and `point_values` interpolates spectrally at arbitrary points.

## Errors

Tool failures are returned as tool errors whose text is a JSON object (after the MCP SDK prefix
`Error executing tool <name>: `):

```json
{"error": "SINGULAR_MATRIX", "message": "...", "suggestion": "Check tau terms and boundary conditions: ..."}
```

| Code | Meaning |
|---|---|
| `NO_DOMAIN`, `NO_PROBLEM`, `NO_SOLVER` | A prerequisite step is missing |
| `INVALID_NAME`, `NAME_IN_USE`, `RESERVED_NAME`, `OBJECT_NOT_FOUND`, `INVALID_ARGUMENT` | Bad arguments |
| `DISALLOWED_EXPRESSION`, `UNKNOWN_SYMBOL` | An expression failed validation |
| `EQUATION_ERROR`, `NONLINEAR_LHS`, `EQUATION_COUNT_MISMATCH`, `SINGULAR_MATRIX` | The problem is ill posed |
| `WRONG_PROBLEM_TYPE`, `SOLVER_ERROR`, `NOT_CONVERGED`, `BLOWUP_NAN`, `TIMEOUT` | Solving failed |
| `RESOURCE_LIMIT` | A configured limit was reached |
| `RUN_NOT_FOUND`, `FILE_IO_ERROR`, `CUSTOM_CODE_DISABLED`, `DEDALUS_ERROR` | Other failures |

## Workspace layout

```
workspace/
  plots/            PNG files from the plot tools
  scripts/          exported scripts
  session_outputs/  HDF5 output of in-process time stepping
  runs/<run_id>/    run.py, run.log, status.json, exit_code and HDF5 output of each background run
```
