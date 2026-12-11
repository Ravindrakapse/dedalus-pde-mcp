# Contributing

Thanks for helping improve dedalus-pde-mcp. Bug reports, documentation fixes, new templates and new tools are all
welcome. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development set-up

Dedalus comes from conda-forge; everything else from pip.

```bash
git clone https://github.com/Ravindrakapse/dedalus-pde-mcp
cd dedalus-pde-mcp
micromamba create -n dedalus-mcp-dev -f environment.yml
micromamba activate dedalus-mcp-dev
pip install --no-deps -e .
pip install pytest pytest-cov ruff pyright build twine jsonschema pyyaml
export OMP_NUM_THREADS=1
```

## Checks (the same as CI)

```bash
ruff format --check src tests scripts examples
ruff check src tests scripts examples
pyright
pytest -m "not slow"                 # fast tests, about 10 s
pytest                               # everything, including MPI runs (about a minute)
python scripts/gen_tool_docs.py --check
```

## Adding a tool

1. Implement it in the right module of `src/dedalus_pde_mcp/tools/` with the `@tool(toolset, title, ...)`
   decorator. The first parameter is the server state; describe every other parameter with
   `Annotated[type, Field(description=...)]`.
2. Set the annotations honestly: `read_only=True` if it never changes the session; `destructive=True` if it
   discards state.
3. Validate every expression with `safe_expr` (never call `eval`/`exec` on client input directly) and raise
   `ToolFailure(code, message, suggestion)` for expected failures.
4. Add tests (in-memory client tests in `tests/`), regenerate `docs/tools.md` with
   `python scripts/gen_tool_docs.py` and add a line to `CHANGELOG.md`.

## Pull requests

Keep pull requests focused, describe the motivation, and make sure CI passes. For numerical changes, include a
check against a known answer (an exact solution, a published eigenvalue, or an official Dedalus example).

## Releases

Maintainers tag `vX.Y.Z` after updating the version in `src/dedalus_pde_mcp/__init__.py`, `server.json`,
`CITATION.cff` and `CHANGELOG.md`. The release workflow publishes to PyPI (trusted publishing), pushes the Docker
image to GHCR and publishes `server.json` to the MCP Registry.
