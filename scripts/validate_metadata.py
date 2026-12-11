"""Validate server.json (MCP Registry schema) and CITATION.cff (Citation File Format schema).

python scripts/validate_metadata.py                    # downloads the schemas
python scripts/validate_metadata.py --schema-dir DIR   # uses server.schema.json / cff.schema.json from DIR
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFF_SCHEMA = "https://raw.githubusercontent.com/citation-file-format/citation-file-format/main/schema.json"


def load_schema(url: str, local: Path | None) -> dict[str, Any]:
    if local is not None and local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310 - fixed https URLs
        return json.loads(resp.read())


def check(name: str, doc: Any, schema: dict[str, Any]) -> int:
    validator = jsonschema.validators.validator_for(schema)(schema)
    errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.path))
    for e in errors:
        print(f"{name}: {list(e.path)}: {e.message}", file=sys.stderr)
    print(f"{name}: {'OK' if not errors else f'{len(errors)} error(s)'}")
    return len(errors)


def main() -> int:
    schema_dir = Path(sys.argv[sys.argv.index("--schema-dir") + 1]) if "--schema-dir" in sys.argv else None
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    server_schema = load_schema(server["$schema"], schema_dir / "server.schema.json" if schema_dir else None)
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    cff["date-released"] = str(cff.get("date-released"))
    cff_schema = load_schema(CFF_SCHEMA, schema_dir / "cff.schema.json" if schema_dir else None)
    failures = check("server.json", server, server_schema) + check("CITATION.cff", cff, cff_schema)
    if len(server["description"]) > 100:
        print("server.json: description longer than 100 characters", file=sys.stderr)
        failures += 1
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if f"mcp-name: {server['name']}" not in readme:
        print("README.md: missing 'mcp-name: <server name>' marker for MCP Registry ownership", file=sys.stderr)
        failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
