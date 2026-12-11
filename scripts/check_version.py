"""Check that every place that carries the version agrees (and matches a release tag, if given).

python scripts/check_version.py            # package, server.json, CITATION.cff, CHANGELOG.md
python scripts/check_version.py v0.1.0     # ... and the git tag
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    init = (ROOT / "src" / "dedalus_pde_mcp" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"', init, re.M)
    if not match:
        print("no __version__ in src/dedalus_pde_mcp/__init__.py", file=sys.stderr)
        return 1
    version = match.group(1)
    found = {"package": version}
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    found["server.json"] = server["version"]
    for pkg in server["packages"]:
        if pkg["registryType"] == "pypi":
            found["server.json pypi"] = pkg["version"]
        elif pkg["registryType"] == "oci":
            found["server.json oci tag"] = pkg["identifier"].rsplit(":", 1)[-1]
    cff = re.search(r"^version: (\S+)", (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M)
    found["CITATION.cff"] = cff.group(1) if cff else "missing"
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    found["CHANGELOG.md"] = version if f"## [{version}]" in changelog else "missing"
    if len(sys.argv) > 1:
        found["git tag"] = sys.argv[1].removeprefix("refs/tags/").removeprefix("v")
    bad = {k: v for k, v in found.items() if v != version}
    for k, v in found.items():
        print(f"{k:20s} {v}")
    if bad:
        print(f"version mismatch, expected {version}: {bad}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
