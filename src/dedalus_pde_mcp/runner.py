"""Background runs: an exported session script launched with mpiexec as a detached process.

Each run lives in ``<workspace>/runs/<run_id>/`` with ``run.py``, ``run.log``, ``status.json``
(written by the script every few iterations), ``run.json`` (launch metadata) and ``exit_code``
(written when the process ends). Runs survive the server process: the launch uses a new
session/process group, and status is read back from those files.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .errors import ToolFailure


def _resolve_exe(name: str) -> str:
    """An executable next to the running Python (same environment) wins over PATH lookup."""
    if os.sep in name:
        return name
    cand = Path(sys.executable).parent / name
    if cand.exists():
        return str(cand)
    found = shutil.which(name)
    return found or name


class RunManager:
    def __init__(
        self,
        workspace: Path,
        mpiexec: str = "mpiexec",
        wrapper: tuple[str, ...] = (),
        max_procs: int = 8,
        max_runs: int = 2,
    ):
        self.root = Path(workspace) / "runs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.mpiexec = mpiexec
        self.wrapper = tuple(wrapper)
        self.max_procs = int(max_procs)
        self.max_runs = int(max_runs)

    def _dir(self, run_id: str) -> Path:
        if not run_id or "/" in run_id or ".." in run_id:
            raise ToolFailure("RUN_NOT_FOUND", f"invalid run id {run_id!r}")
        d = self.root / run_id
        if not (d / "run.json").exists():
            raise ToolFailure("RUN_NOT_FOUND", f"no run {run_id!r}")
        return d

    def active(self) -> list[str]:
        """Ids of runs that have not ended."""
        out = []
        for d in self.root.iterdir():
            if (d / "run.json").exists() and not (d / "exit_code").exists():
                meta = json.loads((d / "run.json").read_text())
                if _pg_alive(meta["pgid"]):
                    out.append(d.name)
        return out

    def start(self, script: str, n_procs: int, label: str | None, dim: int) -> dict[str, Any]:
        if not isinstance(n_procs, int) or n_procs < 1:
            raise ToolFailure("INVALID_ARGUMENT", "n_procs must be a positive integer")
        if n_procs > self.max_procs:
            raise ToolFailure(
                "RESOURCE_LIMIT",
                f"n_procs is limited to {self.max_procs} on this server",
                "Use fewer processes or raise --max-procs.",
            )
        if n_procs > 1 and dim < 2:
            raise ToolFailure("INVALID_ARGUMENT", "1D problems cannot be split across MPI processes; use n_procs=1")
        active = self.active()
        if len(active) >= self.max_runs:
            raise ToolFailure(
                "RESOURCE_LIMIT",
                f"{len(active)} runs are active (limit {self.max_runs}): {active}",
                "Wait for a run to finish, cancel one, or raise --max-runs.",
            )
        run_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(6)
        d = self.root / run_id
        d.mkdir(parents=True)
        (d / "run.py").write_text(script, encoding="utf-8")
        python = sys.executable
        cmd = [python, "run.py"]
        if n_procs > 1:
            cmd = [_resolve_exe(self.mpiexec), "-n", str(n_procs), *cmd]
        cmd = [*self.wrapper, *cmd]
        shell = f"{shlex.join(cmd)} > run.log 2>&1; echo $? > exit_code"
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("NUMEXPR_MAX_THREADS", "1")
        proc = subprocess.Popen(  # noqa: S603 - argument list built from configuration, quoted with shlex
            ["/bin/sh", "-c", shell],
            cwd=d,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        meta = {
            "run_id": run_id,
            "label": label,
            "n_procs": n_procs,
            "pid": proc.pid,
            "pgid": os.getpgid(proc.pid),
            "started": time.time(),
            "command": shell,
            "host": os.uname().nodename,
        }
        (d / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {
            "run_id": run_id,
            "directory": str(d),
            "n_procs": n_procs,
            "wrapper": " ".join(self.wrapper) or None,
            "note": "poll get_run_status; outputs are written to the run directory",
        }

    def status(self, run_id: str) -> dict[str, Any]:
        d = self._dir(run_id)
        meta = json.loads((d / "run.json").read_text())
        out: dict[str, Any] = {
            "run_id": run_id,
            "label": meta.get("label"),
            "n_procs": meta.get("n_procs"),
            "directory": str(d),
            "elapsed_seconds": round(time.time() - meta["started"], 1),
        }
        status_file = d / "status.json"
        if status_file.exists():
            try:
                out["progress"] = json.loads(status_file.read_text())
            except json.JSONDecodeError:
                out["progress"] = "being written"
        exit_file = d / "exit_code"
        if exit_file.exists():
            code = exit_file.read_text().strip()
            out["exit_code"] = int(code) if code.lstrip("-").isdigit() else code
            if out["exit_code"] == 0:
                out["state"] = "finished"
            elif meta.get("cancelled"):
                out["state"] = "cancelled"
            else:
                out["state"] = "failed"
                out["log_tail"] = self.tail(run_id, 15)["lines"]
        else:
            alive = _pg_alive(meta["pgid"])
            if not alive:
                out["state"] = "cancelled" if meta.get("cancelled") else "lost"
            elif "progress" in out:
                out["state"] = "running"
            else:
                out["state"] = "waiting_or_starting"
        out["outputs"] = sorted(p.name for p in d.iterdir() if p.is_dir())
        return out

    def tail(self, run_id: str, lines: int) -> dict[str, Any]:
        d = self._dir(run_id)
        log = d / "run.log"
        if not log.exists():
            return {"run_id": run_id, "lines": []}
        text = log.read_text(errors="replace").splitlines()
        lines = max(1, min(int(lines), 500))
        return {"run_id": run_id, "lines": text[-lines:]}

    def cancel(self, run_id: str) -> dict[str, Any]:
        d = self._dir(run_id)
        meta = json.loads((d / "run.json").read_text())
        if (d / "exit_code").exists():
            return {"run_id": run_id, "state": "already ended"}
        meta["cancelled"] = True
        (d / "run.json").write_text(json.dumps(meta, indent=2))
        # MPI launchers put ranks in their own process groups: signal the whole process tree
        pids = [meta["pid"], *_descendants(meta["pid"])]
        alive = False
        for pid in reversed(pids):
            try:
                os.kill(pid, signal.SIGTERM)
                alive = True
            except ProcessLookupError:
                pass
        time.sleep(1.0)
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        if not (d / "exit_code").exists():
            (d / "exit_code").write_text("-15\n")
        return {"run_id": run_id, "state": "cancelled" if alive else "not running", "signalled": len(pids)}

    def list(self) -> list[dict[str, Any]]:
        out = []
        for d in sorted(self.root.iterdir()):
            if (d / "run.json").exists():
                try:
                    st = self.status(d.name)
                    out.append({k: st.get(k) for k in ("run_id", "label", "state", "n_procs", "elapsed_seconds")})
                except ToolFailure:
                    continue
        return out

    def directory(self, run_id: str) -> Path:
        return self._dir(run_id)


def _descendants(pid: int) -> list[int]:
    """All descendant process ids of ``pid`` (Linux /proc)."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as fh:
                stat = fh.read()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    out: list[int] = []
    stack = [pid]
    while stack:
        for c in children.get(stack.pop(), []):
            out.append(c)
            stack.append(c)
    return out


def _pg_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
