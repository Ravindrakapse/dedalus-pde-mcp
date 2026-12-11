"""Read Dedalus HDF5 file-handler output (``<handler>/<handler>_s<N>.h5``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .errors import ToolFailure


def _group(parent: h5py.File | h5py.Group, key: str) -> h5py.Group:
    obj = parent[key]
    if not isinstance(obj, h5py.Group):
        raise ToolFailure("FILE_IO_ERROR", f"unexpected HDF5 layout: {key!r} is not a group")
    return obj


def _dataset(parent: h5py.File | h5py.Group, key: str) -> h5py.Dataset:
    obj = parent[key]
    if not isinstance(obj, h5py.Dataset):
        raise ToolFailure("FILE_IO_ERROR", f"unexpected HDF5 layout: {key!r} is not a dataset")
    return obj


def _sets(handler_dir: Path) -> list[Path]:
    files = list(handler_dir.glob(f"{handler_dir.name}_s*.h5"))

    def key(p: Path) -> int:
        m = re.search(r"_s(\d+)\.h5$", p.name)
        return int(m.group(1)) if m else 0

    return sorted(files, key=key)


def list_outputs(root: Path) -> dict[str, Any]:
    if not root.exists():
        return {"directory": str(root), "handlers": {}}
    handlers: dict[str, Any] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        sets = _sets(d)
        if not sets:
            continue
        tasks: dict[str, Any] = {}
        times: list[float] = []
        for fn in sets:
            try:
                with h5py.File(fn, "r") as f:
                    times += list(np.asarray(_dataset(_group(f, "scales"), "sim_time")[:], dtype=float))
                    task_group = _group(f, "tasks")
                    for name in map(str, task_group.keys()):
                        dset = _dataset(task_group, name)
                        labels = [dset.dims[i].label for i in range(dset.ndim)]
                        tasks.setdefault(
                            name, {"shape_per_write": list(dset.shape[1:]), "dims": labels[1:], "writes": 0}
                        )
                        tasks[name]["writes"] += int(dset.shape[0])
            except OSError as exc:  # file still being written
                tasks.setdefault("_unreadable", []).append(f"{fn.name}: {exc}")
        handlers[d.name] = {
            "files": [p.name for p in sets],
            "tasks": tasks,
            "n_writes": len(times),
            "sim_time_range": [min(times), max(times)] if times else None,
        }
    return {"directory": str(root), "handlers": handlers}


def load_task(root: Path, handler: str, task: str, write: int) -> dict[str, Any]:
    """One write of a task: data, sim_time, spatial labels and 1D grids (constant dims -> [0])."""
    hdir = root / handler
    sets = _sets(hdir)
    if not sets:
        raise ToolFailure("FILE_IO_ERROR", f"no output files for handler {handler!r} in {root}")
    counts = []
    for fn in sets:
        with h5py.File(fn, "r") as f:
            if task not in _group(f, "tasks"):
                raise ToolFailure(
                    "INVALID_ARGUMENT", f"handler {handler!r} has no task {task!r}; tasks: {list(_group(f, 'tasks'))}"
                )
            counts.append(int(_dataset(_group(f, "tasks"), task).shape[0]))
    total = sum(counts)
    if total == 0:
        raise ToolFailure("FILE_IO_ERROR", "no writes yet")
    if write < 0:
        write += total
    if not 0 <= write < total:
        raise ToolFailure("INVALID_ARGUMENT", f"write must be between {-total} and {total - 1}")
    for fn, n in zip(sets, counts, strict=False):
        if write < n:
            with h5py.File(fn, "r") as f:
                dset = _dataset(_group(f, "tasks"), task)
                data = np.asarray(dset[write])
                sim_time = float(_dataset(_group(f, "scales"), "sim_time")[write])
                labels, grids, rank = [], [], 0
                for i in range(1, dset.ndim):
                    lab = dset.dims[i].label
                    if lab == "":
                        rank += 1
                        continue
                    if lab == "constant" or len(dset.dims[i].keys()) == 0:
                        labels.append(f"constant{i}")
                        grids.append(np.zeros(1))
                    else:
                        labels.append(lab)
                        grids.append(np.asarray(dset.dims[i][0][:]).ravel())
            return {
                "data": data,
                "sim_time": sim_time,
                "labels": labels,
                "grids": grids,
                "rank": rank,
                "write": write,
                "n_writes": total,
            }
        write -= n
    raise ToolFailure("FILE_IO_ERROR", "write not found")


def load_series(root: Path, handler: str, task: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """sim_time and values for a task over all writes. Non-scalar tasks are reduced to max |value|."""
    sets = _sets(root / handler)
    if not sets:
        raise ToolFailure("FILE_IO_ERROR", f"no output files for handler {handler!r} in {root}")
    times, vals = [], []
    reduced = False
    for fn in sets:
        with h5py.File(fn, "r") as f:
            if task not in _group(f, "tasks"):
                raise ToolFailure(
                    "INVALID_ARGUMENT", f"handler {handler!r} has no task {task!r}; tasks: {list(_group(f, 'tasks'))}"
                )
            d = np.asarray(_dataset(_group(f, "tasks"), task)[:])
            times.append(np.asarray(_dataset(_group(f, "scales"), "sim_time")[:], dtype=float))
            flat = d.reshape(d.shape[0], -1)
            if flat.shape[1] == 1:
                vals.append(np.real(flat[:, 0]))
            else:
                reduced = True
                vals.append(np.abs(flat).max(axis=1))
    notes = ["non-scalar task: plotted max |value| over space"] if reduced else []
    return np.concatenate(times), np.concatenate(vals), notes


def infer_kind(labels: list[str]) -> str:
    s = set(labels)
    if {"phi", "theta", "r"} <= s:
        return "spherical"
    if {"phi", "theta"} <= s:
        return "s2"
    if {"phi", "r"} <= s:
        return "polar"
    return "cartesian"
