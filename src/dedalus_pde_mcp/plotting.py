"""PNG plots of fields, spectra, eigenmodes, time series and HDF5 outputs.

Figure text uses plain labels (colons or pipes as separators).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .errors import ToolFailure

DPI = 130


def take_part(data: np.ndarray, part: str) -> np.ndarray:
    if not np.iscomplexobj(data):
        if part == "abs":
            return np.abs(data)
        return data
    if part == "real":
        return np.real(data)
    if part == "imag":
        return np.imag(data)
    if part == "abs":
        return np.abs(data)
    raise ToolFailure("INVALID_ARGUMENT", "part must be real, imag or abs")


def select_component(data: np.ndarray, rank: int, component: Any, coord_names: list[str]) -> tuple[np.ndarray, str]:
    """Reduce a tensor field (leading ``rank`` axes are components) to one scalar array."""
    if rank == 0:
        if component not in (None, "", "magnitude"):
            raise ToolFailure("INVALID_ARGUMENT", "scalar field: omit component")
        return data, ""
    if component in (None, "", "magnitude"):
        return np.sqrt(np.sum(np.abs(data) ** 2, axis=tuple(range(rank)))), "magnitude"
    if isinstance(component, str):
        if component not in coord_names:
            raise ToolFailure("INVALID_ARGUMENT", f"component must be 'magnitude', an index or one of {coord_names}")
        idx = coord_names.index(component)
    else:
        idx = int(component)
    if not 0 <= idx < data.shape[0]:
        raise ToolFailure("INVALID_ARGUMENT", f"component index must be < {data.shape[0]}")
    sub = data[idx]
    label = f"{coord_names[idx] if idx < len(coord_names) else idx} component"
    if rank > 1:
        sub = np.sqrt(np.sum(np.abs(sub) ** 2, axis=tuple(range(rank - 1))))
        label += " (row magnitude)"
    return sub, label


def _axis_grids(grids: list[np.ndarray]) -> list[np.ndarray]:
    return [np.asarray(g).ravel() for g in grids]


def _nearest(arr: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(arr - value)))


def plot_array(
    data: np.ndarray,
    names: list[str],
    grids: list[np.ndarray],
    domain_kind: str,
    path: Path,
    title: str,
    cmap: str = "RdBu_r",
    slice_spec: dict[str, float] | None = None,
    symmetric: bool | None = None,
) -> dict[str, Any]:
    """Plot a scalar grid array given its coordinate names and grids (broadcastable or 1D)."""
    axes = _axis_grids(grids)
    arr = np.asarray(data)
    if arr.ndim != len(names):
        raise ToolFailure("INVALID_ARGUMENT", f"data has {arr.ndim} axes but {len(names)} coordinates")
    info: dict[str, Any] = {}
    spec = dict(slice_spec or {})
    unknown = [k for k in spec if k not in names]
    if unknown:
        raise ToolFailure("INVALID_ARGUMENT", f"slice coordinates {unknown} not in {names}")
    # 1. explicit slices
    for coord in list(spec):
        i = names.index(coord)
        if arr.shape[i] > 1:
            k = _nearest(axes[i], float(spec[coord]))
            info[f"slice_{coord}"] = float(axes[i][k])
            arr = np.take(arr, k, axis=i)
        else:
            arr = np.take(arr, 0, axis=i)
        names = names[:i] + names[i + 1 :]
        axes = axes[:i] + axes[i + 1 :]
    # 2. drop constant axes
    keep = [i for i in range(arr.ndim) if arr.shape[i] > 1]
    arr = np.asarray(arr.reshape([arr.shape[i] for i in keep]) if keep else arr.reshape(()))
    shape: tuple[int, ...] = tuple(int(n) for n in arr.shape)
    names = [names[i] for i in keep]
    axes = [axes[i] for i in keep]
    # 3. default slice for 3D data
    if arr.ndim == 3:
        if domain_kind == "spherical" and names == ["phi", "theta", "r"]:
            k = shape[2] - 1
            info["slice_r"] = float(axes[2][k])
            arr, names, axes = arr[:, :, k], ["phi", "theta"], axes[:2]
        else:
            k = shape[2] // 2
            info[f"slice_{names[2]}"] = float(axes[2][k])
            arr, names, axes = arr[:, :, k], names[:2], axes[:2]
    # 4. geometry of the remaining 2D plane
    kind = "cartesian"
    if domain_kind != "cartesian" and arr.ndim == 2:
        pair = (names[0], names[1])
        kind = {("phi", "r"): "polar", ("phi", "theta"): "s2", ("theta", "r"): "meridional"}.get(pair, "cartesian")
    if arr.ndim == 0:
        raise ToolFailure("INVALID_ARGUMENT", "expression is constant in space; use evaluate instead")
    finite = arr[np.isfinite(arr)]
    if finite.size != arr.size:
        info["warning"] = "array contains non-finite values"
    vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
    if symmetric is None:
        symmetric = bool(finite.size and finite.min() < 0 < finite.max())
    fig = plt.figure(figsize=(6.4, 4.6))
    ax = fig.add_subplot(111)
    if arr.ndim == 1:
        ax.plot(axes[0], arr, lw=1.6)
        ax.set_xlabel(names[0])
        ax.grid(alpha=0.3)
    else:
        kw: dict[str, Any] = {"cmap": cmap, "shading": "auto"}
        if symmetric:
            kw.update(vmin=-vmax, vmax=vmax)
        if kind == "polar":
            phi, r = axes
            phic = np.append(phi, phi[0] + 2 * np.pi)
            arrc = np.concatenate([arr, arr[:1]], axis=0)
            P, R = np.meshgrid(phic, r, indexing="ij")
            kw["shading"] = "gouraud"
            m = ax.pcolormesh(R * np.cos(P), R * np.sin(P), arrc, **kw)
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
        elif kind == "s2":
            phi, theta = axes
            m = ax.pcolormesh(np.degrees(phi), 90 - np.degrees(theta), arr.T, **kw)
            ax.set_xlabel("longitude (deg)")
            ax.set_ylabel("latitude (deg)")
        elif kind == "meridional":
            theta, r = axes
            T, R = np.meshgrid(theta, r, indexing="ij")
            kw["shading"] = "gouraud"
            m = ax.pcolormesh(R * np.sin(T), R * np.cos(T), arr, **kw)
            ax.set_aspect("equal")
            ax.set_xlabel("s")
            ax.set_ylabel("z")
        else:
            m = ax.pcolormesh(axes[0], axes[1], arr.T, **kw)
            ax.set_xlabel(names[0])
            ax.set_ylabel(names[1])
            span0 = float(np.ptp(axes[0])) or 1.0
            span1 = float(np.ptp(axes[1])) or 1.0
            if 0.2 < span1 / span0 < 5:
                ax.set_aspect("equal")
        cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.08)
        fig.colorbar(m, cax=cax)
    ax.set_title(" ".join(title.split()), fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    out = {
        "png": str(path),
        "plotted_axes": names,
        "plotted_shape": list(arr.shape),
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
    }
    out.update(info)
    return out


def plot_spectrum(coeffs: np.ndarray, rank: int, axis_labels: list[str], path: Path, title: str) -> dict[str, Any]:
    mag = np.abs(np.asarray(coeffs))
    if rank:
        mag = np.sqrt(np.sum(mag**2, axis=tuple(range(rank))))
    fig = plt.figure(figsize=(6.4, 4.2))
    ax = fig.add_subplot(111)
    env = envelopes(mag)
    for i, e in env.items():
        label = axis_labels[i] if i < len(axis_labels) else f"axis {i}"
        y = np.where(e > 0, e, np.nan)
        ax.semilogy(np.arange(e.size), y, ".-", ms=3, lw=1, label=label)
    ax.set_xlabel("mode index")
    ax.set_ylabel("max |coefficient|")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(path)}


def envelopes(mag: np.ndarray) -> dict[int, np.ndarray]:
    """Per axis: max of |c| over all other axes, for axes with more than one mode."""
    out = {}
    for i in range(mag.ndim):
        if mag.shape[i] <= 1:
            continue
        other = tuple(j for j in range(mag.ndim) if j != i)
        out[i] = mag.max(axis=other) if other else mag
    return out


def resolution_report(
    coeffs: np.ndarray, rank: int, axis_labels: list[str], tail_fraction: float = 0.1
) -> dict[str, Any]:
    mag = np.abs(np.asarray(coeffs))
    if rank:
        mag = np.sqrt(np.sum(mag**2, axis=tuple(range(rank))))
    peak = float(mag.max()) if mag.size else 0.0
    report: dict[str, Any] = {"peak_coefficient": peak, "axes": {}}
    if peak == 0.0:
        report["verdict"] = "zero field"
        return report
    worst = 0.0
    for i, env in envelopes(mag).items():
        n = env.size
        ntail = max(2, math.ceil(tail_fraction * n))
        tail = float(env[-ntail:].max())
        ratio = tail / peak
        worst = max(worst, ratio)
        label = axis_labels[i] if i < len(axis_labels) else f"axis {i}"
        report["axes"][label] = {
            "n_modes": n,
            "tail_to_peak": ratio,
            "decades_of_decay": None if ratio == 0 else round(-math.log10(ratio), 2),
            "verdict": _verdict(ratio),
        }
    report["worst_tail_to_peak"] = worst
    report["verdict"] = _verdict(worst)
    report["rule"] = "tail = largest |coefficient| in the last 10% of modes along an axis, relative to the overall peak"
    return report


def _verdict(ratio: float) -> str:
    if ratio < 1e-10:
        return "well resolved"
    if ratio < 1e-6:
        return "resolved"
    if ratio < 1e-3:
        return "marginal: consider more modes"
    return "under-resolved: increase resolution"


def plot_series(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    path: Path,
    title: str,
    xlabel: str = "sim_time",
    logy: bool = False,
) -> dict[str, Any]:
    fig = plt.figure(figsize=(6.4, 4.0))
    ax = fig.add_subplot(111)
    for name, (x, y) in series.items():
        ax.plot(x, y, lw=1.4, label=name)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(path)}


def plot_eigenvalues(evals: np.ndarray, highlight: list[int], path: Path, title: str) -> dict[str, Any]:
    ev = evals[np.isfinite(evals)]
    fig = plt.figure(figsize=(5.6, 4.4))
    ax = fig.add_subplot(111)
    ax.plot(np.real(ev), np.imag(ev), ".", ms=4, color="0.4", label="all finite")
    if highlight:
        h = evals[highlight]
        ax.plot(np.real(h), np.imag(h), "o", mfc="none", ms=7, color="C3", label="reported")
    ax.set_xlabel("real part")
    ax.set_ylabel("imaginary part")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(path)}
