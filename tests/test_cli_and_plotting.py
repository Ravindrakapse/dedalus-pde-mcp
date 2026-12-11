"""CLI behaviour and plotting geometry (synthetic data, no solver needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dedalus_pde_mcp import plotting
from dedalus_pde_mcp.__main__ import _is_loopback, main
from dedalus_pde_mcp.errors import ToolFailure


def test_list_tools(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--workspace", str(tmp_path), "--toolsets", "core,runs", "--list-tools"])
    out = capsys.readouterr().out
    assert "create_domain" in out and "start_run" in out and "solve_evp" not in out


def test_cli_rejects_bad_options(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--workspace", str(tmp_path), "--toolsets", "nope", "--list-tools"])
    with pytest.raises(SystemExit):
        main(["--workspace", str(tmp_path), "--max-runs", "0", "--list-tools"])


def test_http_refuses_public_bind_without_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEDALUS_MCP_HTTP_TOKEN", raising=False)
    with pytest.raises(SystemExit) as info:
        main(["--workspace", str(tmp_path), "--transport", "streamable-http", "--host", "0.0.0.0"])  # noqa: S104
    assert "HTTP_TOKEN" in str(info.value)


@pytest.mark.parametrize(
    ("host", "loop"),
    [("127.0.0.1", True), ("localhost", True), ("::1", True), ("0.0.0.0", False), ("example.org", False)],  # noqa: S104
)
def test_loopback_detection(host: str, loop: bool) -> None:
    assert _is_loopback(host) is loop


def _grid(n: int, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    return np.linspace(lo, hi, n)


def test_plot_cartesian_line_map_and_slices(tmp_path: Path) -> None:
    x, z = _grid(16), _grid(8)
    info = plotting.plot_array(np.sin(x), ["x"], [x], "cartesian", tmp_path / "line.png", "line")
    assert info["plotted_axes"] == ["x"]
    data = np.outer(np.sin(x), z)
    info = plotting.plot_array(data, ["x", "z"], [x, z], "cartesian", tmp_path / "map.png", "map")
    assert info["plotted_shape"] == [16, 8]
    y = _grid(4)
    cube = np.random.default_rng(0).normal(size=(16, 4, 8))
    info = plotting.plot_array(cube, ["x", "y", "z"], [x, y, z], "cartesian", tmp_path / "cube.png", "cube")
    assert "slice_z" in info
    info = plotting.plot_array(
        cube, ["x", "y", "z"], [x, y, z], "cartesian", tmp_path / "cube2.png", "cube", slice_spec={"y": 0.5}
    )
    assert "slice_y" in info and info["plotted_axes"] == ["x", "z"]
    with pytest.raises(ToolFailure):
        plotting.plot_array(
            cube, ["x", "y", "z"], [x, y, z], "cartesian", tmp_path / "bad.png", "bad", slice_spec={"q": 1.0}
        )


def test_plot_curvilinear_geometries(tmp_path: Path) -> None:
    phi = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    theta = np.linspace(0.1, np.pi - 0.1, 8)
    r = _grid(6, 0.1, 1.0)
    disk = np.outer(np.cos(3 * phi), r)
    assert plotting.plot_array(disk, ["phi", "r"], [phi, r], "polar", tmp_path / "d.png", "disk")["png"]
    sphere = np.outer(np.cos(phi), np.sin(theta))
    plotting.plot_array(sphere, ["phi", "theta"], [phi, theta], "s2", tmp_path / "s.png", "sphere")
    ball = np.einsum("i,j,k->ijk", np.cos(phi), np.sin(theta), r)
    info = plotting.plot_array(ball, ["phi", "theta", "r"], [phi, theta, r], "spherical", tmp_path / "b.png", "ball")
    assert "slice_r" in info
    info = plotting.plot_array(
        ball, ["phi", "theta", "r"], [phi, theta, r], "spherical", tmp_path / "m.png", "mer", slice_spec={"phi": 0.0}
    )
    assert info["plotted_axes"] == ["theta", "r"]
    radial = ball[:1, :1, :]
    info = plotting.plot_array(
        radial, ["phi", "theta", "r"], [phi[:1], theta[:1], r], "spherical", tmp_path / "r.png", "radial"
    )
    assert info["plotted_axes"] == ["r"]


def test_components_parts_and_resolution() -> None:
    vec = np.stack([np.ones((4, 4)), 2 * np.ones((4, 4))])
    mag, label = plotting.select_component(vec, 1, None, ["x", "z"])
    assert np.allclose(mag, np.sqrt(5)) and label == "magnitude"
    comp, label = plotting.select_component(vec, 1, "z", ["x", "z"])
    assert np.allclose(comp, 2) and "z" in label
    with pytest.raises(ToolFailure):
        plotting.select_component(vec, 1, 5, ["x", "z"])
    c = np.array([1 + 2j, 3 - 1j])
    assert np.allclose(plotting.take_part(c, "imag"), [2, -1])
    assert np.allclose(plotting.take_part(c, "abs"), np.abs(c))
    decaying = np.exp(-np.arange(64.0))
    rep = plotting.resolution_report(decaying, 0, ["x"])
    assert rep["verdict"] == "well resolved"
    flat = np.ones(64)
    assert plotting.resolution_report(flat, 0, ["x"])["verdict"].startswith("under-resolved")
    assert plotting.resolution_report(np.zeros(8), 0, ["x"])["verdict"] == "zero field"
