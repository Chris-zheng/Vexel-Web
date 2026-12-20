"""P2 M2.3 acceptance gates (G2.3): MCP tools, ImageJ/QuPath/OME-Zarr interop, active learning & Fiji cross-check."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

pytestmark = pytest.mark.metrology_regression


def _call_mcp_tool(server, name: str, args: dict):
    raw = asyncio.run(server.call_tool(name, args))
    if getattr(raw, "is_error", False):
        msg = raw.content[0].text if getattr(raw, "content", None) else str(raw)
        raise RuntimeError(msg)
    if getattr(raw, "structured_content", None) is not None:
        return raw.structured_content
    if getattr(raw, "content", None):
        return json.loads(raw.content[0].text)
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return raw[1]
    if isinstance(raw, list) and raw and hasattr(raw[0], "text"):
        return json.loads(raw[0].text)
    return raw


def test_g23_mcp_new_tools_schema_readonly_and_path_traversal_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vexel.agent.mcp_server import build_server
    from vexel.engine.audit import AuditTrail

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    srv = build_server()
    tools = {t.name: t for t in asyncio.run(srv.list_tools())}
    expected = {
        "fluo_probe",
        "fluo_analyze",
        "run_spc_check",
        "run_msa_study",
        "verify_audit_trail",
        "list_installed_models",
        "export_model_pack",
    }
    assert expected.issubset(tools.keys())
    for ro in ("fluo_probe", "run_spc_check", "run_msa_study", "verify_audit_trail", "list_installed_models"):
        assert tools[ro].annotations is not None and tools[ro].annotations.read_only_hint is True

    # Write a 2-channel fluorescence TIFF and probe + analyze via MCP
    arr = np.full((2, 96, 96), 15, dtype=np.uint16)
    yy, xx = np.ogrid[:96, :96]
    arr[0][(yy - 40) ** 2 + (xx - 40) ** 2 <= 9**2] = 600
    arr[1][(yy - 40) ** 2 + (xx - 40) ** 2 <= 13**2] = 450
    tif_path = tmp_path / "fluo.tif"
    tifffile.imwrite(tif_path, arr, metadata={"axes": "CYX"})

    probe_out = _call_mcp_tool(srv, "fluo_probe", {"path": str(tif_path)})
    assert probe_out["n_channels"] == 2

    an_out = _call_mcp_tool(srv, "fluo_analyze", {"path": str(tif_path), "nuclear": 0, "cytoplasm": 1, "out_dir": str(tmp_path / "out")})
    assert an_out["n_cells"] >= 1
    assert Path(an_out["written"]["cells_csv"]).is_file()

    # Path traversal guard on fluo_analyze and export_model_pack
    with pytest.raises(Exception):
        _call_mcp_tool(srv, "fluo_analyze", {"path": str(tif_path), "out_dir": "../escape"})
    with pytest.raises(Exception):
        _call_mcp_tool(srv, "export_model_pack", {"dest_zip": "../escape.zip"})

    # SPC, MSA, Audit & Models MCP tools
    spc_out = _call_mcp_tool(srv, "run_spc_check", {"values": [50.0, 50.1, 49.9, 50.0, 50.2, 49.8], "metric": "cd", "lsl": 47.0, "usl": 53.0})
    assert spc_out["in_control"] is True and spc_out["cpk"] > 1.33

    msa_out = _call_mcp_tool(srv, "run_msa_study", {"values": [50.01, 49.99, 50.00, 50.02, 49.98, 50.00], "reference": 50.0, "tolerance": 6.0})
    assert msa_out["status"] == "acceptable"

    trail_path = tmp_path / "audit.jsonl"
    AuditTrail(trail_path).append("open_image", "fluo.tif")
    av_out = _call_mcp_tool(srv, "verify_audit_trail", {"path": str(trail_path)})
    assert av_out["ok"] is True and av_out["n_entries"] == 1

    models_out = _call_mcp_tool(srv, "list_installed_models", {})
    assert "models" in models_out


def test_g23_bidirectional_interop_imagej_geojson_and_ome_zarr_labels(tmp_path: Path) -> None:
    from vexel.core.pyramid import build_pyramid
    from vexel.io.interop import (
        geojson_to_labels,
        imagej_zip_to_labels,
        labels_to_geojson,
        labels_to_imagej_zip,
        read_ome_zarr_labels,
        write_ome_zarr_labels,
    )

    # 3 distinct non-overlapping rectangular/circular objects in (128, 128)
    labels = np.zeros((128, 128), dtype=np.int32)
    labels[16:48, 20:56] = 1
    labels[20:52, 72:108] = 2
    labels[76:112, 40:84] = 3

    def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = float(np.logical_and(a > 0, b > 0).sum())
        union = float(np.logical_or(a > 0, b > 0).sum())
        return inter / max(union, 1.0)

    # 1. ImageJ / Fiji .roi inside .zip round-trip
    ij_zip = labels_to_imagej_zip(labels, tmp_path / "rois.zip")
    ij_back = imagej_zip_to_labels(ij_zip, labels.shape)
    assert int(ij_back.max()) == 3
    assert mask_iou(labels, ij_back) >= 0.999

    # 2. QuPath GeoJSON round-trip (preserving measurement properties & exact XY orientation)
    gj_path = labels_to_geojson(
        labels,
        tmp_path / "cells.geojson",
        properties_by_id={1: {"area_um2": 12.5}, 2: {"area_um2": 14.0}, 3: {"area_um2": 18.2}},
    )
    gj_back, meta = geojson_to_labels(gj_path, labels.shape)
    assert int(gj_back.max()) == 3
    assert len(meta) == 3
    assert meta[0]["measurements"]["area_um2"] == 12.5
    assert mask_iou(labels, gj_back) >= 0.999

    # 3. OME-Zarr NGFF v0.4 labels/ round-trip (exact pixel-for-pixel 2D & 3D IoU == 1.0)
    zpath = build_pyramid(np.zeros((128, 128), dtype=np.uint8), tmp_path / "sample.ome.zarr", axes="YX", levels=2)
    write_ome_zarr_labels(zpath, labels, name="cells_2d", axes="YX")
    z_back, z_meta = read_ome_zarr_labels(zpath, name="cells_2d")
    assert z_meta.get("version") == "0.4"
    assert np.array_equal(z_back, labels)

    labels_3d = np.stack([labels, labels * 0, labels], axis=0)
    write_ome_zarr_labels(zpath, labels_3d, name="cells_3d", axes="ZYX")
    z3_back, _ = read_ome_zarr_labels(zpath, name="cells_3d")
    assert np.array_equal(z3_back, labels_3d)


def test_g23_active_learning_uncertainty_ranking_and_fiji_crosscheck() -> None:
    import importlib.util

    from vexel.train.suggest import rank_active_learning_samples

    bench_path = Path(__file__).resolve().parent / "benchmarks" / "fiji_crosscheck.py"
    spec = importlib.util.spec_from_file_location("fiji_crosscheck", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run_fiji_crosscheck = mod.run_fiji_crosscheck

    # 5 confident samples (probs near 0.01 / 0.99) + 5 ambiguous/noisy boundary samples (probs near 0.4-0.6)
    rng = np.random.default_rng(9)
    samples = []
    for i in range(5):
        p = np.full((64, 64), 0.01, dtype=np.float32)
        p[16:48, 16:48] = 0.99
        samples.append({"id": f"clear_{i}", "prob": p})
    for i in range(5):
        p = np.full((64, 64), 0.05, dtype=np.float32)
        p[16:48, 16:48] = rng.uniform(0.35, 0.65, size=(32, 32)).astype(np.float32)
        samples.append({"id": f"uncertain_{i}", "prob": p})

    top5 = rank_active_learning_samples(samples, top_k=5)
    hits = sum(1 for item in top5 if item["id"].startswith("uncertain_"))
    assert hits >= 4, f"Expected >= 4/5 uncertain samples in Top-5, got {top5}"

    # Fiji Coloc 2 + Particle morphometry analytical cross-check
    rep = run_fiji_crosscheck()
    assert rep["ok"] is True, rep
