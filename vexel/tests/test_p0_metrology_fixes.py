"""P0 metrology, inference, and API regression guardrails (Gates G0.1 & G0.2).

Covers:
- G0.1: `vexel serve` `/api/v1/run` temp-dir cleanup, input SHA-256 provenance, explicit table pagination.
- P0-2.1: `TiledOnnxModel` global whole-image percentile normalization (no empty-tile false positives or seam jumps).
- P0-2.2: Fluorescence `saturation_level` OME-XML SignificantBits / dtype ceiling (no guessing 8-bit on dim 16-bit images).
- P0-2.3: Fluorescence 2D/3D border truncation flagging & summary exclusion, anisotropic 3D flat-nucleus erosion,
  clamped sphericity, and 3D saturation QC.
- P0-2.4: SEM anisotropic / tilted (`aspect = sy / sx`) circularity, Feret aspect ratio, and hole roundness recovery.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

pytestmark = pytest.mark.metrology_regression


# -- G0.1: API hardening ---------------------------------------------------------------------------


def test_api_run_cleans_tempdir_hashes_input_and_paginates(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from vexel.server.api import create_app
    from vexel.synthetic.droplets import DropletSynthConfig, write_dataset

    ds_dir = tmp_path / "demo"
    write_dataset(ds_dir, DropletSynthConfig(n_frames=6, seed=0))
    rec_path = ds_dir / "droplets.ome.tif"
    client = TestClient(create_app())

    tmp_root = Path(tempfile.gettempdir())
    before = {p.name for p in tmp_root.glob("vexel-api-run-*")}

    r = client.post(
        "/api/v1/run",
        json={
            "path": str(rec_path),
            "recipe": "droplet_basic",
            "max_frames": 4,
            "table_limit": 2,
            "table_offset": 1,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    after = {p.name for p in tmp_root.glob("vexel-api-run-*")}
    assert after == before, f"Leaked temp dirs: {after - before}"

    # Input provenance SHA-256 is recorded by default
    inp = body["provenance"].get("input", {})
    assert isinstance(inp.get("sha256"), str) and len(inp["sha256"]) == 64

    # Explicit pagination metadata prevents silent truncation
    assert "table_meta" in body
    for name, meta in body["table_meta"].items():
        rows = body["tables"][name]
        assert meta["returned_rows"] == len(rows)
        assert meta["offset"] == 1
        assert len(rows) <= 2
        if meta["total_rows"] > 3:
            assert meta["truncated"] is True


# -- P0-2.1: ONNX tiled global normalization -------------------------------------------------------


class _StubLinearSession:
    """Deterministic stub ONNX session returning normalized input clipped to [0, 1]."""

    def get_inputs(self) -> list[Any]:
        return [type("IO", (), {"name": "image"})()]

    def get_outputs(self) -> list[Any]:
        return [type("IO", (), {"name": "prob"})()]

    def run(self, _outs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = feed["image"]
        return [np.clip(x[:, 0], 0.0, 1.0).astype(np.float32)]


def test_tiled_onnx_model_uses_global_normalization_without_empty_tile_fp() -> None:
    from vexel.plugins import ModelCard
    from vexel.runtime.inference import TileSpec, TiledOnnxModel

    rng = np.random.default_rng(7)
    # 768x768 image: dim background noise (10 +/- 1) everywhere, bright particles (1000) ONLY in top-left quadrant
    img = rng.normal(10.0, 1.0, (768, 768)).astype(np.float32)
    img[60:140, 60:140] = 1000.0
    img[220:300, 180:260] = 1000.0
    # Add a uniform bright strip crossing the vertical tile boundary x=512 to check seam continuity
    img[100:160, 440:580] = 600.0

    # Construct TiledOnnxModel bypassing file loading with deterministic stub session
    model = object.__new__(TiledOnnxModel)
    model.card = ModelCard(id="stub", version="1.0", task="segment.instances", framework="onnx", license="MIT")
    model.tile_spec = TileSpec(tile_size=512, overlap=64)
    model.providers = ["CPUExecutionProvider"]
    model.session = _StubLinearSession()
    model.input_name = "image"
    model.output_name = "prob"
    model.clip = (0.0, 1.0)

    prob = model.predict(img)
    assert prob.shape == img.shape
    # Bottom-right tile is pure background noise: must stay near 0 (0 false positives > 0.5)
    bg_tile = prob[520:, 520:]
    assert float(bg_tile.max()) < 0.05
    assert int((bg_tile > 0.5).sum()) == 0
    # Seam continuity across tile boundary x=512 inside the uniform bright strip
    left_of_seam = float(prob[120:140, 508:512].mean())
    right_of_seam = float(prob[120:140, 512:516].mean())
    assert abs(left_of_seam - right_of_seam) < 0.02


# -- P0-2.2: Fluorescence saturation bit-depth -----------------------------------------------------


def test_fluorescence_saturation_uses_metadata_or_dtype_not_image_max(tmp_path: Path) -> None:
    from vexel.packs.fluo import io

    # Dim 16-bit image with brightest pixel 250 MUST NOT be misclassified as 8-bit (255)
    dim16 = np.full((2, 32, 32), 200, dtype=np.uint16)
    dim16[0, 10, 10] = 250
    f_dim = io.from_array(dim16, ["DAPI", "GFP"])
    assert f_dim.saturation == 65535.0
    assert io.saturation_level(np.dtype("uint16"), 250.0) == 65535.0
    assert io.saturation_level(np.dtype("float32"), 1.0) is None

    # OME-TIFF declaring SignificantBits=12 -> 4095.0 even when image peak is dim
    p12 = tmp_path / "cam12.ome.tif"
    tifffile.imwrite(p12, dim16, ome=True, metadata={"axes": "CYX", "SignificantBits": 12})
    assert io.read(p12).saturation == 4095.0

    # OME-TIFF without SignificantBits -> full uint16 ceiling (65535.0), unless overridden
    p16 = tmp_path / "cam16.ome.tif"
    tifffile.imwrite(p16, dim16, ome=True, metadata={"axes": "CYX"})
    assert io.read(p16).saturation == 65535.0
    assert io.read(p16, bit_depth=12).saturation == 4095.0


# -- P0-2.3: Fluorescence 2D/3D border flags, flat-nucleus 3D N/C, sphericity & 3D QC --------------


def test_fluo_2d_border_flagging_and_summary_exclusion() -> None:
    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo import io
    from vexel.packs.fluo import measure as ms

    # Two cells: #1 fully interior (radius 10 -> ~314 px), #2 cut off on left edge (~40 px)
    h, w = 96, 96
    yy, xx = np.mgrid[:h, :w]
    lab = np.zeros((h, w), np.int32)
    lab[(yy - 48) ** 2 + (xx - 56) ** 2 <= 10**2] = 1
    lab[(yy - 48) ** 2 + (xx - 0) ** 2 <= 6**2] = 2
    ch = np.stack([(lab > 0).astype(np.float32) * 500.0 + 20.0])

    df = ms.measure_cells(ch, lab, ["DAPI"])
    assert bool(df.loc[df.cell == 1, "at_border"].iloc[0]) is False
    assert bool(df.loc[df.cell == 2, "at_border"].iloc[0]) is True

    # End-to-end summary excludes the truncated cell when exclude_border=True
    img = io.from_array(ch, ["DAPI"])
    s = an.Settings(nuclear=0, cytoplasm=None, method="classical", offset_auto=False, offset=0.0, exclude_border=True)
    res = an.run(img, s, adapt_to_image=False)
    assert res.summary.get("at_border", 0) >= 1
    interior_area = float(res.cells.loc[~res.cells["at_border"], "area_px"].median())
    assert res.summary["median_area_px"] == pytest.approx(interior_area)


def test_fluo_3d_border_flags_flat_nucleus_nc_and_saturation_qc() -> None:
    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo import io, seg3d

    # Synthetic anisotropic stack: 10 Z planes, 64x64 XY, ratio = 3.0
    nz, ny, nx = 10, 64, 64
    zz, yy, xx = np.mgrid[:nz, :ny, :nx]
    cells = np.zeros((nz, ny, nx), np.int32)
    nuclei = np.zeros((nz, ny, nx), np.int32)

    # Cell 1: fully interior, flat 3-plane nucleus (z=4,5,6) inside 5-plane cell (z=3..7)
    in_c1 = (zz >= 3) & (zz <= 7) & ((yy - 32) ** 2 + (xx - 32) ** 2 <= 12**2)
    in_n1 = (zz >= 4) & (zz <= 6) & ((yy - 32) ** 2 + (xx - 32) ** 2 <= 6**2)
    cells[in_c1] = 1
    nuclei[in_n1] = 1

    # Cell 2: truncated at z=0 (Z border)
    in_c2 = (zz >= 0) & (zz <= 2) & ((yy - 16) ** 2 + (xx - 16) ** 2 <= 7**2)
    cells[in_c2] = 2

    # Cell 3: truncated at x=0 (XY border)
    in_c3 = (zz >= 4) & (zz <= 6) & ((yy - 50) ** 2 + (xx - 1) ** 2 <= 6**2)
    cells[in_c3] = 3

    # Build 2 channels: DAPI + Marker (true N/C ratio = 3.0 in Cell 1)
    dapi = np.full((nz, ny, nx), 20.0, np.float32)
    dapi[nuclei > 0] = 800.0
    marker = np.full((nz, ny, nx), 20.0, np.float32)
    marker[cells > 0] = 220.0  # cyto above bg = 200
    marker[nuclei == 1] = 620.0  # nuc above bg = 600 -> N/C = 3.0

    df = seg3d.measure_3d(
        np.stack([dapi, marker]),
        cells,
        ["DAPI", "GFP"],
        nuclei=nuclei,
        ratio=3.0,
        pixel_size=0.25,
        z_step=0.75,
        saturation=4095.0,
    )
    row1 = df.loc[df.cell == 1].iloc[0]
    row2 = df.loc[df.cell == 2].iloc[0]
    row3 = df.loc[df.cell == 3].iloc[0]

    # Border flags exact
    assert bool(row1["at_border"]) is False
    assert bool(row2["at_z_border"]) is True and bool(row2["at_xy_border"]) is False
    assert bool(row3["at_xy_border"]) is True and bool(row3["at_z_border"]) is False

    # Flat 3-plane nucleus must NOT erode to NaN and must recover true N/C = 3.0
    assert np.isfinite(row1["GFP_nucleus_mean"]) and np.isfinite(row1["GFP_nc_ratio"])
    assert float(row1["GFP_nc_ratio"]) == pytest.approx(3.0, rel=0.05)

    # Sphericity strictly clamped within [0, 1]
    assert df["sphericity"].dropna().between(0.0, 1.0).all()

    # 3D run_3d populates saturation QC when voxels hit saturation
    sat_stack = np.stack([dapi, marker]).astype(np.uint16)
    sat_stack[1, 4:7, 28:36, 28:36] = 4095
    fimg = io.from_array(sat_stack, ["DAPI", "GFP"], pixel_size=0.25, axes="CZYX", bit_depth=12)
    fimg.z_step = 0.75
    res3d = an.run_3d(
        fimg,
        an.Settings(nuclear=0, cytoplasm=1, method="classical", offset_auto=False, offset=0.0),
        adapt_to_image=False,
    )
    assert len(res3d.qc) == 2
    assert res3d.qc[1].saturated is True
    assert res3d.summary.get("saturated_cells", 0) >= 1


# -- P0-2.4: SEM anisotropic / tilted foreshortening morphology ------------------------------------


def test_sem_tilted_circular_particles_and_holes_recover_true_morphology() -> None:
    from vexel.packs.sem.analysis import AnalysisSpec, run
    from vexel.packs.sem.measure import Scale

    tilt_deg = 45.0
    cos_t = math.cos(math.radians(tilt_deg))
    sx = 2.0e-9  # 2 nm/px
    true_radius_px = 30.0  # physical radius = 60 nm, diameter = 120 nm

    h, w = 256, 256
    yy, xx = np.mgrid[:h, :w]
    # Bright circular particles foreshortened along Y by cos(45 deg)
    img_p = np.full((h, w), 30.0, np.float32)
    for cy, cx in ((80, 80), (80, 176), (176, 128)):
        dist2 = ((xx - cx) / true_radius_px) ** 2 + ((yy - cy) / (true_radius_px * cos_t)) ** 2
        img_p[dist2 <= 1.0] = 220.0

    # Reference 0-deg circular particle to establish discrete-mask circularity baseline
    img_ref = np.full((h, w), 30.0, np.float32)
    img_ref[((xx - 128) / true_radius_px) ** 2 + ((yy - 128) / true_radius_px) ** 2 <= 1.0] = 220.0
    an_ref = run(
        AnalysisSpec(id=0, recipe="particles", params={"feature": "bright", "smooth": 0.5}),
        img_ref,
        Scale(pixel_size=sx, source="manual", confirmed=True, tilt=0.0),
        None,
        None,
    )
    ref_circ = float(an_ref.objects["circularity"].mean())

    scale = Scale(pixel_size=sx, source="manual", confirmed=True, tilt=tilt_deg)
    an_p = run(AnalysisSpec(id=1, recipe="particles", params={"feature": "bright", "smooth": 0.5}), img_p, scale, None, None)
    assert len(an_p.objects) == 3
    assert float(an_p.objects["circularity"].mean()) == pytest.approx(ref_circ, rel=0.02)
    assert float(an_p.objects["aspect_ratio"].mean()) >= 0.96
    true_diam_m = 2 * true_radius_px * sx
    assert float(an_p.objects["eq_diameter"].mean()) == pytest.approx(true_diam_m, rel=0.02)
    assert float(an_p.objects["feret_max"].mean()) == pytest.approx(true_diam_m, rel=0.04)
    assert float(an_p.objects["feret_min"].mean()) == pytest.approx(true_diam_m, rel=0.04)

    # Dark circular contact holes foreshortened along Y by cos(45 deg)
    img_h = 250.0 - img_p
    an_h = run(AnalysisSpec(id=2, recipe="holes", params={"feature": "dark", "smooth": 0.8}), img_h, scale, None, None)
    assert len(an_h.objects) == 3
    assert float(an_h.objects["roundness"].mean()) >= 0.95
    assert float(an_h.objects["diameter"].mean()) == pytest.approx(true_diam_m, rel=0.04)
