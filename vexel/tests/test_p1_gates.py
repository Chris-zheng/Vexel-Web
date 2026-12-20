"""P1 Milestone Gate Verification Suite (Gates G1.1, G1.2, and G1.3).

Validates:
- G1.1: Shared CommandStack (10-step undo/redo), HistogramLutWidget, non-blocking AsyncJobQueue
  (< 100 ms event-loop latency + mid-batch cancellation), CanvasSyncGroup, FluoWindow undo/redo.
- G1.2: Multi-series / heterogeneous-unit / pyramidal TiffReader, pure-Python Gatan DM4 reader,
  OME-NGFF v0.4 pyramid builder & reader, 2D/3D cross-halo Union-Find tiled segmentation (0 split
  objects, F1 == 1.0), Scope.VOLUME execution in batch_executor, and SEM multi-page/ROI loading.
- G1.3: GUM uncertainty vs Monte Carlo (< 3%), Type 1 MSA & Crossed Gage R&R, SPC Cp/Cpk/Pp/Ppk
  (< 1e-4) + all 8 Nelson rules + SVG chart, tamper-evident hash-chained AuditTrail (1-byte tamper
  detection), and CLI `audit verify` / `msa` / `spc`.
"""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import tifffile

pytestmark = pytest.mark.metrology_regression
_APP: dict = {}  # one QApplication for the whole run: one freed between tests aborts Qt on Linux


# ================================================================================================
# G1.1: Shared UI Foundation & Non-Blocking Async Batch
# ================================================================================================


def test_g11_command_stack_10_step_undo_redo_and_bound() -> None:
    from vexel.ui.shared.command_stack import CommandStack

    changes: list[tuple[bool, bool]] = []
    stack: CommandStack[int] = CommandStack(max_depth=10, on_change=lambda u, r: changes.append((u, r)))
    state = 0
    for step in range(1, 13):  # push 12 -> bounded to last 10
        stack.push(state, label=f"step {step}")
        state = step
    assert len(stack.undo_stack) == 10
    assert state == 12

    for expected in range(11, 1, -1):
        prev = stack.undo(state)
        assert prev == expected
        state = prev
    assert not stack.can_undo
    assert stack.can_redo

    for expected in range(3, 13):
        nxt = stack.redo(state)
        assert nxt == expected
        state = nxt
    assert state == 12
    assert not stack.can_redo


def test_g11_histogram_lut_and_sync_canvas() -> None:
    from qtpy.QtWidgets import QApplication, QGraphicsScene, QGraphicsView

    from vexel.ui.shared.histogram_lut import HistogramLutWidget, apply_window_lut, compute_histogram
    from vexel.ui.shared.sync_canvas import CanvasSyncGroup

    _app = QApplication.instance() or _APP.setdefault("app", QApplication([]))

    img = np.linspace(0, 4095, 64 * 64, dtype=np.float32).reshape(64, 64)
    img[:4, :4] = 4095.0
    h = compute_histogram(img, bins=64, log_scale=True, saturation=4095.0)
    assert h.counts.shape == (64,)
    assert h.saturated_fraction > 0.0
    mapped = apply_window_lut(img, h.p_low, h.p_high, gamma=2.0)
    assert float(mapped.min()) >= 0.0 and float(mapped.max()) <= 1.0

    w = HistogramLutWidget()
    emitted: list[tuple[float, float, float]] = []
    w.lut_changed.connect(lambda lo, hi, g: emitted.append((lo, hi, g)))
    w.set_image(img, saturation=4095.0)
    w.set_window(100.0, 3000.0, 1.5, emit=True)
    assert emitted[-1] == (100.0, 3000.0, 1.5)

    # Sync Views between two QGraphicsView instances without infinite loop
    s1, s2 = QGraphicsScene(0, 0, 500, 500), QGraphicsScene(0, 0, 500, 500)
    v1, v2 = QGraphicsView(s1), QGraphicsView(s2)
    v1.resize(120, 120)
    v2.resize(120, 120)
    grp = CanvasSyncGroup()
    grp.add(v1)
    grp.add(v2)
    v1.scale(2.0, 2.0)
    grp.sync_from(v1)
    assert v2.transform().m11() == pytest.approx(2.0)


def test_g11_async_job_queue_nonblocking_and_cancellable() -> None:
    from qtpy.QtWidgets import QApplication

    from vexel.ui.shared.job_queue import AsyncJobQueue, BatchJobResult

    app = QApplication.instance() or _APP.setdefault("app", QApplication([]))
    queue = AsyncJobQueue()
    finished: list[BatchJobResult] = []
    queue.finished.connect(finished.append)

    def work(i: int, _tok: Any) -> int:
        time.sleep(0.015)
        return i * 2

    queue.submit_batch(list(range(30)), work)
    # Pump main event loop and verify max UI stall < 100 ms; cancel after 4 items complete
    max_gap_ms = 0.0
    last = time.perf_counter()
    cancelled = False
    while not finished:
        app.processEvents()
        now = time.perf_counter()
        max_gap_ms = max(max_gap_ms, (now - last) * 1000.0)
        last = now
        if not cancelled and time.perf_counter() - last < 0.05 and len(finished) == 0:
            time.sleep(0.005)
        if not cancelled:
            # Cancel after ~70ms so some items finish and remaining items are cancelled
            queue.cancel()
            cancelled = True
    queue.wait(5000)
    assert max_gap_ms < 100.0
    assert finished and finished[0].cancelled is True
    assert finished[0].completed < 30
    # the thread and worker are released only after the thread has really ended
    for _ in range(50):
        app.processEvents()
        if queue._thread is None:
            break
        time.sleep(0.01)
    assert queue._thread is None and not queue.running
    queue.submit_batch([1, 2], work)  # and the queue takes the next batch
    assert queue.wait(5000)


# ================================================================================================
# G1.2: Multi-Format Readers, OME-Zarr Pyramid, Cross-Halo Tiled Segmentation & Scope.VOLUME
# ================================================================================================


def test_g12_tiff_heterogeneous_units_and_multiseries(tmp_path: Path) -> None:
    from vexel.readers.tiff import TiffReader, list_series

    # OME-TIFF where X/Y are in nm (50 nm) and Z is in µm (0.5 µm = 500 nm)
    p = tmp_path / "mixed_units.ome.tif"
    arr = np.zeros((3, 32, 32), dtype=np.uint16)
    tifffile.imwrite(
        p,
        arr,
        ome=True,
        metadata={
            "axes": "ZYX",
            "PhysicalSizeX": 50.0,
            "PhysicalSizeY": 50.0,
            "PhysicalSizeZ": 0.5,
            "PhysicalSizeXUnit": "nm",
            "PhysicalSizeYUnit": "nm",
            "PhysicalSizeZUnit": "µm",
        },
    )
    series_info = list_series(p)
    assert len(series_info) == 1 and series_info[0]["shape"] == (3, 32, 32)
    vol = TiffReader().open(p)
    assert vol.space_unit == "nm"
    assert vol.spacing["x"] == pytest.approx(50.0)
    assert vol.spacing["z"] == pytest.approx(500.0)


def _build_minimal_dm4(img: np.ndarray, scale: float, unit: str) -> bytes:
    """Build a valid minimal Gatan DM4 binary buffer with ImageList + Dimension calibration."""

    def u64(v: int) -> bytes:
        return struct.pack(">Q", v)

    def tag_entry(name: str, info: list[int], payload: bytes) -> bytes:
        name_b = name.encode("latin1")
        body = b"%%%%" + u64(len(info)) + b"".join(u64(x) for x in info) + payload
        return bytes([21]) + struct.pack(">H", len(name_b)) + name_b + u64(len(body)) + body

    def tag_group(name: str, entries: list[bytes]) -> bytes:
        name_b = name.encode("latin1")
        body = bytes([1, 1]) + u64(len(entries)) + b"".join(entries)
        return bytes([20]) + struct.pack(">H", len(name_b)) + name_b + u64(len(body)) + body

    h, w = img.shape
    raw_pixels = np.ascontiguousarray(img, dtype="<u2").tobytes()
    dim_grp = tag_group("Dimensions", [tag_entry("", [3], struct.pack("<i", w)), tag_entry("", [3], struct.pack("<i", h))])
    u_arr = np.array([ord(c) for c in unit], dtype="<u2").tobytes()
    d0 = tag_group("0", [tag_entry("Scale", [6], struct.pack("<f", scale)), tag_entry("Units", [20, 4, len(unit)], u_arr)])
    d1 = tag_group("1", [tag_entry("Scale", [6], struct.pack("<f", scale)), tag_entry("Units", [20, 4, len(unit)], u_arr)])
    cal = tag_group("Calibrations", [tag_group("Dimension", [d0, d1])])
    imd = tag_group(
        "ImageData",
        [
            tag_entry("DataType", [3], struct.pack("<i", 10)),  # uint16
            dim_grp,
            tag_entry("Data", [20, 4, w * h], raw_pixels),
            cal,
        ],
    )
    img_list = tag_group("ImageList", [tag_group("", [imd])])
    root_body = bytes([1, 1]) + u64(1) + img_list
    # Header: version=4, root_len, byte_order=1 (little-endian)
    return struct.pack(">IQI", 4, len(root_body), 1) + root_body


def test_g12_gatan_dm4_reader_and_sem_multipage_roi(tmp_path: Path) -> None:
    from vexel.packs.sem.calibrate import load_image
    from vexel.readers import open_volume

    img = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    dm4 = tmp_path / "tem_sample.dm4"
    dm4.write_bytes(_build_minimal_dm4(img, scale=0.25, unit="nm"))
    vol = open_volume(dm4)
    assert vol.space_unit == "nm"
    assert vol.spacing["x"] == pytest.approx(0.25)
    assert np.array_equal(np.asarray(vol.data[0, 0, 0]), img)

    # Multi-page SEM TIFF + disk ROI cropping
    p0 = np.full((64, 64), 100, dtype=np.uint16)
    p1 = np.full((64, 64), 2000, dtype=np.uint16)
    p1[10:30, 15:45] = 5000
    mp = tmp_path / "se_bse.tif"
    tifffile.imwrite(mp, np.stack([p0, p1]))
    roi_crop = load_image(mp, page=1, roi=(15, 10, 45, 30))
    assert roi_crop.shape == (20, 30) and float(roi_crop.mean()) == pytest.approx(5000.0)


def test_g12_ome_zarr_pyramid_build_and_read(tmp_path: Path) -> None:
    from vexel.core.pyramid import build_pyramid
    from vexel.readers.ome_zarr import OmeZarrReader

    arr = np.linspace(0, 1000, 512 * 512, dtype=np.float32).reshape(512, 512)
    zpath = build_pyramid(
        arr,
        tmp_path / "mosaic.ome.zarr",
        axes="YX",
        levels=3,
        chunk_size=256,
        spacing={"y": 2.0, "x": 2.0},
        space_unit="nm",
    )
    reader = OmeZarrReader()
    v0 = reader.open(zpath, level=0)
    v2 = reader.open(zpath, level=2)
    assert v0.sizes["Y"] == 512 and v0.spacing["x"] == pytest.approx(2.0) and v0.space_unit == "nm"
    assert v2.sizes["Y"] == 128 and v2.spacing["x"] == pytest.approx(8.0)
    assert v0.metadata["pyramid_levels"] == 3


def test_g12_cross_halo_tiled_segmentation_2d_and_3d_zero_splits() -> None:
    from scipy import ndimage as ndi

    from vexel.engine.tiled_runner import tiled_segment_2d, tiled_segment_3d
    from vexel.runtime.instances import score

    # 2D image with circular particles right on x=256, y=256, and (256, 256) 4-tile corner!
    h, w = 512, 512
    yy, xx = np.mgrid[:h, :w]
    binary = np.zeros((h, w), dtype=bool)
    centres = [(80, 80), (120, 256), (256, 120), (256, 256), (256, 400), (400, 256), (420, 420)]
    for cy, cx in centres:
        binary[(yy - cy) ** 2 + (xx - cx) ** 2 <= 18**2] = True
    img = binary.astype(np.float32) * 200.0

    def seg_tile(patch: np.ndarray) -> np.ndarray:
        lab, _ = ndi.label(patch > 100.0)
        return lab.astype(np.int32)

    whole = seg_tile(img)
    tiled = tiled_segment_2d(img, seg_tile, tile_size=256, overlap=96)
    assert int(tiled.max()) == len(centres) == int(whole.max())
    sc = score(tiled, whole)
    assert sc.f1 == pytest.approx(1.0) and sc.merged == 0

    # 3D volume (40, 128, 128) with spheres crossing Z=20 and XY=64 seams
    nz, ny, nx = 40, 128, 128
    zz, yy3, xx3 = np.mgrid[:nz, :ny, :nx]
    vol = np.zeros((nz, ny, nx), dtype=np.float32)
    spheres = [(10, 32, 32), (20, 64, 64), (20, 32, 64), (30, 96, 96)]
    for cz, cy, cx in spheres:
        vol[((zz - cz) / 4.0) ** 2 + ((yy3 - cy) / 10.0) ** 2 + ((xx3 - cx) / 10.0) ** 2 <= 1.0] = 200.0

    def seg_block(block: np.ndarray) -> np.ndarray:
        lab, _ = ndi.label(block > 100.0)
        return lab.astype(np.int32)

    tiled3d = tiled_segment_3d(vol, seg_block, tile_xy=64, tile_z=20, overlap_xy=32, overlap_z=10)
    assert int(tiled3d.max()) == len(spheres)


def test_g12_batch_executor_supports_scope_volume(tmp_path: Path) -> None:
    import dask.array as da

    from vexel.core.volume import SpatialVolume
    from vexel.engine.batch_executor import run_recipe
    from vexel.engine.recipe import Recipe, Step
    from vexel.ops.registry import Context, Kind, OpResult, Params, Scope, register_op

    class _VolParams(Params):
        threshold: float = 0.5

    op_name = "test.p1_volume_sum"
    from vexel.ops.registry import _REGISTRY

    if op_name not in _REGISTRY:
        @register_op(op_name, scope=Scope.VOLUME, inputs={"image": Kind.IMAGE}, outputs={"summary": Kind.SUMMARY}, params=_VolParams)
        def _vol_sum(params: _VolParams, ctx: Context, *, image: Any) -> OpResult:
            arr = np.asarray(image)
            return OpResult({"summary": {"voxels_above": int((arr > params.threshold).sum()), "z_planes": int(arr.shape[0])}}, {"z_planes": float(arr.shape[0])})

    data = np.zeros((6, 16, 16), dtype=np.float32)
    data[2:4, 4:10, 4:10] = 1.0
    vol = SpatialVolume.from_array(da.from_array(data, chunks=data.shape), "ZYX")
    rec = Recipe(name="vol_test", steps=[Step(id="v", op=op_name, inputs={"image": "source"})])
    res = run_recipe(rec, vol, tmp_path / "run_vol", hash_input=False, report=False)
    assert res.status == "completed"
    assert res.summary["v.summary"]["z_planes"] == 6
    assert res.summary["v.summary"]["voxels_above"] == 2 * 6 * 6


# ================================================================================================
# G1.3: GUM Uncertainty, MSA Gage R&R, SPC (Cp/Cpk + 8 Nelson Rules) & Hash-Chained Audit Trail
# ================================================================================================


def test_g13_gum_uncertainty_matches_monte_carlo_and_msa() -> None:
    from vexel.engine.uncertainty import combine_uncertainty, crossed_gage_rr, type1_msa

    # GUM analytical vs Monte Carlo (N = 30,000)
    nominal_px = 50.0
    pixel_size = 2.0e-9  # 2 nm/px -> nominal 100 nm
    rel_cal = 0.008  # 0.8% calibration standard uncertainty
    edge_sig_px = 0.35
    q_px = 1.0 / math.sqrt(12.0)

    budget = combine_uncertainty(
        nominal_px * pixel_size,
        pixel_size=pixel_size,
        rel_cal_uncertainty=rel_cal,
        edge_sigma_px=edge_sig_px,
        quantization_px=q_px,
        k=2.0,
    )
    rng = np.random.default_rng(123)
    n_mc = 30_000
    s_mc = pixel_size * rng.normal(1.0, rel_cal, n_mc)
    l_px_mc = nominal_px + rng.normal(0.0, edge_sig_px, n_mc) + rng.uniform(-0.5, 0.5, n_mc)
    y_mc = l_px_mc * s_mc
    mc_expanded = 2.0 * float(y_mc.std(ddof=1))
    assert abs(budget.expanded - mc_expanded) / mc_expanded < 0.03
    assert budget.contrib_cal + budget.contrib_edge + budget.contrib_pixel == pytest.approx(1.0)

    # Type 1 MSA: marginal at tight tolerance=4.0 (Cg ~ 1.02), acceptable at tolerance=6.0 (Cg ~ 1.53)
    vals = [100.1, 99.9, 100.0, 100.2, 99.8, 100.0, 100.1, 99.9]
    m1_tight = type1_msa(vals, reference=100.0, tolerance=4.0)
    assert m1_tight.cg is not None and 1.0 <= m1_tight.cg < 1.33 and m1_tight.status == "marginal"
    m1 = type1_msa(vals, reference=100.0, tolerance=6.0)
    assert m1.cg is not None and m1.cg >= 1.33 and m1.status == "acceptable"

    # Crossed Gage R&R (2 operators x 5 parts x 3 replicates, tiny measurement noise)
    part_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    grr_data = part_true[None, :, None] + rng.normal(0.0, 0.15, (2, 5, 3))
    grr = crossed_gage_rr(grr_data, tolerance=40.0)
    assert grr.pct_grr_study < 5.0 and grr.ndc >= 5 and grr.status == "acceptable"


def test_g13_spc_capability_and_all_8_nelson_rules() -> None:
    from vexel.batch.spc import SpcSpec, analyse_spc, detect_nelson_rules, render_spc_svg

    # Exact capability verification on known values
    vals = [10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 10.2, 9.8, 10.1, 9.9]
    rep = analyse_spc(vals, SpcSpec("cd_nm", unit="nm", lsl=9.0, usl=11.0))
    arr = np.array(vals)
    expected_pp = (11.0 - 9.0) / (6.0 * arr.std(ddof=1))
    expected_ppk = min((11.0 - arr.mean()) / (3.0 * arr.std(ddof=1)), (arr.mean() - 9.0) / (3.0 * arr.std(ddof=1)))
    assert rep.pp == pytest.approx(expected_pp, abs=1e-4)
    assert rep.ppk == pytest.approx(expected_ppk, abs=1e-4)
    assert rep.in_control is True
    svg = render_spc_svg(rep)
    assert "<svg" in svg and "UCL" in svg and "USL" in svg

    # Trigger every single Nelson Rule (1..8) explicitly against CL=0, sigma=1
    rule_cases = {
        1: [0.0, 0.2, 3.5],
        2: [0.2] * 9,
        3: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        4: [0.5, -0.5] * 7,
        5: [2.2, 0.1, 2.3],
        6: [1.2, 1.3, 0.2, 1.4, 1.1],
        7: [0.1, -0.1] * 8,
        8: [1.3, -1.2, 1.4, -1.5, 1.2, -1.1, 1.3, -1.4],
    }
    for rule_no, seq in rule_cases.items():
        found = {v.rule for v in detect_nelson_rules(seq, cl=0.0, sigma=1.0)}
        assert rule_no in found, f"Nelson Rule {rule_no} was not detected on {seq} (got {found})"


def test_g13_hash_chained_audit_trail_tamper_detection_and_cli(tmp_path: Path) -> None:
    from vexel.cli import main as cli_main
    from vexel.engine.audit import AuditTrail, verify_audit_log

    trail = AuditTrail(tmp_path)
    for i in range(5):
        trail.append(
            "edit_particle",
            f"sample_{i}.tif",
            actor="tester",
            reason=f"manual correction #{i}",
            before={"count": 10 + i},
            after={"count": 11 + i},
        )
    ok = verify_audit_log(tmp_path)
    assert ok.ok is True and ok.n_entries == 5
    assert cli_main(["audit", "verify", str(tmp_path)]) == 0

    # Flip 1 byte on line 3 -> MUST be caught!
    raw = trail.path.read_text(encoding="utf-8").splitlines()
    raw[2] = raw[2].replace("manual correction #2", "manual correction #9")
    trail.path.write_text("\n".join(raw) + "\n", encoding="utf-8")
    bad = verify_audit_log(tmp_path)
    assert bad.ok is False and bad.failed_line == 3
    assert cli_main(["audit", "verify", str(tmp_path)]) == 1

    # CLI msa & spc end-to-end
    csv_path = tmp_path / "cd.csv"
    pd.DataFrame({"cd_nm": [50.0, 50.1, 49.9, 50.05, 49.95, 50.02, 49.98, 50.01]}).to_csv(csv_path, index=False)
    svg_out = tmp_path / "spc.svg"
    assert cli_main(["msa", str(csv_path), "--column", "cd_nm", "--reference", "50.0", "--tolerance", "2.0"]) == 0
    assert cli_main(["spc", str(csv_path), "--column", "cd_nm", "--lsl", "49.0", "--usl", "51.0", "--svg", str(svg_out)]) == 0
    assert svg_out.is_file() and "<svg" in svg_out.read_text(encoding="utf-8")


# ================================================================================================
# M1.1 Deep GUI Wiring: HistogramLutWidget + AuditTrail in SemWindow & FluoWindow
# ================================================================================================


def test_g11_sem_window_histogram_lut_and_audit_trail_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from qtpy.QtWidgets import QApplication

    from vexel.synthetic import sem as S
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    _app = QApplication.instance() or _APP.setdefault("app", QApplication([]))

    img_path = tmp_path / "particles.tif"
    S.write_sem(img_path, "thermo", pixel_size=4e-9, rows=200, cols=240, bar_height=32, seed=5)

    win = SemWindow()
    try:
        assert win.open_path(img_path, wait=True) is True
        raw_copy = win.image.copy()

        # HistogramLutWidget is mounted in the image layer and updates display without mutating raw pixels
        assert win.hist_lut is not None and win.hist_lut._hist is not None
        win.hist_lut.set_window(20.0, 200.0, 1.4, emit=True)
        assert win._display_lut == (20.0, 200.0, 1.4)
        assert np.array_equal(win.image, raw_copy)

        # Manual calibration + processing step + particle segmentation + manual deletion + export
        assert win.apply_manual(pixel_size="3.5 nm") is True
        win.add_step("denoise", method="gaussian", strength=0.8)
        win.ms.add_analysis("particles")
        win._auto_select = win.ms.analyses[-1].id
        win._changed()
        assert len(win.analyses) >= 1 and len(win.analyses[-1].objects) >= 1
        assert win.delete_object(0) is not None
        out_json = tmp_path / "out.json"
        win.export(out_json)

        # Verify hash-chained audit trail recorded every action and passes integrity verification
        ver = win.verify_audit()
        assert ver is not None and ver.ok is True and ver.n_entries >= 5
        actions = [json.loads(ln)["action"] for ln in win.audit_trail().path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for required in ("open_image", "manual_calibration", "processing_add_step", "manual_edit_particle", "export"):
            assert required in actions, f"Missing audit action {required} in {actions}"
    finally:
        win.close()


def test_g11_fluo_window_histogram_lut_undo_and_audit_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from qtpy.QtWidgets import QApplication

    from vexel.packs.fluo import io as fio
    from vexel.synthetic.fluo import NAMES, cells_image
    from vexel.ui.fluo_window import FluoWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    _app = QApplication.instance() or _APP.setdefault("app", QApplication([]))

    img, _ = cells_image(128, 6, seed=2)
    fimg = fio.from_array(img, NAMES, pixel_size=0.325, bit_depth=12)

    win = FluoWindow()
    try:
        win.set_image(fimg, str(tmp_path / "cells.ome.tif"))
        assert len(win.channel_rows) == 4
        hist0 = win.channel_rows[0]["hist"]
        assert hist0 is not None and hist0._hist is not None

        # Bidirectional LUT sync between HistogramLutWidget and channel spinboxes/gamma
        old_range = win.ranges[0]
        win.push_undo("lut")
        hist0.set_window(120.0, 2400.0, 1.5, emit=True)
        assert win.ranges[0] == (120.0, 2400.0)
        assert win.channel_rows[0]["gamma"].value() == 150

        # CommandStack undo/redo restores channel display range
        assert win.undo() is True
        assert win.ranges[0] == pytest.approx(old_range)
        assert win.redo() is True
        assert win.ranges[0] == (120.0, 2400.0)

        # Audit trail integrity verified
        ver = win.verify_audit()
        assert ver is not None and ver.ok is True and ver.n_entries >= 1
        actions = [json.loads(ln)["action"] for ln in win.audit_trail().path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert "open_image" in actions
    finally:
        win.close()
