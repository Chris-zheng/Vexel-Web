"""P2 M2.1 acceptance gates (G2.1): sem_window slimming, 256 MP pyramid canvas, Fluo T/Scene & mask edit, live theme."""

from __future__ import annotations

import time
from pathlib import Path

import dask.array as da
import numpy as np
import pytest

pytestmark = pytest.mark.metrology_regression
_APP: dict = {}  # one QApplication for the whole run: one freed between tests aborts Qt on Linux


def test_g21_sem_window_slimming_under_1500_lines() -> None:
    sem_win = Path(__file__).resolve().parents[1] / "src" / "vexel" / "ui" / "sem_window.py"
    n_lines = len(sem_win.read_text(encoding="utf-8").splitlines())
    assert n_lines < 1500, f"sem_window.py has {n_lines} lines; expected < 1500"


def test_g21_256mp_pyramid_viewport_lru_and_roi_crop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qtpy.QtCore import QRectF
    from qtpy.QtWidgets import QApplication

    from vexel.ui.sem_window import SemWindow
    from vexel.ui.shared.pyramid_canvas import PyramidImageSource, run_tiled_pyramid_segmentation

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    _app = QApplication.instance() or _APP.setdefault("app", QApplication([]))

    # 16384 x 16384 = 268.4 MP lazy Dask array (zero eager full allocation)
    t0 = time.perf_counter()
    big = da.zeros((16384, 16384), chunks=(512, 512), dtype=np.uint8)
    src = PyramidImageSource.from_array(big, min_side=512, chunk_size=512)
    assert src.base_shape == (16384, 16384)
    assert src.n_levels >= 5

    win = SemWindow()
    ctrl = win.open_pyramid(src, tile_size=512, max_tiles=16)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"256 MP pyramid open took {elapsed:.2f}s (expected < 3.0s)"
    assert win.session_state().pyramid_active is True
    assert win.session_state().pyramid_levels == src.n_levels

    # 20 zoom & pan viewport updates: LRU cache must stay bounded <= max_tiles
    scales = [0.05, 0.12, 0.25, 0.5, 1.0]
    for step in range(20):
        sc = scales[step % len(scales)]
        x = (step * 400) % 12000
        y = (step * 350) % 12000
        stats = ctrl.update_viewport(QRectF(x, y, 800 / sc, 600 / sc), view_scale=sc)
        assert stats.cached_tiles <= 16
        assert stats.active_level == src.choose_level(sc)

    # Exact level-0 ROI crop without materializing full 256 MP image
    roi = win.extract_pyramid_roi(100, 356, 200, 456)
    assert roi.shape == (256, 256)
    assert roi.dtype == np.uint8

    # Out-of-core tiled segmentation on smaller synthetic pyramid with progress callback
    small = np.zeros((320, 320), dtype=np.uint8)
    small[40:90, 40:90] = 200
    small[140:190, 140:190] = 200
    small_src = PyramidImageSource.from_array(small, min_side=128, chunk_size=128)
    ticks: list[tuple[int, int]] = []
    from skimage.measure import label as cc_label

    seg = run_tiled_pyramid_segmentation(
        small_src,
        lambda t: cc_label(t > 100),
        tile_size=160,
        halo=32,
        progress_cb=lambda d, tot: ticks.append((d, tot)),
    )
    assert int(seg.max()) == 2
    assert len(ticks) >= 1 and ticks[-1][0] == ticks[-1][1]
    win.close()


def test_g21_fluo_t_scene_mask_editing_undo_audit_and_sync_canvas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qtpy.QtCore import QPointF
    from qtpy.QtWidgets import QApplication

    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo.io import from_array
    from vexel.ui.fluo_window import FluoWindow
    from vexel.ui.sem_window import SemWindow
    from vexel.synthetic import sem as S

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    _app = QApplication.instance() or _APP.setdefault("app", QApplication([]))

    # Synthetic 2-channel 2D image with multi-T and multi-scene metadata
    rng = np.random.default_rng(7)
    arr = rng.integers(5, 25, size=(2, 128, 128), dtype=np.uint16)
    yy, xx = np.ogrid[:128, :128]
    for cy, cx in ((36, 36), (36, 90), (92, 64)):
        arr[0][(yy - cy) ** 2 + (xx - cx) ** 2 <= 10**2] = 600
        arr[1][(yy - cy) ** 2 + (xx - cx) ** 2 <= 14**2] = 450
    img = from_array(arr, ["DAPI", "GFP"], pixel_size=0.325)
    img.n_timepoints = 5
    img.scenes = ["FOV_A", "FOV_B"]

    w = FluoWindow()
    w.set_image(img, str(tmp_path / "live_stack.ome.tif"))
    assert w.ts_bar.isHidden() is False
    assert w.t_slider.maximum() == 4
    assert w.scene_combo.count() == 2

    # Run analysis and perform 10-step manual mask edits (paint, merge, split, erase, delete) + Undo/Redo
    res = an.run(img, an.Settings(nuclear=0, cytoplasm=1, method="classical"))
    w._done(res)
    orig_labels = w.result.segmentation.cells.copy()
    orig_count = w.result.summary["cells"]
    assert orig_count >= 2

    new_id = w.edit_mask_paint(slice(4, 16), slice(4, 16))
    assert new_id > int(orig_labels.max())
    assert w.result.summary["cells"] == orig_count + 1

    w.edit_mask_erase(slice(4, 10), slice(4, 10))
    merged = w.edit_mask_merge([1, new_id])
    assert merged == 1
    assert not np.any(w.result.segmentation.cells == new_id)

    split_mask = np.zeros_like(orig_labels, dtype=bool)
    split_mask[:20, :20] = True
    split_id = w.edit_mask_split(1, split_mask)
    assert np.any(w.result.segmentation.cells == split_id)

    w.edit_mask_delete(split_id)
    assert not np.any(w.result.segmentation.cells == split_id)

    # Full 5-step Undo back to exact original mask, then Redo forward
    for _ in range(5):
        assert w.undo() is True
    assert np.array_equal(w.result.segmentation.cells, orig_labels)
    for _ in range(5):
        assert w.redo() is True
    assert not np.any(w.result.segmentation.cells == split_id)

    # Audit trail must contain manual_edit_cell entries and pass hash verification
    v = w.verify_audit()
    assert v is not None and v.ok and v.n_entries >= 7

    # Multi-channel SyncCanvasGroup dialog
    dlg = w.open_sync_channels_view()
    assert dlg is not None and len(dlg._views) == 2
    v0, v1 = dlg._views
    v0.scale(2.5, 2.5)
    dlg._sync_group.sync_from(v0)
    assert abs(v1.transform().m11() - v0.transform().m11()) < 1e-6
    dlg.close()
    w.close()

    # SEM side-by-side sync compare
    sem_path = tmp_path / "sem.tif"
    S.write_sem(sem_path, "thermo", pixel_size=4e-9, rows=160, cols=180, bar_height=24, seed=2)
    sw = SemWindow()
    sw._sync = True
    sw.open_path(sem_path)
    sdlg = sw.open_sync_compare()
    assert sdlg is not None
    r0, r1 = sdlg._views
    r0.scale(1.8, 1.8)
    sdlg._sync_group.sync_from(r0)
    assert abs(r1.transform().m11() - r0.transform().m11()) < 1e-6
    sdlg.close()
    sw.close()


def test_g21_live_theme_hot_switch_without_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qtpy.QtWidgets import QApplication

    from vexel.ui import theme

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_THEME", raising=False)
    app = QApplication.instance() or _APP.setdefault("app", QApplication([]))

    c_light = theme.apply_live("light", app)
    assert c_light["bg"] == theme.LIGHT["bg"]
    assert theme.choice() == "light"
    assert theme.LIGHT["bg"] in app.styleSheet()

    c_dark = theme.apply_live("dark", app)
    assert c_dark["bg"] == theme.DARK["bg"]
    assert theme.choice() == "dark"
    assert theme.DARK["bg"] in app.styleSheet()
