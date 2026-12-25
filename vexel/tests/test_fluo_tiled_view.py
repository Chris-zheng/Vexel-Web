"""Huge 2D pictures in 荧光细胞 shown through the shared pyramid viewport (eval H).

The window is driven with a low ``tiled_pixels`` so a small picture takes the tiled path; what it
shows must match the whole-picture path pixel for pixel at full resolution, and the analysis is
never touched by any of it.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtCore import QCoreApplication, QRectF  # noqa: E402
from qtpy.QtGui import QImage  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from vexel.synthetic.fluo import NAMES, cells_image  # noqa: E402


@pytest.fixture(scope="module")
def app():
    QCoreApplication.setOrganizationName("VexelTests")
    yield QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(sys.modules, "keyring", None)


def _window(tiled: bool, img: np.ndarray):
    from vexel.packs.fluo.io import from_array
    from vexel.ui.fluo_window import FluoWindow

    w = FluoWindow()
    w.resize(900, 700)
    w.show()
    if tiled:
        w.view.tiled_pixels = 1000  # every picture here is "huge"
    w.set_image(from_array(img, list(NAMES), pixel_size=0.325))
    return w


def _png(view, path) -> np.ndarray:
    assert view.render_png(str(path))
    q = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    ptr = q.constBits()
    return np.frombuffer(ptr, np.uint8, q.bytesPerLine() * q.height()).reshape(q.height(), q.bytesPerLine())[:, : 3 * q.width()].copy()


# -- shared pieces ---------------------------------------------------------------------------------


def test_from_planes_levels_are_views_with_exact_scales() -> None:
    from vexel.ui.shared.pyramid_canvas import PyramidImageSource

    a = np.arange(3 * 1000 * 1300, dtype=np.float32).reshape(3, 1000, 1300)
    src = PyramidImageSource.from_planes(a, channels=True, min_side=100)
    assert src.base_shape == (1000, 1300) and src.scales[:4] == [1.0, 2.0, 4.0, 8.0]
    assert all(np.shares_memory(lvl, a) for lvl in src._levels)  # nothing copied
    assert np.array_equal(src.read_tile(2, 10, 20, 30, 45), a[:, ::4, ::4][:, 10:20, 30:45])
    assert max(src.level_shapes[-1]) <= 100 < max(src.level_shapes[-2])


def test_label_colours_in_bands_match_the_whole_image(monkeypatch) -> None:
    import vexel.ui.fluo_canvas as fc

    _img, truth = cells_image(160, 18, seed=4)
    lab = np.asarray(truth.cells, np.int32)
    whole = fc.label_colours(lab)
    monkeypatch.setattr(fc, "_BAND", 7)
    assert np.array_equal(fc.label_colours(lab), whole)
    assert fc.label_colours(np.zeros((5, 5), np.int32)) is None


def test_mapped_tiles_with_a_halo_equal_the_whole_overlay() -> None:
    from vexel.ui.fluo_canvas import label_colours, labels_rgba
    from vexel.ui.shared.pyramid_canvas import MappedSource, PyramidImageSource

    rng = np.random.default_rng(0)
    lab = np.kron(rng.integers(0, 9, (20, 24)), np.ones((8, 8), np.int64)).astype(np.int32)
    lut = label_colours(lab)
    whole = labels_rgba(lab, lut)
    src = MappedSource(PyramidImageSource.from_planes(lab, min_side=32), lambda t: labels_rgba(t, lut), halo=1)
    for y0, x0 in ((0, 0), (37, 50), (120, 150)):
        assert np.array_equal(src.read_tile(0, y0, y0 + 40, x0, x0 + 42), whole[y0 : y0 + 40, x0 : x0 + 42])


# -- the window ------------------------------------------------------------------------------------


def test_a_huge_picture_is_tiled_and_looks_the_same_at_full_resolution(app, tmp_path) -> None:
    img, _ = cells_image(256, 14, seed=2)
    plain, tiled = _window(False, img), _window(True, img)
    try:
        assert not plain.view.is_tiled() and tiled.view.is_tiled()
        assert tiled.view.image_item.pixmap().isNull()  # never composited whole
        assert tiled.view.shape == (256, 256) and tiled.view.scene().sceneRect() == QRectF(0, 0, 256, 256)
        assert np.array_equal(_png(plain.view, tmp_path / "a.png"), _png(tiled.view, tmp_path / "b.png"))
        for w in (plain, tiled):  # outlines too
            w.choose_workflow("cells")
            assert w.run(wait=True)
        assert tiled.view.has_outlines() and tiled.view._ovl_ctrls
        assert np.array_equal(_png(plain.view, tmp_path / "c.png"), _png(tiled.view, tmp_path / "d.png"))
        # results are the analysis's own: the same with and without tiles
        a, b = plain.result.segmentation, tiled.result.segmentation
        assert np.array_equal(a.cells, b.cells) and np.array_equal(a.nuclei, b.nuclei)
        # a range change recolours the tiles without colouring the outlines again
        src = tiled.view._ovl_src["cells"]
        tiled.channel_rows[0]["hi"].setValue(tiled.channel_rows[0]["hi"].value() / 2)
        assert tiled.view._ovl_src["cells"] is src and tiled.view.is_tiled()
    finally:
        plain.close()
        tiled.close()


def test_zooming_out_reads_a_coarser_level_and_panning_keeps_the_cache_bounded(app) -> None:
    img, _ = cells_image(256, 14, seed=2)
    big = np.tile(img, (1, 8, 8))  # 2048 x 2048
    w = _window(True, big)
    try:
        v = w.view
        v.fit()
        ctrl = v._pic_ctrls[0]
        assert ctrl.stats.active_level >= 1  # fitted: under one screen pixel per image pixel
        for _ in range(12):
            v.zoom_by(1)
        assert ctrl.stats.active_level == 0
        for k in range(20):
            v.horizontalScrollBar().setValue(k * 90)
            v.verticalScrollBar().setValue(k * 70)
            assert ctrl.stats.cached_tiles <= ctrl.max_tiles
        x = v.mapToScene(v.viewport().rect().center())
        assert 0 <= x.x() <= 2048 and 0 <= x.y() <= 2048
    finally:
        w.close()


def test_curtain_eye_opacity_selection_and_side_by_side_on_tiles(app, tmp_path) -> None:
    img, _ = cells_image(192, 10, seed=5)
    w = _window(True, img)
    plain = _window(False, img)
    try:
        for x in (w, plain):
            x.choose_workflow("cells")
            assert x.run(wait=True)
        v = w.view
        # 卷帘 against another colouring of the same channels: left of the line is the before
        chans = w._shown
        v.set_tiled(chans, [(w._colour(), (0, 0))], before=(chans, w._colour([True, False, False, False])))
        v.set_split(0.25)
        assert v.curtain.active() and v.curtain._clip.rect().width() == 48
        only_dapi = w._colour([True, False, False, False])(chans)
        v.set_layers(outlines=False)
        pic = _png(v, tmp_path / "s2.png").reshape(192, 192, 3)
        assert np.array_equal(pic[:, :40], only_dapi[:, :40]) and not np.array_equal(pic[:, 60:], only_dapi[:, 60:])
        v.set_split(None)
        # the eye and the opacity reach the outline tiles through their layer
        child = v._ovl_ctrls[0][1]._cache
        tile = next(iter(child.values()))
        assert not tile.isVisible()
        v.set_layers(outlines=True)
        v.set_overlay_opacity(0.4)
        assert tile.isVisible() and abs(tile.effectiveOpacity() - 0.4) < 1e-6
        v.set_overlay_opacity(1.0)
        # the picked cell: only its box is drawn
        lab = w.result.segmentation.cells
        v.set_selection(lab == 3)
        ys, xs = np.nonzero(lab == 3)
        pm = v.selection_item.pixmap()
        assert (pm.width(), pm.height()) == (xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
        assert (v.selection_item.pos().x(), v.selection_item.pos().y()) == (xs.min(), ys.min())
        v.set_selection(None)
        # side by side: one picture controller per tile, outlines on every tile, same pixels
        for x in (w, plain):
            x.side_by_side_act.setChecked(True)
        assert len(v._pic_ctrls) == len(v.tile_corners) == 5 and v.shape == plain.view.shape
        assert len([k for k, _c in v._ovl_ctrls if k == "cells"]) == 5
        assert [it.text() for it in v._tile_items if hasattr(it, "text")] == list(NAMES) + ["合并"]
        assert np.array_equal(_png(plain.view, tmp_path / "p.png"), _png(v, tmp_path / "t.png"))
        x0, y0 = v.tile_corners[4]
        assert v.to_tile(y0 + 5, x0 + 7) == (5, 7)
        for x in (w, plain):
            x.side_by_side_act.setChecked(False)
        assert len(v._pic_ctrls) == 1 and v.shape == (192, 192)
    finally:
        w.close()
        plain.close()


def test_export_of_a_tiled_picture_is_capped(app, tmp_path, monkeypatch) -> None:
    import vexel.ui.fluo_canvas as fc

    img, _ = cells_image(256, 14, seed=2)
    w = _window(True, img)
    try:
        monkeypatch.setattr(fc, "EXPORT_MAX_SIDE", 64)
        out = tmp_path / "v.png"
        assert w.view.render_png(str(out)) and QImage(str(out)).width() == 64
        assert w.view.export_reduced == (64, 64) and "64 × 64" in w.view.saved_note("v.png")
        assert w.view._pic_ctrls[0].stats.cached_tiles <= w.view._pic_ctrls[0].max_tiles
    finally:
        w.close()


def test_back_to_a_small_picture_leaves_no_tiles(app) -> None:
    from vexel.packs.fluo.io import from_array

    img, _ = cells_image(128, 6, seed=2)
    w = _window(True, img)
    try:
        w.choose_workflow("cells")
        assert w.run(wait=True)
        w.view.tiled_pixels = 10**9
        w.set_image(from_array(img, list(NAMES), pixel_size=0.325))
        v = w.view
        assert not v.is_tiled() and not v._pic_ctrls and not v._ovl_ctrls
        assert not v.image_item.pixmap().isNull() and not v.image_item.childItems()
    finally:
        w.close()
