"""Large images (docs/eval_large_image_loading.md): one-allocation time-point reads, stacks too big
to keep projected plane by plane, the 3D view's binning, and the fluo window's T and Z sliders
(byte-bounded frame cache, drags that read where the handle rests, the next frame read ahead)."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
import tifffile

from vexel.packs.fluo import io
from vexel.readers import open_volume

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_RNG = np.random.default_rng(1)
LAYOUTS = {
    "ome_tczyx": (_RNG.integers(0, 4000, (3, 2, 4, 32, 40), dtype=np.uint16), {"ome": True, "metadata": {"axes": "TCZYX"}}),
    "ome_czyx_tiled_zlib": (_RNG.integers(0, 4000, (2, 5, 64, 48), dtype=np.uint16),
                            {"ome": True, "metadata": {"axes": "CZYX"}, "tile": (16, 16), "compression": "zlib"}),
    "imagej_tzcyx": (_RNG.integers(0, 255, (2, 3, 2, 20, 24), dtype=np.uint8), {"imagej": True, "metadata": {"axes": "TZCYX"}}),
    "plain_pages": (_RNG.integers(0, 4000, (7, 20, 24), dtype=np.uint16), {}),
    "rgb": (_RNG.integers(0, 255, (20, 24, 3), dtype=np.uint8), {"photometric": "rgb"}),
    "yx": (_RNG.integers(0, 255, (20, 24), dtype=np.uint8), {}),
    "ome_zyx": (_RNG.integers(0, 255, (6, 20, 24), dtype=np.uint8), {"ome": True, "metadata": {"axes": "ZYX"}}),
}


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_read_timepoint_matches_the_lazy_data(tmp_path, name):
    data, kw = LAYOUTS[name]
    path = tmp_path / f"{name}.tif"
    tifffile.imwrite(path, data, **kw)
    vol = open_volume(path)
    try:
        assert vol._fast_read is not None  # every common layout takes tifffile's page path
        for t in range(vol.sizes["T"]):
            want = np.asarray(vol.data[t])
            got = vol.read_timepoint(t)
            assert got.shape == want.shape and got.dtype == want.dtype and np.array_equal(got, want)
            if vol.sizes["Z"] > 2:
                assert np.array_equal(vol.read_timepoint(t, slice(1, 3)), np.asarray(vol.data[t, :, 1:3]))
        vol._fast_read = None  # the generic path (any reader): the same values
        assert np.array_equal(vol.read_timepoint(0), np.asarray(vol.data[0]))
    finally:
        vol.close()
    assert vol._fast_read is None and not vol._closers


def test_close_releases_the_tiff_after_a_fast_read(tmp_path):
    path = tmp_path / "s.ome.tif"
    tifffile.imwrite(path, LAYOUTS["ome_tczyx"][0], ome=True, metadata={"axes": "TCZYX"})
    img = io.read(path, timepoint=2)
    assert img.timepoint == 2 and img.stack is not None and img.stack.shape == (2, 4, 32, 40)
    assert np.array_equal(img.stack, LAYOUTS["ome_tczyx"][0][2])
    os.replace(path, tmp_path / "moved.ome.tif")  # nothing keeps it open (on Windows an open file cannot be moved)


@pytest.mark.parametrize("how", ["max", "mean", "4"])
def test_a_stack_too_big_to_keep_is_projected_plane_by_plane(tmp_path, monkeypatch, how):
    """Above STACK_LIMIT the stack is read a few planes at a time: the same image as projecting
    the whole stack read at once, without holding it."""
    data = _RNG.integers(0, 4000, (2, 3, 9, 40, 30), dtype=np.uint16)
    path = tmp_path / "s.ome.tif"
    tifffile.imwrite(path, data, ome=True, metadata={"axes": "TCZYX", "PhysicalSizeX": 0.2, "PhysicalSizeZ": 0.5})
    monkeypatch.setattr(io, "STACK_LIMIT", 1000)
    whole = io._finish(data[1], [], None, "", how, [], {})  # what reading it all and then dropping it gave
    reads: list[int] = []
    from vexel.core.volume import SpatialVolume

    real = SpatialVolume.read_timepoint
    monkeypatch.setattr(SpatialVolume, "read_timepoint", lambda self, t=0, z=None: reads.append(1) or real(self, t, z))
    monkeypatch.setattr(io, "_STREAM_CHUNK", 3 * 40 * 30 * 2 * 2)  # two planes at a time
    img = io.read(path, projection=how, timepoint=1)
    assert np.array_equal(img.channels, whole.channels) and img.channels.dtype == np.float32
    assert (img.z_planes, img.projection, img.stack) == (whole.z_planes, whole.projection, None)
    assert img.meta["stack_dropped"] == whole.meta["stack_dropped"] and img.saturation == whole.saturation
    assert len(reads) == (1 if how == "4" else 5)


def test_3d_view_bins_whole_pixels():
    from vexel.packs.fluo.volume import prepare

    st = np.zeros((2, 6, 40, 40), np.uint16)
    st[0, :, :20, :20] = 1000  # a quarter bright: block means stay exact
    vol = prepare(st, max_side=10)  # 4 x 4 pixels a voxel, z 6 -> 2 (1.5 planes a voxel... fitted)
    assert vol.data.shape == (2, 2, 10, 10) and vol.scale == 4
    assert np.allclose(vol.data[0, :, :5, :5], 1000) and np.allclose(vol.data[0, :, 5:, 5:], 0) and not vol.data[1].any()
    odd = prepare(np.ones((1, 3, 45, 31), np.float32), max_side=10)  # not a multiple: binned, then fitted
    assert odd.data.shape[2:] == (10, round(31 / 4.5)) and np.allclose(odd.data, 1)


# -- the fluo window ------------------------------------------------------------------------------

pytest.importorskip("qtpy")


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import QCoreApplication
    from qtpy.QtWidgets import QApplication

    QCoreApplication.setOrganizationName("VexelTests")
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def series(app, tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(sys.modules, "keyring", None)
    from vexel.ui.fluo_window import FluoWindow

    data = np.stack([np.roll(_RNG.integers(100, 3000, (2, 5, 48, 64), dtype=np.uint16), 3 * t, axis=-1) for t in range(6)])
    path = tmp_path / "series.ome.tif"
    tifffile.imwrite(path, data, ome=True, metadata={"axes": "TCZYX"})
    w = FluoWindow()
    w.show()
    assert w.open_path(path, offer=False)
    yield w, data
    w.close()


def test_frame_cache_is_bounded_by_bytes(series, monkeypatch):
    from vexel.ui.fluo import zstack_controller as zc

    w, _data = series
    per_frame = zc._image_bytes(w.img)
    monkeypatch.setattr(zc, "T_CACHE_BYTES", int(per_frame * 2.5))
    for t in range(1, 6):
        w.t_slider.setValue(t)
    assert len(w._t_cache) == 2 and [k[2] for k in w._t_cache] == [4, 5]  # the newest that fit
    assert w.img.timepoint == 5


def test_dragging_the_t_slider_reads_where_it_rests(series, app):
    w, data = series
    read: list[int] = []
    real = w._read_timepoint
    w._read_timepoint = lambda t: read.append(t) or real(t)
    w.t_slider.setSliderDown(True)
    for t in range(1, 5):
        w.t_slider.setValue(t)
    assert read == [] and w.img.timepoint == 0 and w.t_label.text() == "5 / 6"  # the label follows the handle
    w.t_slider.setSliderDown(False)  # released: that frame only
    assert read == [4] and w.img.timepoint == 4
    assert np.array_equal(w.img.stack, data[4])
    w.t_slider.setSliderDown(True)
    w.t_slider.setValue(2)
    from qtpy.QtCore import QElapsedTimer

    clock = QElapsedTimer()
    clock.start()
    while w.img.timepoint != 2 and clock.elapsed() < 3000:  # resting on it while still held: read too
        app.processEvents()
    assert w.img.timepoint == 2 and read == [4, 2]
    w.t_slider.setSliderDown(False)
    assert read == [4, 2]  # released where it was already shown: not read again


def test_playing_reads_the_next_frame_ahead(series):
    w, data = series
    w.t_play.setChecked(True)
    w._play_step()
    assert w.img.timepoint == 1 and w._t_next is not None and w._t_next[0][2] == 2
    w._t_next[1].result(timeout=10)
    calls: list[int] = []
    real = io.read
    import threading

    import vexel.ui.fluo.zstack_controller as zc

    main = threading.current_thread()
    zc.read, saved = (lambda *a, **k: (threading.current_thread() is main and calls.append(1)) or real(*a, **k)), zc.read
    try:
        w._play_step()
    finally:
        zc.read = saved
    assert w.img.timepoint == 2 and np.array_equal(w.img.stack, data[2])
    assert calls == []  # frame 2 came from the read ahead, not read on the main thread (frame 3 is read by the worker)
    w.t_play.setChecked(False)


def test_dragging_the_z_slider_draws_once_it_rests(series, app):
    w, data = series
    w.z_mode.setCurrentIndex(w.z_mode.findData("plane"))
    drawn: list[int] = []
    real = w._refresh_display
    w._refresh_display = lambda: drawn.append(w.z_slider.value()) or real()
    w._z_drag.timeout.disconnect()
    w._z_drag.timeout.connect(w._refresh_display)
    w.z_slider.setSliderDown(True)
    for z in (0, 1, 3, 4):
        w.z_slider.setValue(z)
    assert drawn == [] and "5 / 5" in w.z_label.text()
    app.processEvents()
    assert drawn == [4] and np.allclose(w._shown, data[0][:, 4])
    w.z_slider.setSliderDown(False)
    w.z_slider.setValue(2)  # not dragging (keys, wheel, code): drawn at once
    assert drawn == [4, 2]


# -- a big file's digest on a thread (G) -----------------------------------------------------------


def test_digest_on_a_thread_is_shared_with_a_direct_call(tmp_path, monkeypatch):
    import threading

    from vexel.engine import provenance as prov

    path = tmp_path / "big.bin"
    path.write_bytes(os.urandom(3_000_000))
    gate, calls = threading.Event(), []
    real = prov.sha256_path
    monkeypatch.setattr(prov, "sha256_path", lambda p: calls.append(1) or gate.wait(10) and real(p))
    fut = prov.content_sha256_async(path)
    assert not fut.done() and prov.content_sha256_async(path) is fut  # one digest per file at a time
    threading.Timer(0.2, gate.set).start()
    assert prov.content_sha256(path) == prov.sha256_file(path) == fut.result(10)  # waited for the thread
    assert calls == [1] and prov.content_sha256_async(path).done()


def test_a_big_file_is_shown_before_its_digest(app, tmp_path, monkeypatch):
    """The picture first; the open_image audit entry and the earlier-result question once the
    digest is known (asked only if the same image is still open without a result)."""
    import threading

    from qtpy.QtCore import QElapsedTimer

    from vexel.engine import provenance as prov
    from vexel.engine.audit import audit_path_for
    from vexel.ui.fluo import opening
    from vexel.ui.fluo_window import FluoWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(sys.modules, "keyring", None)
    monkeypatch.setattr(opening, "DIGEST_AHEAD_BYTES", 0)
    gate = threading.Event()
    real = prov.sha256_path
    monkeypatch.setattr(prov, "sha256_path", lambda p: gate.wait(10) and real(p))
    paths = []
    for name in ("a", "b"):
        paths.append(tmp_path / f"{name}.ome.tif")
        tifffile.imwrite(paths[-1], _RNG.integers(0, 4000, (2, 3, 40, 50), dtype=np.uint16), ome=True, metadata={"axes": "CZYX"})
    w = FluoWindow()
    w.show()
    offered: list[str] = []
    w._offer_earlier = lambda p: offered.append(p.name)

    def settle() -> None:
        clock = QElapsedTimer()
        clock.start()
        while w.__dict__.get("_digests") and clock.elapsed() < 5000:
            app.processEvents()

    try:
        assert w.open_path(paths[0])
        assert w.img is not None and w.img.stack is not None and offered == []  # shown, nothing asked yet
        w._audit("change_settings", after={"x": 1})  # waits, in order
        gate.set()
        settle()
        assert offered == ["a.ome.tif"]
        log = audit_path_for("fluo", prov.content_sha256(paths[0])[:16])
        actions = [json.loads(line)["action"] for line in log.read_text().splitlines()]
        assert [a for a in actions if a in ("open_image", "change_settings")] == ["open_image", "change_settings"]
        gate.clear()
        assert w.open_path(paths[1])
        w.result = object()  # analysed before the digest came: not asked
        gate.set()
        settle()
        assert offered == ["a.ome.tif"]
        w.result = None
    finally:
        gate.set()
        w.close()
