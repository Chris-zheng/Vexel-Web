"""Particle outlines as label images: starting a measurement from a draft, correcting it and
saving it as ground truth (packs/sem/outlines.py, SEM window File menu)."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("skimage")


def _discs(shape: tuple[int, int], centres: list[tuple[int, int]], r: int = 12) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    lab = np.zeros(shape, np.int32)
    for i, (x, y) in enumerate(centres, 1):
        lab[(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = i
    return lab


def test_outlines_round_trip_store_and_region(tmp_path, monkeypatch):
    from vexel.packs.sem import outlines as O

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    lab = _discs((120, 160), [(30, 30), (100, 40), (60, 100)]) * 7  # numbers need not be 1..n
    p = O.write(lab, tmp_path / "a.png")
    back = O.read(p, (120, 160))
    assert back.max() == 3 and np.array_equal(back > 0, lab > 0)
    assert np.array_equal(O.read(O.write(lab, tmp_path / "a.tif")) > 0, lab > 0)
    key = O.store(back)
    assert O.store(back) == key and (O.store_dir() / f"{key}.png").exists()
    part = O.region(key, (80, 20, 200, 70))  # reaches past the right edge: background there
    assert part.shape == (50, 120) and part.max() == 1 and part[:, 80:].max() == 0
    with pytest.raises(ValueError, match="重新导入"):
        O.load("0" * 64)
    with pytest.raises(ValueError):
        O.read(p, (100, 100))  # not this image's size


def test_outlines_are_found_next_to_images(tmp_path):
    from vexel.packs.sem import outlines as O

    (tmp_path / "images").mkdir()
    (tmp_path / "labels_draft").mkdir()
    img = tmp_path / "images" / "a.tif"
    img.write_bytes(b"")
    assert O.find_for(img) is None
    O.write(np.ones((4, 4), np.int32), tmp_path / "labels_draft" / "a.png")
    assert O.find_for(img) == tmp_path / "labels_draft" / "a.png"
    O.write(np.ones((4, 4), np.int32), tmp_path / "labels" / "a.png")
    assert O.find_for(img) == tmp_path / "labels" / "a.png"  # ground truth before the draft
    assert O.save_path_for(img) == tmp_path / "labels" / "a.png"
    assert O.save_path_for(tmp_path / "b.tif") == tmp_path / "labels" / "b.png"


def test_measurement_starts_from_imported_outlines_and_takes_corrections(tmp_path, monkeypatch):
    from vexel.packs.sem import outlines as O
    from vexel.packs.sem.analysis import AnalysisSpec, run
    from vexel.packs.sem.annotate import particle_labels

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    rng = np.random.default_rng(0)
    lab = _discs((200, 240), [(40, 40), (120, 50), (190, 60), (60, 150), (170, 150)])
    image = (0.3 + 0.4 * (lab > 0) + rng.normal(0, 0.03, lab.shape)).astype(np.float32)
    key = O.store(lab)

    class Scale:
        sx = sy = 1e-9

    spec = AnalysisSpec(id=1, recipe="particles", outlines=key, edits=[{"kind": "delete", "at": (40, 40)}])
    an = run(spec, image, Scale())
    assert an.error is None and len(an.objects) == 4  # five imported, one deleted
    assert any("导入的颗粒轮廓" in w for w in an.warnings)
    spec_r = AnalysisSpec(id=2, recipe="particles", outlines=key, region=[100, 0, 240, 100])
    got, box = particle_labels(spec_r, image)
    assert box == (100, 0, 240, 100) and got.max() == 2  # the two discs inside the region
    gone = AnalysisSpec(id=3, recipe="particles", outlines="f" * 64)
    assert "重新导入" in (run(gone, image, Scale()).error or "")


def test_window_imports_a_draft_corrects_and_saves_ground_truth(tmp_path, monkeypatch, _sem_window_answers_yes):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication

    from vexel.packs.sem import outlines as O
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    QApplication.instance() or QApplication([])
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    root = tmp_path / "set"
    a, b = root / "images" / "a.tif", root / "images" / "b.tif"
    truth = write_sem(a, "thermo", pixel_size=3e-9, rows=400, cols=600)
    write_sem(b, "thermo", pixel_size=3e-9, rows=400, cols=600, seed=1)
    shape = truth.image_shape
    centres = [(100, 100), (250, 120), (400, 200), (500, 300)]
    O.write(_discs(shape, centres + [(300, shape[0] - 10)]), root / "labels_draft" / "a.png")  # the last one in the data bar
    O.write(_discs(shape, centres[:2]), root / "labels_draft" / "b.png")

    w = SemWindow()
    try:
        w.open_path(a, wait=True)
        assert O.find_for(a) == root / "labels_draft" / "a.png"
        an = w.import_outlines(O.find_for(a))
        assert an is not None and an.error is None and len(an.objects) == 4  # the one in the data bar is left out
        spec = an.spec
        assert spec.outlines and spec.name == "a.png" and w._shown_analysis() is spec
        w.add_particle_edit({"kind": "delete", "at": [400, 200]})
        out = w.save_outlines(mark_checked=True, path=O.save_path_for(a))
        assert out == root / "labels" / "a.png" and spec.checked
        saved = O.read(out, shape)
        assert saved.max() == 3 and saved[200, 400] == 0 and saved[100, 100] > 0
        assert w.next_unlabelled() == b
        nxt = w.open_next_for_outlines(b)
        assert nxt is not None and len(nxt.objects) == 2 and w.path == b
        # reopening a: its record keeps the corrected measurement; the saved ground truth is preferred to the draft
        w.open_path(a, wait=True)
        assert any(s.outlines and s.checked and s.edits for s in w.ms.analyses)
        assert O.find_for(a) == out
    finally:
        w.close()
        w.deleteLater()
