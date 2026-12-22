"""标注与训练: an outline added with SAM (or the wand, or the brush) goes to the training region it
is in, whatever measurement is selected in the list (12-21: a particle inside region 1 was added
to the automatic result when that was selected, and did not show)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import QCoreApplication
    from qtpy.QtWidgets import QApplication

    from vexel.ui.theme import apply

    QCoreApplication.setOrganizationName("VexelTests")
    application = QApplication.instance() or QApplication([])
    apply(application, dark=False)
    return application


def _disc(x: float, y: float, r: float = 12.0) -> list[tuple[float, float]]:
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return [(float(x + r * np.cos(a)), float(y + r * np.sin(a))) for a in t]


def _window(tmp_path):
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    rng = np.random.default_rng(0)
    img = np.full((300, 400), 60, np.float32)
    yy, xx = np.mgrid[:300, :400]
    for x, y in [(60, 60), (110, 60), (160, 90), (210, 60), (300, 200), (330, 120)]:
        img[(xx - x) ** 2 + (yy - y) ** 2 <= 144] = 200
    p = tmp_path / "discs.tif"
    tifffile.imwrite(p, (img + rng.normal(0, 4, img.shape)).clip(0, 255).astype(np.uint8))
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w._sync = True
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    w.run_analysis()
    return w


@pytest.mark.parametrize("finetune", [False, True])
def test_an_outline_goes_to_the_region_it_is_in(app, tmp_path, finetune):
    w = _window(tmp_path)
    auto = w.ms.analyses[0]
    w.start_finetune() if finetune else w.improve_btn.click()
    r1 = w.add_training_roi([20, 20, 220, 140])
    r2 = w.add_training_roi([240, 150, 390, 290])
    w.auto_list.setCurrentRow(0)  # the automatic result selected, as after clicking it
    assert w.add_particle_edit({"kind": "add", "polygon": _disc(110, 60)}) is r1
    assert w.add_particle_edit({"kind": "add", "polygon": _disc(213, 60)}) is r1  # crosses the region's edge
    w.select_training_roi(1)  # region 2 selected, a particle of region 1 clicked
    assert w.add_particle_edit({"kind": "add", "polygon": _disc(160, 90)}) is r1
    assert len(r1.edits) == 3 and not r2.edits and not auto.edits
    n, reviewed, _ = w.review_state(r1)
    assert reviewed == 3 and n >= 3
    assert w.add_particle_edit({"kind": "add", "polygon": _disc(330, 120)}) is None  # outside every region
    assert not auto.edits and "不在任何训练区域" in w.statusBar().currentMessage()
    w.close()


def test_on_the_segment_page_edits_still_go_to_the_selected_result(app, tmp_path):
    w = _window(tmp_path)
    auto = w.ms.analyses[0]
    w.auto_list.setCurrentRow(0)
    assert w.add_particle_edit({"kind": "add", "polygon": _disc(330, 120)}) is auto
    w.close()
