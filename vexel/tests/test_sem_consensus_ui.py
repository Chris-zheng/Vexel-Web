"""候选 in the SEM window (docs/plan_segmentation_quality.md S1): choosing 颗粒 ranks every particle
method by agreement, uses the first unless the person changed something meanwhile, and a row of
thumbnails switches method and settings with one click (nothing is measured)."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import QCoreApplication
    from qtpy.QtWidgets import QApplication

    QCoreApplication.setOrganizationName("VexelTests")
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def sem(app, tmp_path, monkeypatch):
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    w._sync = True
    assert w.open_path(p, wait=True)
    w._ask = lambda *_a: True
    w.live_on.setChecked(False)
    yield w
    w.close()


def test_choosing_particles_ranks_the_methods_and_uses_the_first(sem, app):
    from vexel.packs.sem.analysis import variants
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    assert not w.cons_row.isVisibleTo(w)
    w.recipe_tile["particles"].click()
    app.processEvents()
    assert w.consensus and len(w.consensus) >= 7
    top = w.consensus[0]
    assert w.recipe.currentData() == top.preset in variants("particles")
    params = w._recipe_params()
    assert all(params.get(k, v) == v for k, v in top.params.items() if k in ("feature", "rim_polarity"))
    assert w.cons_row.isVisibleTo(w)
    shown = [b for b in w.cons_buttons if b.isVisibleTo(w)]
    assert shown and shown[0].isChecked() and "推荐" in shown[0].text()
    assert not w.ms.analyses  # nothing measured


def test_a_candidate_click_switches_method_and_settings(sem, app):
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    app.processEvents()
    if len(w._cons_shown) < 2:
        pytest.skip("all methods agreed on this image")
    other = w._cons_shown[1]
    w.cons_buttons[1].click()
    app.processEvents()
    assert w.recipe.currentData() == other.preset
    assert w.cons_buttons[1].isChecked() and not w.cons_buttons[0].isChecked()
    assert w._chosen_candidate() is not None and w._chosen_candidate().key in (other.key, *other.same_as)
    assert not w.ms.analyses


def test_settings_changed_while_comparing_are_kept(sem, app):
    """The ranking arrives after the person already changed a setting: it is shown, not applied."""
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w._sync = False  # comparing runs on a worker thread
    w.recipe_tile["particles"].click()
    _prm, box = w._auto_widgets["min_diameter"]
    box.setValue(box.value() + 7)
    mine = w._recipe_params()
    for t, _j in list(w._cons_jobs):
        t.wait(120_000)
    app.processEvents()
    app.processEvents()
    assert w.consensus
    assert w._recipe_params() == mine
    assert w.cons_row.isVisibleTo(w)


def test_a_method_asked_for_by_name_is_not_replaced(sem, app):
    """The 方法 list, a script, a plan or a suggestion choosing a particular method: the ranking is
    shown under it but does not switch to another method."""
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    assert w.choose_method("particles_spheres")
    app.processEvents()
    assert w.consensus and w.recipe.currentData() == "particles_spheres"
    assert w.cons_row.isVisibleTo(w)


def test_switched_off_and_on_a_new_image(sem, app, tmp_path):
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.consensus_act.setChecked(False)
    w.recipe_tile["particles"].click()
    app.processEvents()
    assert w.consensus is None and not w.cons_row.isVisibleTo(w)
    w.consensus_act.setChecked(True)
    app.processEvents()
    assert w.consensus and w.cons_row.isVisibleTo(w)
    p = tmp_path / "b.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400, seed=3)
    assert w.open_path(p, wait=True)
    assert w.consensus is None and not w.cons_row.isVisibleTo(w)
