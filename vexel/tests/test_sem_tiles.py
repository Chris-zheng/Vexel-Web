"""SEM workflow tiles: one tile per kind of measurement, a tile's methods under 方法 (2026-12-25).

颗粒与缺陷 has four methods (灰度阈值, 亮边屏障, 环形, 球形匹配), 截面层厚 two, 嵌套区域 two. Each
method is still a workflow (preset) of its own, so records, batch recipes and suggestions that name
``particles_rim`` and the like keep working."""

from __future__ import annotations

import pytest

from vexel.packs.sem.analysis import PRESETS, tile_of, tiles, variants

pytestmark = pytest.mark.gui


def test_ten_tiles_and_their_methods():
    assert tiles() == ["lines", "holes", "particles", "pores", "fibres", "traces", "layers", "profile", "nested", "tip"]
    assert variants("particles") == ["particles", "particles_edge", "particles_rim", "particles_spheres"]
    assert variants("layers") == ["layers", "layers_curved"] and variants("nested") == ["nested", "nested_cell"]
    assert variants("holes") == ["holes"]
    assert all(tile_of(k) in tiles() for k in PRESETS)  # every workflow is under a tile
    assert all(PRESETS[k].variant for t in tiles() if len(variants(t)) > 1 for k in variants(t))  # each has a 方法 name
    assert tile_of("not-a-preset") == "not-a-preset"  # a preview method in an old record keeps its own key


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
    w._ask = lambda *_a: True  # switching methods removes the old preview without asking
    w.live_on.setChecked(False)
    yield w
    w.close()


def test_the_window_shows_one_tile_per_workflow_and_methods_under_it(sem, app):
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    assert set(w.recipe_tile) <= set(tiles()) and not {"particles_rim", "particles_spheres", "layers_curved"} & set(w.recipe_tile)
    assert not w.variant_row.isVisibleTo(w)  # nothing chosen yet: no 方法
    w.recipe_tile["holes"].click()
    app.processEvents()
    assert w.recipe.currentData() == "holes" and not w.variant_row.isVisibleTo(w)  # one method: no 方法
    w.recipe_tile["particles"].click()
    app.processEvents()
    assert tile_of(w.recipe.currentData()) == "particles" and w.variant_row.isVisibleTo(w)
    assert [w.variant_combo.itemData(i) for i in range(w.variant_combo.count())] == variants("particles")
    # 方法 → 环形: the 环形 workflow (its settings and preprocessing), the 颗粒 tile stays checked
    w.variant_combo.setCurrentIndex(w.variant_combo.findData("particles_rim"))
    app.processEvents()
    assert w.recipe.currentData() == "particles_rim" and w._preset().params["separation"] == "rim"
    assert w.recipe_tile["particles"].isChecked()
    w.variant_combo.setCurrentIndex(w.variant_combo.findData("particles_spheres"))
    app.processEvents()
    assert w.recipe.currentData() == "particles_spheres" and w._preset().params["separation"] == "spheres"


def test_an_old_workflow_key_selects_its_tile_and_method(sem, app):
    """A record, a batch recipe or a suggestion naming 叠压晶体 (``particles_edge``) still picks it."""
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    assert w.choose_method("particles_edge")
    app.processEvents()
    assert w.recipe_tile["particles"].isChecked() and w.variant_combo.currentData() == "particles_edge"
    assert [st.op for st in w._prep_steps()] == [st.op for st in PRESETS["particles_edge"].steps()]  # its own preprocessing
    assert w.choose_method("layers_curved")
    app.processEvents()
    assert w.recipe_tile["layers"].isChecked() and w.variant_combo.currentData() == "layers_curved"


def test_the_particles_tile_follows_the_recommendation(sem, app):
    """With 比较全部颗粒方法 off (on, 候选 decides: test_sem_consensus_ui), a click on 颗粒 picks the
    method the particles' appearance points to (the 推荐 tag), and the tag sits on the 颗粒 tile
    when it points to 环形 or 亮边屏障."""
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.consensus_act.setChecked(False)
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recommended = "particles_rim"
    w.recipe_tiles.set_recommended(tile_of(w.recommended))
    assert w.recipe_tiles.recommended == "particles"
    w.recipe_tile["particles"].click()
    app.processEvents()
    assert w.recipe.currentData() == "particles_rim"
    w.recommended = "holes"  # a recommendation for another tile does not choose 颗粒's method
    assert w.tile_choice("particles") in variants("particles")
    assert w.tile_choice("layers") == "layers"
