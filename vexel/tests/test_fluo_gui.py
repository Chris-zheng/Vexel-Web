"""The fluorescence cells window, driven headlessly (Qt offscreen platform)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

import tifffile  # noqa: E402
from qtpy.QtCore import QCoreApplication  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from vexel.synthetic.fluo import NAMES, cells_image  # noqa: E402


@pytest.fixture(scope="module")
def app():
    QCoreApplication.setOrganizationName("VexelTests")
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DEEPCELL_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("VEXEL_POLICY", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", None)


@pytest.fixture(scope="module")
def image_path(tmp_path_factory):
    img, _ = cells_image(256, 14, seed=2)
    path = tmp_path_factory.mktemp("fluo") / "cells.ome.tif"
    tifffile.imwrite(path, img, ome=True, metadata={"axes": "CYX", "Channel": {"Name": NAMES}, "PhysicalSizeX": 0.325,
                                                    "PhysicalSizeY": 0.325, "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"})  # fmt: skip
    return path


@pytest.fixture
def window(app, image_path, monkeypatch):
    from vexel.ui.fluo_window import FluoWindow

    asked: list[tuple[str, str]] = []
    answers: list[bool] = []
    monkeypatch.setattr(FluoWindow, "_ask", lambda self, title, text: asked.append((title, text)) or (answers.pop(0) if answers else True))
    w = FluoWindow()
    w.asked, w.answers = asked, answers  # type: ignore[attr-defined]
    w.show()
    assert w.open_path(image_path)
    yield w
    w.close()


def test_opening_shows_channels_but_analyses_nothing_until_a_workflow_is_chosen(window):
    w = window
    assert [r["visible"].text() for r in w.channel_rows] == NAMES
    assert w.roles() == (0, 1, [2, 3])  # DAPI nucleus, Actin cytoplasm, the rest markers
    assert w.workflow is None and not w.run_button.isEnabled() and not w.view.has_outlines()
    assert not any(b.isChecked() for b in w.workflow_buttons.values())
    assert not w.run()  # nothing chosen: nothing runs
    assert "256 × 256" in w.image_label.text() and "0.325" in w.image_label.text()


def test_display_follows_visibility_colour_and_range(window):
    w = window
    before = w.view.image_item.pixmap().toImage().pixelColor(0, 0)
    for r in w.channel_rows:
        r["visible"].setChecked(False)
    assert w.view.image_item.pixmap().toImage().pixelColor(128, 128).value() == 0  # all hidden: black
    w.channel_rows[0]["visible"].setChecked(True)
    w.set_channel_colour(0, "#ff0000")
    img = w.view.image_item.pixmap().toImage()
    reds = [img.pixelColor(x, y) for x in range(0, 256, 8) for y in range(0, 256, 8)]
    assert any(c.red() > 100 for c in reds) and all(c.green() == 0 and c.blue() == 0 for c in reds)
    assert before is not None


def test_workflow_is_adjusted_to_the_image_and_settings_hide_unless_expert(window):
    w = window
    assert w.expert_box.isHidden()
    assert w.choose_workflow("cells")
    assert w.run_button.isEnabled() and w.workflow_buttons["cells"].isChecked()
    assert "核直径" in w.workflow_info.info_text() and "背景半径" in w.workflow_info.info_text()
    assert w.settings.diameter and 10 < w.settings.diameter < 25
    w.advanced_act.setChecked(True)
    assert not w.expert_box.isHidden()
    assert w.diameter_spin.value() == pytest.approx(w.settings.diameter, abs=0.01)
    w.adapt_act.setChecked(False)
    assert w.settings.diameter is None and "核直径" not in w.workflow_info.info_text()
    w.adapt_act.setChecked(True)
    w.advanced_act.setChecked(False)


def test_run_shows_outlines_summary_and_table_then_export(window, tmp_path):
    w = window
    w.choose_workflow("positivity")
    assert w.run(wait=True)
    res = w.result
    assert res is not None and res.summary["cells"] >= 12
    assert w.view.has_outlines() and w.cell_table.rowCount() == len(res.cells)
    items = {w.summary_table.item(r, 0).text(): w.summary_table.item(r, 1).text() for r in range(w.summary_table.rowCount())}
    assert items["细胞数"] == str(res.summary["cells"]) and "GFP+" in items
    assert "经典方法" in items["分割方法"]
    assert "经典方法" in w.notes_label.text() and "CellSAM" in w.notes_label.toolTip()  # says why no model was used, on hover
    headers = [w.cell_table.horizontalHeaderItem(c) for c in range(w.cell_table.columnCount())]
    assert headers[0].text() == "细胞" and "GFP 平均强度" in [h.text() for h in headers]  # readable headers
    assert "GFP_mean" in [h.toolTip().split("：")[-1] for h in headers]  # the CSV's column names on hover
    out = w.export_csv(tmp_path / "x.csv")
    assert out.exists() and (tmp_path / "x.summary.json").exists()
    meta = json.loads((tmp_path / "x.summary.json").read_text(encoding="utf-8"))
    assert meta["workflow"] == "positivity" and meta["summary"]["cells"] == res.summary["cells"]


def test_switching_workflow_asks_before_removing_results(window):
    w = window
    w.choose_workflow("cells")
    w.run(wait=True)
    assert w.result is not None
    w.answers.append(False)
    assert not w.choose_workflow("coloc")
    assert w.workflow == "cells" and w.workflow_buttons["cells"].isChecked() and not w.workflow_buttons["coloc"].isChecked()
    assert w.result is not None and "共定位" in w.asked[-1][1]
    w.answers.append(True)
    assert w.choose_workflow("coloc")
    assert w.result is None and not w.view.has_outlines() and w.cell_table.rowCount() == 0
    assert w.settings.coloc == [("GFP", "Cy5")]
    # choosing a workflow without results asks nothing
    n = len(w.asked)
    assert w.choose_workflow("spots") and len(w.asked) == n


def test_spot_and_coloc_channels_are_chosen_without_expert_mode(window):
    w = window
    assert w.choice_box.isHidden()
    w.choose_workflow("spots")
    assert not w.choice_box.isHidden() and not w.spot_combo.isHidden() and w.coloc_row.isHidden()
    assert w.settings.spots and next(iter(w.settings.spots)) == "GFP"  # the first marker, until the person chooses
    w.spot_combo.setCurrentText("Cy5")
    assert list(w.settings.spots) == ["Cy5"]
    w.run(wait=True)
    assert "Cy5" in w.result.spots and w.result.summary["Cy5_spots_per_cell"] > 0
    w.choose_workflow("coloc")
    assert w.coloc_row.isVisibleTo(w) and w.spot_combo.isHidden()
    w.coloc_b.setCurrentText("Actin")
    assert w.settings.coloc == [("GFP", "Actin")]
    w.coloc_b.setCurrentText("GFP")
    assert not w.run()  # the same channel twice


def test_background_run_reports_progress_in_the_task_strip(window):
    w = window
    w.choose_workflow("coloc")
    w.random_spin.setValue(10)
    assert w.run()
    assert "analyze" in w.task_bar.running() and not w.run_button.isEnabled()
    assert not w.run()  # one at a time
    w.wait_for_job()
    assert w.result is not None and "GFP|Cy5" in w.result.coloc
    assert "analyze" not in w.task_bar.running() and w.run_button.isEnabled()
    items = [w.summary_table.item(r, 0).text() for r in range(w.summary_table.rowCount())]
    assert "Pearson GFP/Cy5" in items


def test_channel_roles_drive_the_analysis(window):
    w = window
    w.choose_workflow("cells")
    w.set_role(1, "marker")  # no cytoplasm channel: cells grow from the nuclei
    assert w.roles() == (0, None, [1, 2, 3])
    assert any(c.setting == "细胞扩展" for c in w.changes)
    w.set_role(0, "none")
    assert not w.run_button.isEnabled() and "通道" in w.workflow_info.info_text()
    w.set_role(0, "nuclear")
    assert w.run_button.isEnabled()
    w.run(wait=True)
    assert w.result.settings.cytoplasm is None and w.result.summary["cells"] >= 12
    w.set_role(1, "cytoplasm")
    assert "运行" in w.notes_label.text()  # results are now out of date


def test_opening_another_image_resets_the_workflow(window, image_path):
    w = window
    w.choose_workflow("cells")
    w.run(wait=True)
    n = len(w.asked)
    w.open_path(image_path)
    assert w.workflow is None and w.result is None and not w.run_button.isEnabled() and len(w.asked) == n


def test_cellsam_status_follows_terms_token_and_policy(window, monkeypatch, tmp_path):
    from vexel.packs.fluo import models

    w = window
    assert "CellSAM" in w.model_label.text() and "经典方法" in w.model_label.text()
    models.accept_terms(True)
    models.set_token("t")
    monkeypatch.setattr(models, "installed", lambda mid: mid == "cellsam")
    monkeypatch.setattr(models, "_weights_cached", lambda mid: True)
    w._show_models()
    assert "已启用" in w.model_label.text()
    pol = tmp_path / "policy.json"
    pol.write_text(json.dumps({"allow_noncommercial_models": False}))
    monkeypatch.setenv("VEXEL_POLICY", str(pol))
    w._show_models()
    assert "组织策略" in w.model_label.text()


def test_cellsam_dialog_records_acceptance_and_token(app):
    from vexel.packs.fluo import models
    from vexel.ui.fluo_window import CellSamDialog

    d = CellSamDialog()
    assert not d.accept_box.isChecked()
    d.accept_box.setChecked(True)
    d.token.setText("secret")
    d.apply()
    assert models.terms_accepted() and models.get_token() == "secret"
    d2 = CellSamDialog()
    assert d2.accept_box.isChecked() and d2.token.text() == ""  # the token is never shown again


def test_module_is_registered_and_opens_from_the_launcher(app, image_path, monkeypatch):
    from vexel import modules
    from vexel.ui import launcher

    m = modules.get("fluo")
    assert m.window == "vexel.ui.fluo_window:FluoWindow"
    assert m.ready  # opens without the preview switch (since 2026-12-08)
    monkeypatch.delenv("VEXEL_PREVIEW", raising=False)
    w = launcher.open_module("fluo", image_path)
    try:
        assert w.img is not None and w.img.n_channels == 4
    finally:
        w.close()


def test_english_interface_has_no_chinese_left(tmp_path):
    helper = Path(__file__).parent / "helpers" / "fluo_english_ui.py"
    env = dict(os.environ, VEXEL_HOME=str(tmp_path / "home"))
    p = subprocess.run([sys.executable, str(helper), str(tmp_path)], capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    left = [line for line in p.stdout.splitlines() if line.strip()]
    assert left == [], "\n".join(left[:40])


def test_single_channel_image_explains_what_a_workflow_needs(app, tmp_path):
    from vexel.ui.fluo_window import FluoWindow

    img, _ = cells_image(128, 6, seed=1)
    tifffile.imwrite(tmp_path / "dapi.tif", img[0])
    w = FluoWindow()
    try:
        assert w.open_path(tmp_path / "dapi.tif")
        assert not w.choose_workflow("spots") and "斑点" in w.notes_label.text() and w.workflow is None
        assert not w.choose_workflow("coloc") and "共定位" in w.notes_label.text()
        assert w.choose_workflow("nuclei") and w.run(wait=True) and w.result.summary["cells"] >= 5
    finally:
        w.close()


def test_composite_and_outlines_helpers():
    from vexel.ui.fluo_canvas import auto_range, composite, outline_rgba

    c = np.zeros((2, 10, 10), np.float32)
    c[0, 2, 2] = 100
    c[1, 5, 5] = 50
    rgb = composite(c, ["#ff0000", "#00ff00"], [(0, 100), (0, 50)], [True, True])
    assert tuple(rgb[2, 2]) == (255, 0, 0) and tuple(rgb[5, 5]) == (0, 255, 0)
    assert tuple(composite(c, ["#ff0000", "#00ff00"], [(0, 100), (0, 50)], [False, True])[2, 2]) == (0, 0, 0)
    lab = np.zeros((10, 10), np.int32)
    lab[2:8, 2:8] = 1
    o = outline_rgba(lab, "#facc15")
    assert o[2, 4, 3] > 0 and o[5, 5, 3] == 0 and o[0, 0, 3] == 0
    lo, hi = auto_range(c[0])
    assert hi > lo
