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
    assert [r["row"].name.text() for r in w.channel_rows] == NAMES
    assert set(w.layer_dock.rows) == {"outlines", "spots", "ch0", "ch1", "ch2", "ch3"}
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


def test_describe_in_words_chooses_the_workflow_and_report_preview_is_not_a_report(window):
    """UI3: 用文字描述 picks the workflow (and the spot channel it names) without running; ⑤ 报告
    previews the HTML report, which does not tick ⑤ (exporting does)."""
    w = window
    w.workflow_tiles.describe.click()
    assert not w.describe_box.isHidden()
    w.describe_box.goal.setText("今天天气不错")
    w.describe_box.plan_btn.click()
    assert w.workflow is None and "没能" in w.describe_box.status.text()
    assert w.describe_workflow("count the spots in " + NAMES[-1]) == "spots"
    assert w.workflow == "spots" and w.workflow_buttons["spots"].isChecked() and w.result is None
    assert w.spot_choice == NAMES[-1] and "离线规则" in w.describe_box.status.text()
    assert not w.report_step.preview_btn.isEnabled()
    w.choose_workflow("nuclei")
    assert w.run(wait=True)
    assert w.report_step.preview_btn.isEnabled() and "细胞核计数" in w.report_step.info.text()
    out = w.preview_report(open_it=False)
    assert out is not None and out.exists() and out.suffix == ".html"
    assert not w._reported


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
    assert "组织策略" in w.model_label.toolTip()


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


def test_z_stack_bar_views_and_analysis_plane(app, tmp_path, monkeypatch):
    """A z-stack: a bar under the image (projection, plane, orthogonal views, turned 3D, red-cyan)
    and 分析用 (max, mean, the slider's plane); 2D images show neither."""
    import tifffile

    from vexel.synthetic.fluo import NAMES, cells_stack
    from vexel.ui.fluo_window import FluoWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    st, _t, _f = cells_stack(128, 8, planes=12, seed=1)
    p = tmp_path / "s.ome.tif"
    tifffile.imwrite(p, st, ome=True, metadata={"axes": "CZYX", "Channel": {"Name": list(NAMES)}, "PhysicalSizeX": 0.5,
                                                "PhysicalSizeY": 0.5, "PhysicalSizeZ": 1.0})  # fmt: skip
    w = FluoWindow()
    w.show()
    assert w.open_path(p)
    assert w.z_bar.isVisibleTo(w) and not w.analyse_row.isHidden() and "12 层 z-stack" in w.image_label.text()  # analyse_row: on ③ 分析
    assert w.z_slider.maximum() == 11 and not w.z_slider.isEnabled()
    w.z_mode.setCurrentIndex(w.z_mode.findData("plane"))
    w.z_slider.setValue(3)
    assert w.z_slider.isEnabled() and np.allclose(w._shown, st[:, 3]) and "4 / 12" in w.z_label.text()
    w.z_mode.setCurrentIndex(w.z_mode.findData("ortho"))
    assert w.view.shape[0] > 128 and not w.view.overlays_allowed
    w._picture_clicked(140, 20)  # in XZ: picks the plane
    assert w.z_slider.value() == int((140 - 128 - 4) / 2.0)
    w.z_mode.setCurrentIndex(w.z_mode.findData("project"))
    assert w.image_stack.currentWidget() is w.volume_view and w.volume_view._picture is not None
    w.volume_view.turn(40)
    w.volume_view.redraw()
    assert w.volume_view.angle == pytest.approx(40)
    w.z_mode.setCurrentIndex(w.z_mode.findData("stereo"))
    assert w.z_swap.isVisibleTo(w) and w.volume_view._picture.shape[2] == 3
    # what 运行 measures
    w.analyse_combo.setCurrentIndex(w.analyse_combo.findData("plane"))
    assert w.z_mode.currentData() == "plane" and w.image_stack.currentWidget() is w.view
    w.z_slider.setValue(6)
    assert np.allclose(w._analysis_image().channels, st[:, 6])
    w.analyse_combo.setCurrentIndex(w.analyse_combo.findData("mean"))
    assert np.allclose(w._analysis_image().channels, st.mean(axis=1), atol=1e-3)
    w.choose_workflow("nuclei")
    assert w.run(wait=True) and w.result is not None
    w.analyse_combo.setCurrentIndex(w.analyse_combo.findData("max"))
    assert w.result is None  # another image to measure: the old result goes
    # a 2D image hides the bar
    flat = tmp_path / "f.tif"
    tifffile.imwrite(flat, st[:, 0], metadata={"axes": "CYX"})
    assert w.open_path(flat) and not w.z_bar.isVisibleTo(w) and w.image_stack.currentWidget() is w.view
    w.close()


def test_z_stack_analysed_in_3d(app, tmp_path):
    """分析用 → 三维: cells segmented in 3D; outlines follow the plane, the projection and the turned
    view; the table has volumes; the export adds the 3D labels; spots are refused in 3D."""
    import tifffile

    from vexel.synthetic.fluo import cells_volume
    from vexel.ui.fluo_window import FluoWindow

    st, t = cells_volume(128, 10, planes=20, z_ratio=3.0, seed=4)
    p = tmp_path / "v.ome.tif"
    tifffile.imwrite(p, st, ome=True, metadata={"axes": "CZYX", "Channel": {"Name": ["DAPI", "Actin", "GFP"]}, "PhysicalSizeX": 0.3,
                                                "PhysicalSizeY": 0.3, "PhysicalSizeZ": 0.9})  # fmt: skip
    w = FluoWindow()
    w.show()
    assert w.open_path(p)
    w.analyse_combo.setCurrentIndex(w.analyse_combo.findData("3d"))
    assert w._analysis_image() is w.img
    w.choose_workflow("spots")
    assert not w.run(wait=True) and w.result is None
    w.choose_workflow("cells")
    assert w.run(wait=True) and w.result is not None and w.result.dims == 3
    assert w.result.summary["cells"] == t.cells.max()
    headers = [w.cell_table.horizontalHeaderItem(i).text() for i in range(w.cell_table.columnCount())]
    assert "体积（µm³）" in headers and "球度" in headers
    rows = {w.summary_table.item(r, 0).text(): w.summary_table.item(r, 1).text() for r in range(w.summary_table.rowCount())}
    assert "µm³" in rows["细胞体积中位数"] and "三维分割" in rows["分割方法"]
    w.z_mode.setCurrentIndex(w.z_mode.findData("plane"))
    w.z_slider.setValue(2)
    near_top = w._labels_2d()[0]
    w.z_slider.setValue(10)
    cells_z, _n = w._labels_2d()
    assert cells_z.max() > 0 and np.array_equal(cells_z, w.result.segmentation.cells[10])
    assert (near_top > 0).sum() < (cells_z > 0).sum()  # the outlines follow the plane
    w.z_mode.setCurrentIndex(w.z_mode.findData("project"))
    assert w.volume_view._labels is not None
    out = w.export_csv(tmp_path / "v.csv")
    lab = tifffile.imread(out.with_suffix(".labels.tif"))
    assert lab.shape == st.shape[1:] and lab.max() == t.cells.max()
    w.analyse_combo.setCurrentIndex(w.analyse_combo.findData("max"))
    assert w.result is None and w.volume_view._labels is None
    w.close()


def test_unknown_bit_depth_asks_the_user_and_the_choice_is_used(app):
    """A 16-bit file without the camera's bit depth: a warning names the likely depth (12 bit);
    choosing it sets the saturation level and goes into the settings that are run."""
    from vexel.packs.fluo.io import from_array
    from vexel.ui.fluo_window import FluoWindow

    img, _ = cells_image(128, 6, seed=2)
    w = FluoWindow()
    w.show()
    w.set_image(from_array(img, list(NAMES)))
    app.processEvents()
    assert not w.bit_row.isHidden() and not w.bit_hint.isHidden() and "12" in w.bit_hint.text()
    assert w.img.saturation == 65535.0
    w.bit_combo.setCurrentIndex(w.bit_combo.findData(12))
    assert w.img.saturation == 4095.0 and w.bit_hint.isHidden()
    w.choose_workflow("cells") if hasattr(w, "choose_workflow") else w.workflow_buttons["cells"].click()
    assert w.current_settings().bit_depth_override == 12
    # a file that records it: no warning, the row shows where the depth came from
    w.set_image(from_array(img, list(NAMES), bit_depth=12))
    app.processEvents()
    assert not w.bit_row.isHidden() and w.bit_hint.isHidden() and w.bit_combo.currentData() is None
    w.close()


def test_panel_is_an_accordion_with_one_line_per_folded_step(app, tmp_path):
    """U4 → UI1: the five steps every module has, one open at a time. Opening the image opens
    ② 预处理 when the bit depth must be chosen, else ③ 分析; choosing a workflow opens ③; a run
    opens ④. A folded step shows one line of what it did."""
    from vexel.packs.fluo.io import from_array
    from vexel.ui.fluo_window import FluoWindow

    img, _ = cells_image(128, 6, seed=2)
    w = FluoWindow()
    w.show()
    w.set_image(from_array(img, list(NAMES)))
    app.processEvents()
    assert w.steps.current() == "prep" and w.bit_hint.isVisible()  # the bit depth is to choose
    assert w.steps.is_locked("results")  # nothing to show yet: greyed out, the reason on hover
    w.open_step("analysis")
    assert w.step_pages.currentIndex() == 1
    assert "128 × 128" in w.steps.summary("import") and "位深待选" in w.steps.summary("prep")
    w.bit_combo.setCurrentIndex(w.bit_combo.findData(12))
    assert "12 位" in w.steps.summary("prep")
    w.choose_workflow("cells")
    assert w.steps.current() == "analysis" and w.next_btn.text() == "下一步 ›"
    assert not w.next_btn.isEnabled() and "运行" in w.next_btn.toolTip()  # one 运行: the panel's
    assert w.run(wait=True)
    app.processEvents()
    assert w.run_row.state == "ok" and f"{w.result.summary['cells']} 个细胞" in w.run_row.status.text()
    assert w.steps.current() == "results"
    n = w.result.summary["cells"]
    assert w.steps.summary("analysis").startswith("细胞与强度") and f"{n} 个细胞" == w.steps.summary("results").split(" · ")[0]
    w.open_step("prep")
    lab = w.steps._summaries["results"]
    assert lab.isVisibleTo(w) and f"{n} 个细胞" in lab.text()
    # 下一步 walks the steps; ⑤ 报告 ✓ after an export
    w.go_step(1)
    w.go_step(1)
    assert w.steps.current() == "results"
    w.go_step(1)
    assert w.steps.current() == "report" and not w.next_btn.isEnabled()
    w.export_csv(tmp_path / "c.csv")
    assert w._step_status()["report"] == "done"
    w.close()


def test_bleed_through_from_single_stain_controls_in_the_window(app, tmp_path):
    """P10: 串扰校正 → 用单染对照计算… fills the mixing matrix the run uses, says where the most
    light goes, and marks a result as out of date."""
    import tifffile

    from vexel.packs.fluo.io import from_array
    from vexel.synthetic.fluo import single_stain_control
    from vexel.ui.fluo_window import FluoWindow

    img, _ = cells_image(128, 6, seed=2)
    w = FluoWindow()
    w.show()
    w.set_image(from_array(img, list(NAMES)))
    assert not w.mixing_row.isHidden() and w.mixing_status.text() == "未校正"
    w.choose_workflow("cells")
    assert w.run(wait=True)
    for d in (0, 2):
        tifffile.imwrite(tmp_path / f"c{d}.tif", single_stain_control(d), imagej=True, metadata={"axes": "CYX"})
    dlg = w.open_mixing_dialog({0: tmp_path / "c0.tif", 2: tmp_path / "c2.tif"}, accept=True)
    assert dlg.matrix is not None and dlg.warn.isHidden()
    m = np.array(w.current_settings().mixing)
    assert m[1, 0] == pytest.approx(0.15, abs=0.015) and m[3, 2] == pytest.approx(0.15, abs=0.015)
    assert "已校正（单染对照）" in w.mixing_status.text() and w._stale
    bad = w.open_mixing_dialog({0: tmp_path / "c0.tif"}, accept=False)  # a control with three channels
    tifffile.imwrite(tmp_path / "three.tif", single_stain_control(0)[:3], imagej=True, metadata={"axes": "CYX"})
    bad.set_control(0, tmp_path / "three.tif")
    assert bad.compute() is None and "通道" in bad.warn.text()
    bad.close()
    w.close()


@pytest.mark.parametrize("nuclear", [True, False])
def test_live_dead_workflow_in_the_window(app, nuclear):
    """F5: 活/死染色 guesses the stains, gives the viability in the results and in the folded
    ③ 结果 line; the cell table names each cell's state."""
    from vexel.packs.fluo.io import from_array
    from vexel.synthetic.fluo import VIABILITY_NAMES, viability_image
    from vexel.ui.fluo_window import FluoWindow

    img, t = viability_image(256, 24, seed=1, dead_fraction=0.3, nuclear=nuclear)
    w = FluoWindow()
    w.show()
    w.set_image(from_array(img, VIABILITY_NAMES if nuclear else VIABILITY_NAMES[1:]))
    assert w.choose_workflow("viability")
    assert not w.viability_row.isHidden()
    assert (w.live_combo.currentText(), w.dead_combo.currentText()) == ("Calcein", "PI")
    s = w.current_settings()
    assert (s.nuclear is None) == (not nuclear)
    assert w.run(wait=True)
    rows = {w.summary_table.item(r, 0).text(): w.summary_table.item(r, 1).text() for r in range(w.summary_table.rowCount())}
    assert rows["存活率"].endswith("%") and int(rows["死细胞"]) >= 5
    assert "存活率" in w.steps.summary("results")
    header = [w.cell_table.horizontalHeaderItem(c).text() for c in range(w.cell_table.columnCount())]
    col = header.index("活/死")
    assert {w.cell_table.item(r, col).text() for r in range(w.cell_table.rowCount())} <= {"活", "死", "濒死", "未染色"}
    w.close()


def test_channels_side_by_side_with_outlines_and_export(app, tmp_path):
    """U5: 视图 → 通道并排显示 shows each visible channel alone plus the merge, repeats the
    outlines on every tile, reports positions within a tile, and 导出当前显示的图 saves it."""
    from qtpy.QtGui import QImage

    from vexel.packs.fluo.io import from_array
    from vexel.ui.fluo_canvas import TILE_GAP, tile_layout
    from vexel.ui.fluo_window import FluoWindow

    assert [tile_layout(n) for n in (1, 2, 4, 5, 6, 9)] == [1, 2, 4, 3, 3, 3]
    img, _ = cells_image(128, 6, seed=2)
    w = FluoWindow()
    w.show()
    w.set_image(from_array(img, list(NAMES)))
    w.choose_workflow("cells")
    assert w.run(wait=True)
    w.side_by_side_act.setChecked(True)
    v = w.view
    assert v.tile_size == (128, 128) and len(v.tile_corners) == 5  # 4 channels + merge, 3 x 2
    assert v.shape == (2 * 128 + TILE_GAP, 3 * 128 + 2 * TILE_GAP)
    labels = [it.text() for it in v._tile_items if hasattr(it, "text")]
    assert labels == list(NAMES) + ["合并"]
    assert sum(1 for it in v._tile_items if it.data(0) == "outline") >= 4  # outlines on the other tiles
    x, y = v.tile_corners[4]
    assert v.to_tile(y + 10, x + 20) == (10, 20) and v.to_tile(130, 5) is None  # in the gap
    w.channel_rows[1]["visible"].setChecked(False)  # hide Actin: 3 channels + merge, one row
    assert len(v.tile_corners) == 4 and v.shape == (128, 4 * 128 + 3 * TILE_GAP)
    out = tmp_path / "view.png"
    assert v.render_png(str(out)) and QImage(str(out)).width() == 4 * 128 + 3 * TILE_GAP
    w.side_by_side_act.setChecked(False)
    assert v.tile_size is None and v.shape == (128, 128) and not v._tile_items
    w.close()


def test_progress_is_shown_under_the_open_step(app):
    """U4: what is running is shown in the panel, at the end of the open step, not under the image."""
    from vexel.packs.fluo.io import from_array
    from vexel.ui.fluo_window import FluoWindow

    img, _ = cells_image(128, 6, seed=2)
    w = FluoWindow()
    w.show()
    w.set_image(from_array(img, list(NAMES)))
    w.choose_workflow("cells")
    lay = w.steps.layout()
    assert w.task_bar.compact and lay.indexOf(w.task_bar) == lay.indexOf(w.step_pages) + 1  # under the open page
    assert lay.indexOf(w.step_pages) == lay.indexOf(w.steps._rows["analysis"]) + 1
    w.run(wait=True)
    assert w.steps.current() == "results"
    assert lay.indexOf(w.step_pages) == lay.indexOf(w.steps._rows["results"]) + 1
    assert lay.indexOf(w.task_bar) == lay.indexOf(w.step_pages) + 1
    w.task_bar.begin("x", "正在分割", 4)
    w.task_bar.progress("x", 1)
    assert w.task_bar.isVisible() and w.task_bar.bar.maximum() == 4
    w.task_bar.end("x")
    assert w.task_bar.isHidden()
    w.close()


def test_edit_cell_outlines_on_the_picture_then_apply(app, tmp_path):
    """U6: 在图上修改轮廓: delete a cell by clicking it, merge two, cut one along a dragged line,
    draw a new one; undo; 应用 measures again without segmenting."""
    from vexel.packs.fluo.io import from_array
    from vexel.ui.fluo_window import FluoWindow

    img, _ = cells_image(192, 10, seed=3)
    w = FluoWindow()
    w.show()
    w.set_image(from_array(img, list(NAMES)))
    w.choose_workflow("cells")
    assert w.run(wait=True)
    n0 = w.result.summary["cells"]
    assert not w.edit_box.isHidden() and w.edit_tools.isHidden()
    w.edit_link.click()  # ④ 结果 → 修改轮廓…: ③ 分析 → 标注与训练 (UI5)
    assert w.page_switch.page() == "annotate" and w.annotate_page.isVisible() and not w.analyze_page.isVisible()
    assert w.annotate_page.titles == ["范围", "标注", "训练"] and not w.annotate_page.train.train_btn.isEnabled()
    assert not w.edit_tools.isHidden() and w.view.edit_tool == "delete" and not w.side_by_side_act.isEnabled()
    w.show_analysis_page("analyze")  # away and back: the tools stop, the editor waits
    assert w.view.edit_tool is None and w._edit is not None
    w.page_switch.buttons["annotate"].click()
    assert w.view.edit_tool == "delete"
    cells = w.result.segmentation.cells
    ids = sorted(set(np.unique(cells)) - {0})
    centre = lambda k: tuple(int(v) for v in np.argwhere(cells == k).mean(axis=0))  # noqa: E731
    w._edit_click(*centre(ids[0]))  # 删除
    assert w.edit_status.text() == "1 处修改，未应用" and ids[0] not in w._edit.cells
    w.set_edit_tool("merge")
    w._edit_click(*centre(ids[1]))
    assert w._edit.first == ids[1]
    w._edit_click(*centre(ids[2]))
    assert ids[2] not in w._edit.cells and w._edit.n_changes == 2
    w.undo_edit()
    assert ids[2] in w._edit.cells and w._edit.n_changes == 1
    assert w.redo_any() and ids[2] not in w._edit.cells  # Ctrl+Shift+Z while editing
    assert w.undo_any() and ids[2] in w._edit.cells  # Ctrl+Z while editing
    y, x = centre(ids[3])
    w.set_edit_tool("split")
    w.view.line_drawn.emit(y - 40.0, float(x), y + 40.0, float(x))
    assert w._edit.n_changes == 2
    assert w.apply_edits()
    assert w.result.summary["cells"] == n0 - 1 + 1  # one deleted, one cut in two
    assert "edited" in w.result.segmentation.used and w.edit_tools.isHidden() and w.view.edit_tool is None
    assert w.page_switch.page() == "analyze" and w.step_pages.currentIndex() == 2  # the new numbers under ④ 结果
    assert w.cell_table.rowCount() == w.result.summary["cells"]
    edited = w.result
    rec = w.export_csv(tmp_path / "e.cells.csv").with_suffix(".summary.json")
    assert json.loads(rec.read_text(encoding="utf-8"))["edits"]["labels"]  # the export is a run record with the edited outlines
    assert (tmp_path / "e.cells.labels.tif").exists()
    assert w.undo_any()  # Ctrl+Z after applying: the labels and the measurements before the edits
    assert w.result.summary["cells"] == n0 and w.cell_table.rowCount() == n0 and "edited" not in w.result.segmentation.used
    assert w.redo_any() and w.result is edited
    w.close()


def test_prep_switches_feed_the_settings_and_survive_choosing_a_workflow(window, tmp_path):
    """② 预处理: the buttons (flat field, background, denoising, deconvolution, registration) feed
    the settings and stay when a workflow is chosen; the optics from the file (none here: stated as
    assumed), a PSF made from a bead image, the advanced measurement switch."""
    from scipy import ndimage as ndi

    w = window
    w.open_step("prep")
    strip = w.prep_strip
    assert w._prep_on == {"fluo_background"}  # as before: the background subtracted, radius from the workflow
    flat = tmp_path / "flat.tif"
    tifffile.imwrite(flat, np.ones((256, 256), np.float32))
    assert w.choose_flat(str(flat)) and w.flat_box.isChecked()
    w.register_box.click()  # on, and its reference channel
    assert w.register_box.isChecked() and strip.is_shown("fluo_register") and w.register_combo.isVisibleTo(w)
    w.register_combo.setCurrentIndex(0)
    strip.buttons["fluo_denoise"].click()  # on: Gaussian, the catalog's first method
    strip.buttons["fluo_deconvolve"].click()  # on: Richardson–Lucy; its short form shows
    assert strip.current == "fluo_deconvolve" and list(strip.form.widgets) == ["decon", "decon_iterations", "decon_fidelity", "decon_sparsity", "psf_source"]
    assert not strip.form.widgets["decon_fidelity"][1].isVisibleTo(w)  # 稀疏反卷积's own settings: shown for it only
    assert "文件没有记录" in w.psf_label.text()
    strip.form.widgets["decon_iterations"][1].setValue(10)
    w.choose_workflow("cells")  # the workflow's defaults leave the prep steps alone
    s = w.current_settings()
    assert s.flat_path == str(flat) and s.register_to == 0 and s.denoise == "gaussian"
    assert s.decon == "rl" and s.decon_iterations == 10 and s.psf_source == "theoretical"
    assert s.na == pytest.approx(w.na_spin.value()) and s.modality == "widefield" and not s.measure_deconvolved
    assert s.background_radius and s.background_radius > 0  # 自动: the workflow's, from the nucleus size
    assert w.run(wait=True)
    log = w.result.prep_log
    assert any(line.startswith("deconvolution 2D") for line in log) and any(line.startswith("flat field") for line in log)
    assert any(line.startswith("registration") for line in log)
    # a PSF from a bead image
    beads = np.full((128, 128), 100.0, np.float32)
    for y, x in ((30, 30), (30, 95), (95, 30), (95, 95), (62, 62)):
        beads[y, x] += 40000
    beads = np.random.default_rng(0).poisson(ndi.gaussian_filter(beads, 1.3)).astype(np.uint16)
    bead_path = tmp_path / "beads.tif"
    tifffile.imwrite(bead_path, beads)
    out = w.psf_from_bead_image(str(bead_path), out=str(tmp_path / "beads_psf.tif"))
    assert out and Path(out).exists() and strip.form.values()["psf_source"] == "file"
    w.measure_decon_box.setChecked(True)
    s = w.current_settings()
    assert s.psf_source == "file" and s.psf_path == out and s.measure_deconvolved
    from vexel.packs.fluo import analysis as an

    w._prep_from_settings(an.Settings())  # a record without corrections switches them off
    assert w._prep_on == {"fluo_background"} and not w.flat_box.isChecked() and not w.register_box.isChecked()
    assert not strip.buttons["fluo_deconvolve"].isChecked() and strip.current is None


def test_restoration_inputs_round_trip_through_the_settings(window):
    """Denoising, deconvolution and background come from the shared catalog (the short form under
    each button): a record's settings go into the steps and come back unchanged, with the same keys."""
    from vexel.packs.fluo import analysis as an

    w = window
    strip = w.prep_strip
    w.choose_workflow("cells")
    keys = set(w.current_settings().to_dict())
    assert keys == set(an.Settings().to_dict())
    rec = an.Settings(denoise="median", denoise_strength=2.4, decon="rl", decon_iterations=77, psf_source="theoretical",
                      na=1.3, immersion="oil", modality="confocal", measure_deconvolved=True,
                      background_method="tophat", background_radius=35.0)  # fmt: skip
    w._prep_from_settings(an.Settings.from_dict(rec.to_dict()))
    assert w._prep_on == {"fluo_background", "fluo_denoise", "fluo_deconvolve"}
    strip.select("fluo_deconvolve")
    assert strip.form.layout.isRowVisible(strip.form.widgets["decon_iterations"][1])
    assert not w.optics_row.isHidden() and not w.psf_file_btn.isEnabled()
    s = w.current_settings()
    for key in ("denoise", "denoise_strength", "decon", "decon_iterations", "psf_source", "na", "immersion", "modality",
                "measure_deconvolved", "background_method", "background_radius"):  # fmt: skip
        want = getattr(rec, key)
        assert getattr(s, key) == (pytest.approx(want) if isinstance(want, float) else want), key
    assert s.decon_tv == 0.0 and set(s.to_dict()) == keys  # TV has no input on the page: left at its default
    assert isinstance(s.decon_iterations, int) and isinstance(s.denoise_strength, float)
    w._prep_from_settings(an.Settings(decon="wiener", psf_source="file", psf_path="beads_psf.tif"))
    strip.select("fluo_deconvolve")
    assert not strip.form.layout.isRowVisible(strip.form.widgets["decon_iterations"][1])  # Wiener: no iterations
    assert w.psf_file_btn.isEnabled() and w.optics_row.isHidden() and "beads_psf.tif" in w.psf_label.text()
    s = w.current_settings()
    assert (s.decon, s.psf_source, s.psf_path, s.denoise, s.na) == ("wiener", "file", "beads_psf.tif", "none", None)
    w._prep_from_settings(an.Settings(background_radius=0.0))  # a record made with 均一化 off
    assert "fluo_background" not in w._prep_on and w.current_settings().background_radius == 0.0


def test_prep_buttons_show_their_effect_and_the_curtain_compares(window):
    """A click on a step turns it on and shows its few settings; while ② is open the picture is
    the preprocessed image (computed in the background) and 卷帘 shows the picture before left of
    the line; elsewhere the picture is the image as it is. A click on the step shown turns it off."""
    w = window
    strip = w.prep_strip
    w.open_step("prep")
    raw = w.view.image_item.pixmap().toImage().copy()
    strip.buttons["fluo_denoise"].click()
    assert "fluo_denoise" in w._prep_on and strip.is_shown("fluo_denoise")
    assert list(strip.form.widgets) == ["denoise", "denoise_strength"]  # no "关": the button is the switch
    assert w.wait_prep_preview() and w._preview["channels"] is not None
    assert w.view.image_item.pixmap().toImage() != raw and w.view.curtain.before is not None
    assert "预处理后" in w.preview_note.text()
    assert w.toggle_compare_split() and w.split_act.isChecked() and w.view.split == 0.5 and w.view.curtain.active()
    assert w.split_act.iconText() == "卷帘" and w.split_act in w.toolbar.actions()
    strip.form.widgets["denoise_strength"][1].setValue(3.0)  # an edit: the preview again
    assert w.wait_prep_preview() and w._preview_settings().denoise_strength == 3.0
    w.open_step("analysis")  # elsewhere: the image as it is, nothing to compare
    assert w.view.curtain.before is None and w.view.image_item.pixmap().toImage() == raw
    w.open_step("prep")
    assert w.wait_prep_preview() and w.view.curtain.before is not None
    strip.buttons["fluo_background"].click()  # on but not shown: shows it, stays on
    assert "fluo_background" in w._prep_on and strip.current == "fluo_background"
    assert strip.form.widgets["background_radius"][1].specialValueText() == "自动"
    strip.buttons["fluo_background"].click()  # the one shown: off
    assert "fluo_background" not in w._prep_on and strip.current is None
    strip.buttons["fluo_denoise"].click()
    strip.buttons["fluo_denoise"].click()
    assert not w._prep_on and w.view.curtain.before is None  # nothing on: the image as it is
    assert "不扣除背景" in w.steps.summary("prep")
    assert not w.toggle_compare_split() and w.view.split is None


def test_time_points_keep_the_workflow_and_play(app, tmp_path):
    """A time series: the T slider shows another time point without dropping the workflow, the
    channels' display or the preprocessing; a result belongs to the frame it was run on; ▶ plays."""
    from vexel.ui.fluo_window import FluoWindow

    frames = [np.roll(cells_image(160, 6, seed=1)[0], 5 * t, axis=-1) for t in range(4)]
    path = tmp_path / "series.ome.tif"
    tifffile.imwrite(path, np.stack(frames).astype(np.uint16), ome=True, metadata={"axes": "TCYX", "Channel": {"Name": NAMES}})
    w = FluoWindow()
    w.show()
    try:
        assert w.open_path(path, offer=False)
        assert w.img.n_timepoints == 4 and not w.ts_bar.isHidden() and w.t_slider.maximum() == 3 and w.t_play.isVisibleTo(w)
        w.choose_workflow("cells")
        w.prep_strip.buttons["fluo_denoise"].click()
        w.ranges[1] = (5.0, 900.0)
        assert w.run(wait=True) and w.result is not None
        first = w.img.channels.copy()
        w.t_slider.setValue(2)
        assert w.img.timepoint == 2 and not np.array_equal(w.img.channels, first)
        assert w.workflow == "cells" and w.result is None and "fluo_denoise" in w._prep_on and w.ranges[1] == (5.0, 900.0)
        assert "3 / 4" == w.t_label.text() and "时间帧 3" in w.statusBar().currentMessage()
        w.t_play.setChecked(True)
        w._play_step()
        assert w.t_slider.value() == 3
        w._play_step()
        assert w.t_slider.value() == 0  # loops
        w.t_play.setChecked(False)
        assert not w._t_timer.isActive() and w.t_play.text() == "▶"
        assert len(w._t_cache) >= 2  # frames read once are kept
    finally:
        w.close()


def test_flat_field_that_does_not_fit_a_new_image_is_switched_off(window, tmp_path):
    from vexel.packs.fluo.io import from_array

    w = window
    flat = tmp_path / "flat.tif"
    tifffile.imwrite(flat, np.ones((256, 256), np.float32))
    assert w.choose_flat(str(flat)) and w.flat_box.isChecked()
    img, _ = cells_image(256, 10, seed=3)
    w.set_image(from_array(img, NAMES, pixel_size=0.325))  # the same size: kept
    assert w.flat_box.isChecked()
    small, _ = cells_image(128, 4, seed=4)
    w.set_image(from_array(small, NAMES, pixel_size=0.325))
    assert not w.flat_box.isChecked() and w._flat_path is None
    assert "不符" in w.flat_label.text() and "平场图大小" in w.flat_label.toolTip()


def test_suggestions_without_a_sentence_click_to_fill_and_log(window, monkeypatch):
    """用文字描述 with no sentence: facts from the metadata, at most three clickable suggestions with
    reasons, workflows the channels cannot run listed with what is missing; a click fills in the
    settings without running; each suggestion and the final choice go to the local JSONL log
    (no pixels, no paths), and a later change of workflow is logged as such."""
    from vexel.core import suggestion_log
    from vexel.packs.fluo.io import from_array
    from vexel.synthetic.fluo import VIABILITY_NAMES, viability_image

    w = window
    w.workflow_tiles.describe.click()  # opening the box suggests at once
    card = w.suggest_card
    assert not card.isHidden() and 1 <= len(card.buttons) <= 3
    assert "DAPI：核" in card.facts.text() and "0.325 µm/px" in card.facts.text()
    assert "活/死染色" in card.excluded.text() and "viability" not in card.buttons
    first = next(iter(card.buttons))
    assert "DAPI 是核染色" in card.buttons[first].text()
    card.buttons[first].click()
    assert w.workflow == first and w.result is None and card.buttons[first].isChecked()
    assert "还没有运行" in w.describe_box.status.text()
    lines = suggestion_log.read("fluo")
    assert len(lines) == 1 and lines[0]["chosen"] == first and lines[0]["via"] == "suggestion" and lines[0]["rank"] == 1
    assert lines[0]["names"] == NAMES and "path" not in json.dumps(lines[0]) and str(w.path) not in json.dumps(lines[0])
    other = next(k for k in ("coloc", "spots", "nuclei") if k != first)
    w.choose_workflow(other)
    assert suggestion_log.read("fluo")[-1] == {**suggestion_log.read("fluo")[-1], "event": "changed", "from": first, "to": other}

    img, _ = viability_image(128, 8, seed=1)
    w.set_image(from_array(img, VIABILITY_NAMES, pixel_size=0.5))  # the box is open: new suggestions
    assert next(iter(w.suggest_card.buttons)) == "viability"
    assert "Calcein" in w.suggest_card.buttons["viability"].text() and "PI" in w.suggest_card.buttons["viability"].text()

    from vexel.core.config import set_config

    set_config(suggestion_log.CONFIG_KEY, False)  # 偏好设置 → 工作流 → 建议记录 off
    n = len(suggestion_log.read())
    w.suggest_card.buttons["viability"].click()
    assert w.workflow == "viability" and len(suggestion_log.read()) == n


def test_suggestion_question_for_generic_channel_names(window):
    """C1/C2: the roles are guesses (said so), and one multiple-choice question is asked."""
    from vexel.packs.fluo.io import from_array

    img, _ = cells_image(128, 4, seed=3)
    w = window
    w.set_image(from_array(img[:2], ["C1", "C2"], pixel_size=0.325))
    w.describe_workflow("")
    card = w.suggest_card
    assert "C1/C2" in card.facts.text() and not card.question.isHidden() and not card.other_btn.isHidden()
    assert w.describe_box.status.text() == card.question.text()
    card.other_btn.click()  # 其他（写一句）: back to the sentence
    assert w.describe_workflow("共定位") is None and "但这张图" in w.describe_box.status.text()  # one marker only
    assert w.describe_workflow("每个细胞的强度") == "cells"


def test_preferences_switch_turns_the_suggestion_log_off(app, monkeypatch):
    from vexel.core import suggestion_log
    from vexel.ui.preferences import PreferencesDialog, load_prefs

    d = PreferencesDialog(load_prefs())
    assert d.log_suggestions.isChecked() and suggestion_log.enabled()
    d.log_suggestions.setChecked(False)
    d._accept()
    assert not suggestion_log.enabled() and suggestion_log.append("fluo", {"x": 1}) is None
    assert not PreferencesDialog(load_prefs()).log_suggestions.isChecked()


def test_suggestions_follow_the_3d_choice(window):
    """A z-stack is analysed as its maximum projection by default, where every workflow can run;
    分析用 → 三维 suggests again without spots, colocalisation and live/dead (run_3d refuses them)."""
    from vexel.packs.fluo.io import from_array

    w = window
    img, _ = cells_image(96, 3, seed=5)
    stack = np.stack([img * (0.5 + 0.1 * z) for z in range(5)], axis=1)  # (C, Z, Y, X)
    w.set_image(from_array(stack, NAMES, pixel_size=0.325, axes="CZYX"))
    assert w.analyse_combo.currentData() == "max"
    w.workflow_tiles.describe.click()
    assert "z-stack 5 层" in w.suggest_card.facts.text() and "斑点计数" not in w.suggest_card.excluded.text()
    w.analyse_combo.setCurrentIndex(w.analyse_combo.findData("3d"))
    text = w.suggest_card.excluded.text()
    assert all(n in text for n in ("斑点计数", "共定位", "活/死染色")) and "三维分析暂不支持" in text
    assert not {"spots", "coloc", "viability"} & set(w.suggest_card.buttons)


def test_a_file_without_a_pixel_size_gets_one_typed_in_prep(app, tmp_path):
    """The theoretical PSF of 反卷积 needs the pixel size; a file without one gets it typed under
    the image line of ② 预处理 (2026-12-25: the message pointed to a field that did not exist)."""
    from vexel.packs.fluo import record as fr
    from vexel.ui.fluo_window import FluoWindow

    img, _ = cells_image(192, 8, seed=3)
    path = tmp_path / "bare.tif"
    tifffile.imwrite(path, img)  # no calibration
    w = FluoWindow()
    w._ask = lambda *_a: True
    w.show()
    try:
        assert w.open_path(path)
        w.open_step("prep")
        assert w.img.pixel_size is None and w.pixel_spin.value() == 0 and w.pixel_spin.isVisibleTo(w)
        assert not w.z_step_spin.isVisibleTo(w)  # a 2D image: no z 间距
        w.prep_strip.buttons["fluo_deconvolve"].click()
        assert "需要像素大小" in w.psf_label.text()
        w.pixel_spin.setValue(0.2)
        assert w.img.pixel_size == pytest.approx(0.2) and "0.2 µm" in w.image_label.text()
        assert "需要像素大小" not in w.psf_label.text()
        w.choose_workflow("cells")
        assert w.run(wait=True) and any(line.startswith("deconvolution 2D") for line in w.result.prep_log)
        assert fr.read_info(w.img)["pixel_size"] == pytest.approx(0.2)  # 重新运行 replays with it
        w.pixel_spin.setValue(0.25)  # a new value: the µm of the last result are wrong
        assert w.result is None and w.img.pixel_size == pytest.approx(0.25)
        other = tmp_path / "other.tif"
        tifffile.imwrite(other, img)
        assert w.open_path(other) and w.img.pixel_size is None and w.pixel_spin.value() == 0  # another file forgets it
    finally:
        w.close()


def test_sparse_deconvolution_in_prep(window):
    """② 反卷积 → 稀疏反卷积: its 保真度 and 稀疏度 show for it only, go into the settings and come back
    from a record; 运行 records what it did."""
    from vexel.packs.fluo import analysis as an

    w = window
    w.open_step("prep")
    strip = w.prep_strip
    strip.buttons["fluo_deconvolve"].click()
    form = strip.form.widgets
    form["decon"][1].setCurrentIndex(form["decon"][1].findData("sparse"))
    assert form["decon_fidelity"][1].isVisibleTo(w) and form["decon_sparsity"][1].isVisibleTo(w) and form["decon_iterations"][1].isVisibleTo(w)
    form["decon_sparsity"][1].setValue(0.05)
    form["decon_iterations"][1].setValue(8)
    w.choose_workflow("cells")
    s = w.current_settings()
    assert (s.decon, s.decon_fidelity, s.decon_sparsity, s.decon_iterations) == ("sparse", 0.0, 0.05, 8)
    assert w.run(wait=True) and any(line.startswith("deconvolution 2D: sparse-Hessian") for line in w.result.prep_log)
    w._prep_from_settings(an.Settings(decon="sparse", decon_fidelity=120.0, decon_sparsity=0.1))
    s = w.current_settings()
    assert (s.decon, s.decon_fidelity, s.decon_sparsity) == ("sparse", 120.0, 0.1)
    form["decon"][1].setCurrentIndex(form["decon"][1].findData("rl"))
    assert not form["decon_fidelity"][1].isVisibleTo(w)


def test_a_cell_on_the_picture_and_its_table_row_pick_each_other(window):
    w = window
    w.choose_workflow("positivity")
    assert w.run(wait=True)
    res, lab = w.result, w.result.segmentation.cells
    assert w.cell_table.selectionBehavior() == w.cell_table.SelectionBehavior.SelectRows
    # a row picked in the table outlines its cell on the picture
    w.cell_table.selectRow(2)
    cell = int(res.cells["cell"].iloc[2])
    assert w._picked_cell == cell and not w.view.selection_item.pixmap().isNull()
    assert all(not it.path().isEmpty() for it in w.view.selection_border)  # its border, at any zoom
    # a click on another cell picks its row
    other = int(res.cells["cell"].iloc[5])
    ys, xs = np.nonzero(lab == other)
    w.view.clicked.emit(int(ys[len(ys) // 2]), int(xs[len(xs) // 2]))
    assert w._picked_cell == other and w.cell_table.selectionModel().selectedRows()[0].row() == 5
    # the background drops the pick
    by, bx = np.argwhere(lab == 0)[0]
    w.view.clicked.emit(int(by), int(bx))
    assert w._picked_cell is None and not w.cell_table.selectionModel().selectedRows()
    assert w.view.selection_item.pixmap().isNull() and w.view.selection_border[0].path().isEmpty()
    # the editing tools keep their clicks
    w.view.edit_tool = "delete"
    w.view.clicked.emit(int(ys[0]), int(xs[0]))
    assert w._picked_cell is None
    w.view.edit_tool = None
