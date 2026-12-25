"""Every module window follows the same shell (``docs/plan_ui_unification.md`` §3–4): the same
five steps, 上一步 / 跳过此步 / 下一步, the layer panel open by default, the same menus and toolbar
start, the same side-panel width. What only the analysis or the preset workflows change is left to
each module.

What is not unified yet is marked ``xfail`` with the step that does it (``_params``); each step turns
its marks into passes. ``strict=True``: a mark that starts passing fails the run, so it is removed
when its step lands. Since UI4 every module passes every column.
"""

from __future__ import annotations

from pathlib import Path

import pytest

STEP_NAMES = ["导入", "预处理", "分析", "结果", "报告"]
MODULES = ["sem", "fluo", "droplet"]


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


def _window(module: str):
    if module == "sem":
        from vexel.ui.sem_window import SemWindow

        return SemWindow()
    if module == "fluo":
        from vexel.ui.fluo_window import FluoWindow

        return FluoWindow()
    from vexel.ui.main_window import MainWindow

    return MainWindow()


def _step_panel(w):
    from vexel.ui.shell.steps import StepPanel

    found = w.findChildren(StepPanel)
    return found[0] if found else None


def _todo(module: str, todo: dict[str, str]):
    """``module`` with an xfail mark when it is listed in ``todo`` (module -> the step that fixes it)."""
    if module in todo:
        return pytest.param(module, marks=pytest.mark.xfail(reason=f"not unified yet ({todo[module]})", strict=True))
    return module


def _params(todo: dict[str, str]):
    return [_todo(m, todo) for m in MODULES]


@pytest.fixture
def window(app, request):
    w = _window(request.param)
    w.show()
    app.processEvents()
    yield w
    w.close()


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_five_steps_with_the_same_names(window):
    from vexel.ui.shell.steps import STEP_KEYS, step_name

    panel = _step_panel(window)
    assert panel is not None
    assert [step_name(k) for k in STEP_KEYS] == STEP_NAMES
    for i, key in enumerate(STEP_KEYS):
        text = panel.button(key).text()
        assert STEP_NAMES[i] in text and "①②③④⑤"[i] in text


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_back_skip_next_under_the_steps(window):
    for name, text in (("prev_btn", "上一步"), ("skip_btn", "跳过"), ("next_btn", "下一步")):
        assert text in getattr(window, name).text()


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_layer_panel_open_by_default(window):
    from vexel.ui.layer_panel import LayerDock

    docks = window.findChildren(LayerDock)
    assert docks and docks[0].isVisible()


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_side_panel_width_is_the_same(window):
    panel = _step_panel(window)
    assert panel is not None
    side = panel.parentWidget()
    assert side.minimumWidth() == side.maximumWidth() == 390  # zh; 450 in English


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_same_menus_in_the_same_order(window):
    assert [a.text() for a in window.menuBar().actions()] == ["文件", "编辑", "视图", "帮助"]


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_file_menu_starts_with_open(window):
    first = next(a for a in window.menuBar().actions()[0].menu().actions() if not a.isSeparator())
    assert first.text() == "打开…" and first.shortcut().toString() == "Ctrl+O"


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_toolbar_starts_with_open(window):
    from qtpy.QtWidgets import QToolBar

    bars = window.findChildren(QToolBar)
    assert bars and "打开" in bars[0].actions()[0].text()


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_toolbar_view_group_is_the_same(window):
    """UI6: 适应窗口 then 标注 (H) next to it in every toolbar; a module's own view switch (卷帘, 并排) after them."""
    from qtpy.QtWidgets import QToolBar

    acts = [a for a in window.findChildren(QToolBar)[0].actions() if not a.isSeparator() and a.isVisible()]
    texts = [a.iconText() for a in acts]
    i = texts.index("适应窗口")
    assert texts[i + 1] == "标注" and acts[i + 1].shortcut().toString() == "H" and acts[i + 1].isCheckable()
    # UI7: 标注 ▾, its arrow opens the 图层 panel
    menu = window.annotate_button.menu()
    assert window.annotate_button.defaultAction() is acts[i + 1] or window.annotate_button.actions()[0] is acts[i + 1]
    assert [a.text() for a in menu.actions()] == ["图层面板"]


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_same_step_and_run_keys(window):
    """UI7 (plan §3.8): Ctrl+Enter 运行, Alt+S 跳过此步, Alt+← / Alt+→ 上一步 / 下一步 in every module."""
    from qtpy.QtGui import QAction

    keys = {k.toString() for a in window.findChildren(QAction) for k in a.shortcuts()}
    assert {"Ctrl+Return", "Alt+S", "Alt+Left", "Alt+Right", "H", "Ctrl+0", "Ctrl+O"} <= keys


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_pointer_position_value_and_zoom_bottom_right(window, app):
    """UI7 (plan §3.1): x, y · value · zoom in a label at the right of the status bar, in every module."""
    from qtpy.QtCore import QPoint
    from qtpy.QtTest import QTest

    assert window.pointer_label.parent() is not None and window.pointer_label.text() == ""
    window.resize(1200, 800)
    window.show()
    assert window.open_sample()
    for _ in range(20):
        app.processEvents()
    view = window._pointer_view
    view.fit()
    p = view.mapFromScene(view.sceneRect().center())
    # Qt drops a move to where the pointer already is, and the same spot in the previous module's window counts
    QTest.mouseMove(view.viewport(), QPoint(p.x() + 1, p.y() + 1))
    QTest.mouseMove(view.viewport(), QPoint(p.x(), p.y()))
    app.processEvents()
    text = window.pointer_label.text()
    assert text.startswith("x ") and ", y " in text and text.endswith("%"), text


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_image_and_chart_pages_above_the_image(window):
    """UI8 (decision 2 of 12-21): 图像 | 图表 above the image area in every module, 视图 → 图像 (Ctrl+1) ·
    图表 (Ctrl+2); 图表 greyed out before a result, its tooltip saying what to do first."""
    bar = window.page_bar
    assert list(bar.buttons)[:2] == ["image", "charts"] and [b.text() for b in bar.buttons.values()][:2] == ["图像", "图表"]
    assert bar.buttons["image"].isChecked() and not bar.buttons["charts"].isEnabled()
    assert bar.buttons["charts"].toolTip()
    view_items = {a.text(): [k.toString() for k in a.shortcuts()] for a in _menu(window, "视图").actions()}
    assert view_items["图像"] == ["Ctrl+1"] and view_items["图表"] == ["Ctrl+2"]


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_status_bar_says_what_to_open(window):
    """UI6: before any image the status bar says what kind of file to open, in every module."""
    assert window.statusBar().isVisible() or not window.isVisible()
    assert "打开" in window.statusBar().currentMessage()


def _items(menu) -> list[str]:
    return [a.text() for a in menu.actions() if not a.isSeparator() and a.isVisible()]


def _menu(window, title: str):
    return next(a.menu() for a in window.menuBar().actions() if a.text() == title)


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_shared_menu_items_in_their_places(window):
    file_items, edit_items = _items(_menu(window, "文件")), _items(_menu(window, "编辑"))
    assert file_items[:3] == ["打开…", "最近打开", "载入记录…"] and file_items[-1] == "关闭窗口"
    # UI7: 导出… · (批量分析…) · 模型… at the end, the module's items between
    tail = [t for t in file_items[3:] if t in ("导出…", "模型…", "模型（导入、删除）…") or t.startswith("批量分析")]
    assert tail[0] == "导出…" and tail[-1].startswith("模型") and file_items.index("导出…") > max(
        (i for i, t in enumerate(file_items) if t not in tail and t != "关闭窗口"), default=0
    )
    assert edit_items[:2] == ["撤销", "重做"] and edit_items[-1] == "偏好设置与快捷键…"
    view_items = _items(_menu(window, "视图"))
    shared = [t for t in view_items if t in ("图层面板", "适应窗口", "左右对比卷帘", "显示比例尺", "外观")]
    assert view_items[: len(shared)] == shared and shared[:2] == ["图层面板", "适应窗口"] and "外观" in shared
    assert view_items[-1].startswith("质控与审计")
    assert _items(_menu(window, "帮助")) == ["快捷键速查…", "示例数据", "AI 规划服务…", "诊断包…", "English"]


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_same_shortcuts(window):
    from qtpy.QtGui import QKeySequence

    def keys(title: str, text: str) -> list[str]:
        act = next(a for a in _menu(window, title).actions() if a.text() == text)
        return [k.toString() for k in act.shortcuts()]

    assert keys("文件", "打开…") == [QKeySequence(QKeySequence.StandardKey.Open).toString()] or "Ctrl+O" in keys("文件", "打开…")
    assert keys("编辑", "撤销")[0] == "Ctrl+Z" and keys("编辑", "重做") == ["Ctrl+Shift+Z", "Ctrl+Y"]
    assert keys("视图", "适应窗口") == ["Ctrl+0"]


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_empty_window_offers_open_and_sample(window):
    empty = window.empty_state
    assert empty.isVisible() and empty.open_btn.text() == "打开…" and "示例数据" in empty.sample_link.text()
    assert window.acceptDrops()


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_sample_data_opens_and_a_dropped_file_opens(window, app, tmp_path, monkeypatch):
    from qtpy.QtCore import QMimeData, QPoint, Qt, QUrl
    from qtpy.QtGui import QDropEvent

    monkeypatch.setattr(window, "_ask_load_earlier", lambda _text: False, raising=False)  # no dialog in a test
    assert window.open_sample()
    app.processEvents()
    assert not window.empty_state.isVisible()
    from pathlib import Path

    sample = Path(str(window.path))
    assert sample.parent == tmp_path / "home" / "samples"
    target = tmp_path / ("again" + "".join(sample.suffixes))
    target.write_bytes(sample.read_bytes())
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(target))])
    ev = QDropEvent(QPoint(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    window.dropEvent(ev)
    app.processEvents()
    assert str(window.path).endswith(target.name)


# -- UI3: ③ 分析 and ⑤ 报告 built from the same parts (plan §3.4) --------------------------------------


def _one(w, cls):
    found = w.findChildren(cls)
    assert len(found) == 1, (cls.__name__, len(found))
    return found[0]


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_workflows_are_icon_tiles_with_describe_last(window):
    from vexel.ui.shell.pages import DESCRIBE, DescribeBox, RecipeTiles

    tiles = _one(window, RecipeTiles)
    assert len(tiles.tiles) >= 2 and all(not b.icon().isNull() for b in tiles.tiles.values())
    assert tiles.describe is not None and tiles.describe.text().startswith(DESCRIBE) and "用文字描述" in tiles.describe.text()
    positions = [tiles.grid.getItemPosition(tiles.grid.indexOf(b))[:2] for b in [*tiles.tiles.values(), tiles.describe]]
    last = max(r * tiles.columns + c for r, c in positions[:-1])
    r, c = positions[-1]
    assert r * tiles.columns + c > last  # 用文字描述 is the last tile
    box = _one(window, DescribeBox)
    assert box.isHidden()
    tiles.describe.click()
    assert not box.isHidden() and box.plan_btn.objectName() == "primary"


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_one_model_row_with_manage(window):
    from vexel.ui.shell.pages import ModelRow

    row = _one(window, ModelRow)
    assert row.manage_btn.text() == "管理…" and row.manage_btn.toolTip()  # the drop-down fills once there is an image


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_run_row_with_the_primary_run_button(window):
    from vexel.ui.shell.pages import RunRow

    row = _one(window, RunRow)
    assert row.run_btn.text() == "运行" and row.run_btn.objectName() == "primary"


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_report_step_preview_and_the_same_exports(window):
    from vexel.ui.shell.pages import ExportStep

    step = _one(window, ExportStep)
    assert step.preview_btn.text() == "预览报告" and step.preview_btn.objectName() == "primary"
    assert [b.text() for b in step.exports] == ["导出报告…", "导出表格…", "导出标注图…"]


def test_fluo_describe_in_words_picks_the_workflow():
    from vexel.packs.fluo.goal import workflow_from_words

    cases = {
        "数一数有多少个细胞核": "nuclei", "count the nuclei": "nuclei", "每个细胞的平均强度和 CTCF": "cells",
        "Ki67 阳性比例": "positivity", "NF-κB 入核": "translocation", "count FISH spots per nucleus": "spots",
        "γH2AX 焦点": "spots", "活/死染色，算存活率": "viability", "Calcein and PI": "viability",
        "两个通道的 Pearson 共定位": "coloc",
    }  # fmt: skip
    for text, key in cases.items():
        assert workflow_from_words(text).workflow == key, text
    assert workflow_from_words("今天天气不错").workflow is None
    c = workflow_from_words("count spots in Cy5", ["DAPI", "GFP", "Cy5"])
    assert c.workflow == "spots" and c.channel == "Cy5"



@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_annotate_page_is_the_same(window):
    """UI5: ③ 分析 starts with 分析 | 标注与训练, and 标注与训练 is the shared page: ‹ 返回分析, then
    ① what is annotated · ② 标注 · ③ 训练, the tools as a grid and one primary button in ③."""
    from vexel.ui.shell.annotate import ANALYZE, ANNOTATE, AnnotatePage, PageSwitch, ToolGrid

    assert isinstance(window.page_switch, PageSwitch) and isinstance(window.annotate_page, AnnotatePage)
    assert [b.text() for b in window.page_switch.buttons.values()] == ["分析", "标注与训练"]
    page = window.annotate_page
    assert page.back_btn.text() == "‹ 返回分析" and page.titles[1:] == ["标注", "训练"]
    assert page.train.train_btn.objectName() == "primary" and page.findChildren(ToolGrid)
    shown = lambda: not page.isHidden() and not page.parentWidget().isHidden()  # noqa: E731 - SEM keeps it in a holder
    assert window.page_switch.page() == ANALYZE and not shown()
    if window.SHELL_MODULE == "sem":
        window.set_seg_page("train")
    else:
        window.show_analysis_page(ANNOTATE)
    assert window.page_switch.page() == ANNOTATE and shown()
    page.back_btn.click()
    assert window.page_switch.page() == ANALYZE and not shown()


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_recent_files(window, tmp_path):
    """UI5: 文件 → 最近打开 lists what this module opened, newest first; 示例数据 is not kept."""
    from vexel.ui.shell import recent

    window._fill_recent()
    assert [a.text() for a in window.recent_menu.actions()] == ["还没有"]
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    window._shell_remember(a)
    window._shell_remember(b)
    window._shell_remember(a)
    assert recent.load(window.SHELL_MODULE) == [a.resolve(), b.resolve()]
    window._fill_recent()
    assert [x.text() for x in window.recent_menu.actions() if not x.isSeparator()] == ["a.tif", "b.tif", "清除列表"]
    assert recent.load("other") == []
    window.open_sample()
    assert recent.load(window.SHELL_MODULE) == [a.resolve(), b.resolve()]


def test_fluo_load_record_and_one_export_dialog(app, tmp_path, monkeypatch):
    """UI7: 荧光 文件 → 载入记录… opens the record's image and runs it again; 导出… writes the format
    the file name asks for (one dialog, as in SEM and 液滴)."""
    from qtpy.QtWidgets import QFileDialog

    from vexel.packs.fluo import record
    from vexel.ui.fluo_window import FluoWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    img = record.sample(tmp_path)
    w = FluoWindow()
    assert w.open_path(img, offer=False)
    assert not w.export_any_act.isEnabled()
    w.choose_workflow("nuclei")
    assert w.run(wait=True)
    assert w.result is not None and w.export_any_act.isEnabled()
    out = tmp_path / "out" / "cells"
    out.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), "每个细胞的结果 CSV (*.csv)"))
    w.export_any_act.trigger()
    rec = out.parent / "cells.csv"
    assert rec.is_file() and rec.with_suffix(".summary.json").is_file()
    html = tmp_path / "out" / "r.html"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(html), ""))
    w.export_any_act.trigger()
    assert html.is_file()
    n = len(w.result.cells)
    w2 = FluoWindow()
    assert w2.load_record(rec.with_suffix(".summary.json"))
    assert w2.result is not None and len(w2.result.cells) == n and Path(w2.path) == Path(img)
    w.close()
    w2.close()


def test_sem_and_fluo_charts_follow_the_result(app, tmp_path, monkeypatch):
    """UI8: after a run, 图表 shows the distribution in the image area (SEM: the selected measurement's
    objects; 荧光: every cell, first the workflow's own quantity); clearing the result goes back to 图像."""
    from vexel.packs.fluo import record
    from vexel.ui.fluo_window import FluoWindow
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    from vexel.synthetic.sem import write_sem

    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w.recipe.setCurrentIndex(w.recipe.findData("particles"))
    assert w.run_analysis() is not None
    assert w.page_bar.buttons["charts"].isEnabled()
    w.page_acts["charts"].trigger()
    assert w.current_page() == "charts" and w.auto_chart.xq.currentData().startswith("eq_diameter")
    assert "A1" in w.chart_page.heading.text() and "个对象" in w.chart_page.info.text()
    cards = [c for c in w.chart_page.cards if not c.isHidden()]  # the summary cards, as the droplet dashboard's
    assert 1 <= len(cards) <= 4 and all(c.value.text() not in ("", "–") for c in cards)
    w.show_page("image")
    assert w.current_page() == "image"
    w.close()

    f = FluoWindow()
    monkeypatch.setattr(FluoWindow, "_ask", lambda self, *a, **k: True)
    assert f.open_path(record.sample(tmp_path), offer=False)
    f.choose_workflow("spots")
    assert f.run(wait=True)
    f.charts_link.click()
    assert f.current_page() == "charts" and f.cell_chart.xq.currentText().endswith("斑点数")
    titles = [c.title.text() for c in f.chart_page.cards if not c.isHidden()]
    assert titles[0] == "细胞数" and any("斑点" in t for t in titles) and len(titles) <= 4
    f.choose_workflow("nuclei")  # another workflow removes the results: back to 图像, 图表 greyed out
    assert f.current_page() == "image" and not f.page_bar.buttons["charts"].isEnabled()
    f.close()


def _toolbar_tools(w) -> list[str]:
    from qtpy.QtWidgets import QToolBar

    acts = [a for a in w.findChildren(QToolBar)[0].actions() if not a.isSeparator() and a.isVisible()]
    return [a.iconText() for a in acts[1 : [a.iconText() for a in acts].index("适应窗口")]]


def test_droplet_tools_frame_layer_and_frame_range(app):
    """UI9 (plan §3.6, 3.7, 3.5): 选择 · 量液滴 · 标记帧 on the toolbar; the 帧 layer's display range;
    marked frames in their own layer; 帧范围 on ③ 分析."""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    from vexel.ui.droplet.window import DropletWindow

    w = DropletWindow()
    w.resize(1200, 800)
    w.show()
    assert w.open_sample()
    assert _toolbar_tools(w)[:3] == ["选择", "量液滴", "标记帧"]
    v = w.frame_view
    lo, hi, _g = v.display_range()
    w.frame_hist.set_window(lo, (lo + hi) / 2, 1.5)
    assert v.display_range() == (lo, (lo + hi) / 2, 1.5)
    w.measure_act.trigger()
    a, b = v.mapFromScene(380, 128), v.mapFromScene(410, 128)
    QTest.mousePress(v.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
    QTest.mouseMove(v.viewport(), b)
    QTest.mouseRelease(v.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b)
    assert w.statusBar().currentMessage().startswith("直径") and "µm" in w.statusBar().currentMessage()
    w.mark_act.trigger()
    v.show_frame(5)
    w.mark_act.trigger()
    assert v.marked == {0, 5} and "已标记" in w.frame_bar.label.text() and w.layer_dock.rows["marks"].note.text() == "2 帧"
    w.marks_list.itemClicked.emit(w.marks_list.item(0))
    assert v.frame == 0 and w.mark_act.isChecked()
    assert w.frame_range() is None
    w.set_frame_range((11, 30))
    assert w.frame_range() == (10, 20) and "第 11–30 帧" in w.range_label.text()
    w.range_all_btn.click()
    assert w.frame_range() is None
    w.close()


def test_fluo_pick_outline_length_profile_and_region(app, tmp_path, monkeypatch):
    """UI9: 荧光's 选择 · 点选轮廓 · 长度 · 改轮廓 (one pressed at a time), the 线剖面 under the image and
    框选区域 on ③ 分析 (only the box's cells measured)."""
    import numpy as np

    from vexel.packs.fluo import record
    from vexel.ui.fluo_window import FluoWindow

    monkeypatch.setattr(FluoWindow, "_ask", lambda self, *a, **k: True)
    f = FluoWindow()
    assert f.open_path(record.sample(tmp_path), offer=False)
    assert _toolbar_tools(f)[:4] == ["选择", "点选轮廓", "长度", "改轮廓"]
    f.pick_act.trigger()  # nothing to outline before a run: back to 选择
    assert f.select_act.isChecked()
    f.choose_workflow("cells")
    assert f.run(wait=True)
    whole = f.result.summary["cells"]
    acts = [f.select_act, f.pick_act, f.length_act, f.edit_act]
    f.pick_act.trigger()
    assert f.view.edit_tool == "pick" and [a for a in acts if a.isChecked()] == [f.pick_act]
    cells = f._edit.cells
    k = int(np.bincount(cells.ravel())[1:].argmax()) + 1
    ys, xs = np.nonzero(cells == k)
    cy, cx = int(ys.mean()), int(xs.mean())
    f.set_edit_tool("delete")
    assert [a for a in acts if a.isChecked()] == [f.edit_act]
    f._edit_click(cy, cx)
    f.pick_act.trigger()
    f._edit_click(cy, cx)  # the deleted cell outlined again with a click
    assert f._edit.cells[cy, cx] > 0 and f._edit.n_changes == 2
    f._edit_click(2, 2)
    assert "找不到清楚的边界" in f.edit_hint.text()
    f.length_act.trigger()
    assert f.view.edit_tool == "length" and [a for a in acts if a.isChecked()] == [f.length_act]
    assert f.measure_line(10, 10, 10, 110) == 100.0
    assert not f.line_profile.isHidden() and len(f.line_profile.curves) == f.img.n_channels
    assert f.line_profile.csv_text().startswith("distance_px,")
    f.select_act.trigger()
    assert f.view.edit_tool is None and f.line_profile.isHidden()
    f.discard_edits()
    f.region_box_btn.click()
    assert f.view.edit_tool == "region"
    f._edit_split(0, 0, 80, 160)
    assert f.region() == (0, 0, 80, 160) and "框选" in f.region_label.text()
    assert f.run(wait=True)
    assert 0 < f.result.summary["cells"] < whole and f.result.summary["region"] == [0, 0, 80, 160]
    f.region_whole_btn.click()
    assert f.region() is None and f.current_settings().region is None
    f.close()


def test_droplet_run_layers_cells_positive_and_channel(tmp_path):
    """UI9 (plan §3.7): what the 细胞, 荧光阳性 and 流道区域 layers read from a run folder."""
    import numpy as np
    import pandas as pd

    from vexel.ui.droplet.run_layers import channel_band, read_run_layers

    t = tmp_path / "run" / "tables"
    t.mkdir(parents=True)
    rows = pd.DataFrame({"frame": [0, 0, 1, 1], "label": [1, 2, 1, 2], "centroid_y_px": [100.0] * 4,
                         "centroid_x_px": [50.0, 150.0, 60.0, 160.0], "diameter_px": [30.0] * 4})  # fmt: skip
    pd.DataFrame({"frame": [0, 1], "label": [1, 1], "y_px": [98.0, 101.0], "x_px": [52.0, 61.0], "weight": [1, 1]}).to_csv(t / "inclusions.cells.csv", index=False)
    pd.DataFrame({"frame": [0, 0, 1, 1], "label": [1, 2, 1, 2], "n_inclusions": [1, 0, 1, None]}).to_csv(t / "inclusions.table.csv", index=False)
    pd.DataFrame({"track_id": [7], "frame": [0], "centroid_x_px": [50.0]}).to_csv(t / "flags.table.csv", index=False)  # also has frame and track_id
    rows.assign(track_id=[1, 2, 1, 2]).to_csv(t / "track.table.csv", index=False)
    pd.DataFrame({"track_id": [1, 2], "positive": [True, False]}).to_csv(t / "droplets.droplets.csv", index=False)
    still = np.full((200, 300), 50.0)
    still[40:160] = 200.0  # the channel's bright interior between two walls
    lay = read_run_layers(tmp_path / "run", rows.assign(frame=rows["frame"] + 10), "x", start=10, background=still)
    assert list(lay.cells["frame"]) == [10, 11] and lay.counts == {(10, 1): 1.0, (10, 2): 0.0, (11, 1): 1.0}
    assert lay.has_positivity and lay.positive == {(10, 50), (11, 60)}
    assert lay.channel == (40.0, 160.0) and lay.channel_from_walls
    assert channel_band(np.full(200, 50.0), (85.0, 115.0)) is None  # nothing differs: the droplets' path is used instead
    lay = read_run_layers(tmp_path / "run", rows, "x")
    assert not lay.channel_from_walls and 84 <= lay.channel[0] <= 86 and 114 <= lay.channel[1] <= 116


def test_droplet_layer_rows(app):
    """UI9: the droplet layer panel lists 液滴轮廓 · 细胞 · 荧光阳性 · 可疑液滴 · 计数线 · 流道区域 · 标记的帧 · 帧."""
    from vexel.ui.droplet.window import DropletWindow

    w = DropletWindow()
    assert list(w.layer_dock.rows) == ["outlines", "cells", "positive", "flagged", "line", "channel", "marks", "frame"]
    assert not w.layer_dock.is_visible("channel") and w.layer_dock.rows["cells"].note.text() == "包裹计数运行后显示"
    w.close()


@pytest.mark.parametrize("window", MODULES, indirect=True)
def test_every_module_has_batch_analysis_in_the_file_menu(window):
    """文件 → 批量分析… in all three windows opens the shared batch window with group statistics."""
    items = _items(_menu(window, "文件"))
    batch = [t for t in items if t.startswith("批量分析")]
    assert len(batch) == 1 and items.index(batch[0]) == items.index("导出…") + 1
