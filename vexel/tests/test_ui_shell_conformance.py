"""Every module window follows the same shell (``docs/plan_ui_unification.md`` §3–4): the same
five steps, 上一步 / 跳过此步 / 下一步, the layer panel open by default, the same menus and toolbar
start, the same side-panel width. What only the analysis or the preset workflows change is left to
each module.

What is not unified yet is marked ``xfail`` with the step that does it (``_params``); each step turns
its marks into passes. ``strict=True``: a mark that starts passing fails the run, so it is removed
when its step lands. Since UI4 every module passes every column.
"""

from __future__ import annotations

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
    assert file_items[:2] == ["打开…", "最近打开"] and file_items[-1] == "关闭窗口"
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
    assert [a.text() for a in window.recent_menu.actions()] == ["（还没有）"]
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
