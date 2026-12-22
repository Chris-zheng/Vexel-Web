"""Every module window follows the same shell (``docs/plan_ui_unification.md`` §3–4): the same
five steps, 上一步 / 跳过此步 / 下一步, the layer panel open by default, the same menus and toolbar
start, the same side-panel width. What only the analysis or the preset workflows change is left to
each module.

What is not unified yet is marked ``xfail`` with the step (UI2 … UI6) that does it; each step turns
its marks into passes. ``strict=True``: a mark that starts passing fails the run, so it is removed
when its step lands.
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


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_five_steps_with_the_same_names(window):
    from vexel.ui.shell.steps import STEP_KEYS, step_name

    panel = _step_panel(window)
    assert panel is not None
    assert [step_name(k) for k in STEP_KEYS] == STEP_NAMES
    for i, key in enumerate(STEP_KEYS):
        text = panel.button(key).text()
        assert STEP_NAMES[i] in text and "①②③④⑤"[i] in text


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_back_skip_next_under_the_steps(window):
    for name, text in (("prev_btn", "上一步"), ("skip_btn", "跳过"), ("next_btn", "下一步")):
        assert text in getattr(window, name).text()


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_layer_panel_open_by_default(window):
    from vexel.ui.layer_panel import LayerDock

    docks = window.findChildren(LayerDock)
    assert docks and docks[0].isVisible()


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_side_panel_width_is_the_same(window):
    panel = _step_panel(window)
    assert panel is not None
    side = panel.parentWidget()
    assert side.minimumWidth() == side.maximumWidth() == 390  # zh; 450 in English


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_same_menus_in_the_same_order(window):
    assert [a.text() for a in window.menuBar().actions()] == ["文件", "编辑", "视图", "帮助"]


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_file_menu_starts_with_open(window):
    first = next(a for a in window.menuBar().actions()[0].menu().actions() if not a.isSeparator())
    assert first.text() == "打开…" and first.shortcut().toString() == "Ctrl+O"


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_toolbar_starts_with_open(window):
    from qtpy.QtWidgets import QToolBar

    bars = window.findChildren(QToolBar)
    assert bars and "打开" in bars[0].actions()[0].text()


def _items(menu) -> list[str]:
    return [a.text() for a in menu.actions() if not a.isSeparator() and a.isVisible()]


def _menu(window, title: str):
    return next(a.menu() for a in window.menuBar().actions() if a.text() == title)


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_shared_menu_items_in_their_places(window):
    file_items, edit_items = _items(_menu(window, "文件")), _items(_menu(window, "编辑"))
    assert file_items[0] == "打开…" and file_items[-1] == "关闭窗口"
    assert edit_items[:2] == ["撤销", "重做"] and edit_items[-1] == "偏好设置与快捷键…"
    view_items = _items(_menu(window, "视图"))
    shared = [t for t in view_items if t in ("图层面板", "适应窗口", "左右对比卷帘", "显示比例尺", "外观")]
    assert view_items[: len(shared)] == shared and shared[:2] == ["图层面板", "适应窗口"] and "外观" in shared
    assert view_items[-1].startswith("质控与审计")
    assert _items(_menu(window, "帮助")) == ["快捷键速查…", "示例数据", "AI 规划服务…", "诊断包…", "English"]


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_same_shortcuts(window):
    from qtpy.QtGui import QKeySequence

    def keys(title: str, text: str) -> list[str]:
        act = next(a for a in _menu(window, title).actions() if a.text() == text)
        return [k.toString() for k in act.shortcuts()]

    assert keys("文件", "打开…") == [QKeySequence(QKeySequence.StandardKey.Open).toString()] or "Ctrl+O" in keys("文件", "打开…")
    assert keys("编辑", "撤销")[0] == "Ctrl+Z" and keys("编辑", "重做") == ["Ctrl+Shift+Z", "Ctrl+Y"]
    assert keys("视图", "适应窗口") == ["Ctrl+0"]


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
def test_empty_window_offers_open_and_sample(window):
    empty = window.empty_state
    assert empty.isVisible() and empty.open_btn.text() == "打开…" and "示例数据" in empty.sample_link.text()
    assert window.acceptDrops()


@pytest.mark.parametrize("window", _params({"droplet": "UI4"}), indirect=True)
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
