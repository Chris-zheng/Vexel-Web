"""The window shell every module shares (UI2, ``docs/plan_ui_unification.md`` §3.1, 3.5, 3.6).

- the empty image area: a drop zone with 打开… and 示例数据 (``EmptyState``, ``with_empty_state``);
- dropping a file on the window opens it (``ShellMixin.dropEvent``), not while something runs;
- 帮助 the same in every module: 快捷键速查 · 示例数据 · AI 规划服务… · 诊断包… · English/中文;
- the fixed start of the toolbar (打开) and the fixed ends of 文件 (打开… first, 关闭窗口 last)
  and 编辑 (撤销, 重做 first; 偏好设置与快捷键… last).

What the menus hold in between, and the module tools on the toolbar, are the module's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtGui import QAction, QKeySequence
from qtpy.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.shell.charts import ChartsMixin

REDO_KEYS = (QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y"))  # the same in every module


class EmptyState(QFrame):
    """What the image area shows before an image is open: drop here, 打开…, 示例数据."""

    open_requested = Signal()
    sample_requested = Signal()

    def __init__(self, kinds: str, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("emptyState")
        lay = QVBoxLayout(self)
        lay.addStretch(1)
        self.title = QLabel(tr("把图像拖到这里"))
        self.title.setObjectName("heading")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.title)
        self.open_btn = QPushButton(tr("打开…"))
        self.open_btn.setObjectName("primary")
        self.open_btn.setMinimumWidth(180)
        self.open_btn.clicked.connect(self.open_requested.emit)
        lay.addWidget(self.open_btn, 0, Qt.AlignmentFlag.AlignCenter)
        self.sample_link = QLabel(f'<a href="sample" style="text-decoration:none;">{tr("或者用示例数据试一试")}</a>')
        self.sample_link.setTextFormat(Qt.TextFormat.RichText)
        self.sample_link.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sample_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sample_link.linkActivated.connect(lambda _h: self.sample_requested.emit())
        lay.addWidget(self.sample_link)
        self.kinds = QLabel(kinds)
        self.kinds.setObjectName("muted")
        self.kinds.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.kinds.setWordWrap(True)
        lay.addWidget(self.kinds)
        lay.addStretch(2)


def with_empty_state(image: QWidget, kinds: str) -> tuple[QStackedWidget, EmptyState]:
    """The image area: ``EmptyState`` until an image is open, then ``image`` (page 1)."""
    area = QStackedWidget()
    empty = EmptyState(kinds)
    area.addWidget(empty)
    area.addWidget(image)
    return area, empty


def file_paths(mime: Any) -> list[Path]:
    """The local files in a drag."""
    if mime is None or not mime.hasUrls():
        return []
    return [Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile() and u.toLocalFile()]


VIEW_FIRST = ("图层面板", "适应窗口", "左右对比卷帘", "显示比例尺", "外观")  # 视图 starts with these, in this order
VIEW_LAST = ("质控与审计（SPC / MSA / Audit）…",)  # … and ends with these


def order_view_menu(menu: QMenu) -> None:
    """视图 in the shared order: 图层面板 · 适应窗口 · 卷帘 · 比例尺 · 外观, the module's items,
    then 质控与审计, each group between separators (items a module lacks are skipped)."""
    acts = list(menu.actions())
    for a in acts:
        menu.removeAction(a)
    first = [a for t in VIEW_FIRST for a in acts if a.text() == tr(t)]
    last = [a for t in VIEW_LAST for a in acts if a.text() == tr(t)]
    middle = [a for a in acts if a not in first and a not in last]
    order: list[QAction | None] = [*first, None, *middle, None, *last]
    prev_sep = True
    for a in order:
        if a is None or a.isSeparator():
            if not prev_sep:
                menu.addSeparator()
                prev_sep = True
            continue
        menu.addAction(a)
        prev_sep = False


class ShortcutSheet(QDialog):
    """快捷键速查: every menu and toolbar action of the window that has a shortcut."""

    def __init__(self, window: Any) -> None:
        super().__init__(window)
        self.setWindowTitle(tr("快捷键速查"))
        lay = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        seen: set[str] = set()
        row = 0
        groups = [(a.text(), _all_actions(a.menu())) for a in window.menuBar().actions() if a.menu() is not None]
        groups.append((tr("其他"), list(window.actions())))  # shortcuts that sit on no menu (tools, H …)
        for title, actions in groups:
            items = []
            for a in actions:
                text = a.text().replace("&", "")
                if a.shortcut().isEmpty() or not text or text in seen:
                    continue
                seen.add(text)
                items.append((a.shortcut().toString(QKeySequence.SequenceFormat.NativeText), text))
            if not items:
                continue
            grid.addWidget(QLabel(f"<b>{title}</b>"), row, 0, 1, 2)
            row += 1
            for key, text in items:
                grid.addWidget(QLabel(f"<code>{key}</code>"), row, 0)
                grid.addWidget(QLabel(text), row, 1)
                row += 1
        lay.addLayout(grid)
        self.rows = row


def _all_actions(menu: QMenu) -> list[QAction]:
    out: list[QAction] = []
    for a in menu.actions():
        if a.menu() is not None:
            out += _all_actions(a.menu())
        elif not a.isSeparator():
            out.append(a)
    return out


class ShellMixin(ChartsMixin):
    """Mixed into every module window (before ``QMainWindow``). The window provides
    ``open_path(path)``, ``busy() -> str`` and, for 示例数据, ``SHELL_MODULE`` (its registry id)."""

    SHELL_MODULE = ""

    # -- the image area ------------------------------------------------------------------------

    def _shell_image_area(self, image: QWidget, kinds: str) -> QStackedWidget:
        """Wrap the image widget: the empty state until ``_shell_show_image(True)``."""
        self.image_area, self.empty_state = with_empty_state(image, kinds)
        self.empty_state.open_requested.connect(self._shell_open)
        self.empty_state.sample_requested.connect(self.open_sample)
        self.setAcceptDrops(True)
        return self.image_area

    def _shell_show_image(self, shown: bool) -> None:
        if hasattr(self, "image_area"):
            self.image_area.setCurrentIndex(1 if shown else 0)

    def _shell_open(self) -> None:
        """打开… (toolbar, 文件, the empty image area); the window's own dialog."""
        self.open_act.trigger()

    # -- dropping a file -----------------------------------------------------------------------

    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if file_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self.dragEnterEvent(event)

    def dropEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        paths = file_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        self.open_dropped(paths[0])

    def open_dropped(self, path: str | Path) -> bool:
        """A file dropped on the window: opened like 打开… (not while something runs)."""
        b = self.busy()
        if b:
            self.statusBar().showMessage(tr(f"{b}还在进行：完成或取消后再打开别的图片"), 10000)
            return False
        return bool(self.open_path(path))

    def _ask_load_earlier(self, text: str) -> bool:
        """An image opened that was processed before, fully or in part (each module finds its own
        record): 载入上次分析结果 (True) or 从头开始 (False), the same box in every module (tests
        replace it). Esc and closing the box load: nothing is lost by that."""
        box = QMessageBox(QMessageBox.Icon.Question, tr("这张图以前处理过"), text, parent=self)
        load = box.addButton(tr("载入上次分析结果"), QMessageBox.ButtonRole.AcceptRole)
        fresh = box.addButton(tr("从头开始"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(load)
        box.setEscapeButton(load)
        box.exec()
        return box.clickedButton() is not fresh

    # -- 示例数据 ---------------------------------------------------------------------------------

    def open_sample(self) -> bool:
        """A small synthetic image made for this module (``~/.vexel/samples``)."""
        from vexel import modules
        from vexel.core.config import vexel_home

        folder = vexel_home() / "samples"
        folder.mkdir(parents=True, exist_ok=True)
        path = modules.resolve(modules.get(self.SHELL_MODULE).sample)(folder)
        return self.open_dropped(path)

    # -- menus and toolbar ---------------------------------------------------------------------

    def _shell_toolbar(self, open_slot: Any, title: str = "工具") -> QToolBar:
        """The toolbar, starting with 打开 (``self.open_act``, also 文件 → 打开…, Ctrl+O)."""
        from vexel.ui.icons import icon

        bar = QToolBar(tr(title))
        bar.setMovable(False)
        bar.setIconSize(QSize(18, 18))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(bar)
        self.open_act = bar.addAction(icon("open"), tr("打开…"), open_slot)
        self.open_act.setIconText(tr("打开"))
        self.open_act.setShortcut(QKeySequence.StandardKey.Open)
        return bar

    def _shell_keys(self, run: str = "run_btn", *, steps: bool = True) -> None:
        """The same keys in every module (plan §3.8, UI7): Ctrl+Enter presses 运行 (on ③ 分析), Alt+S
        跳过此步, Alt+← / Alt+→ 上一步 / 下一步. ``run``: the window's run button attribute. SEM has
        its own step keys (changeable in 偏好设置), so it passes ``steps=False``."""

        def press(name: str) -> None:
            b = getattr(self, name, None)
            if b is not None and b.isVisible() and b.isEnabled():
                b.click()
            elif name == run:
                self.statusBar().showMessage(tr("运行在 ③ 分析 里：先打开这一步"), 6000)

        keys = [(run, ("Ctrl+Return", "Ctrl+Enter"), "运行")]
        if steps:
            keys += [("skip_btn", ("Alt+S",), "跳过此步"), ("prev_btn", ("Alt+Left",), "上一步"), ("next_btn", ("Alt+Right",), "下一步")]
        self.key_actions: dict[str, QAction] = {}
        for name, seqs, text in keys:
            act = QAction(tr(text), self)
            act.setShortcuts([QKeySequence(k) for k in seqs])
            act.triggered.connect(lambda _c=False, n=name: press(n))
            self.addAction(act)
            self.key_actions[name] = act

    def _shell_export(self, default: str | Path, formats: list[tuple[str, str, Any]]) -> Path | None:
        """文件 → 导出… (plan §3.5, UI7): one save dialog in every module, the format chosen by the
        file type. ``formats``: (name, ".ext", write(path)); ``default``: the suggested file."""
        filters = [f"{tr(name)} (*{ext})" for name, ext, _ in formats]
        path, chosen = QFileDialog.getSaveFileName(self, tr("导出"), str(default), ";;".join(filters))
        if not path:
            return None
        p = Path(path)
        write = next((w for _, ext, w in formats if p.name.lower().endswith(ext)), None)
        if write is None:  # no or another ending: the chosen type's
            _, ext, write = formats[filters.index(chosen) if chosen in filters else 0]
            p = p.with_name(p.name + ext)
        write(p)
        return p

    def _shell_annotate_button(self, act: QAction) -> None:
        """标注 ▾ in the toolbar (plan §3.6, UI7): the button shows or hides every annotation (H); its
        arrow opens the 图层 panel, where each layer has its own eye, style and opacity. The same in
        every module, in place of SEM's old second 标注 button on the image."""
        from qtpy.QtWidgets import QToolBar, QToolButton

        for bar in self.findChildren(QToolBar):
            button = bar.widgetForAction(act)
            if isinstance(button, QToolButton):
                menu = QMenu(button)
                menu.addAction(self.layer_dock.toggle_action)
                button.setMenu(menu)
                button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
                self.annotate_button = button
                return

    def _shell_overlay_control(self, view: Any, act: QAction, set_opacity: Any, opacity: float = 1.0) -> Any:
        """叠加层 on the image (``vexel.ui.shared.overlay_control``), the same in every module: its eye
        is the toolbar's 标注 (``act``, H) and its slider calls ``set_opacity(0.1 … 1.0)``."""
        from vexel.ui.shared.overlay_control import OverlayControl

        ctl = self.overlay_control = OverlayControl(view, opacity=opacity)
        ctl.set_overlays_on(act.isChecked())
        ctl.visibility_changed.connect(act.setChecked)
        act.toggled.connect(ctl.set_overlays_on)
        ctl.opacity_changed.connect(set_opacity)
        view.overlay_control = ctl  # a view with its own buttons in that corner keeps them clear of it
        return ctl

    def _shell_pointer(self, view: Any) -> QLabel:
        """Bottom right of the status bar: x, y · value · zoom under the pointer (plan §3.1, UI7), the
        same in every module; messages stay on the left. The module calls ``show_pointer`` from its
        hover handler with the value it reads there (grey level, channel values)."""
        self.pointer_label = QLabel("")
        self.pointer_label.setObjectName("muted")
        self.statusBar().addPermanentWidget(self.pointer_label)
        self._pointer_view = view
        self._pointer_text = ""
        view.view_changed.connect(lambda: self.show_pointer(None))
        view.pointer_left.connect(lambda: self.show_pointer(None, clear=True))
        return self.pointer_label

    def show_pointer(self, xy: tuple[float, float] | None, value: str = "", *, clear: bool = False) -> None:
        """``xy``: the image pixel under the pointer (None: keep the last, only the zoom changed)."""
        view = getattr(self, "_pointer_view", None)
        if view is None:
            return
        if clear:
            self._pointer_text = ""
        elif xy is not None:
            x, y = xy
            self._pointer_text = f"x {int(x)}, y {int(y)}" + (f" · {value}" if value else "")
        zoom = f"{view.transform().m11() * 100:.0f}%" if view.has_picture() else ""
        self.pointer_label.setText("  ·  ".join(t for t in (self._pointer_text, zoom) if t))

    def _shell_recent_menu(self, file_menu: QMenu) -> QMenu:
        """文件 → 最近打开, right after 打开… (``vexel.ui.shell.recent``)."""
        self.recent_menu = file_menu.addMenu(tr("最近打开"))
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self._fill_recent()
        return self.recent_menu

    def _fill_recent(self) -> None:
        from vexel.ui.shell import recent

        m = self.recent_menu
        m.clear()
        paths = recent.load(self.SHELL_MODULE)
        for p in paths:
            act = m.addAction(p.name, lambda p=p: self.open_dropped(p))
            act.setToolTip(str(p))
        if not paths:
            m.addAction(tr("还没有")).setEnabled(False)
            return
        m.addSeparator()
        m.addAction(tr("清除列表"), lambda: (recent.clear(self.SHELL_MODULE), self._fill_recent()))

    def _shell_remember(self, path: str | Path) -> None:
        """An image opened: first in 最近打开."""
        from vexel.ui.shell import recent

        recent.remember(self.SHELL_MODULE, path)

    def _shell_help_menu(self) -> QMenu:
        """帮助, the same in every module."""
        m = self.menuBar().addMenu(tr("帮助"))
        self.shortcuts_act = m.addAction(tr("快捷键速查…"))
        self.shortcuts_act.setShortcut(QKeySequence("F1"))
        self.shortcuts_act.triggered.connect(self.open_shortcuts)
        self.sample_act = m.addAction(tr("示例数据"))
        self.sample_act.setToolTip(tr("打开一张为这个模块合成的小图，试一试整个流程"))
        self.sample_act.triggered.connect(self.open_sample)
        self.ai_act = m.addAction(tr("AI 规划服务…"))
        self.ai_act.triggered.connect(self.open_ai_service)
        self.bug_act = m.addAction(tr("诊断包…"))
        self.bug_act.setToolTip(tr("报告问题用：版本、系统和这张图的记录；不含图像"))
        self.bug_act.triggered.connect(self._bugreport)
        from vexel.i18n import language

        other = "en" if language() == "zh" else "zh"
        self.lang_act = m.addAction("English" if other == "en" else "中文")
        self.lang_act.setToolTip("Show the window in English (when it is next opened)" if other == "en" else "Chinese interface (when the window is next opened)")
        self.lang_act.triggered.connect(lambda: self.switch_language(other))
        for act in (self.shortcuts_act,):
            self.addAction(act)
        return m

    def open_shortcuts(self) -> None:
        ShortcutSheet(self).exec()

    def open_ai_service(self) -> None:
        from vexel.ui.ai_service import AiServiceDialog

        self.ai_dialog = AiServiceDialog(self)
        self.ai_dialog.show()

    def switch_language(self, lang: str) -> None:
        """Remember the interface language; it applies when a window is opened again."""
        from vexel.i18n import set_language

        set_language(lang)
        QMessageBox.information(self, "Vexel", "The window will be in English the next time it is opened." if lang == "en"
                                else "下次打开窗口时将使用中文界面。")  # fmt: skip

    def _bugreport(self) -> None:
        note, ok = QInputDialog.getMultiLineText(self, tr("诊断包"), tr("发生了什么？可以不填"))
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("保存诊断包"), tr("诊断包.zip"), "Zip (*.zip)")
        if path:
            out = self.bugreport(path, note)
            self.statusBar().showMessage(tr(f"已保存诊断包：{out.name} · 发送前可以解压查看"), 10000)

    def bugreport(self, path: str | Path, note: str = "") -> Path:
        from vexel.bugreport import write_bundle

        return write_bundle(path, note=note)

    def open_preferences(self) -> None:
        from vexel.ui.preferences import PreferencesDialog, load_prefs

        dlg = PreferencesDialog(load_prefs(), self)
        dlg.exec()  # the dialog saves what is applied


__all__ = ["REDO_KEYS", "EmptyState", "ShellMixin", "ShortcutSheet", "file_paths", "order_view_menu", "with_empty_state"]
