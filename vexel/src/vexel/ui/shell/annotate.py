"""标注与训练, the same page in every module (plan §3.4 item 5, UI5).

③ 分析 has two sub-pages, switched at its top by ``PageSwitch`` (分析 | 标注与训练). The second is an
``AnnotatePage``:

- ‹ 返回分析 (a link back to the first sub-page);
- ① what is annotated: SEM training regions, droplet frames, the fluorescence image;
- ② 标注: a class row when the module has classes (``ClassRow``), the tools as an exclusive grid of
  buttons (``ToolGrid``, three a row, 更多 for the rest), then the module's own row;
- ③ 训练: where (本机 · 在线 GPU, only when the module can train online), the primary button,
  a progress bar with 取消, and one line on the result (``TrainRow``).

Each heading is a numbered one-line title with the explanation behind ⓘ (``step_head``). The parts
only lay out; the module window connects them and keeps its own attribute names as aliases.
"""

from __future__ import annotations

from typing import Callable

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr

ANALYZE, ANNOTATE = "analyze", "annotate"
PAGE_NAMES = {ANALYZE: "分析", ANNOTATE: "标注与训练"}


def _number(number: str) -> str:
    """①②③ as they read in the interface language: "1." in English, as the step rows have it."""
    from vexel.i18n import language

    circled = "①②③④⑤⑥⑦⑧⑨"
    return f"{circled.index(number) + 1}." if language() == "en" and number in circled else number


def step_head(number: str, title: str, info: str = "") -> QWidget:
    """A numbered step heading: one short line, the explanation behind ⓘ (unnumbered: an option of
    the step above)."""
    from vexel.ui.info import with_info

    mark = f"<span style='font-weight:700'>{_number(number)}</span>&nbsp; " if number else ""
    lab = QLabel(f"{mark}<span style='font-weight:650'>{tr(title)}</span>")
    lab.setObjectName("stepHead")
    lab.setTextFormat(Qt.TextFormat.RichText)
    return with_info(lab, info)[0] if info else lab


def _muted(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("muted")
    lab.setWordWrap(True)
    return lab


class PageSwitch(QWidget):
    """分析 | 标注与训练 at the top of ③ 分析, beside the step's heading. ``switched(page)`` on a click."""

    switched = Signal(str)

    def __init__(self, heading: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageSwitch")
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(heading)
        h.addStretch(1)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        for key in (ANALYZE, ANNOTATE):
            b = QPushButton(tr(PAGE_NAMES[key]).replace("&", "&&"))  # "Annotate & train": not a keyboard mnemonic
            b.setObjectName("toggle")
            b.setCheckable(True)
            self.group.addButton(b)
            b.clicked.connect(lambda _c=False, k=key: self.switched.emit(k))
            self.buttons[key] = b
            h.addWidget(b)
        self.buttons[ANALYZE].setChecked(True)

    def page(self) -> str:
        return ANNOTATE if self.buttons[ANNOTATE].isChecked() else ANALYZE

    def show_page(self, key: str) -> None:
        """Check ``key``'s button without emitting (the window shows the page)."""
        self.buttons[key].setChecked(True)


class ToolGrid(QWidget):
    """The annotation tools: exclusive checkable buttons, three a row, then 更多 with the rest.

    ``toggled(tool, on)`` for a button; a 更多 entry calls ``picked(tool)``. ``none()`` unchecks
    them all (no tool)."""

    toggled = Signal(str, bool)
    picked = Signal(str)

    def __init__(self, tools: list[tuple[str, str, str]], more: list[tuple[str, str]] | None = None,
                 columns: int = 3, parent: QWidget | None = None) -> None:  # fmt: skip
        super().__init__(parent)
        self.setObjectName("toolGrid")
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        for col in range(columns):
            grid.setColumnStretch(col, 1)
        self.buttons: dict[str, QPushButton] = {}
        for i, (key, label, tip) in enumerate(tools):
            b = QPushButton(tr(label))
            b.setCheckable(True)
            if tip:
                b.setToolTip(tr(tip))
            b.toggled.connect(lambda on, k=key: self._toggled(k, on))
            grid.addWidget(b, i // columns, i % columns)
            self.buttons[key] = b
        self.more_menu: QMenu | None = None
        self.more_btn: QPushButton | None = None
        if more is not None:
            self.more_btn = QPushButton(tr("更多"))  # a push button with a menu: styled like the tools beside it (UI6)
            self.more_btn.setObjectName("menuButton")
            self.more_menu = QMenu(self.more_btn)
            for key, label in more:
                self.more_menu.addAction(tr(label), lambda k=key: self.picked.emit(k))
            self.more_btn.setMenu(self.more_menu)
            self.more_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            n = len(tools)
            grid.addWidget(self.more_btn, n // columns, n % columns)

    def _toggled(self, key: str, on: bool) -> None:
        if on:  # exclusive, but every button can also be unchecked (no tool)
            for k, b in self.buttons.items():
                if k != key and b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.blockSignals(False)
        self.toggled.emit(key, on)

    def adopt(self, key: str, button: QPushButton) -> None:
        """A tool button placed elsewhere (e.g. in the class row) that belongs to the group."""
        self.buttons[key] = button
        button.toggled.connect(lambda on, k=key: self._toggled(k, on))

    def current(self) -> str | None:
        return next((k for k, b in self.buttons.items() if b.isChecked()), None)

    def check(self, key: str | None) -> None:
        """Show ``key`` as the tool (None: none) without emitting."""
        for k, b in self.buttons.items():
            b.blockSignals(True)
            b.setChecked(k == key)
            b.blockSignals(False)

    def none(self) -> None:
        self.check(None)

    def set_enabled(self, on: bool) -> None:
        for b in self.buttons.values():
            b.setEnabled(on)
        if self.more_btn is not None:
            self.more_btn.setEnabled(on)


class TrainRow(QWidget):
    """③ 训练: 本机 · 在线 GPU (``online`` None: only this computer, no choice shown), a row for the
    module's options and the primary button, a progress bar with 取消, and the result line."""

    def __init__(self, button: str = "开始训练", online: bool | None = None, online_tip: str = "",
                 parent: QWidget | None = None) -> None:  # fmt: skip
        super().__init__(parent)
        self.setObjectName("trainRow")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        self.where_row = QWidget()
        wr = QHBoxLayout(self.where_row)
        wr.setContentsMargins(0, 0, 0, 0)
        self.local_btn = QPushButton(tr("本机"))
        self.online_btn = QPushButton(tr("在线 GPU"))
        self.where = QButtonGroup(self)
        for b in (self.local_btn, self.online_btn):
            b.setObjectName("toggle")
            b.setCheckable(True)
            self.where.addButton(b)
            wr.addWidget(b)
        self.local_btn.setChecked(True)
        self.online_btn.setEnabled(bool(online))
        if online_tip:
            self.online_btn.setToolTip(tr(online_tip))
        self.where_row.setVisible(online is not None)
        v.addWidget(self.where_row)
        self.row = QHBoxLayout()  # module options (left), then the primary button
        self.train_btn = QPushButton(tr(button))
        self.train_btn.setObjectName("primary")
        self.row.addWidget(self.train_btn, 1)
        v.addLayout(self.row)
        self.info = _muted("")
        v.addWidget(self.info)
        self.extra = QVBoxLayout()  # module lines under the button (training set …)
        self.extra.setContentsMargins(0, 0, 0, 0)
        v.addLayout(self.extra)
        self.progress_row = QWidget()
        pr = QHBoxLayout(self.progress_row)
        pr.setContentsMargins(0, 0, 0, 0)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.cancel_btn = QPushButton(tr("取消"))
        pr.addWidget(self.progress, 1)
        pr.addWidget(self.cancel_btn)
        self.progress_row.hide()
        v.addWidget(self.progress_row)
        self.result = _muted("")
        self.result.hide()
        v.addWidget(self.result)

    def add_option(self, w: QWidget) -> None:
        """A module option before the primary button (e.g. how long to train)."""
        self.row.insertWidget(self.row.count() - 1, w, 1)

    def online(self) -> bool:
        return self.online_btn.isChecked() and self.online_btn.isEnabled() and self.where_row.isVisibleTo(self)

    def unavailable(self, why: str) -> None:
        """Training is not there yet for this module: the button greyed, ``why`` on hover."""
        self.train_btn.setEnabled(False)
        self.train_btn.setToolTip(tr(why))
        self.info.setText(tr(why))


class AnnotatePage(QWidget):
    """The 标注与训练 sub-page: ‹ 返回分析, ① ``scope`` · ② ``mark`` · ③ ``train`` (each a title and
    an ⓘ explanation). Modules fill ``scope_box``, ``mark_box`` and ``train`` (a ``TrainRow``)."""

    back = Signal()

    def __init__(self, scope: tuple[str, str], mark: tuple[str, str], train: tuple[str, str],
                 train_row: TrainRow, parent: QWidget | None = None) -> None:  # fmt: skip
        super().__init__(parent)
        self.setObjectName("annotatePage")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        top = QHBoxLayout()
        self.back_btn = QPushButton(tr("‹ 返回分析"))
        self.back_btn.setFlat(True)
        self.back_btn.setObjectName("link")
        self.back_btn.clicked.connect(self.back.emit)
        top.addWidget(self.back_btn, 0, Qt.AlignmentFlag.AlignLeft)
        top.addStretch(1)
        self.badge = _muted("")
        self.badge.setWordWrap(False)
        top.addWidget(self.badge)
        v.addLayout(top)
        self.titles: list[str] = []
        self.heads: list[QWidget] = []
        boxes = []
        for number, (title, info) in zip(("①", "②", "③"), (scope, mark, train)):
            self.titles.append(tr(title))
            head = step_head(number, title, info)
            self.heads.append(head)
            v.addWidget(head)
            box = QVBoxLayout()
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(4)
            v.addLayout(box)
            boxes.append(box)
        self.scope_box, self.mark_box, self.train_box = boxes
        self.train = train_row
        self.train_box.addWidget(train_row)

    # the SEM window treated its training section as a folding Section; the page never folds
    def set_badge(self, text: str) -> None:
        self.badge.setText(text)

    def set_open(self, _on: bool = True) -> None:
        pass

    def is_open(self) -> bool:
        return True


def class_row(label: str = "类别", tip: str = "", manage: list[tuple[str, Callable[[], None]]] | None = None) -> tuple[QHBoxLayout, QComboBox, QPushButton | None]:
    """类别 · the class drop-down · … (manage the classes). Returns the row, the combo and the … button."""
    row = QHBoxLayout()
    row.addWidget(QLabel(tr(label)))
    combo = QComboBox()
    if tip:
        combo.setToolTip(tr(tip))
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(6)
    row.addWidget(combo, 1)
    more = None
    if manage:
        more = QPushButton("…")
        more.setObjectName("dotsButton")  # no menu arrow: "…" says it
        more.setToolTip(tr("管理类别"))
        menu = QMenu(more)
        for text, fn in manage:
            menu.addAction(tr(text), fn)
        more.setMenu(menu)
    return row, combo, more


__all__ = ["ANALYZE", "ANNOTATE", "PAGE_NAMES", "AnnotatePage", "PageSwitch", "ToolGrid", "TrainRow", "class_row", "step_head"]
