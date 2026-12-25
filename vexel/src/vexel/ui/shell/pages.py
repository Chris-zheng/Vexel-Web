"""The parts of ③ 分析 and ⑤ 报告 every module builds the same way (plan §3.4, UI3):

- ``RecipeTiles``: the workflows as icon tiles, the recommended one with a dashed accent frame, and
  last the ✦ 用文字描述 tile; ``DescribeBox`` is what that tile opens (a sentence → a workflow).
- ``ModelRow``: the segmentation model as one drop-down with 管理… beside it and a one-line note.
- ``RunRow``: the primary 运行 button, then 实时预览 (when the module has one) and module extras.
- ``ExportStep``: ⑤ 报告 — a heading with ⓘ, one line on what the report holds, 预览报告 (primary)
  and a row of 导出报告… · 导出表格… · 导出标注图….

Each part only lays out and styles; the module window connects the signals and keeps its own
attribute names (``recipe_tile``, ``run_btn``, ``seg_model`` …) as aliases of the parts' widgets.
"""

from __future__ import annotations

from typing import Any, Callable

from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import (
    QButtonGroup,
    QStyle,
    QStyleOptionToolButton,
    QStylePainter,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr

DESCRIBE = "✦"


def _muted(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("muted")
    lab.setWordWrap(True)
    return lab


class _Tile(QToolButton):
    """A workflow tile that never makes the panel wider: in a narrow panel (or with long English
    names) its name is cut with … (the whole name and what it measures are on hover)."""

    TEXT_PAD = 8  # the tile's border and padding around its name

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt
        s = super().minimumSizeHint()
        return QSize(min(s.width(), 56), s.height())

    def text_width(self) -> int:
        fm = self.fontMetrics()
        return max((fm.horizontalAdvance(line) for line in self.text().split("\n")), default=0) + self.TEXT_PAD

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        p = QStylePainter(self)
        opt = QStyleOptionToolButton()
        self.initStyleOption(opt)
        room = max(8, self.width() - self.TEXT_PAD)
        fm = self.fontMetrics()
        opt.text = "\n".join(fm.elidedText(line, Qt.TextElideMode.ElideRight, room) for line in opt.text.split("\n"))
        p.drawComplexControl(QStyle.ComplexControl.CC_ToolButton, opt)


class RecipeTiles(QWidget):
    """Workflow tiles in a grid (``columns`` wide at most); exclusive, with the 用文字描述 tile last.
    When the panel is too narrow for the names (English), the grid has fewer columns (two at
    least), so the tiles stay inside the panel.

    ``chosen(key)`` when a tile is clicked; ``describe_toggled(on)`` for the last tile."""

    chosen = Signal(str)
    describe_toggled = Signal(bool)

    def __init__(self, columns: int = 4, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("recipeTiles")
        self.columns = columns
        self._cols = columns  # in use now (``_fit_columns``)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.tiles: dict[str, QToolButton] = {}
        self.describe: QToolButton | None = None
        self.recommended: str | None = None

    def _place(self, b: QToolButton) -> None:
        n = len(self.tiles) + (1 if self.describe is not None else 0)
        self.grid.addWidget(b, n // self._cols, n % self._cols)

    def _ordered(self) -> list[QToolButton]:
        return [*self.tiles.values(), *([self.describe] if self.describe is not None else [])]

    def _fit_columns(self) -> None:
        """As many columns as fit the longest shown name (``columns`` at most, 2 at least)."""
        shown = [b for b in self._ordered() if not b.isHidden()]
        if self.width() <= 0 or not shown:
            return
        need = max(b.text_width() for b in shown if isinstance(b, _Tile))
        cols = self.columns
        while cols > 2 and (self.width() - (cols - 1) * self.grid.horizontalSpacing()) / cols < need:
            cols -= 1
        if cols == self._cols:
            return
        self._cols = cols
        for b in self._ordered():
            self.grid.removeWidget(b)
        for i, b in enumerate(self._ordered()):
            self.grid.addWidget(b, i // cols, i % cols)
        for c in range(self.columns):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        self._fit_columns()

    def add(self, key: str, text: str, icon: QIcon | None = None, tip: str = "") -> QToolButton:
        """A tile: ``icon`` over its short ``text``; the tooltip says what the workflow measures."""
        b = _Tile()
        b.setObjectName("recipeTile")
        b.setCheckable(True)
        b.setText(text)
        if icon is not None and not icon.isNull():
            b.setIcon(icon)
            b.setIconSize(QSize(32, 32))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        else:
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            b.setMinimumSize(QSize(0, 52))
        b.setToolTip(tip)
        b.setProperty("baseTip", tip)
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        b.clicked.connect(lambda _c=False, k=key: self.chosen.emit(k))
        self._place(b)
        self.group.addButton(b)
        self.tiles[key] = b
        return b

    def add_describe(self, tip: str) -> QToolButton:
        """The last tile: describe the measurement in a sentence and a workflow is made from it."""
        b = _Tile()
        b.setObjectName("recipeTile")
        b.setCheckable(True)
        b.setText(DESCRIBE + "\n" + tr("用文字描述"))
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        b.setMinimumSize(QSize(0, 52))
        b.setToolTip(tip)
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        b.toggled.connect(self.describe_toggled.emit)
        self._place(b)
        self.describe = b
        return b

    def select(self, key: str | None) -> None:
        """Check ``key``'s tile (``None``: none), without emitting ``chosen``."""
        self.group.setExclusive(False)
        for k, b in self.tiles.items():
            b.setChecked(k == key)
        self.group.setExclusive(True)

    def current(self) -> str | None:
        return next((k for k, b in self.tiles.items() if b.isChecked()), None)

    def set_recommended(self, key: str | None, why: str = "") -> None:
        """Mark ``key``'s tile as recommended for this image (dashed accent frame; why on hover)."""
        self.recommended = key if key in self.tiles else None
        for k, b in self.tiles.items():
            on = k == self.recommended
            if bool(b.property("recommended")) != on:
                b.setProperty("recommended", on)
                b.style().unpolish(b)
                b.style().polish(b)
            base = str(b.property("baseTip") or b.toolTip().split("<br><i>")[0])
            b.setToolTip(base + (f"<br><i>{tr('推荐')}: {why}</i>" if on and why else ""))


class DescribeBox(QFrame):
    """What the 用文字描述 tile opens: one line for the sentence, 生成, and one status line with ⓘ."""

    generate = Signal(str)

    def __init__(self, placeholder: str, tip: str, parent: QWidget | None = None) -> None:
        from vexel.ui.info import InfoButton

        super().__init__(parent)
        self.setObjectName("card")
        al = QVBoxLayout(self)
        al.setContentsMargins(8, 6, 8, 8)
        row = QHBoxLayout()
        self.goal = QLineEdit()
        self.goal.setPlaceholderText(placeholder)
        self.goal.returnPressed.connect(lambda: self.generate.emit(self.goal.text().strip()))
        self.plan_btn = QPushButton(tr("生成"))
        self.plan_btn.setObjectName("primary")
        self.plan_btn.setToolTip(tip)
        self.plan_btn.clicked.connect(lambda: self.generate.emit(self.goal.text().strip()))
        row.addWidget(self.goal, 1)
        row.addWidget(self.plan_btn)
        al.addLayout(row)
        self.status = _muted("")
        self.status_row = QWidget()
        sr = QHBoxLayout(self.status_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.addWidget(self.status, 1)
        self.info = InfoButton("")
        sr.addWidget(self.info, 0, Qt.AlignmentFlag.AlignTop)
        self.status_row.hide()
        al.addWidget(self.status_row)
        self.hide()

    def say(self, text: str, why: str = "") -> None:
        self.status.setText(text)
        self.info.set_text(why)
        self.status_row.show()


class ModelRow(QWidget):
    """The segmentation model: a drop-down, 管理… beside it, and a one-line note under it."""

    def __init__(self, manage: Callable[[], Any] | None = None, manage_tip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("modelRow")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(8)
        row.addWidget(self.combo, 1)
        self.manage_btn = QPushButton(tr("管理…"))
        self.manage_btn.setToolTip(manage_tip or tr("导入、删除模型，或设置需要许可的模型"))
        if manage is not None:
            self.manage_btn.clicked.connect(lambda: manage())
        row.addWidget(self.manage_btn)
        self.row = row
        v.addLayout(row)
        self.note = _muted("")
        self.note.setWordWrap(False)
        self.note.hide()
        v.addWidget(self.note)

    def add(self, w: QWidget) -> QWidget:
        """A module button between the drop-down and 管理… (液滴: 训练…)."""
        self.row.insertWidget(self.row.indexOf(self.manage_btn), w)
        return w

    def set_note(self, text: str, tip: str = "") -> None:
        self.note.setText(text)
        self.note.setToolTip(tip)
        self.note.setVisible(bool(text))


RUN_MARK = {"running": "⏳", "ok": "✓", "failed": "✗", "stopped": "■", "refused": "!"}
RUN_TONE = {"running": "muted", "ok": "good", "failed": "bad", "stopped": "warn", "refused": "warn"}


class RunRow(QWidget):
    """运行 (primary, the widest), then 实时预览 when ``preview`` names it, then ``add``-ed extras;
    under them one line with how the last run went (``set_status``): running, done with what it
    found and when, failed and why, stopped, or not started and why."""

    def __init__(self, preview: str | None = None, preview_tip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("runRow")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        self.row = QHBoxLayout()
        self.row.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self.row)
        self.status = QLabel("")
        self.status.setObjectName("runStatus")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.hide()
        outer.addWidget(self.status)
        self.state = ""
        self.run_btn = QPushButton(tr("运行"))
        self.run_btn.setObjectName("primary")
        self.row.addWidget(self.run_btn, 1)
        self.preview: QCheckBox | None = None
        if preview:
            self.preview = QCheckBox(tr(preview))
            self.preview.setToolTip(preview_tip)
        self._tail = [self.preview] if self.preview is not None else []
        for w in self._tail:
            self.row.addWidget(w)

    def set_status(self, state: str, text: str = "", detail: str = "") -> None:
        """``state``: running, ok, failed, stopped, refused, or "" (no line). Done runs carry the
        time, so a run that found the same as the last one still shows it ran; ``detail`` (the
        whole error) on hover."""
        from vexel.ui.theme import set_tone

        self.state = state
        if not state:
            self.status.hide()
            return
        if state == "ok":
            import time

            text = f"{text} · {time.strftime('%H:%M:%S')}" if text else time.strftime("%H:%M:%S")
        self.status.setText(f"{RUN_MARK[state]} {text}")
        self.status.setToolTip(detail)
        set_tone(self.status, RUN_TONE[state])
        self.status.show()

    def add(self, w: QWidget, before_preview: bool = False) -> QWidget:
        if before_preview and self.preview is not None:
            self.row.insertWidget(self.row.indexOf(self.preview), w)
        else:
            self.row.addWidget(w)
        return w


class FlowRow(QWidget):
    """Buttons side by side while they fit the panel, otherwise in rows of fewer (one at least):
    a row of buttons never runs past the panel's right edge (long English names)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(6)
        self.items: list[QWidget] = []
        self._cols = 0

    def add(self, w: QWidget) -> QWidget:
        self.items.append(w)
        self._cols = 0
        self._reflow()
        return w

    def _fits(self, cols: int) -> bool:
        widths = [max(w.sizeHint().width() for w in self.items[c::cols]) for c in range(cols)]
        return sum(widths) + (cols - 1) * self.grid.horizontalSpacing() <= max(1, self.width())

    def _reflow(self) -> None:
        if not self.items:
            return
        cols = len(self.items)
        while cols > 1 and not self._fits(cols):
            cols -= 1
        if cols == self._cols:
            return
        self._cols = cols
        for w in self.items:
            self.grid.removeWidget(w)
        for i, w in enumerate(self.items):
            self.grid.addWidget(w, i // cols, i % cols)
        for c in range(len(self.items)):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt: as narrow as the widest button
        if not self.items:
            return QSize(0, 0)
        return QSize(max(w.minimumSizeHint().width() for w in self.items), super().minimumSizeHint().height())

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        self._reflow()


class ExportStep(QWidget):
    """⑤ 报告: heading with ⓘ (``about``), one line on what is in it, 预览报告 and the exports."""

    ready_changed = Signal(bool)  # 文件 → 导出… follows it

    def __init__(self, about: str, parent: QWidget | None = None) -> None:
        from vexel.ui.info import with_info
        from vexel.ui.widgets import heading

        super().__init__(parent)
        self.setObjectName("exportStep")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        v.addWidget(with_info(heading(tr("报告")), about)[0])
        self.info = QLabel("")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.preview_btn = QPushButton(tr("预览报告"))
        self.preview_btn.setObjectName("primary")
        self.preview_btn.setToolTip(tr("把报告写到临时文件，在浏览器里打开"))
        v.addWidget(self.preview_btn)
        self.row = FlowRow()  # side by side, in rows when the names are long
        v.addWidget(self.row)
        self.exports: list[QPushButton] = []

    def add_export(self, text: str, slot: Callable[[], Any], tip: str = "") -> QPushButton:
        b = QPushButton(tr(text))
        b.setToolTip(tip)
        b.clicked.connect(lambda: slot())
        self.row.add(b)
        self.exports.append(b)
        return b

    def set_ready(self, ready: bool, info: str = "") -> None:
        """Enable the buttons when there is something to report; ``info`` says what is in it."""
        self.preview_btn.setEnabled(ready)
        for b in self.exports:
            b.setEnabled(ready)
        self.info.setText(info)
        self.ready_changed.emit(bool(ready))


__all__ = ["DESCRIBE", "DescribeBox", "ExportStep", "FlowRow", "ModelRow", "RecipeTiles", "RunRow"]
