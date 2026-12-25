"""The preprocessing buttons of ② 预处理, the same in every module: one button per step, and under
them the short settings form of the step last clicked (``PrepForm(compact=True)``).

    panel = PrepPanel(ops, describe=lambda name: CATALOG[name], values=step_values)
    panel.toggled_op.connect(turn_step_on_or_off)       # (name, on)
    panel.params_changed.connect(apply_step_settings)  # (name, {setting: value}) on every edit
    ...
    panel.sync(active_names)                            # the steps in force, after any change

A click on a step that is off turns it on and shows its settings; a click on a step that is on
but not shown shows its settings; a click on the step shown turns it off. The window decides what
on and off mean (SEM: a step in the processing chain; fluorescence: a setting in ``Settings``) and
shows the effect on the image; the form has no help lines (each setting's help is its tooltip).
A step whose input is not a number or a choice (a file, one of the image's channels) gets the
module's own widget under the form (:meth:`add_extra`).

UI only: imports no module pack (``tests/test_architecture.py``).
"""

from __future__ import annotations

from typing import Any, Callable

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QFormLayout, QFrame, QGridLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from vexel.i18n import tr
from vexel.ui.prep_form import PrepForm

QuickOps = tuple[tuple[str, str, str], ...]  # (step name, button label, tooltip), Chinese: translated here


class PrepPanel(QFrame):
    """Step buttons (``ops``, ``columns`` to a row) and the clicked step's short form.

    ``describe(name)``: the step's ``Op`` (catalog description), or None for a step without
    settings; ``values(name)``: its settings now (all of them, ``Op.resolve``)."""

    toggled_op = Signal(str, bool)  # step name, on
    params_changed = Signal(str, dict)  # step name, the settings the short form holds
    compare_toggled = Signal(bool)  # kept for callers of the old strip; the toolbar's 卷帘 does this

    def __init__(self, ops: QuickOps, describe: Callable[[str], Any] | None = None, values: Callable[[str], dict[str, Any]] | None = None,
                 *, title: str = "", columns: int = 3, parent: Any = None) -> None:  # fmt: skip
        super().__init__(parent)
        self.setObjectName("quickPrepStrip")
        self.describe = describe or (lambda _name: None)
        self.values = values or (lambda _name: {})
        self.current: str | None = None  # the step whose settings are shown
        self.form_enabled = True  # SEM's 专家模式 edits steps in its full list instead
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 4)
        lay.setSpacing(6)
        if title:
            head = QLabel(f"<b>{tr(title)}</b>")
            head.setObjectName("prepTitle")
            lay.addWidget(head)
        self.grid = grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        self.columns = self._cols = columns  # at most; fewer when the names do not fit (English)
        self.buttons: dict[str, QPushButton] = {}
        self.labels: dict[str, str] = {}
        for i, (op, label, tip) in enumerate(ops):
            btn = QPushButton(tr(label).replace("&", "&&"))  # a lone & would underline the next letter
            btn.setObjectName("toggle")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tr(tip))
            # the names set the row's width only through ``_fit_columns``, never the panel's
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _checked, name=op: self._clicked(name))
            grid.addWidget(btn, i // columns, i % columns)
            self.buttons[op] = btn
            self.labels[op] = label
        for c in range(columns):
            grid.setColumnStretch(c, 1)
        lay.addLayout(grid)
        self.setMinimumWidth(0)
        self.detail = QFrame()  # the clicked step: its name, then its few settings
        self.detail.setObjectName("prepDetail")
        dv = QVBoxLayout(self.detail)
        dv.setContentsMargins(10, 8, 10, 8)
        dv.setSpacing(6)
        self.detail_title = QLabel("")
        self.detail_title.setObjectName("prepDetailTitle")
        dv.addWidget(self.detail_title)
        self.form_box = QWidget()
        self.form_layout = QFormLayout(self.form_box)
        self.form_layout.setContentsMargins(0, 0, 0, 0)
        self.form_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        dv.addWidget(self.form_box)
        self.form = PrepForm(self.form_layout, on_change=self._edited)
        self.extras: dict[str, QWidget] = {}
        self._extra_layout = dv
        self.detail.hide()
        lay.addWidget(self.detail)
        self._filling = False
        # the old strip's compare switch: hidden (the toolbar's 卷帘 is the one switch, 2026-12-19)
        self.compare_btn = QPushButton(tr("对比卷帘 (Shift+B)"))
        self.compare_btn.setCheckable(True)
        self.compare_btn.toggled.connect(self.compare_toggled.emit)
        self.compare_btn.hide()

    # -- what the window calls ---------------------------------------------------------------------

    def _fit_columns(self) -> None:
        """As many columns as fit the longest name (``columns`` at most, 1 at least)."""
        if self.width() <= 0 or not self.buttons:
            return
        btns = list(self.buttons.values())
        need = max(b.fontMetrics().horizontalAdvance(b.text()) for b in btns) + 28  # padding + border
        cols, gap = self.columns, self.grid.horizontalSpacing()
        while cols > 1 and (self.width() - (cols - 1) * gap) / cols < need:
            cols -= 1
        if cols == self._cols:
            return
        self._cols = cols
        for b in btns:
            self.grid.removeWidget(b)
        for i, b in enumerate(btns):
            self.grid.addWidget(b, i // cols, i % cols)
        for c in range(self.columns):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        self._fit_columns()

    def add_extra(self, name: str, widget: QWidget) -> None:
        """The module's own controls for step ``name``, under its form (shown with it)."""
        self.extras[name] = widget
        widget.setVisible(False)
        self._extra_layout.addWidget(widget)

    def sync(self, active_ops: set[str], compare_on: bool | None = None) -> None:
        """The buttons as the steps in force are (no signals); the form follows the step shown."""
        for op, btn in self.buttons.items():
            want = op in active_ops
            if btn.isChecked() != want:
                btn.blockSignals(True)
                btn.setChecked(want)
                btn.blockSignals(False)
        if compare_on is not None and self.compare_btn.isChecked() != compare_on:
            self.compare_btn.blockSignals(True)
            self.compare_btn.setChecked(compare_on)
            self.compare_btn.blockSignals(False)
        if self.current is not None and self.current not in active_ops:
            self.select(None)
        elif self.current is not None:
            self.refresh()

    def select(self, name: str | None) -> None:
        """Show the settings of step ``name`` (None: none)."""
        self.current = name if name in self.buttons else None
        for op, btn in self.buttons.items():
            if bool(btn.property("current")) != (op == self.current):
                btn.setProperty("current", op == self.current)
                btn.style().unpolish(btn)
                btn.style().polish(btn)
        for op, w in self.extras.items():
            w.setVisible(op == self.current)
        if self.current is None:
            self.form.clear()
            self.detail.hide()
            return
        self.detail_title.setText(f"<b>{tr(self.labels[self.current])}</b>")
        self._fill()
        self.detail.setVisible(self.form_enabled or self.current in self.extras)

    def refresh(self) -> None:
        """The shown step's settings again, from ``values`` (after an undo, a record, a new image)."""
        if self.current is None:
            return
        op = self.describe(self.current)
        if op is not None and self.form.op is op and self.form_enabled:
            vals = self.values(self.current)
            if vals and self.form.values() != {k: vals.get(k) for k in self.form.widgets}:
                self._filling = True
                try:
                    self.form.set_values(vals)
                finally:
                    self._filling = False
            return
        self._fill()

    def set_form_enabled(self, on: bool) -> None:
        """Whether the short form is shown (SEM 专家模式 edits the step in its full list)."""
        self.form_enabled = bool(on)
        self.select(self.current)

    def is_shown(self, name: str) -> bool:
        return self.current == name and self.detail.isVisible()

    # -- inside ------------------------------------------------------------------------------------

    def _fill(self) -> None:
        op = self.describe(self.current) if self.current else None
        self._filling = True
        try:
            if op is None or not self.form_enabled or not op.visible(compact=True):
                self.form.clear()
                self.form_box.hide()
            else:
                self.form.show(op, self.values(self.current) or op.defaults(), compact=True)
                self.form_box.show()
        finally:
            self._filling = False

    def _clicked(self, name: str) -> None:
        btn = self.buttons[name]
        if btn.isChecked():  # it was off: on, and its settings
            self.toggled_op.emit(name, True)
            if btn.isChecked():  # the window may have refused (no file chosen)
                self.select(name)
        elif self.current != name:  # on but not shown: show it, keep it on
            btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(False)
            self.select(name)
        else:  # the one shown: off
            self.toggled_op.emit(name, False)
            if not btn.isChecked():
                self.select(None)

    def _edited(self) -> None:
        if not self._filling and self.current is not None:
            self.params_changed.emit(self.current, self.form.values())


__all__ = ["PrepPanel", "QuickOps"]
