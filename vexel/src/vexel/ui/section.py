"""A panel section that folds away: a heading with a right/down arrow that shows or hides its content.

``Section(key, title)``: ``body`` is a ``QVBoxLayout`` for the content; clicking the heading
folds or unfolds it, and the state is kept per ``key`` in the config (``sem_sections``) so the
panel looks the same next time. ``set_open(True)`` unfolds it from code (for example when the
workflow leads there). An optional ⓘ explanation sits next to the heading.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QHBoxLayout, QToolButton, QVBoxLayout, QWidget

from vexel.i18n import tr


def _states() -> dict[str, bool]:
    try:
        from vexel.ui.sem_window import _config

        return dict(_config().get("sem_sections") or {})
    except Exception:  # noqa: BLE001
        return {}


def _save(key: str, on: bool) -> None:
    try:
        from vexel.ui.sem_window import _set_config

        st = _states()
        st[key] = bool(on)
        _set_config("sem_sections", st)
    except Exception:  # noqa: BLE001
        pass


class Section(QWidget):
    toggled = Signal(bool)

    def __init__(self, key: str, title: str, *, info: str = "", default_open: bool = False, remember: bool = True,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.key = key
        self.remember = remember  # False: an accordion step, opened by the workflow, not remembered
        self._title = tr(title)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(2)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.head = QToolButton()
        self.head.setObjectName("sectionHead")
        self.head.setCheckable(True)
        self.head.setAutoRaise(True)
        self.head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.head.setCursor(Qt.CursorShape.PointingHandCursor)
        self.head.toggled.connect(self._on_toggle)
        row.addWidget(self.head)
        self.info_btn = None
        if info:
            from vexel.ui.info import InfoButton

            self.info_btn = InfoButton(info)
            row.addWidget(self.info_btn)
        self.badge = QToolButton()  # a short state next to the heading ("3 处修正"), shown folded or not
        self.badge.setObjectName("sectionBadge")
        self.badge.setAutoRaise(True)
        self.badge.setEnabled(False)
        self.badge.hide()
        row.addWidget(self.badge)
        row.addStretch(1)
        outer.addLayout(row)
        self.content = QWidget()
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(4)
        outer.addWidget(self.content)
        on = _states().get(key, default_open) if remember else default_open
        self.head.blockSignals(True)
        self.head.setChecked(on)
        self.head.blockSignals(False)
        self._apply(on)

    def _apply(self, on: bool) -> None:
        self.head.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.head.setText(self._title)
        self.head.setToolTip(tr("收起") if on else tr("展开"))
        self.content.setVisible(on)

    def _on_toggle(self, on: bool) -> None:
        self._apply(on)
        if self.remember:
            _save(self.key, on)
        self.toggled.emit(on)

    def is_open(self) -> bool:
        return self.head.isChecked()

    def set_open(self, on: bool) -> None:
        if self.head.isChecked() != on:
            self.head.setChecked(on)

    def set_badge(self, text: str) -> None:
        self.badge.setText(text)
        self.badge.setToolTip(text)
        self.badge.setVisible(bool(text))

    def addWidget(self, w: Any) -> None:  # noqa: N802 - mirrors QLayout
        self.body.addWidget(w)

    def addLayout(self, lay: Any) -> None:  # noqa: N802
        self.body.addLayout(lay)


class Accordion:
    """Steps as ``Section``s of which only one is open (U4): opening one folds the others; a
    folded step shows one line of what it did (``set_summary``), the open one its content."""

    def __init__(self, sections: list[Section]) -> None:
        self.sections = sections
        self._summaries: dict[str, str] = {}
        self._footer: Any = None
        for sec in sections:
            sec.toggled.connect(lambda on, sec=sec: self._toggled(sec, on))
        self._refresh()

    def _toggled(self, sec: Section, on: bool) -> None:
        if on:
            for other in self.sections:
                if other is not sec and other.is_open():
                    other.head.blockSignals(True)
                    other.head.setChecked(False)
                    other.head.blockSignals(False)
                    other._apply(False)
        self._refresh()

    def open(self, key: str) -> None:
        for sec in self.sections:
            if sec.key == key:
                sec.set_open(True)
        self._refresh()

    def current(self) -> str | None:
        return next((s.key for s in self.sections if s.is_open()), None)

    def set_summary(self, key: str, text: str) -> None:
        self._summaries[key] = text
        self._refresh()

    def set_locked(self, key: str, why: str = "") -> None:
        """A step that cannot be opened yet (``why``: what must happen first; "" unlocks it). The
        open step stays open."""
        for sec in self.sections:
            if sec.key == key:
                sec.head.setEnabled(not why or sec.is_open())
                sec.head.setToolTip(why or (tr("收起") if sec.is_open() else tr("展开")))

    def set_footer(self, widget: Any) -> None:
        """A strip kept at the end of the open step (the progress of what is running)."""
        self._footer = widget
        self._refresh()

    def _refresh(self) -> None:
        for sec in self.sections:
            sec.set_badge("" if sec.is_open() else self._summaries.get(sec.key, ""))
        if self._footer is not None:
            sec = next((s for s in self.sections if s.is_open()), self.sections[-1])
            if self._footer.parentWidget() is not sec.content or sec.body.indexOf(self._footer) != sec.body.count() - 1:
                if self._footer.parentWidget() is not None and self._footer.parentWidget().layout() is not None:
                    self._footer.parentWidget().layout().removeWidget(self._footer)
                sec.body.addWidget(self._footer)


__all__ = ["Accordion", "Section"]
