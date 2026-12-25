"""The right-hand step panel's frame, the same in every module (UI1; the 2026-12-24 alignment pass).

- ``side_panel()``: the panel itself: one surface with one border on its left, where it meets
  the image (no gap, no second border inside), at the width every module uses.
- ``page_layout(page)``: a step page's layout with the inset every page uses (``INSET`` on the
  left and right, the same as the step rows' names and summaries and 上一步 / 下一步), so labels,
  inputs and buttons line up from the rows down to the buttons.
- ``page_scroll()``: a step page that scrolls up and down only and is always as wide as the
  panel, so nothing runs past its right edge.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

INSET = 10  # px from the panel's edges to text and controls, in the rows, the pages and the buttons
SIDE_WIDTH = {"zh": 390, "en": 450}  # English names are longer


def side_width() -> int:
    from vexel.i18n import language

    return SIDE_WIDTH.get(language(), SIDE_WIDTH["en"])


def side_panel() -> QFrame:
    """The panel: ``QFrame#sidePanel`` (styled in ``vexel.ui.theme``), no margins of its own."""
    side = QFrame()
    side.setObjectName("sidePanel")
    side.setFixedWidth(side_width())
    return side


def page_layout(page: Any) -> QVBoxLayout:
    """The layout of a step page with the shared inset."""
    lay = QVBoxLayout(page)
    lay.setContentsMargins(INSET, 8, INSET, INSET)
    lay.setSpacing(6)
    return lay


class _FitWidth(QObject):
    """Keeps a scroll area's page exactly as wide as its viewport. ``setWidgetResizable`` alone
    lets the page grow to its layout's minimum width, which the scroll area then clips: on
    Windows (wider controls and fonts, a scrollbar that takes room) a row a few pixels too wide
    pushed every label on the page past the panel's right edge. A fixed width makes the layout
    squeeze that row instead."""

    def __init__(self, scroll: QScrollArea, page: QWidget) -> None:
        super().__init__(scroll)
        self._scroll, self._page = scroll, page
        scroll.viewport().installEventFilter(self)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt's name
        if event.type() == QEvent.Type.Resize and self._scroll.widget() is self._page:
            self._page.setFixedWidth(max(1, self._scroll.viewport().width()))
        return False


def page_scroll(scroll: QScrollArea | None = None) -> tuple[QScrollArea, QFrame, QVBoxLayout]:
    """A step page (``QFrame#sidebar``) in a scroll area that never scrolls sideways."""
    scroll = scroll if scroll is not None else QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    page = QFrame()
    page.setObjectName("sidebar")
    lay = page_layout(page)
    scroll.setWidget(page)
    scroll._fit_width = _FitWidth(scroll, page)  # type: ignore[attr-defined]  # kept with the scroll area
    return scroll, page, lay


__all__ = ["INSET", "SIDE_WIDTH", "page_layout", "page_scroll", "side_panel", "side_width"]
