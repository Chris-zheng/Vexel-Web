"""Explanations behind a small ⓘ button instead of paragraphs in the panels.

``InfoButton(text)``: hovering shows the text in a small card next to the button; clicking pins
the card (it stays until a click elsewhere or Esc) so it can be read at leisure and its text
selected. ``with_info(widget, text)`` puts a widget (a heading, a parameter name) and its ⓘ in
one row.

Inline mode (视图 → 显示说明文字, config ``sem_inline_help``): every ⓘ is replaced by its text
shown in place, as the panels used to look - for people learning the program. ``set_inline``
switches all live buttons at once.

Status, warnings and the next action to take are not explanations and stay visible; only the
"what is this / how does it work / why" text belongs here.
"""

from __future__ import annotations

import weakref
from typing import Any

from qtpy.QtCore import QPoint, Qt, QTimer
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from vexel.i18n import tr

_BUTTONS: "weakref.WeakSet[InfoButton]" = weakref.WeakSet()
_INLINE: list[bool] = []  # cached config value


def inline() -> bool:
    """Whether explanations are shown in place (视图 → 显示说明文字)."""
    if not _INLINE:
        try:
            from vexel.ui.sem_window import _config

            _INLINE.append(bool(_config().get("sem_inline_help", False)))
        except Exception:  # noqa: BLE001 - no config yet
            _INLINE.append(False)
    return _INLINE[0]


def set_inline(on: bool, *, save: bool = True) -> None:
    """Show every explanation in place (True) or behind its ⓘ (False)."""
    _INLINE[:] = [bool(on)]
    if save:
        try:
            from vexel.ui.sem_window import _set_config

            _set_config("sem_inline_help", bool(on))
        except Exception:  # noqa: BLE001
            pass
    for b in list(_BUTTONS):
        try:
            b._apply_mode()
        except RuntimeError:  # its widget was deleted (a panel rebuilt): forget it
            _BUTTONS.discard(b)


class _Card(QFrame):
    """The text of an ⓘ: a small floating card."""

    def __init__(self, owner: "InfoButton") -> None:
        super().__init__(None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("infoCard")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._owner = owner
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.label.setMaximumWidth(340)
        self.label.setMinimumWidth(280)
        lay.addWidget(self.label)
        self.setStyleSheet(
            "#infoCard { background: palette(tooltip-base); border: 1px solid rgba(100,116,139,0.55); border-radius: 8px; }"
            "#infoCard QLabel { color: palette(tooltip-text); }"
        )

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if event.key() == Qt.Key.Key_Escape:
            self._owner.unpin()
            return
        super().keyPressEvent(event)

    def hideEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().hideEvent(event)
        self._owner._pinned = False  # a popup closed by a click elsewhere


class InfoButton(QToolButton):
    """ⓘ: hover shows ``text``, click pins it. ``inline_label``: the label that shows the same
    text in place in inline mode (made by ``with_info``)."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("infoButton")
        self.setText("ⓘ")
        self.setAutoRaise(True)
        self.setCursor(Qt.CursorShape.WhatsThisCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(tr("说明"))
        self._text = ""
        self._pinned = False
        self._card: _Card | None = None
        self.inline_label: QLabel | None = None
        self._hover = QTimer(self)
        self._hover.setSingleShot(True)
        self._hover.setInterval(250)
        self._hover.timeout.connect(lambda: self.show_card(pinned=False))
        self.clicked.connect(self.toggle_pin)
        self.set_text(text)
        _BUTTONS.add(self)

    # -- text ------------------------------------------------------------------------------------

    def info_text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        """The explanation (translated here); several paragraphs may be joined with newlines."""
        self._text = tr(text) if text else ""
        html = "<br>".join(p for p in self._text.split("\n"))
        if self._card is not None:
            self._card.label.setText(html)
        if self.inline_label is not None:
            self.inline_label.setText(self._text)
        self.setAccessibleDescription(self._text)
        self._apply_mode()

    def _apply_mode(self) -> None:
        has = bool(self._text)
        on = inline() and self.inline_label is not None
        if self.parentWidget() is not None:  # a parentless widget made visible would become a window
            self.setVisible(has and not on)
        elif not has:
            self.hide()
        if self.inline_label is not None:
            self.inline_label.setVisible(has and on)
        if on and self._card is not None:
            self._card.hide()

    # -- the card --------------------------------------------------------------------------------

    def _ensure_card(self) -> _Card:
        if self._card is None:
            self._card = _Card(self)
            self._card.label.setText("<br>".join(self._text.split("\n")))
        return self._card

    def show_card(self, pinned: bool = False) -> None:
        if not self._text or not self.isVisible():
            return
        card = self._ensure_card()
        if pinned and not self._pinned:
            card.hide()
            card.setWindowFlags(Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)  # closes on a click elsewhere
            self._pinned = True
        elif not pinned and self._pinned:
            return
        card.adjustSize()
        g = self.mapToGlobal(QPoint(0, self.height() + 2))
        screen = self.screen().availableGeometry() if self.screen() is not None else None
        x, y = g.x() - card.width() + self.width(), g.y()
        if screen is not None:
            x = max(screen.left() + 4, min(x, screen.right() - card.width() - 4))
            if y + card.height() > screen.bottom():
                y = self.mapToGlobal(QPoint(0, 0)).y() - card.height() - 2
        card.move(x, y)
        card.show()
        if pinned:
            card.setFocus()

    def hide_card(self) -> None:
        if self._card is not None and not self._pinned:
            self._card.hide()

    def toggle_pin(self) -> None:
        if self._pinned:
            self.unpin()
        else:
            self.show_card(pinned=True)

    def unpin(self) -> None:
        self._pinned = False
        if self._card is not None:
            self._card.hide()
            self._card.setWindowFlags(Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)

    def is_pinned(self) -> bool:
        return self._pinned and self._card is not None and self._card.isVisible()

    def card_visible(self) -> bool:
        return self._card is not None and self._card.isVisible()

    def enterEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().enterEvent(event)
        if not self._pinned:
            self._hover.start()

    def leaveEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().leaveEvent(event)
        self._hover.stop()
        self.hide_card()

    def deleteLater(self) -> None:  # noqa: D102
        if self._card is not None:
            self._card.deleteLater()
        super().deleteLater()


def with_info(widget: QWidget, text: str, *, inline_parent: Any = None) -> tuple[QWidget, InfoButton]:
    """``widget`` and an ⓘ for ``text`` in one row (returned with the button). In inline mode the
    text shows under the row instead: pass ``inline_parent`` (a layout) to place that label, else
    it goes inside the returned container below the row."""
    from vexel.ui.widgets import muted

    box = QWidget()
    outer = QVBoxLayout(box)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(2)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    row.addWidget(widget)
    btn = InfoButton()
    row.addWidget(btn)
    row.addStretch(1)
    outer.addLayout(row)
    lab = muted("")
    if inline_parent is not None:
        inline_parent.addWidget(lab)
    else:
        outer.addWidget(lab)
    btn.inline_label = lab
    btn.set_text(text)
    return box, btn


__all__ = ["InfoButton", "inline", "set_inline", "with_info"]
