"""Lightweight non-blocking feedback overlays and wheel-guard filter for the SEM UI.

- ``ToastBanner``: floating bottom-center toast with optional clickable action (e.g. Undo).
- ``CanvasHud``: transient translucent badge over the canvas when adjusting threshold/opacity.
- ``WheelGuardFilter``: prevents unfocused sidebar spinboxes/combos/sliders from hijacking scroll.
"""

from __future__ import annotations

from typing import Any, Callable

from qtpy.QtCore import QEvent, QObject, Qt, QTimer
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton


class ToastBanner(QFrame):
    """Floating bottom-center notification bar with an optional action button (e.g. Undo)."""

    def __init__(self, parent: Any) -> None:
        super().__init__(parent)
        self.setObjectName("toastBanner")
        self.setStyleSheet(
            "#toastBanner { background: rgba(17, 24, 39, 228); color: #f9fafb; "
            "border: 1px solid rgba(255, 255, 255, 40); border-radius: 6px; }"
            "#toastBanner QLabel { color: #f9fafb; background: transparent; }"
            "#toastBanner QPushButton { color: #93c5fd; background: transparent; "
            "border: none; font-weight: 600; padding: 2px 6px; }"
            "#toastBanner QPushButton:hover { color: #dbeafe; text-decoration: underline; }"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 7, 10, 7)
        lay.setSpacing(10)
        self.label = QLabel("")
        self.action_btn = QPushButton("")
        self.action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action_btn.clicked.connect(self._run_action)
        self.action_btn.hide()
        self.undo_btn = self.action_btn  # the action is almost always 撤销
        lay.addWidget(self.label)
        lay.addWidget(self.action_btn)
        self._callback: Callable[[], Any] | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_message(
        self,
        text: str,
        *,
        action_text: str = "",
        on_action: Callable[[], Any] | None = None,
        duration_ms: int = 3500,
    ) -> None:
        self.label.setText(text)
        self._callback = on_action
        if action_text and on_action is not None:
            self.action_btn.setText(action_text)
            self.action_btn.show()
        else:
            self.action_btn.hide()
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        if duration_ms > 0:
            self._timer.start(duration_ms)
        else:
            self._timer.stop()

    def _run_action(self) -> None:
        cb = self._callback
        self._timer.stop()
        self.hide()
        if cb is not None:
            cb()

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        r = parent.rect()
        x = max(12, (r.width() - self.width()) // 2)
        y = max(12, r.height() - self.height() - 18)
        self.move(x, y)


class CanvasHud(QLabel):
    """Short-lived translucent readout shown over the image during wheel parameter adjustments."""

    def __init__(self, parent: Any) -> None:
        super().__init__("", parent)
        self.setObjectName("canvasHud")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet(
            "#canvasHud { background: rgba(15, 23, 42, 210); color: #f8fafc; "
            "border: 1px solid rgba(148, 163, 184, 70); border-radius: 5px; "
            "padding: 5px 12px; font-weight: 600; font-size: 12px; }"
        )
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def flash(self, text: str, duration_ms: int = 1300) -> None:
        self.setText(text)
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        if duration_ms > 0:
            self._timer.start(duration_ms)
        else:
            self._timer.stop()

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        r = parent.rect()
        x = max(12, (r.width() - self.width()) // 2)
        y = 14
        self.move(x, y)


class WheelGuardFilter(QObject):
    """Blocks accidental wheel value changes on unfocused sidebar input controls.

    When scrolling the sidebar, unfocused SpinBox/ComboBox/Slider widgets ignore the wheel event
    so the enclosing QScrollArea scrolls smoothly instead. Focused widgets or Alt+Wheel still work.
    """

    def eventFilter(self, obj: Any, event: Any) -> bool:  # noqa: N802 - Qt
        if event.type() == QEvent.Type.Wheel:
            if not obj.hasFocus() and not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
                event.ignore()
                return True
        return super().eventFilter(obj, event)


__all__ = ["CanvasHud", "ToastBanner", "WheelGuardFilter"]
