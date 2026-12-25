"""The overlay control on the image, the same in every module: an eye to show or hide what is
drawn over the picture (the segmentation result, outlines, measurements: the toolbar's 标注, H)
and a slider for how opaque it is.

``OverlayControl(view)`` floats in the top right corner of an image view (a ``QGraphicsView``)
and keeps its place when the view is resized. The window connects ``visibility_changed(bool)``
and ``opacity_changed(float)`` (0.1 … 1.0) to what its view does, and calls ``set_overlays_on``
/ ``set_opacity`` when the same thing is changed elsewhere (H, the 图层 panel, Shift+wheel);
those calls do not emit.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import QEvent, QObject, QSize, Qt, Signal
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QSlider, QToolButton

from vexel.i18n import tr

MIN_PERCENT = 10  # never fully transparent: a hidden overlay is the eye's job
MARGIN = 10  # from the view's top right corner


class OverlayControl(QFrame):
    visibility_changed = Signal(bool)
    opacity_changed = Signal(float)

    def __init__(self, view: Any, *, opacity: float = 1.0) -> None:
        from vexel.ui.icons import icon

        super().__init__(view)  # a child of the view, not of its viewport: it does not scroll with the picture
        self.setObjectName("overlayControl")
        self.view = view
        h = QHBoxLayout(self)
        h.setContentsMargins(4, 2, 8, 2)
        h.setSpacing(6)
        self.eye = QToolButton()
        self.eye.setObjectName("overlayEye")
        self.eye.setCheckable(True)
        self.eye.setChecked(True)
        self.eye.setIcon(icon("eye"))
        self.eye.setIconSize(QSize(16, 16))
        self.eye.setText(tr("叠加层"))
        self.eye.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.eye.setCursor(Qt.CursorShape.PointingHandCursor)
        self.eye.setToolTip(tr("显示或隐藏图上的分割结果和标注（H，与工具栏的“标注”相同）"))
        self.eye.toggled.connect(self._toggled)
        h.addWidget(self.eye)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("overlayOpacity")
        self.slider.setRange(MIN_PERCENT, 100)
        self.slider.setFixedWidth(84)
        self.slider.setToolTip(tr("叠加层的不透明度"))
        self.slider.valueChanged.connect(self._slid)
        h.addWidget(self.slider)
        self.value = QLabel("")
        self.value.setObjectName("overlayValue")
        self.value.setMinimumWidth(self.value.fontMetrics().horizontalAdvance("100%") + 2)
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        h.addWidget(self.value)
        self.set_opacity(opacity)
        view.installEventFilter(self)
        self.place()

    # -- what the window calls ---------------------------------------------------------------------

    def set_overlays_on(self, on: bool) -> None:
        """Show the state without emitting (H or the 图层 panel changed it)."""
        self.eye.blockSignals(True)
        self.eye.setChecked(bool(on))
        self.eye.blockSignals(False)
        self._sync()

    def overlays_on(self) -> bool:
        return self.eye.isChecked()

    def set_opacity(self, alpha: float) -> None:
        """``alpha`` in 0.1 … 1.0, without emitting."""
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(max(MIN_PERCENT / 100, min(1.0, float(alpha))) * 100)))
        self.slider.blockSignals(False)
        self._sync()

    def opacity(self) -> float:
        return self.slider.value() / 100

    def place(self) -> None:
        """Top right of the view's picture area (inside its scroll bars)."""
        self.adjustSize()
        vp = self.view.viewport().geometry()
        self.move(vp.right() - self.width() - MARGIN + 1, vp.top() + MARGIN)
        self.raise_()

    # -- inside ------------------------------------------------------------------------------------

    def _toggled(self, on: bool) -> None:
        self._sync()
        self.visibility_changed.emit(bool(on))

    def _slid(self, value: int) -> None:
        self._sync()
        self.opacity_changed.emit(value / 100)

    def _sync(self) -> None:
        self.value.setText(f"{self.slider.value()}%")
        self.slider.setEnabled(self.eye.isChecked())
        self.value.setEnabled(self.eye.isChecked())

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt
        if obj is self.view and event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.LayoutRequest):
            self.place()
        return super().eventFilter(obj, event)


__all__ = ["MIN_PERCENT", "OverlayControl"]
