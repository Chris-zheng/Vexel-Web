"""What every image view in Vexel shares (docs/review_modularity.md, M3): a scene, zoom under the
pointer, the scale bar and 回到原始视图 (``ViewExtras``), and fitting the picture. The SEM view
(``sem_canvas.ImageView``) and the fluorescence view (``fluo_canvas.FluoView``) add their own tools
on top; a new module's view starts here."""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import QEvent, Qt, Signal
from qtpy.QtWidgets import QGraphicsScene, QGraphicsView

ZOOM_STEP = 1.2


class ImageCanvas(QGraphicsView):
    pointer_moved = Signal(float, float)  # x, y in the picture (scene) under the pointer, whatever the tool
    pointer_left = Signal()
    view_changed = Signal()  # zoomed, scrolled, fitted or resized (the status bar's zoom)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.extras: Any = None  # ViewExtras; made by add_extras once the subclass is set up
        self.viewport().installEventFilter(self)  # sees the pointer without taking events from the tools

    def eventFilter(self, obj: Any, event: Any) -> bool:  # noqa: N802 - Qt
        if obj is self.viewport():
            kind = event.type()
            if kind == QEvent.Type.MouseMove:
                pos = event.position() if hasattr(event, "position") else event.pos()
                p = self.mapToScene(int(pos.x()), int(pos.y()))
                self.pointer_moved.emit(float(p.x()), float(p.y()))
            elif kind == QEvent.Type.Leave:
                self.pointer_left.emit()
        return super().eventFilter(obj, event)

    def add_extras(self) -> None:
        """The scale bar and 回到原始视图 (they read the subclass's pixel size and picture)."""
        from vexel.ui.view_extras import ViewExtras

        self.extras = ViewExtras(self)

    def has_picture(self) -> bool:
        return True

    def fit(self) -> None:
        """The whole picture in the window."""
        if self.has_picture():
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            if getattr(self, "extras", None) is not None:
                self.extras.fitted()
        self.view_changed.emit()

    def zoom_by(self, steps: float) -> None:
        """Zoom in (steps > 0) or out under the pointer, ``ZOOM_STEP`` per step."""
        f = ZOOM_STEP**steps
        self.scale(f, f)
        if getattr(self, "extras", None) is not None:
            self.extras.changed()
        self.view_changed.emit()

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802 - Qt
        super().scrollContentsBy(dx, dy)
        if getattr(self, "extras", None) is not None:
            self.extras.changed()
        self.view_changed.emit()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        if getattr(self, "extras", None) is not None:
            self.extras.changed()
        self.view_changed.emit()

    def drawForeground(self, painter: Any, rect: Any) -> None:  # noqa: N802 - Qt
        super().drawForeground(painter, rect)
        if getattr(self, "extras", None) is not None:
            self.extras.paint(painter)


__all__ = ["ImageCanvas", "ZOOM_STEP"]
