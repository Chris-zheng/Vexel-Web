"""The fluorescence window's image: a colour composite of the visible channels with outlines.

``composite(channels, colours, ranges, visible)`` mixes channels additively in their display
colours, each stretched over its display range (as on a microscope: black to full colour).
``FluoView`` shows the composite, cell and nucleus outlines (from label images) and spots;
the mouse wheel zooms around the pointer, a drag pans, double click fits the image.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import QGraphicsEllipseItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


def hex_rgb(colour: str) -> tuple[float, float, float]:
    c = colour.lstrip("#")
    return int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255


def auto_range(channel: np.ndarray) -> tuple[float, float]:
    """Display range: 0.5th to 99.8th percentile (a sample of the pixels for big images)."""
    a = np.asarray(channel)
    step = max(1, int(np.sqrt(a.size / 1_000_000)))
    lo, hi = np.percentile(a[::step, ::step], (0.5, 99.8))
    return float(lo), float(max(hi, lo + 1e-3))


def composite(channels: np.ndarray, colours: list[str], ranges: list[tuple[float, float]], visible: list[bool]) -> np.ndarray:
    """RGB uint8 ``(Y, X, 3)``: the visible channels added in their colours."""
    c = np.asarray(channels, np.float32)
    out = np.zeros(c.shape[1:] + (3,), np.float32)
    for i in range(c.shape[0]):
        if not visible[i]:
            continue
        lo, hi = ranges[i]
        v = np.clip((c[i] - lo) / max(hi - lo, 1e-6), 0, 1)
        r, g, b = hex_rgb(colours[i])
        out[..., 0] += v * r
        out[..., 1] += v * g
        out[..., 2] += v * b
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def outline_rgba(labels: np.ndarray, colour: str, alpha: int = 230) -> np.ndarray:
    """RGBA uint8 with the boundaries of ``labels`` in ``colour``, transparent elsewhere."""
    from skimage.segmentation import find_boundaries

    lab = np.asarray(labels)
    edge = find_boundaries(lab, mode="inner") & (lab > 0)
    r, g, b = (int(255 * x) for x in hex_rgb(colour))
    out = np.zeros(lab.shape + (4,), np.uint8)
    out[edge] = (r, g, b, alpha)
    return out


def _qimage(a: np.ndarray) -> QImage:
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    if a.ndim == 3 and a.shape[2] == 4:
        img = QImage(a.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    else:
        img = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return img.copy()  # own the pixels


class FluoView(QGraphicsView):
    hovered = Signal(int, int)  # pixel under the mouse

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("#0b0f14")))
        self.setMouseTracking(True)
        self.image_item = QGraphicsPixmapItem()
        self.cells_item = QGraphicsPixmapItem()
        self.nuclei_item = QGraphicsPixmapItem()
        for z, it in enumerate((self.image_item, self.cells_item, self.nuclei_item)):
            it.setZValue(z)
            self.scene().addItem(it)
        self.spot_items: list[QGraphicsEllipseItem] = []
        self.shape: tuple[int, int] | None = None
        self.show_outlines = True
        self.show_spots = True

    def set_composite(self, rgb: np.ndarray) -> None:
        first = self.shape is None or self.shape != rgb.shape[:2]
        self.shape = rgb.shape[:2]
        self.image_item.setPixmap(QPixmap.fromImage(_qimage(rgb)))
        self.scene().setSceneRect(QRectF(0, 0, rgb.shape[1], rgb.shape[0]))
        if first:
            self.fit()

    def set_outlines(self, cells: np.ndarray | None, nuclei: np.ndarray | None) -> None:
        self.cells_item.setPixmap(QPixmap.fromImage(_qimage(outline_rgba(cells, "#facc15"))) if cells is not None else QPixmap())
        self.nuclei_item.setPixmap(QPixmap.fromImage(_qimage(outline_rgba(nuclei, "#e5e7eb", 170))) if nuclei is not None else QPixmap())
        self._apply_visibility()

    def set_spots(self, spots: np.ndarray | None, radius: float = 3.0) -> None:
        for it in self.spot_items:
            self.scene().removeItem(it)
        self.spot_items = []
        if spots is None:
            return
        pen = QPen(QColor("#f97316"))
        pen.setCosmetic(True)
        pen.setWidthF(1.5)
        for y, x, *_ in np.asarray(spots)[:5000]:
            it = QGraphicsEllipseItem(float(x) - radius + 0.5, float(y) - radius + 0.5, 2 * radius, 2 * radius)
            it.setPen(pen)
            it.setZValue(3)
            self.scene().addItem(it)
            self.spot_items.append(it)
        self._apply_visibility()

    def clear_results(self) -> None:
        self.set_outlines(None, None)
        self.set_spots(None)

    def set_layers(self, outlines: bool | None = None, spots: bool | None = None) -> None:
        if outlines is not None:
            self.show_outlines = outlines
        if spots is not None:
            self.show_spots = spots
        self._apply_visibility()

    def _apply_visibility(self) -> None:
        self.cells_item.setVisible(self.show_outlines)
        self.nuclei_item.setVisible(self.show_outlines)
        for it in self.spot_items:
            it.setVisible(self.show_spots)

    def has_outlines(self) -> bool:
        return not self.cells_item.pixmap().isNull() or not self.nuclei_item.pixmap().isNull()

    def fit(self) -> None:
        if self.shape is not None:
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        f = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)

    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self.fit()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().mouseMoveEvent(event)
        if self.shape is not None:
            p: QPointF = self.mapToScene(event.position().toPoint() if hasattr(event, "position") else event.pos())
            y, x = int(p.y()), int(p.x())
            if 0 <= y < self.shape[0] and 0 <= x < self.shape[1]:
                self.hovered.emit(y, x)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)


__all__ = ["FluoView", "auto_range", "composite", "hex_rgb", "outline_rgba"]
