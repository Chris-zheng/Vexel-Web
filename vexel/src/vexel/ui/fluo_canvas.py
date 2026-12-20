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

from vexel.ui.visual_tokens import DEFAULT_FILL_ALPHA, DEFAULT_MASK_FILL_OPACITY, fill_opacity_to_alpha
from vexel.ui.visual_tokens import INSTANCE_PALETTE_RGB as INSTANCE_PALETTE


def hex_rgb(colour: str) -> tuple[float, float, float]:
    c = colour.lstrip("#")
    return int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255


def auto_range(channel: np.ndarray) -> tuple[float, float]:
    """Display range: 0.5th to 99.8th percentile (a sample of the pixels for big images)."""
    a = np.asarray(channel)
    step = max(1, int(np.sqrt(a.size / 1_000_000)))
    lo, hi = np.percentile(a[::step, ::step], (0.5, 99.8))
    return float(lo), float(max(hi, lo + 1e-3))


def composite(channels: np.ndarray, colours: list[str], ranges: list[tuple[float, float]], visible: list[bool],
              gammas: list[float] | None = None) -> np.ndarray:  # fmt: skip
    """RGB uint8 ``(Y, X, 3)``: the visible channels added in their colours. ``gammas``: per
    channel, the scaled value is raised to this power (1: linear; below 1 brightens faint signal)."""
    c = np.asarray(channels, np.float32)
    out = np.zeros(c.shape[1:] + (3,), np.float32)
    for i in range(c.shape[0]):
        if not visible[i]:
            continue
        lo, hi = ranges[i]
        v = np.clip((c[i] - lo) / max(hi - lo, 1e-6), 0, 1)
        if gammas is not None and abs(gammas[i] - 1.0) > 1e-3:
            v = v ** gammas[i]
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


def mask_overlay_rgba(labels: np.ndarray, fill_alpha: int = DEFAULT_FILL_ALPHA, outline_alpha: int = 245) -> np.ndarray:
    """RGBA uint8 with neighbor-distinct semi-transparent fills (default 60%) and crisp outlines."""
    from skimage.segmentation import find_boundaries

    lab = np.asarray(labels, np.int32)
    out = np.zeros(lab.shape + (4,), np.uint8)
    ids = np.unique(lab[lab > 0])
    if ids.size == 0:
        return out
    max_id = int(ids[-1])
    # Vectorized 4-neighbor adjacency discovery across touching instances
    adj: dict[int, set[int]] = {int(i): set() for i in ids}
    for a, b in ((lab[:-1, :], lab[1:, :]), (lab[:, :-1], lab[:, 1:])):
        diff = (a != b) & (a > 0) & (b > 0)
        if np.any(diff):
            pairs = np.unique(np.stack([a[diff], b[diff]], axis=1), axis=0)
            for u, v in pairs:
                ui, vi = int(u), int(v)
                adj[ui].add(vi)
                adj[vi].add(ui)
    k_cols = len(INSTANCE_PALETTE)
    lut = np.zeros((max_id + 1, 3), np.uint8)
    assigned: dict[int, int] = {}
    for u in sorted(adj, key=lambda x: (-len(adj[x]), x)):
        used = [0] * k_cols
        for v in adj[u]:
            c = assigned.get(v)
            if c is not None:
                used[c] += 1
        start = (u * 7) % k_cols
        best = min(range(k_cols), key=lambda step: used[(start + step) % k_cols])
        cidx = (start + best) % k_cols
        assigned[u] = cidx
        lut[u] = INSTANCE_PALETTE[cidx]
    fg = lab > 0
    edge = find_boundaries(lab, mode="inner") & fg
    out[fg, :3] = lut[lab[fg]]
    out[fg, 3] = int(np.clip(fill_alpha, 0, 255))
    out[edge, 3] = int(np.clip(outline_alpha, 0, 255))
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
    clicked = Signal(int, int)  # a click without dragging (y, x in the picture)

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
        self.fill_opacity: float = DEFAULT_MASK_FILL_OPACITY
        self._last_cells: np.ndarray | None = None
        self._last_nuclei: np.ndarray | None = None
        self.overlays_allowed = True  # off while the picture is not the XY image (orthogonal views)
        self._press: QPointF | None = None
        from vexel.ui.view_extras import ViewExtras

        self.extras = ViewExtras(self)  # scale bar and 回到原始视图

    def set_pixel_size(self, micrometres: float | None) -> None:
        """The scale bar's pixel size (µm per pixel); None hides it."""
        self.extras.set_pixel_size(micrometres * 1e-6 if micrometres else None)

    def set_composite(self, rgb: np.ndarray) -> None:
        first = self.shape is None or self.shape != rgb.shape[:2]
        self.shape = rgb.shape[:2]
        self.image_item.setPixmap(QPixmap.fromImage(_qimage(rgb)))
        self.scene().setSceneRect(QRectF(0, 0, rgb.shape[1], rgb.shape[0]))
        if first:
            self.fit()

    def set_fill_opacity(self, opacity: float) -> None:
        """Update cell mask fill opacity (0.0..0.95) and redraw active cell overlay immediately."""
        self.fill_opacity = max(0.0, min(0.95, float(opacity)))
        if self._last_cells is not None:
            alpha = fill_opacity_to_alpha(self.fill_opacity)
            self.cells_item.setPixmap(QPixmap.fromImage(_qimage(mask_overlay_rgba(self._last_cells, fill_alpha=alpha))))

    def set_outlines(self, cells: np.ndarray | None, nuclei: np.ndarray | None) -> None:
        self._last_cells = cells
        self._last_nuclei = nuclei
        alpha = fill_opacity_to_alpha(self.fill_opacity)
        self.cells_item.setPixmap(
            QPixmap.fromImage(_qimage(mask_overlay_rgba(cells, fill_alpha=alpha))) if cells is not None else QPixmap()
        )
        self.nuclei_item.setPixmap(QPixmap.fromImage(_qimage(outline_rgba(nuclei, "#f8fafc", 220))) if nuclei is not None else QPixmap())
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
        self.cells_item.setVisible(self.show_outlines and self.overlays_allowed)
        self.nuclei_item.setVisible(self.show_outlines and self.overlays_allowed)
        for it in self.spot_items:
            it.setVisible(self.show_spots and self.overlays_allowed)

    def allow_overlays(self, on: bool) -> None:
        self.overlays_allowed = bool(on)
        self._apply_visibility()

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self._press = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().mouseReleaseEvent(event)
        if self._press is not None and (event.position() - self._press).manhattanLength() < 4 and self.shape is not None:
            p = self.mapToScene(event.position().toPoint())
            y, x = int(p.y()), int(p.x())
            if 0 <= y < self.shape[0] and 0 <= x < self.shape[1]:
                self.clicked.emit(y, x)
        self._press = None

    def has_outlines(self) -> bool:
        return not self.cells_item.pixmap().isNull() or not self.nuclei_item.pixmap().isNull()

    def fit(self) -> None:
        if self.shape is not None:
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.extras.fitted()

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        f = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)
        self.extras.changed()

    def drawForeground(self, painter: Any, rect: Any) -> None:  # noqa: N802 - Qt
        super().drawForeground(painter, rect)
        self.extras.paint(painter)

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802 - Qt
        super().scrollContentsBy(dx, dy)
        if hasattr(self, "extras"):
            self.extras.changed()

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
        if hasattr(self, "extras"):
            self.extras.changed()


__all__ = ["DEFAULT_FILL_ALPHA", "FluoView", "INSTANCE_PALETTE", "auto_range", "composite", "hex_rgb", "mask_overlay_rgba", "outline_rgba"]
