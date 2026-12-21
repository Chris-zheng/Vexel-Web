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
from qtpy.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView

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


TILE_GAP = 6  # pixels between the tiles of the side-by-side view


def tile_layout(n: int) -> int:
    """Columns for ``n`` tiles: one row up to 4, then two rows, then a square-ish grid."""
    if n <= 4:
        return n
    if n <= 8:
        return (n + 1) // 2
    return int(np.ceil(np.sqrt(n)))


def montage(tiles: list[np.ndarray], gap: int = TILE_GAP) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """RGB tiles of one size in a grid (``tile_layout``), black between them. Returns the picture
    and each tile's top-left corner ``(x, y)``."""
    h, w = tiles[0].shape[:2]
    cols = tile_layout(len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    out = np.zeros((rows * h + (rows - 1) * gap, cols * w + (cols - 1) * gap, 3), np.uint8)
    corners = []
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        y, x = r * (h + gap), c * (w + gap)
        out[y : y + h, x : x + w] = t[..., :3]
        corners.append((x, y))
    return out, corners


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
    line_drawn = Signal(float, float, float, float)  # 切开: a line dragged across a cell (y0, x0, y1, x1)
    polygon_drawn = Signal(list)  # 添加: an outline clicked point by point, closed by a double click or Enter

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
        self.edit_tool: str | None = None  # editing labels: "delete", "merge", "split", "add" (None: viewing)
        self._draft: list[tuple[float, float]] = []  # the line or outline being drawn, (y, x)
        self._draft_item: Any = None
        self.selection_item = QGraphicsPixmapItem()  # the cell picked while editing (merge: the first one)
        self.selection_item.setZValue(4)
        self.scene().addItem(self.selection_item)
        self.tile_size: tuple[int, int] | None = None  # (h, w) of one tile in the side-by-side view
        self.tile_corners: list[tuple[int, int]] = []
        self._tile_items: list[Any] = []  # outline copies and labels on the other tiles
        self._tile_labels: list[str] = []

    def set_pixel_size(self, micrometres: float | None) -> None:
        """The scale bar's pixel size (µm per pixel); None hides it."""
        self.extras.set_pixel_size(micrometres * 1e-6 if micrometres else None)

    def set_tiles(self, size: tuple[int, int] | None, corners: list[tuple[int, int]] | None = None,
                  labels: list[str] | None = None) -> None:  # fmt: skip
        """The side-by-side view: the picture is a grid of tiles of ``size`` (h, w) with these
        top-left corners; outlines are repeated on every tile, each tile gets its label, and the
        mouse reports positions within a tile. None: one picture."""
        self.tile_size = size
        self.tile_corners = list(corners or []) if size else []
        self._tile_labels = list(labels or []) if size else []
        self._rebuild_tiles()

    def _rebuild_tiles(self) -> None:
        for it in self._tile_items:
            self.scene().removeItem(it)
        self._tile_items = []
        if not self.tile_size:
            return
        for k, (x, y) in enumerate(self.tile_corners):
            if (x, y) != (0, 0):
                for src in (self.cells_item, self.nuclei_item):
                    if not src.pixmap().isNull():
                        it = QGraphicsPixmapItem(src.pixmap())
                        it.setPos(x, y)
                        it.setZValue(src.zValue())
                        it.setData(0, "outline")
                        self.scene().addItem(it)
                        self._tile_items.append(it)
            if k < len(self._tile_labels):
                t = QGraphicsSimpleTextItem(self._tile_labels[k])
                t.setBrush(QBrush(QColor("#f8fafc")))
                f = t.font()
                f.setPointSizeF(11)
                f.setBold(True)
                t.setFont(f)
                t.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                t.setPos(x + 4, y + 2)
                t.setZValue(5)
                self.scene().addItem(t)
                self._tile_items.append(t)
        self._apply_visibility()

    def to_tile(self, y: int, x: int) -> tuple[int, int] | None:
        """A picture position as a position in the image (within whichever tile it falls)."""
        if not self.tile_size:
            return (y, x) if self.shape and 0 <= y < self.shape[0] and 0 <= x < self.shape[1] else None
        h, w = self.tile_size
        for cx, cy in self.tile_corners:
            if cy <= y < cy + h and cx <= x < cx + w:
                return y - cy, x - cx
        return None

    def render_png(self, path: str) -> bool:
        """What is shown (picture, outlines, tile labels) at one screen pixel per image pixel."""
        rect = self.scene().sceneRect()
        img = QImage(int(rect.width()), int(rect.height()), QImage.Format.Format_RGB888)
        img.fill(QColor("#000000"))
        p = QPainter(img)
        self.scene().render(p, QRectF(0, 0, rect.width(), rect.height()), rect)
        p.end()
        return img.save(str(path))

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
        if self.tile_size:
            self._rebuild_tiles()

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
        self.set_selection(None)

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
        for it in self._tile_items:
            if it.data(0) == "outline":
                it.setVisible(self.show_outlines and self.overlays_allowed)

    def allow_overlays(self, on: bool) -> None:
        self.overlays_allowed = bool(on)
        self._apply_visibility()

    # -- editing labels ------------------------------------------------------------------------------

    def set_edit_tool(self, tool: str | None) -> None:
        """Editing tools: clicks pick cells (删除, 合并), a drag draws a cutting line (切开), clicks
        draw an outline (添加); dragging no longer moves the picture (scroll bars and the wheel do)."""
        self.edit_tool = tool
        self._clear_draft()
        self.setDragMode(QGraphicsView.DragMode.NoDrag if tool in ("split", "add") else QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if tool else Qt.CursorShape.OpenHandCursor)

    def set_selection(self, mask: np.ndarray | None) -> None:
        """Highlight these pixels (a picked cell); None clears."""
        if mask is None or not mask.any():
            self.selection_item.setPixmap(QPixmap())
            return
        rgba = np.zeros(mask.shape + (4,), np.uint8)
        rgba[mask] = (250, 204, 21, 110)
        self.selection_item.setPixmap(QPixmap.fromImage(_qimage(rgba)))

    def _clear_draft(self) -> None:
        self._draft = []
        if self._draft_item is not None:
            self.scene().removeItem(self._draft_item)
            self._draft_item = None

    def _draw_draft(self, extra: tuple[float, float] | None = None) -> None:
        from qtpy.QtGui import QPainterPath

        pts = self._draft + ([extra] if extra else [])
        if self._draft_item is None:
            pen = QPen(QColor("#facc15"))
            pen.setCosmetic(True)
            pen.setWidthF(2.0)
            pen.setStyle(Qt.PenStyle.DashLine)
            self._draft_item = self.scene().addPath(QPainterPath(), pen)
            self._draft_item.setZValue(6)
        path = QPainterPath()
        if pts:
            path.moveTo(pts[0][1], pts[0][0])
            for y, x in pts[1:]:
                path.lineTo(x, y)
        self._draft_item.setPath(path)

    def finish_outline(self) -> None:
        """添加: close the outline being drawn and hand it on."""
        if self.edit_tool == "add" and len(self._draft) >= 3:
            pts = list(self._draft)
            self._clear_draft()
            self.polygon_drawn.emit(pts)

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.edit_tool and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_outline()
            return
        if self.edit_tool and event.key() == Qt.Key.Key_Escape:
            self._clear_draft()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self._press = event.position()
        if self.edit_tool == "split" and self.tile_size is None:
            p = self.mapToScene(event.position().toPoint())
            self._draft = [(p.y(), p.x())]
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        p = self.mapToScene(event.position().toPoint())
        if self.edit_tool == "split" and self._draft:
            (y0, x0), (y1, x1) = self._draft[0], (p.y(), p.x())
            self._clear_draft()
            self._press = None
            if np.hypot(y1 - y0, x1 - x0) >= 3:
                self.line_drawn.emit(y0, x0, y1, x1)
            return
        super().mouseReleaseEvent(event)
        if self._press is not None and (event.position() - self._press).manhattanLength() < 4 and self.shape is not None:
            if self.edit_tool == "add":
                self._draft.append((p.y(), p.x()))
                self._draw_draft()
            else:
                hit = self.to_tile(int(p.y()), int(p.x()))
                if hit is not None:
                    self.clicked.emit(*hit)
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
        if self.edit_tool == "add":
            self.finish_outline()
            return
        if self.edit_tool:
            return
        self.fit()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().mouseMoveEvent(event)
        if self.edit_tool in ("split", "add") and self._draft:
            q = self.mapToScene(event.position().toPoint())
            if self.edit_tool == "split":
                self._draft = self._draft[:1]
            self._draw_draft((q.y(), q.x()))
        if self.shape is not None:
            p: QPointF = self.mapToScene(event.position().toPoint() if hasattr(event, "position") else event.pos())
            hit = self.to_tile(int(p.y()), int(p.x()))
            if hit is not None:
                self.hovered.emit(*hit)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        if hasattr(self, "extras"):
            self.extras.changed()


__all__ = ["DEFAULT_FILL_ALPHA", "FluoView", "INSTANCE_PALETTE", "TILE_GAP", "auto_range", "composite", "hex_rgb", "mask_overlay_rgba", "montage",
           "outline_rgba", "tile_layout"]  # fmt: skip
