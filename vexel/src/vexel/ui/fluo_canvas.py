"""The fluorescence window's image: a colour composite of the visible channels with outlines.

The pure-NumPy parts (display ranges, composite, outlines, montage) live in
:mod:`vexel.packs.fluo.render` and are re-exported here.
``FluoView`` shows the composite, cell and nucleus outlines (from label images) and spots;
the mouse wheel zooms around the pointer, a drag pans, double click fits the image.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView

from vexel.packs.fluo.render import TILE_GAP, auto_range, composite, hex_rgb, montage, outline_rgba, tile_layout  # noqa: F401  re-exported
from vexel.ui.shared.image_canvas import ImageCanvas
from vexel.ui.visual_tokens import DEFAULT_FILL_ALPHA, DEFAULT_MASK_FILL_OPACITY, fill_opacity_to_alpha
from vexel.ui.visual_tokens import INSTANCE_PALETTE_RGB as INSTANCE_PALETTE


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


class FluoView(ImageCanvas):
    hovered = Signal(int, int)  # pixel under the mouse
    clicked = Signal(int, int)  # a click without dragging (y, x in the picture)
    line_drawn = Signal(float, float, float, float)  # 切开: a line dragged across a cell (y0, x0, y1, x1)
    polygon_drawn = Signal(list)  # 添加: an outline clicked point by point, closed by a double click or Enter
    length_cleared = Signal()  # 长度: Esc cleared the measured line

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setBackgroundBrush(QBrush(QColor("#0b0f14")))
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
        self.add_extras()  # scale bar and 回到原始视图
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
        self.setDragMode(QGraphicsView.DragMode.NoDrag if tool in ("split", "add", "length", "region") else QGraphicsView.DragMode.ScrollHandDrag)
        if tool != "length":
            self.show_length(None)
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
        if self.edit_tool == "region" and len(pts) == 2:  # 框选区域: the box between the two corners
            (ya, xa), (yb, xb) = pts
            path.addRect(min(xa, xb), min(ya, yb), abs(xb - xa), abs(yb - ya))
        elif pts:
            path.moveTo(pts[0][1], pts[0][0])
            for y, x in pts[1:]:
                path.lineTo(x, y)
        self._draft_item.setPath(path)

    def show_region(self, rect: tuple[float, float, float, float] | None) -> None:
        """框选区域: the box analysed (y0, x0, y1, x1), dashed; None clears it."""
        old = getattr(self, "_region_item", None)
        if old is not None:
            self.scene().removeItem(old)
            self._region_item = None
        if rect is None:
            return
        y0, x0, y1, x1 = rect
        pen = QPen(QColor("#38bdf8"))
        pen.setCosmetic(True)
        pen.setWidthF(1.5)
        pen.setStyle(Qt.PenStyle.DashLine)
        self._region_item = self.scene().addRect(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0), pen)
        self._region_item.setZValue(5)

    def show_length(self, line: tuple[float, float, float, float] | None, label: str = "") -> None:
        """长度: the measured line (y0, x0, y1, x1) with its length; None clears it."""
        from qtpy.QtWidgets import QGraphicsSimpleTextItem

        for item in getattr(self, "_length_items", []):
            self.scene().removeItem(item)
        self._length_items: list[Any] = []
        if line is None:
            return
        y0, x0, y1, x1 = line
        pen = QPen(QColor("#f472b6"))
        pen.setCosmetic(True)
        pen.setWidthF(2.0)
        item = self.scene().addLine(x0, y0, x1, y1, pen)
        item.setZValue(6)
        self._length_items.append(item)
        if label:
            text = QGraphicsSimpleTextItem(label)
            text.setBrush(QColor("#f472b6"))
            text.setFlag(text.GraphicsItemFlag.ItemIgnoresTransformations)
            text.setPos(x1 + 3, y1 + 3)
            text.setZValue(6)
            self.scene().addItem(text)
            self._length_items.append(text)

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
            if self.edit_tool == "length":
                self.show_length(None)
                self.length_cleared.emit()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self._press = event.position()
        if self.edit_tool in ("split", "length", "region") and self.tile_size is None:
            p = self.mapToScene(event.position().toPoint())
            self._draft = [(p.y(), p.x())]
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        p = self.mapToScene(event.position().toPoint())
        if self.edit_tool in ("split", "length", "region") and self._draft:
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

    def has_picture(self) -> bool:
        return self.shape is not None

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self.zoom_by(1 if event.angleDelta().y() > 0 else -1)



    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.edit_tool == "add":
            self.finish_outline()
            return
        if self.edit_tool:
            return
        self.fit()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().mouseMoveEvent(event)
        if self.edit_tool in ("split", "add", "length", "region") and self._draft:
            q = self.mapToScene(event.position().toPoint())
            if self.edit_tool in ("split", "length", "region"):
                self._draft = self._draft[:1]
            self._draw_draft((q.y(), q.x()))
        if self.shape is not None:
            p: QPointF = self.mapToScene(event.position().toPoint() if hasattr(event, "position") else event.pos())
            hit = self.to_tile(int(p.y()), int(p.x()))
            if hit is not None:
                self.hovered.emit(*hit)



__all__ = ["DEFAULT_FILL_ALPHA", "FluoView", "INSTANCE_PALETTE", "TILE_GAP", "auto_range", "composite", "hex_rgb", "mask_overlay_rgba", "montage",
           "outline_rgba", "tile_layout"]  # fmt: skip
