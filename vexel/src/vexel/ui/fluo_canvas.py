"""The fluorescence window's image: a colour composite of the visible channels with outlines.

The pure-NumPy parts (display ranges, composite, outlines, montage) live in
:mod:`vexel.packs.fluo.render` and are re-exported here.
``FluoView`` shows the composite, cell and nucleus outlines (from label images) and spots;
the mouse wheel zooms around the pointer, a drag pans, double click fits the image.

A picture above ``TILED_PIXELS`` is not composited whole: ``set_tiled`` shows it through the
shared pyramid viewport (``vexel.ui.shared.pyramid_canvas``), coloured tile by tile at the
resolution the zoom needs, and outlines, the selection, the 卷帘 and the side-by-side tiles follow
it. Scene coordinates stay full-resolution pixels, so clicks, readouts and tools are unchanged; the
analysis never sees any of this (display only).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QTransform
from qtpy.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView

from vexel.i18n import tr
from vexel.packs.fluo.render import TILE_GAP, auto_range, composite, hex_rgb, montage, outline_rgba, tile_layout  # noqa: F401  re-exported
from vexel.ui.shared.image_canvas import ImageCanvas
from vexel.ui.shared.pyramid_canvas import PYRAMID_PIXEL_THRESHOLD, MappedSource, PyramidImageSource, PyramidViewportController, rgb_to_pixmap
from vexel.ui.visual_tokens import DEFAULT_FILL_ALPHA, DEFAULT_MASK_FILL_OPACITY, fill_opacity_to_alpha
from vexel.ui.visual_tokens import INSTANCE_PALETTE_RGB as INSTANCE_PALETTE


def track_colour(label: int) -> tuple[int, int, int]:
    """The colour of label ``label`` drawn ``by_id`` (a track's colour in every frame)."""
    return tuple(int(v) for v in INSTANCE_PALETTE[int(label) % len(INSTANCE_PALETTE)])  # type: ignore[return-value]


TILED_PIXELS = PYRAMID_PIXEL_THRESHOLD  # pictures with more pixels are shown as tiles (set_tiled)
EXPORT_MAX_SIDE = 8192  # 导出当前显示的图 of a tiled picture: at most this many pixels a side
_BAND = 2048  # rows at a time when colouring a big label image


def label_colours(labels: np.ndarray, *, by_id: bool = False) -> np.ndarray | None:
    """Each label's fill colour, ``(max label + 1, 3)`` uint8: touching cells get different colours
    (``by_id``: from the value alone). None: no labels. Read in bands of rows, so a huge label
    image needs no whole-image temporaries; the colours are the same as reading it at once."""
    lab = np.asarray(labels)
    if lab.size == 0:
        return None
    max_id = int(lab.max())
    if max_id <= 0:
        return None
    present = np.zeros(max_id + 1, bool)
    pair_parts: list[np.ndarray] = []
    for r0 in range(0, lab.shape[0], _BAND):
        band = np.asarray(lab[r0 : r0 + _BAND + 1], np.int32)  # one row more: the pairs across the band edge
        own = band[: min(_BAND, band.shape[0])]
        present[np.unique(own[own > 0])] = True
        for a, b in ((band[:-1, :], band[1:, :]), (own[:, :-1], own[:, 1:])):
            diff = (a != b) & (a > 0) & (b > 0)
            if np.any(diff):
                pair_parts.append(np.unique(np.stack([a[diff], b[diff]], axis=1), axis=0))
    ids = np.flatnonzero(present)
    # Vectorized 4-neighbor adjacency discovery across touching instances
    adj: dict[int, set[int]] = {int(i): set() for i in ids}
    if pair_parts:
        for u, v in np.unique(np.concatenate(pair_parts), axis=0):
            ui, vi = int(u), int(v)
            adj[ui].add(vi)
            adj[vi].add(ui)
    k_cols = len(INSTANCE_PALETTE)
    lut = np.zeros((max_id + 1, 3), np.uint8)
    if by_id:
        lut[ids] = np.asarray(INSTANCE_PALETTE, np.uint8)[ids % k_cols]
        adj = {}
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
    return lut


def labels_rgba(labels: np.ndarray, lut: np.ndarray | None, fill_alpha: int = DEFAULT_FILL_ALPHA, outline_alpha: int = 245) -> np.ndarray:
    """RGBA uint8 of ``labels`` filled in ``lut``'s colours with crisp outlines (``label_colours``)."""
    from skimage.segmentation import find_boundaries

    lab = np.asarray(labels, np.int32)
    out = np.zeros(lab.shape + (4,), np.uint8)
    if lut is None:
        return out
    fg = lab > 0
    edge = find_boundaries(lab, mode="inner") & fg
    out[fg, :3] = lut[np.minimum(lab[fg], len(lut) - 1)]
    out[fg, 3] = int(np.clip(fill_alpha, 0, 255))
    out[edge, 3] = int(np.clip(outline_alpha, 0, 255))
    return out


def mask_overlay_rgba(labels: np.ndarray, fill_alpha: int = DEFAULT_FILL_ALPHA, outline_alpha: int = 245, *, by_id: bool = False) -> np.ndarray:
    """RGBA uint8 with neighbor-distinct semi-transparent fills (default 60%) and crisp outlines.
    ``by_id``: each label's colour from its value alone (``track_colour``), the same in every frame."""
    return labels_rgba(labels, label_colours(labels, by_id=by_id), fill_alpha, outline_alpha)


def _qimage(a: np.ndarray) -> QImage:
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    if a.ndim == 3 and a.shape[2] == 4:
        img = QImage(a.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    else:
        img = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return img.copy()  # own the pixels


def _tile_render(colour: Any) -> Any:
    """A picture tile ``(C, h, w)`` as a pixmap, coloured by ``colour``."""
    return lambda tile: rgb_to_pixmap(colour(tile))


class FluoView(ImageCanvas):
    hovered = Signal(int, int)  # pixel under the mouse
    clicked = Signal(int, int)  # a click without dragging (y, x in the picture)
    line_drawn = Signal(float, float, float, float)  # 切开: a line dragged across a cell (y0, x0, y1, x1)
    polygon_drawn = Signal(list)  # 添加: an outline clicked point by point, closed by a double click or Enter
    length_cleared = Signal()  # 长度: Esc cleared the measured line
    split_moved = Signal(float)  # 卷帘: the line dragged to 0..1 of the width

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
        self._by_id = False  # outlines coloured by label value (tracks), not neighbour-distinct
        self._track_items: list[Any] = []  # track numbers and trails over the cells
        self.overlays_allowed = True  # off while the picture is not the XY image (orthogonal views)
        self.overlay_opacity = 1.0  # 叠加层 on the image: outlines, masks and spots together
        self._press: QPointF | None = None
        self.add_extras()  # scale bar and 回到原始视图
        self.edit_tool: str | None = None  # editing labels: "delete", "merge", "split", "add" (None: viewing)
        self._draft: list[tuple[float, float]] = []  # the line or outline being drawn, (y, x)
        self._draft_item: Any = None
        self.selection_item = QGraphicsPixmapItem()  # the cell picked while editing (merge: the first one)
        self.selection_item.setZValue(4)
        self.scene().addItem(self.selection_item)
        self.selection_border = []  # the picked cell's border: a wide soft glow under a solid line
        for colour, width in ((QColor(250, 204, 21, 150), 7.0), (QColor("#facc15"), 2.4)):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            it = self.scene().addPath(QPainterPath(), pen)
            it.setZValue(4.5)
            self.selection_border.append(it)
        self.tile_size: tuple[int, int] | None = None  # (h, w) of one tile in the side-by-side view
        self.tile_corners: list[tuple[int, int]] = []
        self._tile_items: list[Any] = []  # outline copies and labels on the other tiles
        self._tile_labels: list[str] = []
        from vexel.ui.shared.compare import CompareCurtain

        self.curtain = CompareCurtain(self, z=0.5, on_moved=self.split_moved.emit)  # 卷帘, shared with the SEM view
        # a huge picture as tiles (set_tiled): the picture's controllers (one per side-by-side tile),
        # the outlines' (per tile), and what they were made from; None while the picture is whole
        self.tiled_pixels = TILED_PIXELS
        self.export_reduced: tuple[int, int] | None = None  # the last render_png's size, if smaller than the picture
        self._tiled: dict[str, Any] | None = None
        self._pic_ctrls: list[PyramidViewportController] = []
        self._ovl_ctrls: list[tuple[str, PyramidViewportController]] = []
        self._ovl_src: dict[str, Any] = {}
        self.view_changed.connect(self.sync_tiles)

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
        if self._tiled is not None:
            self._build_overlay_tiles()
        if not self.tile_size:
            return
        for k, (x, y) in enumerate(self.tile_corners):
            if (x, y) != (0, 0) and self._tiled is None:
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
        """What is shown (picture, outlines, tile labels) at one screen pixel per image pixel; a
        tiled picture at most ``EXPORT_MAX_SIDE`` pixels a side (drawn from the matching level)."""
        rect = self.scene().sceneRect()
        k = 1.0
        if self._tiled is not None:
            k = min(1.0, EXPORT_MAX_SIDE / max(rect.width(), rect.height(), 1.0))
            for ctrl in self._all_ctrls():
                ctrl.update_viewport(rect, k)  # every tile of the whole picture, at this scale
            self.curtain.draw_all(k)
        img = QImage(max(1, int(rect.width() * k)), max(1, int(rect.height() * k)), QImage.Format.Format_RGB888)
        self.export_reduced = (img.width(), img.height()) if k < 1.0 else None
        img.fill(QColor("#000000"))
        p = QPainter(img)
        self.scene().render(p, QRectF(0, 0, img.width(), img.height()), rect)
        p.end()
        if self._tiled is not None:  # back to what the window shows, without the export's tiles
            for ctrl in self._all_ctrls():
                ctrl.clear_cache()
            self.curtain.draw_all(None)
            self.sync_tiles()
        return img.save(str(path))

    def set_composite(self, rgb: np.ndarray, before: np.ndarray | None = None) -> None:
        """Show ``rgb``; ``before`` (the same size: the picture before preprocessing) is what the
        卷帘 shows left of its line (None: nothing to compare)."""
        was_tiled = self._drop_tiled()
        first = self.shape is None or self.shape != rgb.shape[:2]
        self.shape = rgb.shape[:2]
        self.image_item.setPixmap(QPixmap.fromImage(_qimage(rgb)))
        self.scene().setSceneRect(QRectF(0, 0, rgb.shape[1], rgb.shape[0]))
        ok = before is not None and before.shape[:2] == rgb.shape[:2]
        self.curtain.set_before(_qimage(before) if ok else None)
        if was_tiled:
            self.set_outlines(self._last_cells, self._last_nuclei, by_id=self._by_id)
        if first:
            self.fit()

    # -- huge pictures as tiles ----------------------------------------------------------------------

    def wants_tiles(self, shape: tuple[int, ...]) -> bool:
        """Whether a picture of this (…, Y, X) shape is shown as tiles (``set_tiled``)."""
        return int(shape[-2]) * int(shape[-1]) > self.tiled_pixels

    def is_tiled(self) -> bool:
        return self._tiled is not None

    def saved_note(self, name: str) -> str:
        """The status line after ``render_png`` saved ``name`` (with its size if it was reduced)."""
        if self.export_reduced:
            w, h = self.export_reduced
            return tr(f"已保存 {name} · 缩小到 {w} × {h} 像素")
        return tr(f"已保存 {name}")

    def set_tiled(self, channels: np.ndarray, parts: list[tuple[Any, tuple[int, int]]],
                  before: tuple[np.ndarray, Any] | None = None) -> None:  # fmt: skip
        """Show ``channels`` (C, Y, X) as tiles at screen resolution, never composited whole.
        ``parts``: ``(colour, (x, y))`` per picture: ``colour((C, h, w)) -> RGB uint8`` and where its
        top-left corner sits (one part, or one per side-by-side tile). ``before``: ``(channels,
        colour)`` that the 卷帘 shows left of its line (None: nothing to compare)."""
        h, w = (int(v) for v in channels.shape[-2:])
        right = max(x for _c, (x, _y) in parts) + w
        bottom = max(y for _c, (_x, y) in parts) + h
        src = self._tiled["source"] if self._tiled and self._tiled["data"] is channels else PyramidImageSource.from_planes(channels, channels=True)
        first = self.shape is None or self.shape != (bottom, right)
        if self._tiled is None:
            self.image_item.setPixmap(QPixmap())
            self.cells_item.setPixmap(QPixmap())
            self.nuclei_item.setPixmap(QPixmap())
        for ctrl in self._pic_ctrls:
            ctrl.clear_cache()
        self._tiled = {"data": channels, "source": src}
        self.shape = (bottom, right)  # the whole picture, as for a montage
        self._pic_ctrls = [
            PyramidViewportController(self.scene(), src, render=_tile_render(colour), origin=corner, parent=self.image_item,
                                      z_value=0.0, set_scene_rect=False)  # fmt: skip
            for colour, corner in parts
        ]
        self.scene().setSceneRect(QRectF(0, 0, right, bottom))
        if before is not None and before[0].shape[-2:] == channels.shape[-2:]:
            bsrc = src if before[0] is channels else PyramidImageSource.from_planes(before[0], channels=True)
            self.curtain.set_before_tiles(bsrc, _tile_render(before[1]))
        else:
            self.curtain.set_before(None)
        if not self._ovl_src and (self._last_cells is not None or self._last_nuclei is not None):
            self.set_outlines(self._last_cells, self._last_nuclei, by_id=self._by_id)  # coloured once, not per refresh
        if first:
            self.fit()
        self.sync_tiles()

    def _drop_tiled(self) -> bool:
        """Back to a whole picture: the tiles go. True if there were tiles."""
        if self._tiled is None:
            return False
        for ctrl in self._all_ctrls():
            ctrl.clear_cache()
        self._pic_ctrls, self._ovl_ctrls, self._ovl_src, self._tiled = [], [], {}, None
        self.curtain.set_before(None)
        return True

    def _all_ctrls(self) -> list[PyramidViewportController]:
        return self._pic_ctrls + [c for _k, c in self._ovl_ctrls]

    def sync_tiles(self) -> None:
        """Draw the tiles on screen at the level the zoom needs (zoomed, scrolled, resized)."""
        if self._tiled is None:
            return
        rect = self.mapToScene(self.viewport().rect()).boundingRect()
        scale = float(self.transform().m11())
        for ctrl in self._all_ctrls():
            ctrl.update_viewport(rect, scale)
        self.curtain.sync()

    def _build_overlay_tiles(self) -> None:
        """The outlines of a tiled picture: one controller per outline layer and side-by-side tile
        (kept, with their drawn tiles, while the outlines and the tile corners stay the same)."""
        corners = self.tile_corners if self.tile_size else [(0, 0)]
        old = {(k, c.source, c.origin): c for k, c in self._ovl_ctrls}
        self._ovl_ctrls = []
        for key, parent in (("cells", self.cells_item), ("nuclei", self.nuclei_item)):
            src = self._ovl_src.get(key)
            if src is None:
                continue
            for corner in corners:
                ctrl = old.pop((key, src, (float(corner[0]), float(corner[1]))), None) or PyramidViewportController(
                    self.scene(), src, render=rgb_to_pixmap, origin=corner, parent=parent, z_value=0.0, set_scene_rect=False)
                self._ovl_ctrls.append((key, ctrl))
        for ctrl in old.values():
            ctrl.clear_cache()
        self.sync_tiles()

    def _overlay_sources(self, cells: np.ndarray | None, nuclei: np.ndarray | None) -> None:
        self._ovl_src = {}
        if cells is not None:
            lut = label_colours(cells, by_id=self._by_id)
            cells_src = PyramidImageSource.from_planes(cells)
            self._ovl_src["cells"] = MappedSource(
                cells_src, lambda t: labels_rgba(t, lut, fill_opacity_to_alpha(self.fill_opacity)), halo=1)
        if nuclei is not None:
            self._ovl_src["nuclei"] = MappedSource(PyramidImageSource.from_planes(nuclei), lambda t: outline_rgba(t, "#f8fafc", 220), halo=1)

    @property
    def split(self) -> float | None:
        """Where the 卷帘 line is (0..1 of the width), or None: off."""
        return self.curtain.split

    def set_split(self, split: float | None) -> None:
        self.curtain.set_split(split)

    def set_fill_opacity(self, opacity: float) -> None:
        """Update cell mask fill opacity (0.0..0.95) and redraw active cell overlay immediately."""
        self.fill_opacity = max(0.0, min(0.95, float(opacity)))
        if self._tiled is not None:
            for key, ctrl in self._ovl_ctrls:
                if key == "cells":
                    ctrl.clear_cache()  # the tiles read the opacity when drawn
            self.sync_tiles()
        elif self._last_cells is not None:
            alpha = fill_opacity_to_alpha(self.fill_opacity)
            self.cells_item.setPixmap(QPixmap.fromImage(_qimage(mask_overlay_rgba(self._last_cells, fill_alpha=alpha, by_id=self._by_id))))

    def set_outlines(self, cells: np.ndarray | None, nuclei: np.ndarray | None, *, by_id: bool = False) -> None:
        """Cell fills and outlines, nucleus outlines; ``by_id``: a cell's colour from its label value
        (tracks: the same colour in every frame)."""
        self._last_cells = cells
        self._last_nuclei = nuclei
        self._by_id = by_id
        if self._tiled is not None:
            size = tuple(self._tiled["data"].shape[-2:])
            fits = [a if a is not None and tuple(a.shape[-2:]) == size else None for a in (cells, nuclei)]
            self._overlay_sources(*fits)
            self._rebuild_tiles()  # the outline tiles (on every side-by-side tile) and the tile labels
            return
        alpha = fill_opacity_to_alpha(self.fill_opacity)
        self.cells_item.setPixmap(
            QPixmap.fromImage(_qimage(mask_overlay_rgba(cells, fill_alpha=alpha, by_id=by_id))) if cells is not None else QPixmap()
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
        self.set_tracks([], [])

    def set_tracks(self, marks: list[tuple[int, float, float]], trails: list[tuple[int, np.ndarray]]) -> None:
        """Over the cells: each ``(label, y, x)`` mark's track number (label - 1) at its centre, and
        each ``(label, points (N, 2) y, x)`` trail as a thin line in the track's colour."""
        from qtpy.QtGui import QPainterPath
        from qtpy.QtWidgets import QGraphicsPathItem

        for it in self._track_items:
            self.scene().removeItem(it)
        self._track_items = []
        for label, pts in trails:
            if len(pts) < 2:
                continue
            path = QPainterPath(QPointF(pts[0][1], pts[0][0]))
            for y, x in pts[1:]:
                path.lineTo(QPointF(x, y))
            item = QGraphicsPathItem(path)
            pen = QPen(QColor(*track_colour(label)), 1.5)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setZValue(3)
            self.scene().addItem(item)
            self._track_items.append(item)
        for label, y, x in marks:
            text = QGraphicsSimpleTextItem(str(int(label) - 1))
            text.setBrush(QBrush(QColor("#f8fafc")))
            text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            br = text.boundingRect()
            text.setPos(x, y)
            text.setTransform(QTransform.fromTranslate(-br.width() / 2, -br.height() / 2))  # centred, in screen pixels
            text.setZValue(3.5)
            self.scene().addItem(text)
            self._track_items.append(text)
        self._apply_visibility()

    def set_layers(self, outlines: bool | None = None, spots: bool | None = None) -> None:
        if outlines is not None:
            self.show_outlines = outlines
        if spots is not None:
            self.show_spots = spots
        self._apply_visibility()

    def set_overlay_opacity(self, alpha: float) -> None:
        """How opaque everything drawn over the picture is (0.1 … 1.0; the 叠加层 slider)."""
        self.overlay_opacity = max(0.1, min(1.0, float(alpha)))
        self._apply_visibility()

    def _apply_visibility(self) -> None:
        op = self.overlay_opacity
        picked = self.edit_tool is None and not self.selection_border[0].path().isEmpty()
        for it in (self.cells_item, self.nuclei_item):
            it.setVisible(self.show_outlines and self.overlays_allowed)
            it.setOpacity(op * (0.35 if picked else 1.0))  # a picked cell: the others dimmed, as in SEM
        for it in self.spot_items:
            it.setVisible(self.show_spots and self.overlays_allowed)
            it.setOpacity(op)
        for it in self._track_items:
            it.setVisible(self.show_outlines and self.overlays_allowed and not self.tile_size)
            it.setOpacity(op)
        for it in self._tile_items:
            if it.data(0) == "outline":
                it.setVisible(self.show_outlines and self.overlays_allowed)
                it.setOpacity(op)

    def allow_overlays(self, on: bool) -> None:
        self.overlays_allowed = bool(on)
        self._apply_visibility()

    # -- editing labels ------------------------------------------------------------------------------

    def set_edit_tool(self, tool: str | None) -> None:
        """Editing tools: clicks pick cells (删除, 合并), a drag draws a cutting line (切开), clicks
        draw an outline (添加); dragging no longer moves the picture (scroll bars and the wheel do)."""
        self.edit_tool = tool
        self._clear_draft()
        self._apply_visibility()  # editing: no dimming around the picked cell
        self.setDragMode(QGraphicsView.DragMode.NoDrag if tool in ("split", "add", "length", "region") else QGraphicsView.DragMode.ScrollHandDrag)
        if tool != "length":
            self.show_length(None)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if tool else Qt.CursorShape.OpenHandCursor)

    def set_selection(self, mask: np.ndarray | None) -> None:
        """Highlight these pixels (a picked cell); None clears: a light fill and a glowing border
        that keeps its width on screen at any zoom. Only the box around them is drawn."""
        from skimage.measure import find_contours

        rows = np.flatnonzero(mask.any(axis=1)) if mask is not None else np.empty(0)
        if rows.size == 0:
            self.selection_item.setPixmap(QPixmap())
            for it in self.selection_border:
                it.setPath(QPainterPath())
            self._apply_visibility()
            return
        cols = np.flatnonzero(mask[rows[0] : rows[-1] + 1].any(axis=0))
        y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
        sub = mask[y0:y1, x0:x1]
        rgba = np.zeros(sub.shape + (4,), np.uint8)
        rgba[sub] = (250, 204, 21, 80)
        self.selection_item.setPixmap(QPixmap.fromImage(_qimage(rgba)))
        self.selection_item.setPos(x0, y0)
        path = QPainterPath()
        for c in find_contours(np.pad(sub, 1).astype(np.uint8), 0.5):  # (row, col) around the pixels' edges
            path.moveTo(c[0, 1] + x0 - 0.5, c[0, 0] + y0 - 0.5)
            for yy, xx in c[1:]:
                path.lineTo(xx + x0 - 0.5, yy + y0 - 0.5)
        for it in self.selection_border:
            it.setPath(path)
        self._apply_visibility()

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
        if self.curtain.press(event):  # the 卷帘 line grabbed
            return
        self._press = event.position()
        if self.edit_tool in ("split", "length", "region") and self.tile_size is None:
            p = self.mapToScene(event.position().toPoint())
            self._draft = [(p.y(), p.x())]
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.curtain.release(event):
            return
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
        if self._tiled is not None:
            return bool(self._ovl_src)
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
        if (self.edit_tool is None or self.curtain._dragging) and self.curtain.move(event):
            return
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
