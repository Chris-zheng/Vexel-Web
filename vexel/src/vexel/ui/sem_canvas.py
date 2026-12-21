"""SEM measurement canvas: a zoomable image on which the person draws measurements.

Tools (``ImageView.set_tool``) and how to use them:

==========  ===========================================================================
tool        clicks
==========  ===========================================================================
pan         drag to move, wheel to zoom; click a measurement to select it
line        two clicks
profile     two clicks (a line profile across lines, edges or a step)
angle       three clicks: an arm, the vertex, the other arm
polyline    clicks; double-click or Enter to finish
polygon     clicks; double-click or Enter to close
freehand    press, draw, release
wand        one click inside a region; the wheel widens or narrows the tolerance, Enter keeps it
outline     click a particle: Segment Anything outlines it (the magic wand without it); the
            wheel makes the outline larger or smaller (Ctrl/Cmd + wheel zooms), Shift+click or a
            right click marks "not this", Ctrl+click adds a point, Tab the next candidate, Enter
            keeps it, Esc drops it
fix_*       correcting an automatic particle measurement: fix_outline (add by a click),
            fix_draw (add by drawing), fix_delete, fix_merge (clicks, Enter), fix_split (a line),
            fix_erase (draw around what to remove)
circle      three or more clicks on the edge; double-click or Enter to fit
ellipse     five or more clicks on the edge; double-click or Enter to fit
point       each click marks one object; Enter (or another tool) ends the count
==========  ===========================================================================

Esc cancels the shape being drawn; Backspace removes its last point. A selected
measurement shows handles: drag one to move that point.

The picture can be replaced without touching the drawings (``set_picture``: after image
processing), shown split into before (left) and after (right) at ``set_split``, with the
saturated pixels tinted red (``set_mask``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from vexel.i18n import tr
from qtpy.QtWidgets import (QGraphicsEllipseItem, QGraphicsItem, QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
                            QMenu, QToolButton)
from vexel.ui.visual_tokens import (DEFAULT_FILL_ALPHA, DEFAULT_MASK_FILL_OPACITY, DEFAULT_OVERLAY_OPACITY, DEFAULT_OVERLAY_STYLE,
                                     INSTANCE_PALETTE_HEX, fill_opacity_to_alpha)

AUTO_FINISH = {"line": 2, "profile": 2, "angle": 3, "calibrate": 2, "region": 2, "train_roi": 2, "hprofile": 2, "box_lower": 2, "box_upper": 2,
               "fix_delete": 1, "fix_split": 2, "fix_classify": 1, "fix_confirm": 1}  # fmt: skip
FINISH_ON_ENTER = {"polyline": 2, "polygon": 3, "circle": 3, "ellipse": 5, "point": 1, "fix_merge": 2}
PROMPT_TOOLS = ("outline", "fix_outline", "wand")  # click-to-outline (Segment Anything, or the magic wand without it)
DRAW_TOOLS = ("freehand", "fix_draw", "fix_erase")  # press, draw along the outline, release
BRUSH_TOOLS = ("brush", "fix_brush", "fix_brush_erase", "fix_background")  # paint the area (Alt or right button: erase); the wheel sizes the brush; Enter confirms
# the kinds of annotation that can be hidden one by one (the button on the image, 视图 → 标注)
LAYERS = [("measure", "手动测量"), ("auto", "分割结果"), ("train", "训练区域"), ("suggest", "建议标哪里"), ("saturation", "过曝"),
          ("calibration", "标定线（信息栏、比例尺）"), ("marks", "区域与示例")]  # fmt: skip
TRAIN_GROUP = "train"  # the group of the training regions' frames among the automatic shapes
TOOL_HINTS = {
    "pan": tr("拖动平移，滚轮缩放；点击测量可选中，拖动小圆点修改"),
    "line": tr("点击起点和终点"),
    "profile": tr("点击剖面线的起点和终点（横穿线条或台阶）"),
    "angle": tr("依次点击：一条边上的点、顶点、另一条边上的点"),
    "polyline": tr("逐点点击；双击或按回车结束"),
    "polygon": tr("逐点点击轮廓；双击或按回车闭合"),
    "freehand": tr("按住鼠标沿轮廓画，松开结束"),
    "brush": tr("按住鼠标涂满要测的区域（Alt 或右键擦除）；滚轮调笔刷大小（Ctrl+滚轮缩放图像），回车测量面积和周长，Backspace 撤销一笔，Esc 放弃"),
    "crop": tr("在信息栏的上边缘点击（或拖动）：这一行以下是信息栏"),
    "wand": tr("点击区域内部，自动找出连通的相似区域；滚轮放宽或收紧容差（Ctrl+滚轮缩放图像），回车确认，Esc 放弃"),
    "outline": tr("点击颗粒自动勾出轮廓；滚轮放大或缩小轮廓（Ctrl+滚轮缩放图像），Shift+点击或右键点“不是这里”，Ctrl+点击补充一点，Tab 换一个候选，回车确认，Esc 放弃"),
    "fix_outline": tr("点击漏掉的颗粒自动勾出轮廓；滚轮放大或缩小轮廓，Shift+点击或右键点“不是这里”，Tab 换一个候选，回车确认添加"),
    "fix_delete": tr("点击要删除的颗粒（灰尘、误检）"),
    "fix_brush": tr("按住鼠标涂满漏掉的颗粒（Alt 或右键擦掉涂错的）；滚轮调笔刷大小，回车添加，Esc 放弃"),
    "fix_brush_erase": tr("按住鼠标涂在多出来的部分上（误检、粘连的边）；滚轮调笔刷大小，回车擦除，Esc 放弃"),
    "fix_merge": tr("依次点击应当是同一个颗粒的几部分，回车合并"),
    "fix_classify": tr("点击颗粒，把它改成当前类别"),
    "fix_confirm": tr("点击看过、没问题的自动颗粒（橙点），确认它是对的；确认过的颗粒才算真值"),
    "fix_background": tr("按住鼠标涂在确定是背景的地方（Alt 或右键擦掉涂错的）；滚轮调笔刷大小，回车标为背景，Esc 放弃"),
    "fix_split": tr("在粘在一起的颗粒之间画一条线：点击线的两端"),
    "fix_draw": tr("按住鼠标沿颗粒轮廓画一圈，松开添加"),
    "fix_erase": tr("按住鼠标圈出要擦掉的部分，松开擦除"),
    "circle": tr("在圆周上点击三个或更多点；双击或回车拟合"),
    "ellipse": tr("在椭圆周上点击五个或更多点；双击或回车拟合"),
    "point": tr("点击每个要计数的目标；回车结束这一组"),
    "calibrate": tr("依次点击比例尺的两端"),
    "region": tr("点击自动测量区域的两个对角"),
    "train_roi": tr("点击训练区域的两个对角（约 10–30 个颗粒）"),
    "example": tr("左键点应该测到的对象（这个），右键或 Shift+左键点不该测到的（不是这个）；然后点“按例子调整”"),
    "hprofile": tr("点击高度剖面线的起点和终点"),
    "box_lower": tr("框选台阶的下平面：点击两个对角"),
    "box_upper": tr("框选台阶的上平面：点击两个对角"),
}


def to_qimage(img: np.ndarray, stretch: bool = True) -> QImage:
    """Grey image to QImage: stretched 0.5-99.5 % to black-white, or (``stretch`` False,
    uint8 already prepared for display) as it is.

    For large micrographs (e.g. 50 MP), estimates percentiles on a strided ~1 MP sample
    and uses a 1-D LUT for uint8/uint16 (or in-place float32 for float images) to cut
    open latency and peak RAM dramatically.
    """
    if img.ndim == 3:  # RGB, prepared (a height map in colour)
        rgb = np.ascontiguousarray(img[..., :3].astype(np.uint8))
        return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    if stretch or img.dtype != np.uint8:
        step = max(1, int(math.sqrt(img.size / 1_000_000))) if img.size > 1_000_000 else 1
        sample = img[::step, ::step] if step > 1 else img
        lo_v, hi_v = np.percentile(sample, (0.5, 99.5))
        lo, hi = float(lo_v), float(hi_v)
        span = max(hi - lo, 1e-9)
        if img.dtype == np.uint8:
            lut = np.clip((np.arange(256, dtype=np.float32) - lo) * (255.0 / span), 0, 255).astype(np.uint8)
            gray = lut[img]
        elif img.dtype == np.uint16:
            lut = np.clip((np.arange(65536, dtype=np.float32) - lo) * (255.0 / span), 0, 255).astype(np.uint8)
            gray = lut[img]
        else:
            buf = img.astype(np.float32, copy=True)
            buf -= np.float32(lo)
            buf *= np.float32(255.0 / span)
            np.clip(buf, 0.0, 255.0, out=buf)
            gray = buf.astype(np.uint8)
    else:
        gray = img
    gray = np.ascontiguousarray(gray)
    return QImage(gray.data, gray.shape[1], gray.shape[0], gray.strides[0], QImage.Format.Format_Grayscale8).copy()


FRAME_WIDTH = 3.0  # region frames (measurement and training regions), on screen pixels


def _pen(colour: str, width: float = 2.0, dash: bool = False) -> QPen:
    pen = QPen(QColor(colour), width)
    pen.setCosmetic(True)  # constant width on screen at any zoom
    if dash:
        pen.setStyle(Qt.PenStyle.DashLine)
    return pen


class Handle(QGraphicsEllipseItem):
    """A draggable point of the selected measurement."""

    def __init__(self, view: "ImageView", item_id: int, index: int, x: float, y: float) -> None:
        super().__init__(-5, -5, 10, 10)
        self.view, self.item_id, self.index = view, item_id, index
        self.setPos(x, y)
        self.setBrush(QBrush(QColor("white")))
        self.setPen(_pen("#111827", 1))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)  # same size at any zoom
        self.setZValue(10)
        self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().mouseReleaseEvent(event)
        self.view.point_moved.emit(self.item_id, self.index, self.pos().x(), self.pos().y())


class BarEnd(QGraphicsRectItem):
    """One end of the scale bar (a tick centre): dragged sideways to adjust where the bar ends."""

    def __init__(self, view: "ImageView", x: float, y: float) -> None:
        super().__init__(-3, -13, 6, 26)
        self.view = view
        self.setPos(x, y)
        self.setBrush(QBrush(QColor("#f59e0b")))
        self.setPen(_pen("#111827", 1))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)  # same size at any zoom
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setZValue(11)
        self.set_editable(False)

    def set_editable(self, on: bool) -> None:
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, on)
        self.setCursor(Qt.CursorShape.SizeHorCursor if on else Qt.CursorShape.ArrowCursor)
        self.setToolTip(tr("拖动到比例尺端线的中心") if on else "")

    def itemChange(self, change: Any, value: Any) -> Any:  # noqa: N802 - Qt
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            w = self.view._full.width() if self.view._full is not None else 1e9
            value = QPointF(min(max(value.x(), 0.0), w), self.pos().y())  # sideways only, on the image
        elif change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.view._bar_line_follow()
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().mouseReleaseEvent(event)
        self.view._bar_released()


class ImageView(QGraphicsView):
    shape_done = Signal(str, list)  # tool, [[x, y], ...]
    point_moved = Signal(int, int, float, float)  # item id, point index, x, y
    item_clicked = Signal(int)  # item id (or -1: empty space)
    hovered = Signal(float, float)
    prompt_click = Signal(float, float, int, bool)  # x, y, label (1 this, 0 not this), add to the outline being made
    prompt_key = Signal(str)  # "confirm", "discard", "next", "undo"
    prompt_wheel = Signal(int)  # wheel steps: + larger outline, - smaller
    brush_paint = Signal(float, float, bool, bool)  # x, y, erase, a new stroke
    bar_moved = Signal(float, float, float)  # the scale bar's ends were dragged: x0, x1, y
    point_clicked = Signal(float, float)  # a click with "选择" on no manual measurement: x, y (picks a segmented object)
    object_clicked = Signal(float, float, bool)  # x, y, shift_multi (multi-select segmented objects)
    threshold_wheel = Signal(int, bool)  # wheel steps, fine (Alt+Wheel or wheel-threshold mode)
    opacity_wheel = Signal(int)  # Shift+Wheel: adjust overlay opacity
    fill_opacity_changed = Signal(float)  # independent mask fill opacity (0.0..0.95)
    escape_pressed = Signal()
    delete_pressed = Signal()
    peek_original_changed = Signal(bool)
    split_moved = Signal(float)  # dragged before/after divider position 0..1

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.tool = "pan"
        self.points: list[QPointF] = []
        self._preview: list[Any] = []
        self._drawn: dict[int, list[Any]] = {}
        self._handles: list[Handle] = []
        self.overlay: list[Any] = []  # calibration overlay (data bar, scale bar)
        self._pix: Any = None  # the picture
        self._before: Any = None  # the unprocessed picture, left of the split
        self._divider: Any = None
        self._mask_item: Any = None
        self._original: QImage | None = None
        self.split: float | None = None  # 0..1 of the width, or None: no comparison
        self._auto: list[Any] = []  # automatic-measurement drawings (not selectable)
        self._auto_shapes: list[Any] = []
        self._auto_groups: list[str] = []  # per shape: which run it belongs to ("A1" ...; TRAIN_GROUP; "" = none)
        self.hidden_groups: set[str] = set()  # runs hidden in the 图层 panel
        self.show_auto = True
        self._region_item: Any = None
        self._region_extras: list[Any] = []
        self._examples: list[Any] = []  # "this one" / "not this" markers
        self._suggested: list[Any] = []  # 建议标哪里: dashed boxes (Q5)
        self.shapes: list[tuple[int, str, Any, str, tuple[float, float], str]] = []
        self._freehand = False
        self.selected: int | None = None
        self.prompt_active = False  # an outline is waiting to be confirmed: the wheel adjusts it
        self.brush_radius = 8.0  # image pixels
        self._brush_item: Any = None  # the painted area
        self._brush_cursor: Any = None
        self._painting = False
        self.crop_rows: int | None = None  # the picture shown without its data bar (rows below hidden)
        self._full: QImage | None = None  # the whole picture (the crop is cut from it)
        self._crop_line: Any = None
        self._bar_ends: list[BarEnd] = []  # the scale bar's two ends (draggable while calibrating)
        self._bar_line: Any = None
        self.bar_editable = False
        self.overlays_on = True  # measurements, results, calibration lines: shown, or all hidden to see the picture
        self.layers = {k: True for k, _ in LAYERS}  # and each kind on its own
        self._highlight: list[Any] = []  # the result picked in a table or on the image
        self._highlight_layer = "measure"
        self._hover_items: list[Any] = []  # lightweight contour preview under mouse
        self._spotlight_active = False
        self.overlay_opacity = DEFAULT_OVERLAY_OPACITY
        self.mask_fill_opacity = DEFAULT_MASK_FILL_OPACITY
        self.auto_style = DEFAULT_OVERLAY_STYLE  # "outline" | "fill" | "pseudocolor" (default: neighbor-distinct 60% fill + outlines)
        self.wheel_threshold_mode = False
        self._peek_original = False
        self._saved_overlays_on: bool | None = None
        self._dragging_split = False
        self.overlay_btn = QToolButton(self)
        self.overlay_btn.setObjectName("overlayToggle")
        self.overlay_btn.setCheckable(True)
        self.overlay_btn.setChecked(True)
        self.overlay_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.overlay_btn.toggled.connect(self.set_overlays_visible)
        self.layer_menu = QMenu(self)
        self.layer_actions: dict[str, Any] = {}
        for key, label in LAYERS:
            act = self.layer_menu.addAction(tr(label))
            act.setCheckable(True)
            act.setChecked(True)
            act.toggled.connect(lambda on, k=key: self.set_layer(k, on))
            self.layer_actions[key] = act
        self.layer_menu.addSeparator()
        from vexel.ui.sem_overlay_controls import build_fill_opacity_menu_action

        fill_act, self._fill_opacity_slider, self._fill_opacity_label = build_fill_opacity_menu_action(
            self.layer_menu, self.mask_fill_opacity, lambda val: self.set_fill_opacity(val, emit=True)
        )
        self.layer_menu.addAction(fill_act)
        self.layer_menu.addSeparator()
        self.layer_menu.addAction(tr("全部显示"), lambda: self.show_all_layers(True))
        self.layer_menu.addAction(tr("全部隐藏"), lambda: self.show_all_layers(False))
        self.overlay_btn.setMenu(self.layer_menu)
        self.overlay_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.overlay_btn.hide()
        self.wheel_mode_btn = QToolButton(self)
        self.wheel_mode_btn.setObjectName("wheelModeToggle")
        self.wheel_mode_btn.setCheckable(True)
        self.wheel_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.wheel_mode_btn.setText(tr("滚轮: 调阈值 (T)"))
        self.wheel_mode_btn.setToolTip(tr("滚轮当前用于增减阈值（Ctrl+滚轮缩放）；按 T 切回缩放模式"))
        self.wheel_mode_btn.toggled.connect(self.set_wheel_threshold_mode)
        self.wheel_mode_btn.hide()
        from vexel.ui.toast import CanvasHud, ToastBanner

        self.hud = CanvasHud(self)
        self.toast = ToastBanner(self)
        from vexel.ui.view_extras import ViewExtras

        self.extras = ViewExtras(self)  # scale bar and 回到原始视图
        self._overlay_text()
        self._prompt_items: list[Any] = []
        self.set_tool("pan")

    # -- image and calibration overlay ---------------------------------------------------------

    def set_image(self, img: np.ndarray) -> None:
        self.scene().clear()
        self.overlay, self._preview, self._handles, self._drawn, self.points = [], [], [], {}, []
        self._before = self._divider = self._mask_item = self._original = None
        self._auto, self._region_item, self._region_extras, self._examples = [], None, [], []
        self._suggested = []
        self._brush_item = self._brush_cursor = self._crop_line = self._bar_line = None
        self._bar_ends = []
        self._highlight = []
        self._hover_items = []
        self._spotlight_active = False
        self._prompt_items = []
        self.split = None
        self.crop_rows = None
        self._full = to_qimage(img)
        self._pix = self.scene().addPixmap(QPixmap.fromImage(self._full))
        self._pix.setZValue(-10)
        self.overlay_btn.show()
        self.overlay_btn.raise_()
        self._place_overlay_btn()
        self.scene().setSceneRect(QRectF(0, 0, img.shape[1], img.shape[0]))
        self.fit()

    def _cropped(self, img: QImage) -> QImage:
        return img.copy(0, 0, img.width(), self.crop_rows) if self.crop_rows else img

    def set_view_crop(self, rows: int | None) -> None:
        """Show only rows [0, ``rows``) (the micrograph without its data bar), or everything."""
        if self._pix is None or self._full is None:
            return
        rows = rows if rows and 0 < rows < self._full.height() else None
        if rows == self.crop_rows:
            return
        self.crop_rows = rows
        self._pix.setPixmap(QPixmap.fromImage(self._cropped(self._full)))
        self.scene().setSceneRect(QRectF(0, 0, self._full.width(), rows or self._full.height()))
        for it in self.overlay:
            it.setVisible(rows is None)
        self.set_split(self.split)
        self.fit()
        self._apply_overlays()

    def set_picture(self, display: np.ndarray, original: np.ndarray | None = None) -> None:
        """Show ``display`` (uint8, prepared) in place of the picture, keeping drawings and zoom;
        ``original`` is what the before/after view shows on the left."""
        if self._pix is None:
            return
        self._full = to_qimage(display, stretch=False)
        self._pix.setPixmap(QPixmap.fromImage(self._cropped(self._full)))
        self._original = to_qimage(original, stretch=False) if original is not None else None
        self.set_split(self.split)

    def set_split(self, split: float | None) -> None:
        """Before/after view: the unprocessed picture left of ``split`` (0..1 of the width)."""
        self.split = split
        for it in (self._before, self._divider):
            if it is not None:
                self.scene().removeItem(it)
        self._before = self._divider = None
        if split is None or self._original is None:
            return
        w, h = self._original.width(), self.crop_rows or self._original.height()
        x = int(round(min(max(split, 0.0), 1.0) * w))
        if x > 0:
            self._before = self.scene().addPixmap(QPixmap.fromImage(self._original.copy(0, 0, x, h)))
            self._before.setZValue(-9)
        pen = _pen("#facc15", 2)
        pen.setCosmetic(True)
        self._divider = self.scene().addLine(x, 0, x, h, pen)
        self._divider.setZValue(-7)

    def set_mask(self, mask: np.ndarray | None, visible: bool = True) -> None:
        """Tint ``mask`` pixels (saturated) red."""
        if self._mask_item is not None:
            self.scene().removeItem(self._mask_item)
            self._mask_item = None
        if mask is None or not visible or not mask.any():
            return
        rgba = np.zeros((*mask.shape, 4), np.uint8)
        rgba[mask] = (239, 68, 68, 120)
        rgba = np.ascontiguousarray(rgba)
        img = QImage(rgba.data, mask.shape[1], mask.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
        self._mask_item = self.scene().addPixmap(QPixmap.fromImage(img))
        self._mask_item.setZValue(-8)
        self._apply_overlays()

    def fit(self) -> None:
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        if hasattr(self, "extras"):
            self.extras.fitted()

    def drawForeground(self, painter: Any, rect: Any) -> None:  # noqa: N802 - Qt
        super().drawForeground(painter, rect)
        if hasattr(self, "extras"):
            self.extras.paint(painter)

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802 - Qt
        super().scrollContentsBy(dx, dy)
        if hasattr(self, "extras"):
            self.extras.changed()

    def show_calibration(self, cal: Any) -> None:
        self.extras.set_pixel_size(cal.pixel_size if getattr(cal, "ok", False) else None)
        for item in self.overlay:
            self.scene().removeItem(item)
        self.overlay = []
        w = self._full.width() if self._full is not None else self.scene().sceneRect().width()
        h = self._full.height() if self._full is not None else self.scene().sceneRect().height()
        if cal.crop_rows:
            confirmed = bool(getattr(cal, "crop_confirmed", False))
            colour = QColor(37, 99, 235) if confirmed else QColor(217, 119, 6)
            shade = self.scene().addRect(QRectF(0, cal.crop_rows, w, h - cal.crop_rows), QPen(Qt.PenStyle.NoPen),
                                         QBrush(QColor(colour.red(), colour.green(), colour.blue(), 45)))  # fmt: skip
            pen = QPen(colour, 2, Qt.PenStyle.SolidLine if confirmed else Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            line = self.scene().addLine(0, cal.crop_rows, w, cal.crop_rows, pen)
            label = QGraphicsSimpleTextItem(tr("信息栏") if confirmed else tr("信息栏（待确认）"))
            label.setBrush(QBrush(colour))
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            label.setPos(4, cal.crop_rows)
            self.scene().addItem(label)
            self.overlay += [shade, line, label]
        self._bar_ends, self._bar_line = [], None
        if cal.scale_bar and "x0" in cal.scale_bar:  # the bar as measured: from one end's centre to the other's
            sb = cal.scale_bar
            self._bar_line = self.scene().addLine(sb["x0"], sb["y"], sb["x1"], sb["y"], _pen("#f59e0b", 2))
            self._bar_ends = [BarEnd(self, sb["x0"], sb["y"]), BarEnd(self, sb["x1"], sb["y"])]
            for end in self._bar_ends:
                self.scene().addItem(end)
                end.set_editable(self.bar_editable)
            self.overlay += [self._bar_line, *self._bar_ends]
        for it in self.overlay:
            if not isinstance(it, BarEnd):
                it.setZValue(3)
            it.setVisible(self.crop_rows is None)
        self._apply_overlays()

    # -- showing or hiding the annotations --------------------------------------------------------

    def set_overlays_visible(self, on: bool) -> None:
        """Show or hide everything drawn over the picture (H): measurements, automatic results,
        the calibration lines, examples, the region and the over-exposure tint. Shapes being drawn stay."""
        self.overlays_on = bool(on)
        if self.overlay_btn.isChecked() != self.overlays_on:
            self.overlay_btn.setChecked(self.overlays_on)
        self._overlay_text()
        self._apply_overlays()

    def set_layer(self, key: str, on: bool) -> None:
        """Show or hide one kind of annotation (see ``LAYERS``)."""
        self.layers[key] = bool(on)
        act = self.layer_actions[key]
        if act.isChecked() != self.layers[key]:
            act.setChecked(self.layers[key])
        if on and not self.overlays_on:
            self.set_overlays_visible(True)  # asking for one kind back shows the annotations again
        self._overlay_text()
        self._apply_overlays()

    def show_all_layers(self, on: bool) -> None:
        for key, _ in LAYERS:
            self.set_layer(key, on)
        self.set_overlays_visible(on)

    def _overlay_text(self) -> None:
        some = not all(self.layers.values())
        text = tr("○ 标注已隐藏") if not self.overlays_on else tr("◐ 标注（部分隐藏）") if some else tr("◉ 标注")
        self.overlay_btn.setText(text)
        self.overlay_btn.setToolTip(tr("显示或隐藏图上的全部标注（测量、分割结果、标定线）（H）") + "\n" + tr("点右边的小箭头可以分别显示或隐藏各类标注"))
        self.overlay_btn.adjustSize()
        self._place_overlay_btn()

    def _place_overlay_btn(self) -> None:
        vp = self.viewport().geometry()
        self.overlay_btn.move(vp.right() - self.overlay_btn.width() - 10, vp.top() + 10)
        if hasattr(self, "wheel_mode_btn"):
            self.wheel_mode_btn.adjustSize()
            self.wheel_mode_btn.move(self.overlay_btn.x() - self.wheel_mode_btn.width() - 8, vp.top() + 10)
        if hasattr(self, "hud"):
            self.hud.reposition()
        if hasattr(self, "toast"):
            self.toast.reposition()

    def set_wheel_threshold_mode(self, on: bool) -> None:
        """Toggle single-hand wheel mode: wheel adjusts threshold (Ctrl+Wheel zooms)."""
        self.wheel_threshold_mode = bool(on)
        if self.wheel_mode_btn.isChecked() != self.wheel_threshold_mode:
            self.wheel_mode_btn.blockSignals(True)
            self.wheel_mode_btn.setChecked(self.wheel_threshold_mode)
            self.wheel_mode_btn.blockSignals(False)
        self.wheel_mode_btn.setVisible(self.wheel_threshold_mode and self._pix is not None)
        if self.wheel_threshold_mode:
            self.wheel_mode_btn.raise_()
        self._place_overlay_btn()

    def set_overlay_opacity(self, alpha: float) -> None:
        """Set overall annotation/mask opacity in [0.1, 1.0] and refresh items immediately."""
        self.overlay_opacity = max(0.1, min(1.0, float(alpha)))
        self._apply_overlays()

    def set_auto_style(self, style: str) -> None:
        """Set segmentation rendering style: 'outline' | 'fill' | 'pseudocolor'."""
        if style not in ("outline", "fill", "pseudocolor"):
            style = "outline"
        if style != self.auto_style:
            self.auto_style = style
            self.show_analysis(self._auto_shapes)

    def cycle_auto_style(self) -> str:
        """Cycle segmentation display style: outline -> fill -> pseudocolor -> outline."""
        order = ("outline", "fill", "pseudocolor")
        nxt = order[(order.index(self.auto_style) + 1) % len(order)]
        self.set_auto_style(nxt)
        return nxt

    def set_peek_original(self, on: bool) -> None:
        """Temporarily show the raw unprocessed image with all annotations hidden (hold \\)."""
        on = bool(on)
        if on == self._peek_original:
            return
        self._peek_original = on
        if on:
            self._saved_overlays_on = self.overlays_on
            if self._pix is not None and self._original is not None:
                self._pix.setPixmap(QPixmap.fromImage(self._cropped(self._original)))
            if self._before is not None:
                self._before.setVisible(False)
            if self._divider is not None:
                self._divider.setVisible(False)
            self.overlays_on = False
            self._apply_overlays()
            self.hud.flash(tr("纯原图对照中（松开 \\ 恢复）"), duration_ms=0)
        else:
            if self._pix is not None and self._full is not None:
                self._pix.setPixmap(QPixmap.fromImage(self._cropped(self._full)))
            if self._before is not None:
                self._before.setVisible(True)
            if self._divider is not None:
                self._divider.setVisible(True)
            if self._saved_overlays_on is not None:
                self.overlays_on = self._saved_overlays_on
                self._saved_overlays_on = None
            self._apply_overlays()
            self.hud.hide()
        self.peek_original_changed.emit(on)

    def layer_shown(self, key: str) -> bool:
        return self.overlays_on and self.layers.get(key, True)

    def _apply_overlays(self) -> None:
        auto = [it for it in self._auto if it.data(1) != TRAIN_GROUP]
        train = [it for it in self._auto if it.data(1) == TRAIN_GROUP]
        groups = {"measure": [it for its in self._drawn.values() for it in its] + list(self._handles), "auto": auto, "train": train,
                  "suggest": list(self._suggested), "saturation": [self._mask_item],
                  "marks": list(self._examples) + [self._region_item, *self._region_extras]}  # fmt: skip
        auto_alpha = self.overlay_opacity * (0.22 if self._spotlight_active else 1.0)
        for key, items in groups.items():
            vis = self.layer_shown(key)
            op = auto_alpha if key in ("auto", "train") else self.overlay_opacity
            for it in items:
                if it is not None:
                    it.setVisible(vis and (key != "auto" or (it.data(1) or "") not in self.hidden_groups))
                    it.setOpacity(op)
        for it in self.overlay:
            it.setVisible(self.layer_shown("calibration") and self.crop_rows is None)
        for it in self._highlight:
            it.setVisible(self.layer_shown(self._highlight_layer))
            it.setOpacity(1.0)
        for it in self._hover_items:
            it.setVisible(self.layer_shown("auto"))

    @staticmethod
    def _build_shape_path(kind: str, geom: Any) -> QPainterPath:
        path = QPainterPath()
        if kind == "points":
            for x, y in geom:
                path.addEllipse(QPointF(x, y), 7, 7)
        elif kind == "ellipse":
            cx, cy, a, b, deg = geom
            t = np.linspace(0, 2 * np.pi, 121)
            th = math.radians(deg)
            xs = cx + a * np.cos(t) * math.cos(th) + b * np.sin(t) * math.sin(th)
            ys = cy - a * np.cos(t) * math.sin(th) + b * np.sin(t) * math.cos(th)
            path.moveTo(xs[0], ys[0])
            for x, y in zip(xs[1:], ys[1:]):
                path.lineTo(x, y)
        elif len(geom) >= 2:
            path.moveTo(QPointF(*geom[0]))
            for x, y in geom[1:]:
                path.lineTo(x, y)
            if kind == "polygon":
                path.closeSubpath()
        return path

    def highlight(
        self,
        shape: tuple[str, Any] | None,
        layer: str = "measure",
        centre: bool = False,
        *,
        spotlight: bool = False,
        extra_shapes: list[tuple[str, Any]] | None = None,
        badge: str = "",
    ) -> None:
        """Mark one or more results on the image with a high-contrast golden glow.

        When ``layer == "auto"`` and ``spotlight=True``, all non-highlighted segmentation items
        dim to 22% opacity so the clicked object stands out clearly in dense scenes.
        """
        for it in self._highlight:
            self.scene().removeItem(it)
        self._highlight, self._highlight_layer = [], layer
        self._spotlight_active = False
        if shape is None and not extra_shapes:
            self._apply_overlays()
            return
        targets = ([shape] if shape is not None else []) + list(extra_shapes or [])
        self._spotlight_active = bool(spotlight and layer == "auto")
        glow = QPen(QColor(250, 204, 21, 175), 9)
        glow.setCosmetic(True)
        glow.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        first_rect: QRectF | None = None
        for kind, geom in targets:
            path = self._build_shape_path(kind, geom)
            if first_rect is None:
                first_rect = path.boundingRect()
            fill = QBrush(QColor(250, 204, 21, 72)) if kind in ("polygon", "ellipse") else QBrush(Qt.BrushStyle.NoBrush)
            back = self.scene().addPath(path, glow, fill)
            line = self.scene().addPath(path, _pen("#facc15", 2.6))
            for it in (back, line):
                it.setZValue(6)
            self._highlight += [back, line]
        if badge and first_rect is not None:
            font = QFont()
            font.setPointSize(10)
            font.setBold(True)
            txt = QGraphicsSimpleTextItem(badge)
            txt.setFont(font)
            txt.setBrush(QBrush(QColor("#fef08a")))
            txt.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            anchor = (first_rect.center().x(), first_rect.top())
            txt.setPos(self._label_pos(txt, anchor, 4, -18))
            bg = self.scene().addRect(
                QRectF(txt.boundingRect()).adjusted(-4, -2, 4, 2),
                _pen("#facc15", 1.0),
                QBrush(QColor(15, 23, 42, 220)),
            )
            bg.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            bg.setPos(txt.pos())
            bg.setZValue(6.5)
            txt.setZValue(7)
            self.scene().addItem(txt)
            self._highlight += [bg, txt]
        if centre and first_rect is not None:
            self.ensureVisible(first_rect, 40, 40)
        self._apply_overlays()

    def show_hover_shape(self, shape: tuple[str, Any] | None, badge: str = "") -> None:
        """Lightweight hover outline preview over a segmented object (does not change selection)."""
        for it in self._hover_items:
            self.scene().removeItem(it)
        self._hover_items = []
        if shape is None:
            return
        kind, geom = shape
        path = self._build_shape_path(kind, geom)
        ring = self.scene().addPath(path, _pen("#38bdf8", 2.2), QBrush(QColor(56, 189, 248, 36)))
        ring.setZValue(5.5)
        self._hover_items.append(ring)
        if badge:
            rect = path.boundingRect()
            font = QFont()
            font.setPointSize(9)
            txt = QGraphicsSimpleTextItem(badge)
            txt.setFont(font)
            txt.setBrush(QBrush(QColor("#e0f2fe")))
            txt.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            txt.setPos(self._label_pos(txt, (rect.center().x(), rect.top()), 4, -14))
            bg = self.scene().addRect(
                QRectF(txt.boundingRect()).adjusted(-3, -1, 3, 1),
                QPen(Qt.PenStyle.NoPen),
                QBrush(QColor(15, 23, 42, 200)),
            )
            bg.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            bg.setPos(txt.pos())
            bg.setZValue(5.6)
            txt.setZValue(5.7)
            self.scene().addItem(txt)
            self._hover_items += [bg, txt]
        self._apply_overlays()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        self._place_overlay_btn()
        if hasattr(self, "extras"):
            self.extras.changed()

    def set_bar_editable(self, on: bool) -> None:
        """Let the person drag the scale bar's ends (on the calibration step)."""
        self.bar_editable = on
        for end in self._bar_ends:
            end.set_editable(on)

    def bar_ends(self) -> tuple[float, float, float] | None:
        """The scale bar's ends as shown: (x0, x1, y), or None without a bar."""
        if len(self._bar_ends) != 2:
            return None
        a, b = sorted(e.pos().x() for e in self._bar_ends)
        return a, b, self._bar_ends[0].pos().y()

    def _bar_line_follow(self) -> None:
        ends = self.bar_ends()
        if ends is not None and self._bar_line is not None:
            self._bar_line.setLine(ends[0], ends[2], ends[1], ends[2])

    def _bar_released(self) -> None:
        ends = self.bar_ends()
        if ends is not None:
            self.bar_moved.emit(*ends)

    # -- tools --------------------------------------------------------------------------

    def set_tool(self, tool: str) -> None:
        if self.tool == "point" and tool != "point" and self.points:
            self.finish()
        self.cancel()
        self.tool = tool
        self._show_crop_line(None)
        self._show_brush_cursor(None)
        drag = QGraphicsView.DragMode.ScrollHandDrag if tool == "pan" else QGraphicsView.DragMode.NoDrag
        self.setDragMode(drag)
        if tool == "pan":
            self.viewport().unsetCursor()
        else:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def cancel(self) -> None:
        self.points = []
        self._freehand = False
        self._update_preview(None)

    def finish(self) -> None:
        need = FINISH_ON_ENTER.get(self.tool)
        if need is not None and len(self.points) >= need:
            pts = [[p.x(), p.y()] for p in self.points]
            tool = self.tool
            self.cancel()
            self.shape_done.emit(tool, pts)

    def _add_point(self, p: QPointF) -> None:
        self.points.append(p)
        n = AUTO_FINISH.get(self.tool)
        if n is not None and len(self.points) == n:
            pts = [[q.x(), q.y()] for q in self.points]
            tool = self.tool
            self.cancel()
            self.shape_done.emit(tool, pts)
        else:
            self._update_preview(None)

    def _update_preview(self, cursor: QPointF | None) -> None:
        for item in self._preview:
            self.scene().removeItem(item)
        self._preview = []
        pts = list(self.points) + ([cursor] if cursor is not None and self.points and not self._freehand and self.tool != "point" else [])
        if not pts:
            return
        pen = _pen("#f59e0b", 2, dash=True)
        if self.tool in ("point", "circle", "ellipse", "fix_merge"):
            for p in self.points:
                self._preview.append(self.scene().addEllipse(QRectF(p.x() - 4, p.y() - 4, 8, 8), _pen("#f59e0b", 2)))
            return
        if self.tool in ("region", "train_roi") or self.tool.startswith("box"):
            a, b = pts[0], pts[-1]
            rect = QRectF(a, b).normalized()
            halo = QPen(QColor(2, 6, 23, 235), 5.5)
            halo.setCosmetic(True)
            accent = _pen("#22d3ee" if self.tool == "region" else "#fde047", 3.0, dash=True)
            self._preview.append(self.scene().addRect(rect, halo))  # outline only: the image inside stays as it is
            self._preview.append(self.scene().addRect(rect, accent))
            return
        path = QPainterPath(pts[0])
        for p in pts[1:]:
            path.lineTo(p)
        if self.tool == "polygon" and len(pts) > 2:
            path.closeSubpath()
        self._preview.append(self.scene().addPath(path, pen))

    # -- drawing the measurements --------------------------------------------------------

    def draw(self, shapes: list[tuple[int, str, Any, str, tuple[float, float], str]], selected: int | None = None) -> None:
        """Redraw every measurement: (id, kind of drawing, geometry, colour, label anchor, label)."""
        for items in self._drawn.values():
            for it in items:
                self.scene().removeItem(it)
        self._drawn = {}
        self.shapes = shapes
        self.selected = selected
        font = QFont()
        font.setPointSize(11)
        for item_id, kind, geom, colour, anchor, label in shapes:
            width = 3.0 if item_id == selected else 2.0
            pen = _pen(colour, width)
            drawn: list[Any] = []
            if kind == "points":
                for x, y in geom:
                    drawn.append(self.scene().addEllipse(QRectF(x - 4, y - 4, 8, 8), pen))
            elif kind in ("polygon", "polyline"):
                path = QPainterPath(QPointF(*geom[0]))
                for x, y in geom[1:]:
                    path.lineTo(x, y)
                if kind == "polygon":
                    path.closeSubpath()
                drawn.append(self.scene().addPath(path, pen))
            elif kind == "ellipse":
                cx, cy, a, b, deg = geom
                path = QPainterPath()
                t = np.linspace(0, 2 * np.pi, 121)
                th = math.radians(deg)
                xs = cx + a * np.cos(t) * math.cos(th) + b * np.sin(t) * math.sin(th)
                ys = cy - a * np.cos(t) * math.sin(th) + b * np.sin(t) * math.cos(th)
                path.moveTo(xs[0], ys[0])
                for x, y in zip(xs[1:], ys[1:]):
                    path.lineTo(x, y)
                drawn.append(self.scene().addPath(path, pen))
            text = QGraphicsSimpleTextItem(label)
            text.setFont(font)
            text.setBrush(QBrush(QColor(colour)))
            text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            text.setPos(self._label_pos(text, anchor, 4, -4))
            back = self.scene().addRect(QRectF(text.boundingRect()).adjusted(-2, -1, 2, 1), QPen(Qt.PenStyle.NoPen), QBrush(QColor(0, 0, 0, 170)))
            back.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            back.setPos(text.pos())
            self.scene().addItem(text)
            drawn += [back, text]
            for d in drawn:
                d.setData(0, item_id)
            self._drawn[item_id] = drawn
        self._apply_overlays()

    INSTANCE_PALETTE: tuple[str, ...] = INSTANCE_PALETTE_HEX
    DEFAULT_FILL_ALPHA: int = DEFAULT_FILL_ALPHA  # 60% opacity (0.60 * 255) from shared visual_tokens.json

    def set_fill_opacity(self, opacity: float, *, emit: bool = False) -> None:
        """Set independent mask fill opacity (0.0..0.95, default 0.60) and refresh segmentation masks."""
        clamped = round(max(0.0, min(0.95, float(opacity))), 2)
        changed = abs(clamped - self.mask_fill_opacity) > 1e-6
        self.mask_fill_opacity = clamped
        pct = int(round(clamped * 100))
        if hasattr(self, "_fill_opacity_slider") and self._fill_opacity_slider.value() != pct:
            self._fill_opacity_slider.blockSignals(True)
            self._fill_opacity_slider.setValue(pct)
            self._fill_opacity_slider.blockSignals(False)
        if hasattr(self, "_fill_opacity_label"):
            self._fill_opacity_label.setText(f"{pct}%")
        if changed and self._auto_shapes:
            self.show_analysis(self._auto_shapes)
        if emit and changed:
            self.fill_opacity_changed.emit(clamped)

    @classmethod
    def _instance_color(cls, index: int) -> QColor:
        """High-contrast qualitative palette color for segmented objects."""
        return QColor(cls.INSTANCE_PALETTE[index % len(cls.INSTANCE_PALETTE)])

    @classmethod
    def _assign_neighbor_colors(cls, shapes: list[tuple[str, Any, str, tuple[float, float], str]]) -> dict[int, QColor]:
        """Spatial graph coloring so touching or closely adjacent polygons never share the same fill color."""
        nodes: list[tuple[int, float, float, float, float, float]] = []
        for idx, (kind, geom, _colour, _anchor, _label) in enumerate(shapes):
            if kind != "polygon" or not geom or len(geom) < 3:
                continue
            xs = [float(p[0]) for p in geom]
            ys = [float(p[1]) for p in geom]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            rad = max(2.0, math.hypot(x1 - x0, y1 - y0) * 0.5)
            nodes.append((idx, x0, y0, x1, y1, rad))
        n = len(nodes)
        if n == 0:
            return {}
        radii = sorted(nd[5] for nd in nodes)
        med_r = radii[n // 2]
        pad = max(8.0, min(42.0, med_r * 0.45))
        cell = max(24.0, min(180.0, med_r * 2.5 + pad * 2.0))
        grid: dict[tuple[int, int], list[int]] = {}
        neighbors: list[set[int]] = [set() for _ in range(n)]
        for i, (_sidx, x0, y0, x1, y1, _rad) in enumerate(nodes):
            gx0, gx1 = int(math.floor((x0 - pad) / cell)), int(math.floor((x1 + pad) / cell))
            gy0, gy1 = int(math.floor((y0 - pad) / cell)), int(math.floor((y1 + pad) / cell))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bucket = grid.setdefault((gx, gy), [])
                    for j in bucket:
                        if j == i or j in neighbors[i]:
                            continue
                        _, ox0, oy0, ox1, oy1, _ = nodes[j]
                        if x0 - pad <= ox1 and x1 + pad >= ox0 and y0 - pad <= oy1 and y1 + pad >= oy0:
                            neighbors[i].add(j)
                            neighbors[j].add(i)
                    bucket.append(i)
        order = sorted(range(n), key=lambda i: (-len(neighbors[i]), nodes[i][0]))
        k_cols = len(cls.INSTANCE_PALETTE)
        assigned = [-1] * n
        for u in order:
            counts = [0] * k_cols
            for v in neighbors[u]:
                c = assigned[v]
                if c >= 0:
                    counts[c] += 1
            start = (nodes[u][0] * 7) % k_cols
            best_c = start
            best_cnt = 10**9
            for step in range(k_cols):
                cand = (start + step) % k_cols
                if counts[cand] == 0:
                    best_c = cand
                    break
                if counts[cand] < best_cnt:
                    best_cnt = counts[cand]
                    best_c = cand
            assigned[u] = best_c
        return {nodes[i][0]: QColor(cls.INSTANCE_PALETTE[assigned[i]]) for i in range(n)}

    def show_analysis(self, shapes: list[tuple[str, Any, str, tuple[float, float], str]], groups: list[str] | None = None) -> None:
        """Draw automatic measurements (outlines, edges, fits): a layer apart from the manual ones.
        ``groups`` (one per shape) says which run each belongs to, so a run can be hidden on its
        own (``set_group_visible``); the training regions' frames (``TRAIN_GROUP``) are the
        训练区域 layer."""
        for it in self._auto:
            self.scene().removeItem(it)
        self._auto = []
        font = QFont()
        font.setPointSize(10)
        if groups is None or len(groups) != len(shapes):
            groups = self._auto_groups if len(self._auto_groups) == len(shapes) and shapes is self._auto_shapes else [""] * len(shapes)
        self._auto_shapes = shapes
        self._auto_groups = list(groups)
        if not self.show_auto:
            return
        neighbor_colors = self._assign_neighbor_colors(shapes) if self.auto_style in ("pseudocolor", "fill") else {}
        halo_pen = QPen(QColor(2, 6, 23, 185), 3.0)
        halo_pen.setCosmetic(True)
        fill_alpha = fill_opacity_to_alpha(self.mask_fill_opacity)
        for idx, (kind, geom, colour, anchor, label) in enumerate(shapes):
            first = len(self._auto)
            self._draw_auto_shape(idx, kind, geom, colour, anchor, label, neighbor_colors, halo_pen, fill_alpha, font)
            for it in self._auto[first:]:
                it.setData(1, groups[idx])
        for it in self._auto:
            it.setZValue(-5)
        self._apply_overlays()

    def _draw_auto_shape(self, idx: int, kind: str, geom: Any, colour: str, anchor: Any, label: str, neighbor_colors: dict,
                         halo_pen: Any, fill_alpha: int, font: Any) -> None:  # fmt: skip
        """One automatic shape into ``self._auto`` (see ``show_analysis``)."""
        if kind == "classed":  # a particle of a person's class: its class colour in every style
            qcol = QColor(colour)
            pen = QPen(qcol, 1.9)
            pen.setCosmetic(True)
            fill = QBrush(QColor(qcol.red(), qcol.green(), qcol.blue(), fill_alpha)) if self.auto_style in ("pseudocolor", "fill") else QBrush(Qt.BrushStyle.NoBrush)
        elif self.auto_style == "pseudocolor" and kind == "polygon":
            qcol = neighbor_colors.get(idx) or self._instance_color(idx)
            pen = QPen(qcol, 1.9)
            pen.setCosmetic(True)
            fill = QBrush(QColor(qcol.red(), qcol.green(), qcol.blue(), fill_alpha))
        elif self.auto_style == "fill" and kind == "polygon":
            qcol = neighbor_colors.get(idx) or QColor(colour)
            pen = QPen(qcol, 1.8)
            pen.setCosmetic(True)
            fill = QBrush(QColor(qcol.red(), qcol.green(), qcol.blue(), fill_alpha))
        elif kind == "frame":  # a measurement's or training region's frame: a bold outline, never filled
            qcol = QColor(colour)
            pen = _pen(colour, FRAME_WIDTH)
            fill = QBrush(Qt.BrushStyle.NoBrush)
        else:
            qcol = QColor(colour)
            pen = _pen(colour, 1.6)
            fill = QBrush(Qt.BrushStyle.NoBrush)
        if kind == "points":
            for x, y in geom:
                self._auto.append(self.scene().addEllipse(QRectF(x - 5, y - 5, 10, 10), pen))
        elif kind in ("polygon", "classed", "polyline", "frame") and len(geom) >= 2:
            path = QPainterPath(QPointF(*geom[0]))
            for x, y in geom[1:]:
                path.lineTo(x, y)
            if kind == "frame":
                path.closeSubpath()
                frame_halo = QPen(QColor(2, 6, 23, 200), FRAME_WIDTH + 2.5)
                frame_halo.setCosmetic(True)
                self._auto.append(self.scene().addPath(path, frame_halo, QBrush(Qt.BrushStyle.NoBrush)))
                self._auto.append(self.scene().addPath(path, pen, QBrush(Qt.BrushStyle.NoBrush)))
            elif kind in ("polygon", "classed"):
                path.closeSubpath()
                if self.auto_style in ("pseudocolor", "fill"):
                    self._auto.append(self.scene().addPath(path, halo_pen, fill))
                    self._auto.append(self.scene().addPath(path, pen, QBrush(Qt.BrushStyle.NoBrush)))
                else:
                    self._auto.append(self.scene().addPath(path, pen, QBrush(Qt.BrushStyle.NoBrush)))
            else:
                self._auto.append(self.scene().addPath(path, pen, QBrush(Qt.BrushStyle.NoBrush)))
        if label:
            text = QGraphicsSimpleTextItem(label)
            text.setFont(font)
            text.setBrush(QBrush(qcol))
            text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            text.setPos(self._label_pos(text, anchor, 3, 2))
            back = self.scene().addRect(QRectF(text.boundingRect()).adjusted(-2, -1, 2, 1), QPen(Qt.PenStyle.NoPen), QBrush(QColor(0, 0, 0, 160)))
            back.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            back.setPos(text.pos())
            self.scene().addItem(text)
            self._auto += [back, text]

    def set_group_visible(self, group: str, on: bool) -> None:
        """Show or hide one run's shapes (a row under 分割结果 in the 图层 panel)."""
        (self.hidden_groups.discard if on else self.hidden_groups.add)(group)
        self._apply_overlays()

    def auto_group_ids(self) -> list[str]:
        """The runs drawn now, in order (not the training regions)."""
        return list(dict.fromkeys(g for g in self._auto_groups if g and g != TRAIN_GROUP))

    def show_examples(self, positives: list[list[float]], negatives: list[list[float]], unreviewed: list[list[float]] | None = None) -> None:
        """Markers of the clicked examples: a green ring for "this one", a red cross for "not this";
        ``unreviewed``: an amber dot on each particle found automatically that nobody reviewed yet."""
        for it in self._examples:
            self.scene().removeItem(it)
        self._examples = []
        for x, y in positives:
            pen = _pen("#16a34a", 2.5)
            pen.setCosmetic(True)
            self._examples.append(self.scene().addEllipse(QRectF(x - 7, y - 7, 14, 14), pen))
        for x, y in negatives:
            pen = _pen("#dc2626", 2.5)
            pen.setCosmetic(True)
            self._examples.append(self.scene().addLine(x - 6, y - 6, x + 6, y + 6, pen))
            self._examples.append(self.scene().addLine(x - 6, y + 6, x + 6, y - 6, pen))
        for x, y in unreviewed or []:
            pen = _pen("#7c2d12", 1.0)
            pen.setCosmetic(True)
            self._examples.append(self.scene().addEllipse(QRectF(x - 3, y - 3, 6, 6), pen, QBrush(QColor("#f59e0b"))))
        for it in self._examples:
            it.setZValue(5)
        self._apply_overlays()

    def show_suggestions(self, boxes: list[list[float]]) -> None:
        """建议标哪里: an amber dashed box with its rank on each suggested region (empty: none)."""
        for it in self._suggested:
            if it.scene() is not None:
                self.scene().removeItem(it)
        self._suggested = []
        for i, (x0, y0, x1, y1) in enumerate(boxes, start=1):
            pen = _pen("#f59e0b", 2.0, dash=True)
            pen.setCosmetic(True)
            self._suggested.append(self.scene().addRect(QRectF(x0, y0, x1 - x0, y1 - y0), pen))
            text = self.scene().addSimpleText(f"建议 {i}")
            text.setBrush(QBrush(QColor("#f59e0b")))
            text.setFlag(text.GraphicsItemFlag.ItemIgnoresTransformations)
            text.setPos(QPointF(x0 + 3, y0 + 3))
            self._suggested.append(text)
        for it in self._suggested:
            it.setZValue(5)
        self._apply_overlays()

    def set_show_auto(self, on: bool) -> None:
        self.show_auto = on
        self.show_analysis(self._auto_shapes)

    def _label_pos(self, text: Any, anchor: tuple[float, float], dx: float, dy: float) -> QPointF:
        """Where a label goes: right of its anchor, or left of it when it would leave the image."""
        scale = max(self.transform().m11(), 1e-6)
        w = text.boundingRect().width() / scale  # labels keep their size on screen
        right = self.scene().sceneRect().right()
        x = anchor[0] + dx if anchor[0] + dx + w <= right else anchor[0] - dx - w
        return QPointF(max(x, self.scene().sceneRect().left()), anchor[1] + dy)

    def show_region(self, region: list[float] | None) -> None:
        """The region chosen for the next automatic measurement: prominent high-contrast ROI frame."""
        if self._region_item is not None:
            self.scene().removeItem(self._region_item)
            self._region_item = None
        for it in self._region_extras:
            self.scene().removeItem(it)
        self._region_extras = []
        if region:
            x0, y0, x1, y1 = region
            rect = QRectF(QPointF(x0, y0), QPointF(x1, y1)).normalized()
            # Dim outside-ROI region so active analysis ROI stands out immediately
            full_rect = self.scene().sceneRect()
            if full_rect.isValid() and not full_rect.isEmpty():
                scrim_path = QPainterPath()
                scrim_path.addRect(full_rect)
                scrim_path.addRect(rect)
                scrim_path.setFillRule(Qt.FillRule.OddEvenFill)
                scrim = self.scene().addPath(scrim_path, QPen(Qt.PenStyle.NoPen), QBrush(QColor(4, 7, 15, 130)))
                scrim.setZValue(3.8)
                self._region_extras.append(scrim)
            # High-contrast dark halo behind vivid cyan dashed border
            halo_pen = QPen(QColor(2, 6, 23, 240), 5.6)
            halo_pen.setCosmetic(True)
            halo = self.scene().addRect(rect, halo_pen)
            halo.setZValue(4.0)
            self._region_extras.append(halo)
            pen = _pen("#22d3ee", 3.0, dash=True)
            pen.setCosmetic(True)
            self._region_item = self.scene().addRect(rect, pen)
            self._region_item.setZValue(4.2)
            # Bold corner L-brackets
            tick = min(max(rect.width(), rect.height()) * 0.14, rect.width() * 0.3, rect.height() * 0.3)
            if tick >= 2.0:
                rx, ry, rw, rh = rect.x(), rect.y(), rect.width(), rect.height()
                cp = QPainterPath()
                cp.moveTo(rx, ry + tick); cp.lineTo(rx, ry); cp.lineTo(rx + tick, ry)  # noqa: E702
                cp.moveTo(rx + rw - tick, ry); cp.lineTo(rx + rw, ry); cp.lineTo(rx + rw, ry + tick)  # noqa: E702
                cp.moveTo(rx, ry + rh - tick); cp.lineTo(rx, ry + rh); cp.lineTo(rx + tick, ry + rh)  # noqa: E702
                cp.moveTo(rx + rw - tick, ry + rh); cp.lineTo(rx + rw, ry + rh); cp.lineTo(rx + rw, ry + rh - tick)  # noqa: E702
                ch_pen = QPen(QColor(2, 6, 23, 240), 6.0)
                ch_pen.setCosmetic(True)
                c_halo = self.scene().addPath(cp, ch_pen)
                c_pen = _pen("#67e8f9", 3.2)
                c_item = self.scene().addPath(cp, c_pen)
                c_halo.setZValue(4.3)
                c_item.setZValue(4.4)
                self._region_extras += [c_halo, c_item]
            # Crisp ROI dimension tag
            font = QFont()
            font.setPointSize(9)
            font.setBold(True)
            tag = QGraphicsSimpleTextItem(f"ROI {int(round(rect.width()))}×{int(round(rect.height()))} px")
            tag.setFont(font)
            tag.setBrush(QBrush(QColor("#ecfeff")))
            tag.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            tag.setPos(rect.left(), max(0.0, rect.top() - 20.0))
            bg = self.scene().addRect(
                QRectF(tag.boundingRect()).adjusted(-6, -2, 6, 2),
                _pen("#22d3ee", 1.4),
                QBrush(QColor(2, 6, 23, 238)),
            )
            bg.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            bg.setPos(tag.pos())
            bg.setZValue(4.5)
            tag.setZValue(4.6)
            self.scene().addItem(tag)
            self._region_extras += [bg, tag]
        self._apply_overlays()

    def show_handles(self, item_id: int | None, points: list[tuple[float, float]] | None) -> None:
        for h in self._handles:
            self.scene().removeItem(h)
        self._handles = []
        if item_id is None or not points:
            return
        for i, (x, y) in enumerate(points):
            h = Handle(self, item_id, i, x, y)
            self.scene().addItem(h)
            self._handles.append(h)
        self._apply_overlays()

    # -- events ---------------------------------------------------------------------------

    def _scene_pos(self, event: Any) -> QPointF:
        return self.mapToScene(event.position().toPoint())

    def _near_split_divider(self, scene_x: float) -> bool:
        if self.split is None or self._original is None:
            return False
        w = max(self._original.width(), 1)
        div_x = self.split * w
        tol = 10.0 / max(self.transform().m11(), 1e-6)
        return abs(scene_x - div_x) <= tol

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if event.button() == Qt.MouseButton.LeftButton and self._near_split_divider(self._scene_pos(event).x()):
            self._dragging_split = True
            self.viewport().setCursor(Qt.CursorShape.SplitHCursor)
            return
        if self.tool in PROMPT_TOOLS and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            p = self._scene_pos(event)
            mods = event.modifiers()
            negative = event.button() == Qt.MouseButton.RightButton or bool(mods & Qt.KeyboardModifier.ShiftModifier)
            add = negative or bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
            self.setFocus()
            self.prompt_click.emit(p.x(), p.y(), 0 if negative else 1, add)
            return
        if self.tool == "example" and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            p = self._scene_pos(event)
            negative = event.button() == Qt.MouseButton.RightButton or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.shape_done.emit("example_no" if negative else "example_yes", [[p.x(), p.y()]])
            return
        if self.tool in BRUSH_TOOLS and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            p = self._scene_pos(event)
            erase = event.button() == Qt.MouseButton.RightButton or bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self._painting = True
            self.setFocus()
            self.brush_paint.emit(p.x(), p.y(), erase, True)
            return
        if self.tool == "crop" and event.button() == Qt.MouseButton.LeftButton:
            self._painting = True
            self._show_crop_line(self._scene_pos(event).y())
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        p = self._scene_pos(event)
        if self.tool == "pan":
            hit = [it for it in self.items(event.position().toPoint()) if isinstance(it, Handle) or (isinstance(it, BarEnd) and self.bar_editable)]
            if hit:
                return super().mousePressEvent(event)
            ids = [it.data(0) for it in self.items(event.position().toPoint()) if it.data(0) is not None]
            self.item_clicked.emit(int(ids[0]) if ids else -1)
            if not ids:
                shift_multi = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                self.point_clicked.emit(p.x(), p.y())
                self.object_clicked.emit(p.x(), p.y(), shift_multi)
            return super().mousePressEvent(event)
        if self.tool in DRAW_TOOLS:
            self.points = [p]
            self._freehand = True
            return
        self._add_point(p)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        p = self._scene_pos(event)
        if self._dragging_split and self._original is not None:
            pos = min(max(p.x() / max(self._original.width(), 1), 0.0), 1.0)
            self.set_split(pos)
            self.split_moved.emit(pos)
            return
        if self.tool == "pan" and self.split is not None and not event.buttons():
            if self._near_split_divider(p.x()):
                self.viewport().setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.viewport().unsetCursor()
        self.hovered.emit(p.x(), p.y())
        if self.tool in BRUSH_TOOLS:
            self._show_brush_cursor(p)
            if self._painting:
                erase = bool(event.buttons() & Qt.MouseButton.RightButton) or bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
                self.brush_paint.emit(p.x(), p.y(), erase, False)
            return
        if self.tool == "crop":
            self._show_crop_line(p.y())
            return
        if self._freehand:
            last = self.points[-1]
            if math.hypot(p.x() - last.x(), p.y() - last.y()) >= 2.0:
                self.points.append(p)
                self._update_preview(None)
            return
        if self.points:
            self._update_preview(p)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self._dragging_split:
            self._dragging_split = False
            self.viewport().unsetCursor()
            return
        if self._painting:
            self._painting = False
            if self.tool == "crop":
                y = self._scene_pos(event).y()
                self._show_crop_line(None)
                self.shape_done.emit("crop", [[self._scene_pos(event).x(), y]])
            return
        if self._freehand:
            pts = [[q.x(), q.y()] for q in self.points]
            tool = self.tool
            self.cancel()
            if len(pts) >= 3:
                self.shape_done.emit("polygon" if tool == "freehand" else tool, pts)
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.tool in FINISH_ON_ENTER and self.tool != "point":
            # the double-click's first press already added this point
            self.finish()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        key = event.key()
        if key == Qt.Key.Key_Backslash and not event.isAutoRepeat():
            self.set_peek_original(True)
            return
        if (self.tool in PROMPT_TOOLS and self.prompt_active) or (self.tool in BRUSH_TOOLS and self._brush_item is not None):
            what = {Qt.Key.Key_Return: "confirm", Qt.Key.Key_Enter: "confirm", Qt.Key.Key_Escape: "discard", Qt.Key.Key_Tab: "next",
                    Qt.Key.Key_Backspace: "undo"}.get(key)  # fmt: skip
            if what:
                self.prompt_key.emit(what)
                return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish()
        elif key == Qt.Key.Key_Escape:
            self.cancel()
            self.escape_pressed.emit()
        elif key == Qt.Key.Key_Backspace and self.points:
            self.points.pop()
            self._update_preview(None)
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_pressed.emit()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if event.key() == Qt.Key.Key_Backslash and not event.isAutoRepeat():
            self.set_peek_original(False)
            return
        super().keyReleaseEvent(event)

    def focusNextPrevChild(self, forward: bool) -> bool:  # noqa: N802 - Qt: Tab picks the next outline candidate
        if self.tool in PROMPT_TOOLS and self.prompt_active:
            return False
        return super().focusNextPrevChild(forward)

    def _consume_wheel_steps(self, delta_y: int) -> int:
        self._wheel_rest = getattr(self, "_wheel_rest", 0) + delta_y
        steps = int(self._wheel_rest / 120)  # one notch = 120; touchpads send smaller steps
        if steps:
            self._wheel_rest -= steps * 120
        return steps

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        """Zoom; Alt+Wheel (or wheel-threshold mode) adjusts active threshold; Shift+Wheel adjusts
        overlay opacity; while an outline/brush is active, wheel sizes it (Ctrl/Cmd + wheel zooms)."""
        mods = event.modifiers()
        zoom_mod = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier
        alt_mod = bool(mods & Qt.KeyboardModifier.AltModifier)
        shift_mod = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        delta_y = event.angleDelta().y()

        if ((self.tool in PROMPT_TOOLS and self.prompt_active) or self.tool in BRUSH_TOOLS) and not (mods & zoom_mod) and not alt_mod:
            steps = self._consume_wheel_steps(delta_y)
            if steps:
                self.prompt_wheel.emit(steps)
            return
        if alt_mod and not (mods & zoom_mod):
            steps = self._consume_wheel_steps(delta_y)
            if steps:
                self.threshold_wheel.emit(steps, shift_mod)
            return
        if shift_mod and not (mods & zoom_mod):
            steps = self._consume_wheel_steps(delta_y)
            if steps:
                self.opacity_wheel.emit(steps)
            return
        if self.wheel_threshold_mode and not (mods & zoom_mod):
            steps = self._consume_wheel_steps(delta_y)
            if steps:
                self.threshold_wheel.emit(steps, False)
            return
        factor = 1.2 if delta_y > 0 else 1 / 1.2
        self.scale(factor, factor)
        self.extras.changed()

    def visible_rect(self) -> tuple[float, float, float, float]:
        """The part of the image on screen: x0, y0, x1, y1 in image pixels."""
        r = self.mapToScene(self.viewport().rect()).boundingRect()
        return r.left(), r.top(), r.right(), r.bottom()

    def show_prompt(self, outline: list[list[float]] | None, points: list[tuple[float, float]] = (), labels: list[int] = ()) -> None:
        """The outline waiting to be confirmed (dashed) and the clicks that made it."""
        for it in self._prompt_items:
            self.scene().removeItem(it)
        self._prompt_items = []
        self.prompt_active = outline is not None
        if outline is None:
            return
        if len(outline) > 2:
            path = QPainterPath(QPointF(*outline[0]))
            for x, y in outline[1:]:
                path.lineTo(QPointF(x, y))
            path.closeSubpath()
            item = self.scene().addPath(path, _pen("#22d3ee", 2, dash=True), QBrush(QColor(34, 211, 238, 40)))
            item.setZValue(20)
            self._prompt_items.append(item)
        for (x, y), lab in zip(points, labels):
            r = 4 / max(self.transform().m11(), 1e-6)  # 4 screen pixels at any zoom
            dot = self.scene().addEllipse(QRectF(x - r, y - r, 2 * r, 2 * r), _pen("#ffffff", 1), QBrush(QColor("#16a34a" if lab else "#dc2626")))
            dot.setZValue(21)
            self._prompt_items.append(dot)


    def _show_crop_line(self, y: float | None) -> None:
        """Where the data bar would start: a line across the image under the cursor."""
        if self._crop_line is not None:
            self.scene().removeItem(self._crop_line)
            self._crop_line = None
        if y is None or self._full is None:
            return
        y = min(max(round(y), 1), self._full.height() - 1)
        pen = QPen(QColor("#2563eb"), 2)
        pen.setCosmetic(True)
        self._crop_line = self.scene().addLine(0, y, self._full.width(), y, pen)
        self._crop_line.setZValue(30)

    def _show_brush_cursor(self, p: QPointF | None) -> None:
        if self._brush_cursor is not None:
            self.scene().removeItem(self._brush_cursor)
            self._brush_cursor = None
        if p is None:
            return
        r = self.brush_radius
        pen = QPen(QColor("#22d3ee"), 1.5)
        pen.setCosmetic(True)
        self._brush_cursor = self.scene().addEllipse(QRectF(p.x() - r, p.y() - r, 2 * r, 2 * r), pen)
        self._brush_cursor.setZValue(31)

    def show_brush(self, mask: np.ndarray | None, box: tuple[int, int, int, int] | None = None) -> None:
        """The painted area (cyan, see-through); ``box`` (x0, y0, x1, y1) bounds the paint."""
        if self._brush_item is not None:
            self.scene().removeItem(self._brush_item)
            self._brush_item = None
        if mask is None or box is None:
            return
        x0, y0, x1, y1 = box
        part = mask[y0:y1, x0:x1]
        if not part.size:
            return
        rgba = np.zeros((*part.shape, 4), np.uint8)
        rgba[part] = (34, 211, 238, 110)
        rgba = np.ascontiguousarray(rgba)
        img = QImage(rgba.data, part.shape[1], part.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
        self._brush_item = self.scene().addPixmap(QPixmap.fromImage(img))
        self._brush_item.setPos(x0, y0)
        self._brush_item.setZValue(19)


class ProfilePlot(QGraphicsView):
    """Grey level along a profile, with the edges found and the edge level."""

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setMinimumHeight(140)
        self.setMaximumHeight(170)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def show_profile(self, values: dict[str, Any] | None) -> None:
        sc = self.scene()
        sc.clear()
        if not values or "profile" not in values:
            return
        y = np.asarray(values["profile"], float)
        d = np.asarray(values["distance"], float)
        w, h = 300.0, 120.0
        if len(y) < 2 or d[-1] <= 0:
            return
        lo, hi = float(y.min()), float(y.max())
        span = max(hi - lo, 1e-12)
        xs = d / d[-1] * w
        ys = h - (y - lo) / span * h
        path = QPainterPath(QPointF(xs[0], ys[0]))
        for a, b in zip(xs[1:], ys[1:]):
            path.lineTo(a, b)
        sc.addRect(QRectF(0, 0, w, h), _pen("#8a8f98", 1))
        sc.addPath(path, _pen("#e5e7eb", 1.5))
        for pos, pol in zip(values["edges"], values["polarity"]):
            x = pos / d[-1] * w
            sc.addLine(x, 0, x, h, _pen("#22c55e" if pol > 0 else "#ef4444", 1))
        self.fitInView(QRectF(-4, -4, w + 8, h + 8), Qt.AspectRatioMode.IgnoreAspectRatio)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        self.fitInView(QRectF(-4, -4, 308, 128), Qt.AspectRatioMode.IgnoreAspectRatio)
