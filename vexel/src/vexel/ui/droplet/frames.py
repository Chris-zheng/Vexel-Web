"""The droplet window's image area (UI4): the recording frame by frame, before and after a run.

``FrameView`` shows one frame of one channel (grey, contrast from a few frames' percentiles) with
what a run found drawn over it: each droplet's outline in that frame (from the run's
``measure.table.csv``), the flagged ones in orange, and the counting line. ``FrameBar`` under it
moves through the frames (like the fluorescence window's Z bar). On 标注与训练 the view paints:
with ``painting`` on, a left drag sends ``stroke`` segments (image pixels) and ``stroke_done`` at the
end, and ``set_overlay`` lays the brush preview (RGBA) over the frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QImage, QPen, QPixmap
from qtpy.QtWidgets import QGraphicsView, QHBoxLayout, QLabel, QSlider, QWidget

from vexel.i18n import tr
from vexel.ui.shared.image_canvas import ImageCanvas

OUTLINE, FLAGGED, LINE = QColor("#ef4444"), QColor("#f59e0b"), QColor("#22d3ee")
CELL, POSITIVE, CHANNEL = QColor("#facc15"), QColor("#22c55e"), QColor("#38bdf8")  # 细胞, 荧光阳性, 流道区域 (UI9)


def _grey(frame: np.ndarray, lo: float, hi: float, gamma: float = 1.0) -> QImage:
    a = np.clip((frame.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    if gamma != 1.0:
        a = a ** (1.0 / gamma)  # as the SEM and 荧光 histograms do (γ > 1 brightens the dark parts)
    a = np.ascontiguousarray((a * 255).astype(np.uint8))
    h, w = a.shape
    img = QImage(a.data, w, h, w, QImage.Format.Format_Grayscale8)
    return img.copy()


class FrameView(ImageCanvas):
    """One frame of a recording, with the run's droplets drawn over it (see the module docstring)."""

    frame_changed = Signal(int)
    measured = Signal(float, float, float)  # 量液滴: centre y, x and diameter in pixels (0: cleared)
    marks_changed = Signal()  # 标记帧: a frame was marked or unmarked
    range_reset = Signal()  # the display range was worked out again (new recording or channel): the 帧 layer's histogram follows
    stroke = Signal(float, float, float, float)  # y0, x0, y1, x1 in image pixels
    stroke_done = Signal()

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("frameView")
        self.setBackgroundBrush(QBrush(QColor(10, 12, 16)))
        self.volume: Any = None
        self.channel = 0
        self.frame = 0
        self.n_frames = 0
        self.plane: np.ndarray | None = None
        self._range = (0.0, 1.0)
        self._gamma = 1.0
        self._pixmap = self.scene().addPixmap(QPixmap())
        self._overlay = self.scene().addPixmap(QPixmap())
        self._overlay.setZValue(1)
        self.painting = False
        self._press: tuple[float, float] | None = None
        self._overlay_data: np.ndarray | None = None
        self._marks: list[Any] = []
        self.rows: Any = None  # the run's per-frame droplets (pandas DataFrame) or None
        self.flagged: set[tuple[int, int]] = set()  # (frame, rounded x) of flagged droplets
        self.flow_axis = "x"
        self.count_line = 0.5
        self.show_outlines = True
        self.show_flagged = True
        self.show_line = True
        self.show_cells = True
        self.show_positive = True
        self.show_channel = False
        self.overlay_opacity = 1.0  # 叠加层 on the image: everything a run drew
        self.layers: Any = None  # ui.droplet.run_layers.RunLayers of the shown run
        self.tool = "select"  # 选择 (drag to move) or measure (量液滴: drag across a droplet)
        self.marked: set[int] = set()  # 标记帧: frames the person marked
        self.run_start = 0  # 帧范围: the frame of the recording that is the shown run's frame 0
        self._measure: list[Any] = []
        self._measure_start: tuple[float, float] | None = None
        self.measure_ends: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.add_extras()

    # -- the recording ---------------------------------------------------------------------------

    def set_volume(self, volume: Any, channel: int = 0, pixel_um: float | None = None) -> None:
        self.volume = volume
        self.channel = int(channel)
        self.n_frames = int(volume.sizes["T"]) if volume is not None else 0
        self.rows = None
        self.flagged = set()
        self.layers = None
        self.marked = set()
        self.show_measure(None)
        self.marks_changed.emit()
        self.extras.set_pixel_size(pixel_um * 1e-6 if pixel_um else None)
        self._range = self._contrast()
        self._gamma = 1.0
        self.frame = 0
        self.show_frame(0)
        self.fit()
        self.range_reset.emit()

    def has_picture(self) -> bool:
        return self.volume is not None

    def display_range(self) -> tuple[float, float, float]:
        """lo, hi, γ of the frames shown (the same for every frame, so moving through them does not flicker)."""
        return (*self._range, self._gamma)

    def set_display(self, lo: float, hi: float, gamma: float = 1.0) -> None:
        """The 帧 layer's histogram: show the frames between ``lo`` and ``hi`` with ``gamma``."""
        self._range = (float(lo), float(hi if hi > lo else lo + 1e-6))
        self._gamma = float(gamma) if gamma > 0 else 1.0
        if self.volume is not None and self.n_frames:
            self.show_frame(self.frame)

    def _still(self) -> np.ndarray | None:
        """The recording's still background: the median of up to 15 frames (droplets move, walls do not)."""
        if self.volume is None or self.n_frames < 3:
            return None
        picks = np.unique(np.linspace(0, self.n_frames - 1, min(15, self.n_frames)).round().astype(int))
        return np.median(np.stack([self._plane(int(t)) for t in picks]).astype(np.float32), axis=0)

    def sample_pixels(self) -> np.ndarray:
        """Pixels of the first, middle and last frame (the 帧 layer's histogram)."""
        if self.volume is None or self.n_frames == 0:
            return np.zeros((1, 1), np.float32)
        picks = sorted({0, self.n_frames // 2, self.n_frames - 1})
        return np.stack([self._plane(t) for t in picks]).astype(np.float32)

    def _plane(self, t: int) -> np.ndarray:
        c = min(self.channel, int(self.volume.sizes["C"]) - 1)
        return np.asarray(self.volume.data[t, c, 0])

    def _contrast(self) -> tuple[float, float]:
        if self.volume is None or self.n_frames == 0:
            return (0.0, 1.0)
        picks = sorted({0, self.n_frames // 2, self.n_frames - 1})
        vals = np.concatenate([self._plane(t).ravel()[::7] for t in picks]).astype(np.float32)
        lo, hi = np.percentile(vals, [0.5, 99.5])
        return (float(lo), float(hi if hi > lo else lo + 1))

    def set_channel(self, channel: int) -> None:
        if self.volume is not None and int(channel) != self.channel:
            self.channel = int(channel)
            self._range = self._contrast()
            self._gamma = 1.0
            self.show_frame(self.frame)
            self.range_reset.emit()

    def show_frame(self, t: int) -> None:
        if self.volume is None or self.n_frames == 0:
            self._pixmap.setPixmap(QPixmap())
            return
        t = int(np.clip(t, 0, self.n_frames - 1))
        self.frame = t
        plane = self.plane = self._plane(t)  # kept: the status bar reads the grey level under the pointer
        self._pixmap.setPixmap(QPixmap.fromImage(_grey(plane, *self._range, self._gamma)))
        self.scene().setSceneRect(QRectF(0, 0, plane.shape[1], plane.shape[0]))
        self._draw_marks()
        self.frame_changed.emit(t)

    # -- what a run found -----------------------------------------------------------------------

    def set_run(self, run_dir: Path | None, flow_axis: str = "x", count_line: float = 0.5) -> int:
        """Read the run's per-frame droplets; returns how many outlines there are in all."""
        import pandas as pd

        self.rows, self.flagged, self.layers = None, set(), None
        self.flow_axis, self.count_line = flow_axis, count_line
        self.run_start = 0
        if run_dir is not None:
            import json

            prov = Path(run_dir) / "provenance.json"
            if prov.exists():  # 帧范围: the run's frame 0 is this frame of the recording
                self.run_start = int(json.loads(prov.read_text(encoding="utf-8")).get("input", {}).get("frames_start") or 0)
            table = Path(run_dir) / "tables" / "measure.table.csv"
            if table.exists():
                df = pd.read_csv(table, usecols=lambda c: c in ("frame", "label", "centroid_y_px", "centroid_x_px", "diameter_px"))
                self.rows = df if {"frame", "centroid_x_px", "centroid_y_px", "diameter_px"} <= set(df.columns) else None
                if self.rows is not None and self.run_start:
                    self.rows = self.rows.assign(frame=self.rows["frame"] + self.run_start)
            flags = Path(run_dir) / "tables" / "flags.table.csv"
            if flags.exists():
                f = pd.read_csv(flags)
                if {"frame", "centroid_x_px"} <= set(f.columns):
                    self.flagged = {(int(r.frame) + self.run_start, int(round(r.centroid_x_px))) for r in f.itertuples(index=False)}
        from vexel.ui.droplet.run_layers import RunLayers, read_run_layers

        self.layers = (read_run_layers(Path(run_dir), self.rows, flow_axis, self.run_start, self._still()) if run_dir is not None
                       else RunLayers())  # fmt: skip
        self._draw_marks()
        return 0 if self.rows is None else len(self.rows)

    # -- tools: 选择, 量液滴, 标记帧 (UI9) ------------------------------------------------------------

    def set_tool(self, tool: str) -> None:
        """``select`` (drag moves the frame) or ``measure`` (drag across a droplet, edge to edge)."""
        self.tool = tool if tool in ("select", "measure") else "select"
        if not self.painting:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag if self.tool == "select" else QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor if self.tool == "measure" else Qt.CursorShape.ArrowCursor)

    def show_measure(self, a: tuple[float, float] | None, b: tuple[float, float] | None = None, label: str = "") -> None:
        """The circle through ``a`` and ``b`` (y, x: the ends of a diameter) with ``label``; None clears it."""
        from qtpy.QtWidgets import QGraphicsEllipseItem, QGraphicsSimpleTextItem

        for item in self._measure:
            self.scene().removeItem(item)
        self._measure = []
        if a is None or b is None:
            return
        cy, cx = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        r = float(np.hypot(b[0] - a[0], b[1] - a[1])) / 2
        pen = QPen(QColor("#f472b6"), 2)
        pen.setCosmetic(True)
        circle = QGraphicsEllipseItem(cx - r, cy - r, 2 * r, 2 * r)
        circle.setPen(pen)
        circle.setZValue(3)
        self.scene().addItem(circle)
        self._measure.append(circle)
        if label:
            text = QGraphicsSimpleTextItem(label)
            text.setBrush(QBrush(QColor("#f472b6")))
            text.setFlag(text.GraphicsItemFlag.ItemIgnoresTransformations)
            text.setPos(cx + r + 2, cy - r)
            text.setZValue(3)
            self.scene().addItem(text)
            self._measure.append(text)

    def set_marked(self, frame: int, on: bool) -> None:
        if (frame in self.marked) != bool(on):
            (self.marked.add if on else self.marked.discard)(int(frame))
            self.marks_changed.emit()
            self.frame_changed.emit(self.frame)  # the frame bar says 已标记

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if event.key() == Qt.Key.Key_Escape and self._measure:
            self.show_measure(None)
            self.measured.emit(0.0, 0.0, 0.0)
            return
        super().keyPressEvent(event)

    def outlines_in_frame(self) -> int:
        if self.rows is None:
            return 0
        return int((self.rows["frame"] == self.frame).sum())

    def _draw_marks(self) -> None:
        self._draw_marks_items()
        for m in self._marks:
            m.setOpacity(self.overlay_opacity)

    def _draw_marks_items(self) -> None:
        for m in self._marks:
            self.scene().removeItem(m)
        self._marks = []
        if self.volume is None:
            return
        rect = self.scene().sceneRect()
        lay = self.layers
        if self.show_channel and lay is not None and lay.channel is not None:  # 流道区域: the band the droplets used
            lo, hi = lay.channel
            pen = QPen(CHANNEL, 1.5, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            band = QColor(CHANNEL)
            band.setAlpha(28)
            box = QRectF(0, lo, rect.width(), hi - lo) if self.flow_axis == "x" else QRectF(lo, 0, hi - lo, rect.height())
            self._marks.append(self.scene().addRect(box, pen, QBrush(band)))
        if self.show_line and self.rows is not None:
            pen = QPen(LINE, 1.5, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            if self.flow_axis == "x":
                x = rect.width() * self.count_line
                self._marks.append(self.scene().addLine(x, 0, x, rect.height(), pen))
            else:
                y = rect.height() * self.count_line
                self._marks.append(self.scene().addLine(0, y, rect.width(), y, pen))
        if lay is not None and self.show_cells and lay.cells is not None:  # 细胞: each counted cell
            pen = QPen(CELL, 1.4)
            pen.setCosmetic(True)
            for c in lay.cells[lay.cells["frame"] == self.frame].itertuples(index=False):
                r = 2.5 + float(getattr(c, "weight", 1) or 1)
                self._marks.append(self.scene().addEllipse(c.x_px - r, c.y_px - r, 2 * r, 2 * r, pen))
        if self.rows is None:
            return
        here = self.rows[self.rows["frame"] == self.frame]
        if lay is not None and self.show_positive and lay.positive:  # 荧光阳性: a green ring outside the outline
            pen = QPen(POSITIVE, 2.5)
            pen.setCosmetic(True)
            for r in here.itertuples(index=False):
                if (self.frame, int(round(r.centroid_x_px))) in lay.positive:
                    d = float(r.diameter_px) + 6
                    self._marks.append(self.scene().addEllipse(r.centroid_x_px - d / 2, r.centroid_y_px - d / 2, d, d, pen))
        if lay is not None and self.show_cells and lay.counts and "label" in here.columns:  # the count beside each droplet
            from qtpy.QtWidgets import QGraphicsSimpleTextItem

            for r in here.itertuples(index=False):
                n = lay.counts.get((self.frame, int(r.label)))
                if n is None:
                    continue
                text = QGraphicsSimpleTextItem(f"{n:g}")
                text.setBrush(QBrush(CELL))
                text.setFlag(text.GraphicsItemFlag.ItemIgnoresTransformations)
                text.setPos(r.centroid_x_px + float(r.diameter_px) / 2, r.centroid_y_px - float(r.diameter_px) / 2)
                self.scene().addItem(text)
                self._marks.append(text)
        if not (self.show_outlines or self.show_flagged):
            return
        for r in here.itertuples(index=False):
            flagged = (self.frame, int(round(r.centroid_x_px))) in self.flagged
            if (flagged and not self.show_flagged) or (not flagged and not self.show_outlines):
                continue
            pen = QPen(FLAGGED if flagged else OUTLINE, 2.0 if flagged else 1.4)
            pen.setCosmetic(True)
            d = float(r.diameter_px)
            self._marks.append(self.scene().addEllipse(r.centroid_x_px - d / 2, r.centroid_y_px - d / 2, d, d, pen))

    def set_overlay_opacity(self, alpha: float) -> None:
        """How opaque what the run drew over the frame is (0.1 … 1.0; the 叠加层 slider)."""
        self.overlay_opacity = max(0.1, min(1.0, float(alpha)))
        for m in self._marks:
            m.setOpacity(self.overlay_opacity)

    def set_layers(self, outlines: bool | None = None, flagged: bool | None = None, line: bool | None = None,
                   cells: bool | None = None, positive: bool | None = None, channel: bool | None = None) -> None:  # fmt: skip
        if cells is not None:
            self.show_cells = cells
        if positive is not None:
            self.show_positive = positive
        if channel is not None:
            self.show_channel = channel
        if outlines is not None:
            self.show_outlines = outlines
        if flagged is not None:
            self.show_flagged = flagged
        if line is not None:
            self.show_line = line
        self._draw_marks()

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self.zoom_by(event.angleDelta().y() / 120)

    # -- painting (标注与训练) ------------------------------------------------------------------

    def set_painting(self, on: bool) -> None:
        self.painting = bool(on)
        self._press = None
        if on:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.set_overlay(None)
            self.set_tool(self.tool)  # back to 选择 or 量液滴

    def set_overlay(self, rgba: np.ndarray | None) -> None:
        """The brush preview over the frame (RGBA, the frame's size), or none."""
        if rgba is None:
            self._overlay_data = None
            self._overlay.setPixmap(QPixmap())
            return
        self._overlay_data = np.ascontiguousarray(rgba)
        h, w = rgba.shape[:2]
        img = QImage(self._overlay_data.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
        self._overlay.setPixmap(QPixmap.fromImage(img.copy()))

    def _image_point(self, event: Any) -> tuple[float, float]:
        pos = event.position() if hasattr(event, "position") else event.pos()
        p = self.mapToScene(int(pos.x()), int(pos.y()))
        return float(p.y()), float(p.x())

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.painting and self.volume is not None and event.button() == Qt.MouseButton.LeftButton:
            self._press = self._image_point(event)
            self.stroke.emit(*self._press, *self._press)
            return
        if self.tool == "measure" and not self.painting and self.volume is not None and event.button() == Qt.MouseButton.LeftButton:
            self._measure_start = self._image_point(event)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.painting and self._press is not None:
            here = self._image_point(event)
            self.stroke.emit(*self._press, *here)
            self._press = here
            return
        if self._measure_start is not None:
            self.show_measure(self._measure_start, self._image_point(event))
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.painting and self._press is not None:
            self._press = None
            self.stroke_done.emit()
            return
        if self._measure_start is not None:
            a, b = self._measure_start, self._image_point(event)
            self._measure_start = None
            d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            if d < 2:  # a click, not a drag: clear
                self.show_measure(None)
                self.measured.emit(0.0, 0.0, 0.0)
            else:
                self.measure_ends = (a, b)  # before the signal: the window labels the circle
                self.measured.emit((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, d)
            return
        super().mouseReleaseEvent(event)


class FrameBar(QWidget):
    """Under the image: 帧, a slider through the recording and where it is."""

    def __init__(self, view: FrameView, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("zBar")
        self.view = view
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 4, 8, 4)
        h.addWidget(QLabel(tr("帧")))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.valueChanged.connect(view.show_frame)
        h.addWidget(self.slider, 1)
        self.label = QLabel("")
        self.label.setMinimumWidth(150)
        h.addWidget(self.label)
        view.frame_changed.connect(self._show)

    def reset(self) -> None:
        self.slider.blockSignals(True)
        self.slider.setMaximum(max(0, self.view.n_frames - 1))
        self.slider.setValue(self.view.frame)
        self.slider.blockSignals(False)
        self._show(self.view.frame)

    def _show(self, t: int) -> None:
        if self.slider.value() != t:
            self.slider.blockSignals(True)
            self.slider.setValue(t)
            self.slider.blockSignals(False)
        n = self.view.outlines_in_frame()
        text = tr(f"第 {t + 1} / {self.view.n_frames} 帧")
        if t in self.view.marked:
            text += " · " + tr("已标记")
        if self.view.rows is not None:
            text += " · " + tr(f"{n} 个液滴")
        self.label.setText(text)


__all__ = ["FrameBar", "FrameView"]
