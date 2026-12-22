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
from qtpy.QtWidgets import QHBoxLayout, QLabel, QSlider, QWidget

from vexel.i18n import tr
from vexel.ui.shared.image_canvas import ImageCanvas

OUTLINE, FLAGGED, LINE = QColor("#ef4444"), QColor("#f59e0b"), QColor("#22d3ee")


def _grey(frame: np.ndarray, lo: float, hi: float) -> QImage:
    a = np.clip((frame.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    a = np.ascontiguousarray((a * 255).astype(np.uint8))
    h, w = a.shape
    img = QImage(a.data, w, h, w, QImage.Format.Format_Grayscale8)
    return img.copy()


class FrameView(ImageCanvas):
    """One frame of a recording, with the run's droplets drawn over it (see the module docstring)."""

    frame_changed = Signal(int)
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
        self._range = (0.0, 1.0)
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
        self.add_extras()

    # -- the recording ---------------------------------------------------------------------------

    def set_volume(self, volume: Any, channel: int = 0, pixel_um: float | None = None) -> None:
        self.volume = volume
        self.channel = int(channel)
        self.n_frames = int(volume.sizes["T"]) if volume is not None else 0
        self.rows = None
        self.flagged = set()
        self.extras.set_pixel_size(pixel_um * 1e-6 if pixel_um else None)
        self._range = self._contrast()
        self.frame = 0
        self.show_frame(0)
        self.fit()

    def has_picture(self) -> bool:
        return self.volume is not None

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
            self.show_frame(self.frame)

    def show_frame(self, t: int) -> None:
        if self.volume is None or self.n_frames == 0:
            self._pixmap.setPixmap(QPixmap())
            return
        t = int(np.clip(t, 0, self.n_frames - 1))
        self.frame = t
        plane = self._plane(t)
        self._pixmap.setPixmap(QPixmap.fromImage(_grey(plane, *self._range)))
        self.scene().setSceneRect(QRectF(0, 0, plane.shape[1], plane.shape[0]))
        self._draw_marks()
        self.frame_changed.emit(t)

    # -- what a run found -----------------------------------------------------------------------

    def set_run(self, run_dir: Path | None, flow_axis: str = "x", count_line: float = 0.5) -> int:
        """Read the run's per-frame droplets; returns how many outlines there are in all."""
        import pandas as pd

        self.rows, self.flagged = None, set()
        self.flow_axis, self.count_line = flow_axis, count_line
        if run_dir is not None:
            table = Path(run_dir) / "tables" / "measure.table.csv"
            if table.exists():
                df = pd.read_csv(table, usecols=lambda c: c in ("frame", "centroid_y_px", "centroid_x_px", "diameter_px"))
                self.rows = df if {"frame", "centroid_x_px", "centroid_y_px", "diameter_px"} <= set(df.columns) else None
            flags = Path(run_dir) / "tables" / "flags.table.csv"
            if flags.exists():
                f = pd.read_csv(flags)
                if {"frame", "centroid_x_px"} <= set(f.columns):
                    self.flagged = {(int(r.frame), int(round(r.centroid_x_px))) for r in f.itertuples(index=False)}
        self._draw_marks()
        return 0 if self.rows is None else len(self.rows)

    def outlines_in_frame(self) -> int:
        if self.rows is None:
            return 0
        return int((self.rows["frame"] == self.frame).sum())

    def _draw_marks(self) -> None:
        for m in self._marks:
            self.scene().removeItem(m)
        self._marks = []
        if self.volume is None:
            return
        rect = self.scene().sceneRect()
        if self.show_line and self.rows is not None:
            pen = QPen(LINE, 1.5, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            if self.flow_axis == "x":
                x = rect.width() * self.count_line
                self._marks.append(self.scene().addLine(x, 0, x, rect.height(), pen))
            else:
                y = rect.height() * self.count_line
                self._marks.append(self.scene().addLine(0, y, rect.width(), y, pen))
        if self.rows is None or not (self.show_outlines or self.show_flagged):
            return
        here = self.rows[self.rows["frame"] == self.frame]
        for r in here.itertuples(index=False):
            flagged = (self.frame, int(round(r.centroid_x_px))) in self.flagged
            if (flagged and not self.show_flagged) or (not flagged and not self.show_outlines):
                continue
            pen = QPen(FLAGGED if flagged else OUTLINE, 2.0 if flagged else 1.4)
            pen.setCosmetic(True)
            d = float(r.diameter_px)
            self._marks.append(self.scene().addEllipse(r.centroid_x_px - d / 2, r.centroid_y_px - d / 2, d, d, pen))

    def set_layers(self, outlines: bool | None = None, flagged: bool | None = None, line: bool | None = None) -> None:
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
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)
        if not on:
            self.set_overlay(None)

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
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.painting and self._press is not None:
            here = self._image_point(event)
            self.stroke.emit(*self._press, *here)
            self._press = here
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self.painting and self._press is not None:
            self._press = None
            self.stroke_done.emit()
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
        if self.view.rows is not None:
            text += " · " + tr(f"{n} 个液滴")
        self.label.setText(text)


__all__ = ["FrameBar", "FrameView"]
