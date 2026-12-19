"""A fluorescence z-stack turned in 3D, in the image area: the maximum projection along the line
of sight for any angle about the vertical axis (drag left-right), or a red-cyan stereo pair of
it. Drawn on the CPU (``packs.fluo.volume``), like the SEM 3D view."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPixmap
from qtpy.QtWidgets import QWidget

from vexel.i18n import tr


class VolumeView(QWidget):
    """``set_volume`` (a ``volume.Volume``) and ``set_compose`` (channels ``(C, Y, X)`` → RGB, the
    window's colours, ranges and visible channels), then ``set_mode("project" | "stereo")``."""

    view_changed = Signal()

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("volumeView")
        self.setMinimumSize(200, 200)
        self.angle = 0.0
        self.separation = 6.0  # degrees between the eyes
        self.swap = False
        self.mode = "project"
        self._vol: Any = None
        self._compose: Callable[[np.ndarray], np.ndarray] | None = None
        self._labels: np.ndarray | None = None  # a 3D analysis's objects on the volume's voxels
        self._picture: np.ndarray | None = None
        self._pix: QPixmap | None = None
        self._drag: QPointF | None = None
        self._again = QTimer(self)
        self._again.setSingleShot(True)
        self._again.setInterval(30)
        self._again.timeout.connect(self.redraw)

    def set_volume(self, vol: Any) -> None:
        self._vol = vol
        self.redraw()

    def set_compose(self, compose: Callable[[np.ndarray], np.ndarray]) -> None:
        self._compose = compose
        self.redraw()

    def set_labels(self, labels: np.ndarray | None) -> None:
        """Objects ``(Z, Y, X)`` of the original stack (None: none), tinted in the projection."""
        from vexel.packs.fluo.volume import labels_on_grid

        self._labels = None if labels is None or self._vol is None else labels_on_grid(labels, self._vol)[None]
        self.redraw()

    def set_mode(self, mode: str) -> None:
        if mode not in ("project", "stereo"):
            raise ValueError(mode)
        self.mode = mode
        self.redraw()

    def set_swap(self, on: bool) -> None:
        self.swap = bool(on)
        self.redraw()

    def picture(self) -> np.ndarray | None:
        """What is shown: the composite projection, or the red-cyan picture (RGB uint8)."""
        from vexel.packs.fluo.volume import anaglyph, rotated_projection, stereo_projections

        if self._vol is None or self._compose is None:
            return None
        if self.mode == "project":
            return self._paint(self._compose(rotated_projection(self._vol, self.angle)), self.angle)
        left, right = stereo_projections(self._vol, self.angle, self.separation)
        a, b = self.angle - self.separation / 2, self.angle + self.separation / 2
        left, right = self._paint(self._compose(left), a), self._paint(self._compose(right), b)
        return anaglyph(right, left) if self.swap else anaglyph(left, right)

    def _paint(self, rgb: np.ndarray, angle: float) -> np.ndarray:
        if self._labels is None:
            return rgb
        from vexel.packs.fluo.volume import paint_labels, rotated_projection
        from vexel.ui.fluo_canvas import INSTANCE_PALETTE

        # the largest label along the line of sight: not always the nearest object, but the
        # same one at every angle nearby, so the colours stay put while turning
        ids = rotated_projection(self._labels, angle)[0]
        return paint_labels(rgb, ids, np.asarray(INSTANCE_PALETTE))

    def redraw(self) -> None:
        pic = self.picture()
        self._picture = pic
        if pic is None:
            self._pix = None
        else:
            pic = np.ascontiguousarray(pic)
            self._pix = QPixmap.fromImage(QImage(pic.data, pic.shape[1], pic.shape[0], pic.strides[0], QImage.Format.Format_RGB888).copy())
        self.update()

    def paintEvent(self, _e: Any) -> None:  # noqa: N802
        from vexel.ui.theme import colors

        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0b0f14"))
        p.setPen(QColor(colors()["muted"]))
        if self._pix is None:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("正在准备三维…"))
            return
        strip = 26
        area = self.rect().adjusted(0, 0, 0, -strip)
        pm = self._pix.scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap((area.width() - pm.width()) // 2, (area.height() - pm.height()) // 2, pm)
        if self.mode == "stereo":
            hint = tr("红青立体 · 红色镜片在左眼 · 左右拖动转动 · 前后反了就点“左右互换”")
        else:
            hint = tr("最大强度投影 · 左右拖动转动 · 双击回到正面")
        z = "" if getattr(self._vol, "z_known", True) else tr("  ·  z 间距未知，按 1 像素画")
        p.drawText(self.rect().adjusted(10, 6, -10, -8), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                   f"{hint}  ·  {self.angle:.0f}°{z}")  # fmt: skip

    def mousePressEvent(self, e: Any) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = e.position()

    def mouseMoveEvent(self, e: Any) -> None:  # noqa: N802
        if self._drag is None:
            return
        d = e.position().x() - self._drag.x()
        self._drag = e.position()
        self.turn(d * 0.5)

    def mouseReleaseEvent(self, _e: Any) -> None:  # noqa: N802
        self._drag = None

    def mouseDoubleClickEvent(self, _e: Any) -> None:  # noqa: N802
        self.angle = 0.0
        self.redraw()
        self.view_changed.emit()

    def turn(self, degrees: float) -> None:
        self.angle = (self.angle + degrees + 180) % 360 - 180
        if not self._again.isActive():  # at most one picture per 30 ms while dragging
            self._again.start()
        self.view_changed.emit()


__all__ = ["VolumeView"]
