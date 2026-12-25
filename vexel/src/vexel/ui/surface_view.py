"""The height map in 3D, in the image area: drag to turn, wheel to stretch the heights, and the
same surface (or the tilt pair itself) as a red-cyan stereo picture. Drawn on the CPU
(``tilt3d.render_3d``): no OpenGL, so it works on computers without a graphics card."""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPixmap
from qtpy.QtWidgets import QWidget

from vexel.i18n import tr

MODES = ("surface", "stereo_height", "stereo_tilt")


def _rgb(hex_colour: str) -> tuple[float, float, float]:
    c = QColor(hex_colour)
    return c.redF(), c.greenF(), c.blueF()


class SurfaceView(QWidget):
    """``set_surface`` (heights, reliable mask, pixel sizes, optional texture) and
    ``set_tilt_pair`` (two 8-bit views from ``tilt3d.tilt_stereo``), then ``set_mode``."""

    view_changed = Signal()

    DRAG_GRID = 140  # grid points a side while dragging; full detail when let go

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("surfaceView")
        self.setMinimumSize(200, 200)
        self.setMouseTracking(False)
        self.azimuth, self.elevation, self.exaggeration = 225.0, 40.0, 1.0
        self.separation = 4.0  # degrees between the eyes of a stereo pair
        self.swap = False
        self.mode = "surface"
        self._z: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._texture: np.ndarray | None = None
        self._sx = self._sy = 1.0
        self._pair: tuple[np.ndarray, np.ndarray] | None = None
        self._picture: np.ndarray | None = None
        self._pix: QPixmap | None = None
        self._drag: QPointF | None = None
        self._fine = QTimer(self)
        self._fine.setSingleShot(True)
        self._fine.setInterval(160)
        self._fine.timeout.connect(lambda: self.redraw(fine=True))

    # -- data -----------------------------------------------------------------------------------

    def set_surface(self, z: np.ndarray | None, mask: np.ndarray | None = None, sx: float = 1.0, sy: float = 1.0,
                    texture: np.ndarray | None = None) -> None:  # fmt: skip
        self._z, self._mask, self._sx, self._sy, self._texture = z, mask, sx, sy, texture
        self.redraw(fine=True)

    def set_texture(self, texture: np.ndarray | None) -> None:
        self._texture = texture
        self.redraw(fine=True)

    def set_tilt_pair(self, pair: tuple[np.ndarray, np.ndarray] | None) -> None:
        self._pair = pair
        if self.mode == "stereo_tilt":
            self.redraw(fine=True)

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.redraw(fine=True)

    def set_swap(self, on: bool) -> None:
        self.swap = bool(on)
        self.redraw(fine=True)

    def reset_view(self) -> None:
        self.azimuth, self.elevation, self.exaggeration = 225.0, 40.0, 1.0
        self.redraw(fine=True)
        self.view_changed.emit()

    @property
    def has_pair(self) -> bool:
        return self._pair is not None

    # -- pictures (also what the exports use) -----------------------------------------------------

    def _render_kw(self, size: int, grid: int) -> dict[str, Any]:
        from vexel.ui.theme import colors

        return {"azimuth": self.azimuth, "elevation": self.elevation, "exaggeration": self.exaggeration, "size": size, "mask": self._mask,
                "sx": self._sx, "sy": self._sy, "texture": self._texture, "background": _rgb(colors()["canvas"]), "max_grid": grid}  # fmt: skip

    def stereo_pair(self, size: int = 800, grid: int = 400, source: str | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """Left and right views: of the surface, or the tilt pair (``source`` "tilt"); swapped if asked."""
        from vexel.packs.sem.tilt3d import stereo_views

        src = source or ("tilt" if self.mode == "stereo_tilt" else "height")
        if src == "tilt":
            if self._pair is None:
                return None
            left, right = self._pair
        else:
            if self._z is None:
                return None
            left, right = stereo_views(self._z, separation=self.separation, **self._render_kw(size, grid))
        return (right, left) if self.swap else (left, right)

    def picture(self, size: int = 800, grid: int = 400) -> np.ndarray | None:
        """What the view shows, at ``size`` pixels wide (the tilt pair: at its own size)."""
        from vexel.packs.sem.tilt3d import anaglyph, render_3d

        if self.mode == "surface":
            return None if self._z is None else render_3d(self._z, fixed=True, **self._render_kw(size, grid))
        pair = self.stereo_pair(size, grid)
        return None if pair is None else anaglyph(*pair)

    def redraw(self, fine: bool = True) -> None:
        side = max(200, min(self.width(), int(self.height() * 1.4)))
        pic = self.picture(size=min(side, 1400) if fine else min(side, 520), grid=400 if fine else self.DRAG_GRID)
        self._picture = pic
        if pic is None:
            self._pix = None
        else:
            pic = np.ascontiguousarray(pic)
            img = QImage(pic.data, pic.shape[1], pic.shape[0], pic.strides[0], QImage.Format.Format_RGB888)
            self._pix = QPixmap.fromImage(img.copy())
        self.update()

    # -- drawing and the mouse --------------------------------------------------------------------

    def paintEvent(self, _e: Any) -> None:  # noqa: N802
        from vexel.ui.theme import colors

        p = QPainter(self)
        p.fillRect(self.rect(), QColor(colors()["canvas"]))
        if self._pix is None:
            p.setPen(QColor(colors()["muted"]))
            text = tr("没有倾转图对：添加另一倾角的图后才能看倾转立体") if self.mode == "stereo_tilt" else tr("先重建高度图")
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)
            return
        strip = 26  # the hint's own line under the picture
        area = self.rect().adjusted(0, 0, 0, -strip)
        pm = self._pix.scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap((area.width() - pm.width()) // 2, (area.height() - pm.height()) // 2, pm)
        p.setPen(QColor(colors()["muted"]))
        if self.mode == "stereo_tilt":
            hint = tr("红青立体 · 倾转图 · 戴红青眼镜，红色镜片在左眼 · 凹凸反了就点“左右互换”")
        elif self.mode == "stereo_height":
            hint = tr("红青立体 · 高度图 · 拖动转动 · 滚轮调高度放大 · 示意，不用于测量")
        else:
            hint = tr("拖动转动 · 滚轮调高度放大 · 双击复位 · 示意，不用于测量")
        p.drawText(self.rect().adjusted(10, 6, -10, -8), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                   hint + (f"  ·  ×{self.exaggeration:g}" if self.mode != "stereo_tilt" else ""))  # fmt: skip

    def resizeEvent(self, e: Any) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fine.start()

    def mousePressEvent(self, e: Any) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self.mode != "stereo_tilt":
            self._drag = e.position()

    def mouseMoveEvent(self, e: Any) -> None:  # noqa: N802
        if self._drag is None:
            return
        d = e.position() - self._drag
        self._drag = e.position()
        self.turn(d.x() * 0.5, -d.y() * 0.3)

    def mouseReleaseEvent(self, _e: Any) -> None:  # noqa: N802
        if self._drag is not None:
            self._drag = None
            self.redraw(fine=True)

    def mouseDoubleClickEvent(self, _e: Any) -> None:  # noqa: N802
        self.reset_view()

    def wheelEvent(self, e: Any) -> None:  # noqa: N802
        if self.mode == "stereo_tilt":
            return
        k = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.stretch(k)

    def turn(self, d_azimuth: float, d_elevation: float, fine: bool = False) -> None:
        self.azimuth = (self.azimuth + d_azimuth) % 360
        self.elevation = float(np.clip(self.elevation + d_elevation, 10, 89))
        self.redraw(fine=fine)
        if not fine:
            self._fine.start()
        self.view_changed.emit()

    def stretch(self, k: float) -> None:
        self.exaggeration = float(np.clip(round(self.exaggeration * k, 2), 0.2, 50))
        self.redraw(fine=False)
        self._fine.start()
        self.view_changed.emit()


__all__ = ["MODES", "SurfaceView"]
