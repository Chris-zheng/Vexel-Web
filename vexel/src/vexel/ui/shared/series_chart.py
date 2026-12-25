"""A line chart of several series against one x axis (time points, frames): faint lines for all,
bold lines for the ones picked out, dashed links between series (a mother's last point to her
daughters' first), a vertical mark at the current x, and a click picks the nearest line.
Painted with QPainter like the other charts (``vexel.ui.sem_charts``), no plotting library."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QPainter, QPen
from qtpy.QtWidgets import QWidget

from vexel.i18n import tr
from vexel.ui.widgets import ACCENT, MUTED

PICK_PX = 8.0  # a click this close to a line picks it


@dataclass
class Series:
    key: int
    x: np.ndarray
    y: np.ndarray
    colour: tuple[int, int, int]
    bold: bool = False


class SeriesChart(QWidget):
    picked = Signal(int)  # the key of the line clicked

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(220)
        self.series: list[Series] = []
        self.links: list[tuple[float, float, float, float, tuple[int, int, int]]] = []
        self.marker: float | None = None
        self.xlabel = self.ylabel = ""
        self.empty_text = ""
        self._points: list[tuple[int, list[QPointF]]] = []

    def set_data(self, series: list[Series], *, links: list[tuple[float, float, float, float, tuple[int, int, int]]] | None = None,
                 marker: float | None = None, xlabel: str = "", ylabel: str = "", empty: str = "") -> None:  # fmt: skip
        self.series = [s for s in series if np.isfinite(s.y).any()]
        self.links, self.marker, self.xlabel, self.ylabel, self.empty_text = list(links or []), marker, xlabel, ylabel, empty
        self.update()

    def set_marker(self, x: float | None) -> None:
        self.marker = x
        self.update()

    def _ranges(self) -> tuple[float, float, float, float]:
        xs = np.concatenate([s.x[np.isfinite(s.y)] for s in self.series])
        ys = np.concatenate([s.y[np.isfinite(s.y)] for s in self.series])
        xlo, xhi = float(xs.min()), float(xs.max())
        if xhi <= xlo:
            xlo, xhi = xlo - 0.5, xhi + 0.5
        ylo, yhi = float(ys.min()), float(ys.max())
        pad = (yhi - ylo) * 0.08 or abs(yhi) * 0.05 or 1.0
        return xlo, xhi, ylo - pad, yhi + pad

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        grey = QColor(MUTED)
        area = QRectF(self.rect()).adjusted(56, 14, -12, -34)
        self._points = []
        if not self.series:
            p.setPen(grey)
            p.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, tr(self.empty_text or "没有可显示的数据"))
            return
        xlo, xhi, ylo, yhi = self._ranges()

        def at(a: float, b: float) -> QPointF:
            return QPointF(area.left() + (a - xlo) / (xhi - xlo) * area.width(), area.bottom() - (b - ylo) / (yhi - ylo) * area.height())

        p.setPen(QPen(grey, 1))
        p.drawLine(area.bottomLeft(), area.bottomRight())
        p.drawLine(area.bottomLeft(), area.topLeft())
        for v in (ylo, (ylo + yhi) / 2, yhi):
            p.drawText(QRectF(0, at(xlo, v).y() - 7, 52, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{v:.4g}")
        step = max(1, int(np.ceil((xhi - xlo) / 10)))  # whole numbers, at most about ten
        ticks = np.arange(np.ceil(xlo), np.floor(xhi) + 1, step)
        for v in ticks:
            q = at(float(v), ylo)
            p.drawText(QRectF(q.x() - 20, area.bottom() + 3, 40, 14), Qt.AlignmentFlag.AlignHCenter, f"{v:.0f}")
        p.drawText(QRectF(area.left(), area.bottom() + 17, area.width(), 16), Qt.AlignmentFlag.AlignHCenter, self.xlabel)
        p.save()
        p.translate(12, area.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-area.height() / 2, -10, area.height(), 16), Qt.AlignmentFlag.AlignHCenter, self.ylabel)
        p.restore()
        if self.marker is not None and xlo <= self.marker <= xhi:
            p.setPen(QPen(QColor(ACCENT), 1, Qt.PenStyle.DashLine))
            p.drawLine(at(self.marker, ylo), at(self.marker, yhi))
        for s in sorted(self.series, key=lambda s: s.bold):  # bold lines on top
            colour = QColor(*s.colour)
            if not s.bold:
                colour.setAlpha(90)
            p.setPen(QPen(colour, 2.4 if s.bold else 1.0))
            ok = np.isfinite(s.y)
            pts = [at(a, b) for a, b in zip(s.x[ok], s.y[ok])]
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
            if s.bold:
                p.setBrush(colour)
                for q in pts:
                    p.drawEllipse(q, 2.6, 2.6)
            self._points.append((s.key, pts))
        for x0, y0, x1, y1, c in self.links:
            p.setPen(QPen(QColor(*c), 1.4, Qt.PenStyle.DashLine))
            p.drawLine(at(x0, y0), at(x1, y1))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt
        pos = event.position()
        best, best_d = None, PICK_PX
        for key, pts in self._points:
            for a, b in zip(pts, pts[1:] or pts):
                d = _distance(pos, a, b)
                if d < best_d:
                    best, best_d = key, d
        if best is not None:
            self.picked.emit(int(best))
        super().mouseReleaseEvent(event)


def _distance(p: QPointF, a: QPointF, b: QPointF) -> float:
    """From ``p`` to the segment ``a``–``b``, in pixels."""
    ax, ay, bx, by, px, py = a.x(), a.y(), b.x(), b.y(), p.x(), p.y()
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))


__all__ = ["Series", "SeriesChart"]
