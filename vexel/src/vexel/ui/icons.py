"""Line icons for the toolbar and tool menus, painted with QPainter (no image files): one stroke
style, in the theme's text colour, and in the accent colour when the tool is chosen.

``icon(name)`` -> QIcon (normal and checked states, 1x and 2x). Names: the measuring tools
(``pan``, ``outline``, ``line``, ``point``, ``polyline``, ``polygon``, ``freehand``, ``brush``,
``wand``, ``angle``, ``circle``, ``ellipse``, ``profile``) and ``open``, ``more``, ``undo``,
``clear``, ``live``, ``eye`` (shown; a struck-through eye while unchecked).
"""

from __future__ import annotations

import math
from typing import Any, Callable

from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QIcon, QIconEngine, QPainter, QPainterPath, QPen, QPixmap


def _pen(c: QColor, w: float = 1.7) -> QPen:
    p = QPen(c, w)
    p.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return p


def _open(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(3.5, 7))
    for x, y in ((3.5, 18.5), (19, 18.5), (20.5, 10), (9.5, 10), (8, 7), (3.5, 7)):
        path.lineTo(x, y)
    p.drawPath(path)


def _pan(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(6, 3.5))
    for x, y in ((6, 18), (10, 14.5), (12.8, 20.5), (15.3, 19.4), (12.6, 13.4), (17.8, 13.2), (6, 3.5)):
        path.lineTo(x, y)
    p.drawPath(path)


def _outline(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(12, 4))
    path.cubicTo(QPointF(19, 4), QPointF(21, 10), QPointF(18, 15))
    path.cubicTo(QPointF(15, 20), QPointF(7, 21), QPointF(5, 15))
    path.cubicTo(QPointF(3, 9), QPointF(6, 4), QPointF(12, 4))
    p.drawPath(path)
    p.setBrush(c)
    p.drawEllipse(QPointF(12, 12), 1.8, 1.8)


def _line(p: QPainter, c: QColor) -> None:
    p.drawLine(QPointF(4, 18), QPointF(20, 6))
    for x, y in ((4, 18), (20, 6)):
        p.drawLine(QPointF(x - 1.8, y - 2.4), QPointF(x + 1.8, y + 2.4))


def _point(p: QPainter, c: QColor) -> None:
    p.setBrush(c)
    for x, y in ((7, 8), (16, 6.5), (11.5, 14), (18, 17), (6, 18)):
        p.drawEllipse(QPointF(x, y), 1.9, 1.9)


def _more(p: QPainter, c: QColor) -> None:
    for x, y in ((5, 5), (13, 5), (5, 13), (13, 13)):
        p.drawRoundedRect(QRectF(x, y, 6, 6), 1.5, 1.5)


def _undo(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(8, 9))
    path.lineTo(15, 9)
    path.cubicTo(QPointF(21, 9), QPointF(21, 18), QPointF(15, 18))
    path.lineTo(9, 18)
    p.drawPath(path)
    p.drawLine(QPointF(8, 9), QPointF(11.5, 5.5))
    p.drawLine(QPointF(8, 9), QPointF(11.5, 12.5))


def _redo(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(16, 9))
    path.lineTo(9, 9)
    path.cubicTo(QPointF(3, 9), QPointF(3, 18), QPointF(9, 18))
    path.lineTo(15, 18)
    p.drawPath(path)
    p.drawLine(QPointF(16, 9), QPointF(12.5, 5.5))
    p.drawLine(QPointF(16, 9), QPointF(12.5, 12.5))


def _fit(p: QPainter, c: QColor) -> None:
    for x, y, dx, dy in ((4, 4, 1, 1), (20, 4, -1, 1), (4, 20, 1, -1), (20, 20, -1, -1)):
        p.drawLine(QPointF(x, y), QPointF(x + 5 * dx, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + 5 * dy))
    p.drawRect(9, 9, 6, 6)


def _clear(p: QPainter, c: QColor) -> None:
    p.drawLine(QPointF(4.5, 7), QPointF(19.5, 7))
    p.drawLine(QPointF(9.5, 7), QPointF(10, 4.5))
    p.drawLine(QPointF(10, 4.5), QPointF(14, 4.5))
    p.drawLine(QPointF(14, 4.5), QPointF(14.5, 7))
    path = QPainterPath(QPointF(6.5, 7))
    for x, y in ((7.5, 20), (16.5, 20), (17.5, 7)):
        path.lineTo(x, y)
    p.drawPath(path)


def _live(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(13.5, 3))
    for x, y in ((6, 13.5), (11.5, 13.5), (10, 21), (18, 10), (12.5, 10), (13.5, 3)):
        path.lineTo(x, y)
    p.drawPath(path)


def _polyline(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(4, 18))
    for x, y in ((9, 8), (14, 15), (20, 5)):
        path.lineTo(x, y)
    p.drawPath(path)


def _polygon(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(5, 8))
    for x, y in ((14, 4.5), (20, 12), (15, 20), (6, 17), (5, 8)):
        path.lineTo(x, y)
    p.drawPath(path)


def _freehand(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(4, 16))
    path.cubicTo(QPointF(7, 6), QPointF(11, 20), QPointF(14, 10))
    path.cubicTo(QPointF(16, 4), QPointF(19, 9), QPointF(20, 12))
    p.drawPath(path)


def _brush(p: QPainter, c: QColor) -> None:
    p.drawLine(QPointF(20, 4), QPointF(11, 13))
    path = QPainterPath(QPointF(11, 13))
    path.cubicTo(QPointF(7, 12), QPointF(5, 15), QPointF(5, 19))
    path.cubicTo(QPointF(9, 19.5), QPointF(12.5, 17.5), QPointF(11, 13))
    p.drawPath(path)


def _wand(p: QPainter, c: QColor) -> None:
    p.drawLine(QPointF(4, 20), QPointF(14, 10))
    for a in range(4):
        ang = a * math.pi / 2 + math.pi / 4
        p.drawLine(QPointF(17 + 1.6 * math.cos(ang), 7 + 1.6 * math.sin(ang)), QPointF(17 + 3.6 * math.cos(ang), 7 + 3.6 * math.sin(ang)))


def _angle(p: QPainter, c: QColor) -> None:
    p.drawLine(QPointF(4, 19), QPointF(20, 19))
    p.drawLine(QPointF(4, 19), QPointF(15, 5))
    p.drawArc(QRectF(-3, 12, 14, 14), 0, int(52 * 16))


def _circle(p: QPainter, c: QColor) -> None:
    p.drawEllipse(QPointF(12, 12), 7.5, 7.5)


def _ellipse(p: QPainter, c: QColor) -> None:
    p.drawEllipse(QPointF(12, 12), 8.5, 5.5)


def _profile(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(3.5, 17))
    for x, y in ((7, 17), (9, 7), (15, 7), (17, 17), (20.5, 17)):
        path.lineTo(x, y)
    p.drawPath(path)


def _split(p: QPainter, c: QColor) -> None:
    """Before/after curtain: a picture split by a vertical line with a handle."""
    p.drawRect(QRectF(3.5, 5.5, 17, 13))
    p.drawLine(QPointF(12, 3.5), QPointF(12, 20.5))
    p.drawEllipse(QPointF(12, 12), 2.2, 2.2)


def _tiles(p: QPainter, c: QColor) -> None:
    """Side by side (fluorescence 并排): four tiles."""
    for x, y in ((3.5, 4.5), (12.5, 4.5), (3.5, 12.5), (12.5, 12.5)):
        p.drawRect(QRectF(x, y, 8, 7))


def _flag(p: QPainter, c: QColor) -> None:
    """标记帧: a flag on a pole."""
    p.drawLine(QPointF(6.5, 3.5), QPointF(6.5, 20.5))
    path = QPainterPath(QPointF(6.5, 4.5))
    for x, y in ((18.5, 4.5), (15, 8.5), (18.5, 12.5), (6.5, 12.5)):
        path.lineTo(QPointF(x, y))
    p.drawPath(path)


def _eye(p: QPainter, c: QColor) -> None:
    """Shown: an eye."""
    path = QPainterPath(QPointF(3, 12))
    path.quadTo(QPointF(12, 3.5), QPointF(21, 12))
    path.quadTo(QPointF(12, 20.5), QPointF(3, 12))
    p.drawPath(path)
    p.setBrush(c)
    p.drawEllipse(QPointF(12, 12), 2.6, 2.6)


def _eye_off(p: QPainter, c: QColor) -> None:
    """Hidden: the eye struck through."""
    path = QPainterPath(QPointF(3, 12))
    path.quadTo(QPointF(12, 3.5), QPointF(21, 12))
    path.quadTo(QPointF(12, 20.5), QPointF(3, 12))
    p.drawPath(path)
    p.drawLine(QPointF(4.5, 19.5), QPointF(19.5, 4.5))


PAINTERS: dict[str, Callable[[QPainter, QColor], None]] = {
    "open": _open, "pan": _pan, "outline": _outline, "line": _line, "point": _point, "more": _more, "undo": _undo,
    "redo": _redo, "fit": _fit,
    "clear": _clear, "live": _live, "polyline": _polyline, "polygon": _polygon, "freehand": _freehand, "brush": _brush,
    "wand": _wand, "angle": _angle, "circle": _circle, "ellipse": _ellipse, "profile": _profile, "split": _split,
    "flag": _flag, "eye": _eye, "eye_off": _eye_off, "tiles": _tiles,
}  # fmt: skip
OFF_SHAPES = {"eye": "eye_off"}  # icons drawn differently while unchecked


def _pix(name: str, colour: str, scale: int) -> QPixmap:
    pm = QPixmap(24 * scale, 24 * scale)
    pm.setDevicePixelRatio(scale)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    c = QColor(colour)
    p.setPen(_pen(c))
    p.setBrush(Qt.BrushStyle.NoBrush)
    PAINTERS[name](p, c)
    p.end()
    return pm


class _ThemeIconEngine(QIconEngine):
    """Draws the icon in the colours of the theme in force when it is painted, so an icon made
    before 视图 → 外观 changes follows the new theme without being made again."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def _name(self, state: Any) -> str:
        return OFF_SHAPES.get(self.name, self.name) if state == QIcon.State.Off else self.name

    def _colour(self, mode: Any, state: Any) -> str:
        from vexel.ui.theme import colors

        c = colors()
        if mode == QIcon.Mode.Disabled:
            return c["faint"]
        return c["accent"] if state == QIcon.State.On else c["muted"]

    def pixmap(self, size: Any, mode: Any, state: Any) -> QPixmap:  # noqa: D102 - Qt
        scale = max(1, round(max(size.width(), size.height()) / 24))
        pm = _pix(self._name(state), self._colour(mode, state), scale)
        return pm

    def scaledPixmap(self, size: Any, mode: Any, state: Any, scale: float) -> QPixmap:  # noqa: N802 - Qt
        return _pix(self._name(state), self._colour(mode, state), max(1, round(scale * max(size.width(), size.height()) / 24)))

    def paint(self, painter: QPainter, rect: Any, mode: Any, state: Any) -> None:  # noqa: D102 - Qt
        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        pm = _pix(self._name(state), self._colour(mode, state), max(1, round(dpr * max(rect.width(), rect.height()) / 24)))
        painter.drawPixmap(rect, pm)

    def clone(self) -> QIconEngine:  # noqa: D102 - Qt
        return _ThemeIconEngine(self.name)


def icon(name: str) -> QIcon:
    """The icon ``name`` in the current theme's colours (normal; checked in the accent colour).
    It is drawn when painted, so it follows a change of theme."""
    if name not in PAINTERS:
        return QIcon()
    return QIcon(_ThemeIconEngine(name))


__all__ = ["PAINTERS", "icon"]
