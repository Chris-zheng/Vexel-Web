"""Icons for the ready-made workflows: SEM presets (the kind of image each one is for, in grey, with
what it measures drawn over it in colour) and the fluorescence workflows (``fluo_<key>``: cells on a
dark field in their stain colours) and the droplet workflows (``droplet_<key>``: droplets in a
channel), so a person sees at a glance which to pick.

Painted with QPainter in a 64 x 64 frame (no image files); ``recipe_icon(name)`` is cached.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

GREEN, CYAN, ORANGE, MAGENTA = QColor("#22c55e"), QColor("#22d3ee"), QColor("#f59e0b"), QColor("#e879f9")


def _grey(v: int) -> QColor:
    return QColor(v, v, v)


def _pen(c: QColor, w: float = 1.6) -> QPen:
    pen = QPen(c, w)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def _arrow(p: QPainter, a: tuple[float, float], b: tuple[float, float], c: QColor = ORANGE) -> None:
    """A double-headed measuring arrow from a to b."""
    p.setPen(_pen(c, 1.8))
    p.drawLine(QPointF(*a), QPointF(*b))
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for (x, y), d in ((a, ang), (b, ang + math.pi)):
        for s in (-0.5, 0.5):
            p.drawLine(QPointF(x, y), QPointF(x + 4 * math.cos(d + s), y + 4 * math.sin(d + s)))


def _lines(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(55))
    for x in (6, 22, 38, 54):
        p.fillRect(QRectF(x, 4, 9, 56), _grey(190))
    p.setPen(_pen(CYAN, 1.4))
    for x in (22, 31):
        p.drawLine(QPointF(x, 4), QPointF(x, 60))
    _arrow(p, (22, 32), (31, 32))
    _arrow(p, (31, 46), (38, 46), GREEN)


def _holes(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(140))
    for i in range(3):
        for j in range(3):
            cx, cy = 12 + 20 * i, 12 + 20 * j
            p.setPen(_pen(_grey(225), 2.2))
            p.setBrush(QBrush(_grey(35)))
            p.drawEllipse(QPointF(cx, cy), 6, 6)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(GREEN, 1.4))
    for i in range(3):
        for j in range(3):
            if (i, j) != (1, 1):
                p.drawEllipse(QPointF(12 + 20 * i, 12 + 20 * j), 7.5, 7.5)
    _arrow(p, (24.5, 32), (39.5, 32))


def _particles(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(30))
    blobs = [(18, 18, 10, 8), (44, 16, 6, 6), (40, 40, 12, 10), (14, 46, 7, 6), (56, 54, 4, 4), (28, 30, 4, 3)]
    for cx, cy, rx, ry in blobs:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(_grey(205)))
        p.drawEllipse(QPointF(cx, cy), rx, ry)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(GREEN, 1.4))
    for cx, cy, rx, ry in blobs:
        p.drawEllipse(QPointF(cx, cy), rx + 1.5, ry + 1.5)
    _arrow(p, (28.5, 40), (51.5, 40))


def _pores(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(175))
    pores = [(16, 16, 8, 5, 20), (44, 14, 5, 7, -10), (30, 36, 10, 6, 35), (52, 44, 6, 6, 0), (14, 50, 6, 4, -25)]
    for cx, cy, rx, ry, deg in pores:
        p.save()
        p.translate(cx, cy)
        p.rotate(deg)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(_grey(45)))
        p.drawEllipse(QPointF(0, 0), rx, ry)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(_pen(ORANGE, 1.4))
        p.drawEllipse(QPointF(0, 0), rx + 1.2, ry + 1.2)
        p.restore()


def _fibres(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(35))
    paths = []
    for pts in (((-4, 14), (24, 30), (40, 10), (68, 22)), ((-4, 50), (20, 34), (44, 58), (68, 40)), ((10, -4), (26, 30), (16, 50), (30, 68))):
        path = QPainterPath(QPointF(*pts[0]))
        path.cubicTo(QPointF(*pts[1]), QPointF(*pts[2]), QPointF(*pts[3]))
        paths.append(path)
    p.setBrush(Qt.BrushStyle.NoBrush)
    for path in paths:
        p.setPen(_pen(_grey(200), 6))
        p.drawPath(path)
    for path in paths:
        p.setPen(_pen(CYAN, 1.2))
        p.drawPath(path)
    p.setPen(_pen(ORANGE, 1.8))
    for path, t in zip(paths, (0.72, 0.3, 0.75)):
        pt = path.pointAtPercent(t)
        ang = math.radians(-path.angleAtPercent(t)) + math.pi / 2
        dx, dy = 4.5 * math.cos(ang), 4.5 * math.sin(ang)
        p.drawLine(QPointF(pt.x() - dx, pt.y() - dy), QPointF(pt.x() + dx, pt.y() + dy))


def _traces(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(40))
    p.setPen(_pen(_grey(200), 6))
    p.drawLine(QPointF(4, 16), QPointF(44, 16))
    p.drawLine(QPointF(44, 16), QPointF(44, 40))
    p.drawLine(QPointF(4, 30), QPointF(30, 30))
    p.drawLine(QPointF(4, 50), QPointF(54, 50))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(_grey(215)))
    for cx, cy in ((44, 42), (30, 30), (54, 50)):
        p.drawEllipse(QPointF(cx, cy), 6, 6)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(GREEN, 1.4))
    p.drawEllipse(QPointF(44, 42), 7.5, 7.5)
    _arrow(p, (14, 19.5), (14, 26.5))
    p.setPen(_pen(CYAN, 1.2))
    p.drawLine(QPointF(4, 50), QPointF(48, 50))


def _layers(p: QPainter) -> None:
    bands = [(0, 16, 60), (16, 30, 200), (30, 44, 120), (44, 64, 85)]
    for y0, y1, g in bands:
        p.fillRect(QRectF(0, y0, 64, y1 - y0), _grey(g))
    p.setPen(_pen(CYAN, 1.3))
    for y in (16, 30, 44):
        path = QPainterPath(QPointF(0, y))
        for x in range(4, 65, 4):
            path.lineTo(x, y + 0.9 * math.sin(x * 0.45 + y))
        p.drawPath(path)
    _arrow(p, (22, 17), (22, 29))
    _arrow(p, (42, 31), (42, 43), GREEN)


def _profile(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(45))
    shape = QPainterPath(QPointF(12, 52))
    for x, y in ((22, 16), (42, 16), (52, 52)):
        shape.lineTo(x, y)
    shape.closeSubpath()
    p.fillRect(QRectF(0, 52, 64, 12), _grey(150))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(_grey(190)))
    p.drawPath(shape)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(CYAN, 1.4))
    p.drawLine(QPointF(12, 52), QPointF(22, 16))
    p.drawLine(QPointF(52, 52), QPointF(42, 16))
    p.setPen(_pen(ORANGE, 1.6))
    p.drawArc(QRectF(2, 42, 20, 20), 0, int(74 * 16))  # the sidewall angle at the foot
    _arrow(p, (32, 18), (32, 50), GREEN)


def _nested(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(70))
    cells = [((4, 4), (34, 2), (36, 30), (6, 34)), ((36, 2), (62, 6), (60, 34), (38, 30)), ((6, 36), (36, 32), (58, 36), (56, 62), (8, 60))]
    nuclei = [(19, 18, 6, 5), (49, 18, 5, 6), (30, 48, 8, 6)]
    for poly in cells:
        path = QPainterPath(QPointF(*poly[0]))
        for pt in poly[1:]:
            path.lineTo(*pt)
        path.closeSubpath()
        p.setPen(_pen(_grey(40), 2))
        p.setBrush(QBrush(_grey(165)))
        p.drawPath(path)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(_pen(GREEN, 1.3))
        p.drawPath(path)
    for cx, cy, rx, ry in nuclei:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(_grey(75)))
        p.drawEllipse(QPointF(cx, cy), rx, ry)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(_pen(MAGENTA, 1.4))
        p.drawEllipse(QPointF(cx, cy), rx + 1, ry + 1)


def _tip(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(35))
    cone = QPainterPath(QPointF(14, 64))
    cone.lineTo(29, 18)
    cone.quadTo(32, 12, 35, 18)
    cone.lineTo(50, 64)
    cone.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(_grey(195)))
    p.drawPath(cone)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(ORANGE, 1.4))
    p.drawLine(QPointF(10, 64 + 12), QPointF(32, 2))
    p.drawLine(QPointF(54, 64 + 12), QPointF(32, 2))
    p.setPen(_pen(GREEN, 1.6))
    p.drawEllipse(QPointF(32, 18.5), 5, 5)


def _particles_edge(p: QPainter) -> None:
    """Packed, overlapping grains with bright rims, each outlined."""
    p.fillRect(QRectF(0, 0, 64, 64), _grey(25))
    grains = [(20, 22, 16, 13, 20), (44, 18, 13, 11, -15), (40, 44, 17, 13, 10), (14, 48, 11, 10, 0), (28, 36, 8, 7, 0)]
    for cx, cy, rx, ry, deg in grains:
        p.save()
        p.translate(cx, cy)
        p.rotate(deg)
        p.setPen(_pen(_grey(250), 2.2))
        p.setBrush(QBrush(_grey(150)))
        p.drawEllipse(QPointF(0, 0), rx, ry)
        p.restore()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(ORANGE, 1.3))
    for cx, cy, rx, ry, deg in grains[:3]:
        p.save()
        p.translate(cx, cy)
        p.rotate(deg)
        p.drawEllipse(QPointF(0, 0), rx + 1.2, ry + 1.2)
        p.restore()


def _layers_curved(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(70))
    greys = (60, 185, 110, 160, 80)
    for i, g in enumerate(greys):
        y0 = -4 + i * 14
        path = QPainterPath(QPointF(0, y0))
        for x in range(0, 65, 4):
            path.lineTo(x, y0 + 8 * math.sin(x / 64 * math.pi))
        path.lineTo(64, 70)
        path.lineTo(0, 70)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(_grey(g)))
        p.drawPath(path)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(CYAN, 1.3))
    for i in range(1, 5):
        y0 = -4 + i * 14
        path = QPainterPath(QPointF(0, y0))
        for x in range(0, 65, 4):
            path.lineTo(x, y0 + 8 * math.sin(x / 64 * math.pi))
        p.drawPath(path)
    _arrow(p, (32, 18.5), (32, 31.5), GREEN)


def _nested_cell(p: QPainter) -> None:
    """One large cell with its dark membrane ring and a nucleus inside."""
    p.fillRect(QRectF(0, 0, 64, 64), _grey(175))
    p.setPen(_pen(_grey(45), 3.5))
    p.setBrush(QBrush(_grey(205)))
    p.drawEllipse(QPointF(32, 33), 25, 22)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(_grey(70)))
    p.drawEllipse(QPointF(28, 30), 10, 8)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(GREEN, 1.4))
    p.drawEllipse(QPointF(32, 33), 27, 24)
    p.setPen(_pen(MAGENTA, 1.4))
    p.drawEllipse(QPointF(28, 30), 11.5, 9.5)


def _particles_rim(p: QPainter) -> None:
    """Hollow particles: bright rims around dark centres, one outlined with its inner diameter."""
    p.fillRect(QRectF(0, 0, 64, 64), _grey(120))
    rings = [(18, 20, 10), (42, 16, 8), (36, 40, 12), (14, 48, 7), (54, 52, 6)]
    for cx, cy, r in rings:
        p.setPen(_pen(_grey(235), 3.2))
        p.setBrush(QBrush(_grey(70)))
        p.drawEllipse(QPointF(cx, cy), r, r)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(GREEN, 1.3))
    p.drawEllipse(QPointF(36, 40), 14, 14)
    p.setPen(_pen(CYAN, 1.2))
    p.drawEllipse(QPointF(36, 40), 10, 10)
    _arrow(p, (26.5, 40), (45.5, 40))


def _particles_spheres(p: QPainter) -> None:
    """Negative stain: packed round cages, light shells on dark stain over a light film; each outlined."""
    p.fillRect(QRectF(0, 0, 64, 64), _grey(215))
    cages = [(16, 17, 11), (38, 14, 10), (27, 36, 11), (50, 33, 10), (14, 52, 9), (40, 54, 9)]
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(_grey(80)))
    for cx, cy, r in cages:
        p.drawEllipse(QPointF(cx, cy), r + 3, r + 3)
    for cx, cy, r in cages:
        p.setPen(_pen(_grey(185), 2.6))
        p.setBrush(QBrush(_grey(110)))
        p.drawEllipse(QPointF(cx, cy), r - 1, r - 1)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(GREEN, 1.3))
    for cx, cy, r in cages[:4]:
        p.drawEllipse(QPointF(cx, cy), r + 0.5, r + 0.5)


def _other(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(90))
    _arrow(p, (12, 32), (52, 32))


BLUE, RED, YELLOW = QColor("#3b82f6"), QColor("#ef4444"), QColor("#facc15")
_CELLS = [(18, 20, 11), (44, 18, 10), (22, 46, 10), (47, 45, 11)]  # (x, y, cell radius) on a 64 x 64 field


def _dark(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), QColor(12, 14, 20))


def _blob(p: QPainter, x: float, y: float, r: float, fill: QColor, alpha: int = 255) -> None:
    c = QColor(fill)
    c.setAlpha(alpha)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(c))
    p.drawEllipse(QPointF(x, y), r, r)


def _ring(p: QPainter, x: float, y: float, r: float, c: QColor = GREEN, w: float = 1.4) -> None:
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(c, w))
    p.drawEllipse(QPointF(x, y), r, r)


def _fluo_nuclei(p: QPainter) -> None:
    _dark(p)
    for x, y, r in _CELLS + [(33, 32, 6)]:
        _blob(p, x, y, r * 0.55, BLUE)
        _ring(p, x, y, r * 0.55 + 1.5, YELLOW, 1.2)


def _fluo_cells(p: QPainter) -> None:
    _dark(p)
    for x, y, r in _CELLS:
        _blob(p, x, y, r, GREEN, 90)
        _blob(p, x, y, r * 0.45, BLUE)
        _ring(p, x, y, r, YELLOW, 1.2)


def _fluo_positivity(p: QPainter) -> None:
    _dark(p)
    for i, (x, y, r) in enumerate(_CELLS):
        on = i in (0, 3)
        _blob(p, x, y, r, MAGENTA if on else _grey(70), 200 if on else 160)
        _blob(p, x, y, r * 0.4, BLUE)
    p.setPen(_pen(QColor("white"), 2.0))
    p.drawLine(QPointF(55, 6), QPointF(55, 14))
    p.drawLine(QPointF(51, 10), QPointF(59, 10))


def _fluo_translocation(p: QPainter) -> None:
    _dark(p)
    _blob(p, 20, 32, 15, GREEN, 70)
    _blob(p, 20, 32, 6, GREEN)
    _ring(p, 20, 32, 6, BLUE, 1.2)
    _blob(p, 46, 32, 15, GREEN, 200)
    _blob(p, 46, 32, 6, BLUE, 200)
    _arrow(p, (28, 56), (40, 56))


def _fluo_spots(p: QPainter) -> None:
    _dark(p)
    dots = [(-4, -3), (3, -5), (5, 3), (-3, 5), (0, 1)]
    for x, y, r in _CELLS:
        _ring(p, x, y, r, _grey(110), 1.0)
        _blob(p, x, y, r * 0.4, BLUE, 140)
        for dx, dy in dots[: 2 + int(x + y) % 4]:
            _blob(p, x + dx * r / 7, y + dy * r / 7, 1.8, RED)


def _fluo_viability(p: QPainter) -> None:
    _dark(p)
    for i, (x, y, r) in enumerate(_CELLS):
        if i == 2:
            _blob(p, x, y, r * 0.5, RED)
        else:
            _blob(p, x, y, r * 0.85, GREEN, 210)
    _blob(p, 34, 31, 4, RED)


def _fluo_coloc(p: QPainter) -> None:
    _dark(p)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
    _blob(p, 25, 30, 15, RED, 220)
    _blob(p, 39, 34, 15, GREEN, 220)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    _arrow(p, (10, 56), (54, 56))


_DROPS = [(12, 32), (32, 32), (52, 32)]  # droplets in a horizontal channel, 9 px radius


def _channel(p: QPainter) -> None:
    p.fillRect(QRectF(0, 0, 64, 64), _grey(40))
    p.fillRect(QRectF(0, 20, 64, 24), _grey(105))
    p.setPen(_pen(_grey(160), 1.0))
    p.drawLine(QPointF(0, 20), QPointF(64, 20))
    p.drawLine(QPointF(0, 44), QPointF(64, 44))


def _drop(p: QPainter, x: float, y: float, fill: QColor | None = None, ring: QColor = RED) -> None:
    if fill is not None:
        _blob(p, x, y, 8.5, fill, 200)
    else:
        _blob(p, x, y, 8.5, _grey(150))
    _ring(p, x, y, 9.5, ring, 1.3)


def _droplet_size(p: QPainter) -> None:
    _channel(p)
    for x, y in _DROPS:
        _drop(p, x, y)
    _arrow(p, (23, 54), (41, 54))


def _cells_in(p: QPainter, x: float, y: float, n: int) -> None:
    for dx, dy in [(-3, -2), (3, 2), (2, -4)][:n]:
        _blob(p, x + dx, y + dy, 2.0, _grey(30))


def _droplet_cells(p: QPainter) -> None:
    _channel(p)
    for (x, y), n in zip(_DROPS, (0, 1, 2)):
        _drop(p, x, y)
        _cells_in(p, x, y, n)
    _ring(p, 32, 32, 4.5, YELLOW, 1.1)


def _droplet_fluo(p: QPainter) -> None:
    _channel(p)
    for (x, y), on in zip(_DROPS, (True, False, True)):
        _drop(p, x, y, GREEN if on else _grey(70), YELLOW if on else _grey(160))


def _droplet_fluo_cells(p: QPainter) -> None:
    _channel(p)
    for (x, y), on, n in zip(_DROPS, (True, False, True), (1, 0, 2)):
        _drop(p, x, y, GREEN if on else _grey(70), YELLOW if on else _grey(160))
        _cells_in(p, x, y, n)


_PAINTERS: dict[str, Callable[[QPainter], None]] = {
    "lines": _lines, "holes": _holes, "particles": _particles, "pores": _pores, "fibres": _fibres, "traces": _traces,
    "layers": _layers, "profile": _profile, "nested": _nested, "tip": _tip,
    "particles_edge": _particles_edge, "particles_rim": _particles_rim, "layers_curved": _layers_curved, "nested_cell": _nested_cell,
    "particles_spheres": _particles_spheres,
    "fluo_nuclei": _fluo_nuclei, "fluo_cells": _fluo_cells, "fluo_positivity": _fluo_positivity, "fluo_translocation": _fluo_translocation,
    "fluo_spots": _fluo_spots, "fluo_viability": _fluo_viability, "fluo_coloc": _fluo_coloc,
    "droplet_size": _droplet_size, "droplet_cells": _droplet_cells, "droplet_fluo": _droplet_fluo, "droplet_fluo_cells": _droplet_fluo_cells,
}  # fmt: skip


def paint(name: str, size: int = 64) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(0, 0, size, size), size * 0.14, size * 0.14)
    p.setClipPath(clip)
    p.scale(size / 64, size / 64)
    _PAINTERS.get(name, _other)(p)
    p.end()
    return pm


@lru_cache(maxsize=None)
def recipe_icon(name: str, recipe: str = "") -> QIcon:
    """The icon of a preset (or recipe) ``name``; a preset without its own uses its recipe's."""
    key = name if name in _PAINTERS or not recipe else recipe
    icon = QIcon()
    for size in (64, 128):
        icon.addPixmap(paint(key, size))
    return icon


__all__ = ["paint", "recipe_icon"]
