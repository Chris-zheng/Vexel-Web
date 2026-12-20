"""What the SEM and fluorescence image views share on top of the picture (U5).

- a scale bar in the bottom-left corner of the view: a round length (1, 2 or 5 × 10^k) about
  100 screen pixels long, from the image's pixel size and the current zoom; it follows zooming;
- a 回到原始视图 button in the bottom-right corner, shown only once the view was zoomed or moved
  away from the whole picture; a click (or Ctrl+0) fits the picture again.

``ViewExtras(view)`` installs both on a ``QGraphicsView`` whose scene unit is one image pixel. The
view calls ``extras.paint(painter)`` from ``drawForeground`` and ``extras.changed()`` whenever
its transform changes (zoom, fit, resize).
"""

from __future__ import annotations

import math
from typing import Any

from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QFont, QPainter, QPen
from qtpy.QtWidgets import QToolButton

from vexel.i18n import tr

STEPS = (1.0, 2.0, 5.0)


def nice_length(metres_per_screen_px: float, target_px: float = 100.0) -> float:
    """The round length (1, 2 or 5 × 10^k metres) whose bar is closest to ``target_px`` long
    without being more than twice as long."""
    want = metres_per_screen_px * target_px
    if not (want > 0 and math.isfinite(want)):
        return 0.0
    k = math.floor(math.log10(want))
    best = min((s * 10.0**e for e in (k - 1, k, k + 1) for s in STEPS), key=lambda v: abs(math.log(v / want)))
    return best


def length_text(metres: float) -> str:
    for unit, f in (("mm", 1e-3), ("µm", 1e-6), ("nm", 1e-9), ("pm", 1e-12)):
        if metres >= f * 0.999:
            v = metres / f
            return f"{v:.0f} {unit}" if v >= 1 else f"{v:g} {unit}"
    return f"{metres:g} m"


class ViewExtras:
    def __init__(self, view: Any) -> None:
        self.view = view
        self.pixel_m: float | None = None  # metres per image pixel; None: no scale bar
        try:
            self.show_scale_bar = scale_bar_on()
        except Exception:  # noqa: BLE001 - no config yet
            self.show_scale_bar = True
        self.fit_btn = QToolButton(view)
        self.fit_btn.setObjectName("fitView")
        self.fit_btn.setText(tr("⤢ 回到原始视图"))
        self.fit_btn.setToolTip(tr("显示整张图（Ctrl+0；双击图像也可以）"))
        self.fit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fit_btn.setStyleSheet(  # on the picture: the same dark chip in both themes, like the scale bar
            "#fitView { background: rgba(15, 23, 42, 200); color: #f8fafc; border: 1px solid rgba(248, 250, 252, 60);"
            " border-radius: 6px; padding: 4px 10px; }"
            "#fitView:hover { background: rgba(37, 99, 235, 220); }"
        )
        self.fit_btn.clicked.connect(self._fit)
        self.fit_btn.hide()
        self._fit_scale: float | None = None  # the zoom right after the last fit

    def _fit(self) -> None:
        self.view.fit()

    def fitted(self) -> None:
        """The view was just fitted to the picture."""
        self._fit_scale = self.view.transform().m11()
        self.changed()

    def set_pixel_size(self, metres: float | None) -> None:
        self.pixel_m = float(metres) if metres and metres > 0 else None
        self.view.viewport().update()

    def set_scale_bar_visible(self, on: bool) -> None:
        self.show_scale_bar = bool(on)
        self.view.viewport().update()

    def away_from_fit(self) -> bool:
        """Zoomed or scrolled away from the whole picture."""
        v = self.view
        if self._fit_scale is None or v.scene() is None or v.scene().sceneRect().isEmpty():
            return False
        if abs(v.transform().m11() - self._fit_scale) > 1e-3 * max(self._fit_scale, 1e-9):
            return True
        shown = v.mapToScene(v.viewport().rect()).boundingRect()
        return not shown.contains(v.scene().sceneRect().adjusted(1, 1, -1, -1))

    def changed(self) -> None:
        away = self.away_from_fit()
        if away != self.fit_btn.isVisible():
            self.fit_btn.setVisible(away)
        if away:
            self.fit_btn.ensurePolished()
            self.fit_btn.resize(self.fit_btn.sizeHint())
            vp = self.view.viewport().geometry()
            self.fit_btn.move(vp.right() - self.fit_btn.width() - 10, vp.bottom() - self.fit_btn.height() - 10)
            self.fit_btn.raise_()
        self.view.viewport().update()

    def bar(self) -> tuple[float, float] | None:
        """(length in metres, length in screen pixels) of the scale bar now, or None."""
        if not self.show_scale_bar or self.pixel_m is None:
            return None
        zoom = self.view.transform().m11()
        if zoom <= 0:
            return None
        per_screen_px = self.pixel_m / zoom
        length = nice_length(per_screen_px)
        if length <= 0:
            return None
        return length, length / per_screen_px

    def paint(self, painter: QPainter) -> None:
        b = self.bar()
        if b is None:
            return
        length, px = b
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        f = QFont(painter.font())
        f.setPixelSize(12)
        painter.setFont(f)
        text = length_text(length)
        tw = painter.fontMetrics().horizontalAdvance(text)
        vp = self.view.viewport().rect()
        x0, y0 = vp.left() + 14, vp.bottom() - 14
        w = max(px, tw) + 16
        box = QRectF(x0 - 8, y0 - 30, w, 38)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 23, 42, 170))
        painter.drawRoundedRect(box, 6, 6)
        pen = QPen(QColor("#f8fafc"), 3)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(x0, y0 - 4), QPointF(x0 + px, y0 - 4))
        painter.setPen(QColor("#f8fafc"))
        painter.drawText(QRectF(x0, y0 - 28, max(px, tw), 18), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


def scale_bar_on() -> bool:
    """视图 → 显示比例尺 as last chosen (on by default)."""
    from vexel.ui.sem_window import _config

    return bool(_config().get("view_scale_bar", True))


def add_scale_bar_action(menu: Any, window: Any, views: Any) -> Any:
    """视图 → 显示比例尺 (on by default, remembered): the scale bar on ``views()`` (a callable, so
    the menu can be built before the views; a new view reads ``scale_bar_on()``)."""
    from qtpy.QtGui import QAction

    from vexel.ui.sem_window import _set_config

    act = QAction(tr("显示比例尺"), window)
    act.setCheckable(True)
    act.setToolTip(tr("在图像左下角显示比例尺（需要像素尺寸），随缩放变化"))
    act.setChecked(scale_bar_on())

    def toggled(value: bool) -> None:
        _set_config("view_scale_bar", bool(value))
        for v in views():
            v.extras.set_scale_bar_visible(value)

    act.toggled.connect(toggled)
    menu.addAction(act)
    return act


__all__ = ["ViewExtras", "add_scale_bar_action", "length_text", "nice_length", "scale_bar_on"]
