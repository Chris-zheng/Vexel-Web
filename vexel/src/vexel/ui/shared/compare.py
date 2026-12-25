"""卷帘 (before / after curtain), the same in every module: the picture before processing left of a
yellow line, the processed picture right of it; the line is dragged on the image.

``CompareCurtain(view)`` draws on any ``ImageCanvas`` (SEM's ``ImageView``, the fluorescence
``FluoView``): the view gives it the "before" picture (``set_before``) and the window turns it on
and off (``set_split(0.5)`` / ``set_split(None)``). The view passes its mouse events through
``press`` / ``move`` / ``release`` first; they return True when the curtain took the event.

A huge picture (shown as pyramid tiles) gives its "before" as tiles too (``set_before_tiles``):
they are drawn under an item that clips them left of the line, and the view calls ``sync`` when it
is zoomed or scrolled so only what is on screen is drawn.

``compare_action(parent, on_toggle)`` makes the toolbar's 卷帘 switch (Shift+B is bound by each
window's shortcuts), so both modules show the same button with the same words.

UI only: imports no module pack.
"""

from __future__ import annotations

from typing import Any, Callable

from qtpy.QtCore import Qt
from qtpy.QtGui import QAction, QColor, QImage, QPen, QPixmap
from qtpy.QtWidgets import QGraphicsItem, QGraphicsRectItem

from vexel.i18n import tr

LINE_COLOUR = "#facc15"
GRAB_PX = 10  # how near the line (screen pixels) a press grabs it


class CompareCurtain:
    """The curtain on ``view``'s scene. ``z``: the before picture's z value (above the picture,
    under every drawing); the line sits just above it. ``on_moved(pos)`` runs while it is dragged."""

    def __init__(self, view: Any, *, z: float = -9.0, on_moved: Callable[[float], None] | None = None) -> None:
        self.view = view
        self.z = z
        self.on_moved = on_moved
        self.before: QImage | None = None
        self.split: float | None = None  # 0..1 of the width, or None: off
        self.height: int | None = None  # rows shown (SEM hides its data bar); None: all
        self._items: list[Any] = []
        self._dragging = False
        self.hidden = False  # SEM's \\ (the whole original for a moment) hides it
        self._tiles: Any = None  # PyramidViewportController of the before picture (huge pictures)
        self._clip: QGraphicsRectItem | None = None

    # -- what the view and window call -------------------------------------------------------------

    def set_before(self, img: QImage | None) -> None:
        self._drop_tiles()
        self.before = img
        self.redraw()

    def set_before_tiles(self, source: Any, render: Callable[[Any], QPixmap] | None) -> None:
        """The before picture as pyramid tiles (``source``, coloured by ``render``); None: nothing."""
        from vexel.ui.shared.pyramid_canvas import PyramidViewportController

        self._drop_tiles()
        self.before = None
        if source is not None:
            self._clip = QGraphicsRectItem()
            self._clip.setPen(QPen(Qt.PenStyle.NoPen))
            self._clip.setFlag(QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape, True)
            self._clip.setZValue(self.z)
            self.view.scene().addItem(self._clip)
            self._tiles = PyramidViewportController(self.view.scene(), source, render=render, parent=self._clip, z_value=0.0,
                                                    set_scene_rect=False)  # fmt: skip
        self.redraw()

    def _drop_tiles(self) -> None:
        if self._clip is not None and self._clip.scene() is self.view.scene():
            self.view.scene().removeItem(self._clip)
        self._clip, self._tiles = None, None

    def _size(self) -> tuple[int, int]:
        """(width, height) of the before picture; (0, 0): none."""
        if self._tiles is not None:
            h, w = self._tiles.source.base_shape
            return int(w), int(h)
        if self.before is not None:
            return self.before.width(), self.before.height()
        return 0, 0

    def draw_all(self, scale: float | None) -> None:
        """Export: every before tile left of the line at ``scale``; None: drop them (``sync`` redraws)."""
        if self._tiles is None or self._clip is None:
            return
        if scale is None:
            self._tiles.clear_cache()
        elif self.active():
            self._tiles.update_viewport(self._clip.rect(), scale)

    def sync(self) -> None:
        """Draw the before tiles that are on screen (the view was zoomed, scrolled or resized)."""
        if self._tiles is None or self._clip is None or not self.active() or self.hidden:
            return
        v = self.view
        rect = v.mapToScene(v.viewport().rect()).boundingRect().intersected(self._clip.rect())
        if rect.width() > 0 and rect.height() > 0:
            self._tiles.update_viewport(rect, float(v.transform().m11()))

    def set_split(self, split: float | None) -> None:
        self.split = None if split is None else min(max(float(split), 0.0), 1.0)
        self.redraw()

    def set_height(self, rows: int | None) -> None:
        self.height = rows
        self.redraw()

    def set_hidden(self, hidden: bool) -> None:
        self.hidden = bool(hidden)
        for it in self._items:
            it.setVisible(not self.hidden)
        if self._clip is not None:
            self._clip.setVisible(self.active() and not self.hidden)
            self.sync()

    def active(self) -> bool:
        return self.split is not None and (self.before is not None or self._tiles is not None)

    def forget(self) -> None:
        """The scene was cleared (a new image): the items are gone with it."""
        self._items = []
        self.before = None
        self.split = None
        self._clip, self._tiles = None, None

    def redraw(self) -> None:
        scene = self.view.scene()
        for it in self._items:
            if it.scene() is scene:
                scene.removeItem(it)
        self._items = []
        if not self.active():
            if self._clip is not None:
                self._clip.setVisible(False)
            return
        w, h0 = self._size()
        h = self.height or h0
        x = int(round(self.split * w))
        if self._clip is not None:
            self._clip.setRect(0, 0, x, h)
        elif x > 0:
            pic = scene.addPixmap(QPixmap.fromImage(self.before.copy(0, 0, x, h)))
            pic.setZValue(self.z)
            self._items.append(pic)
        pen = QPen(QColor(LINE_COLOUR), 2)
        pen.setCosmetic(True)
        line = scene.addLine(x, 0, x, h, pen)
        line.setZValue(self.z + 2)
        self._items.append(line)
        self.set_hidden(self.hidden)

    # -- mouse -------------------------------------------------------------------------------------

    def near(self, scene_x: float) -> bool:
        if not self.active():
            return False
        tol = GRAB_PX / max(self.view.transform().m11(), 1e-6)
        return abs(scene_x - self.split * max(self._size()[0], 1)) <= tol

    def press(self, event: Any) -> bool:
        if event.button() == Qt.MouseButton.LeftButton and self.near(self._scene_x(event)):
            self._dragging = True
            self.view.viewport().setCursor(Qt.CursorShape.SplitHCursor)
            return True
        return False

    def move(self, event: Any) -> bool:
        x = self._scene_x(event)
        if self._dragging and self.active():
            pos = min(max(x / max(self._size()[0], 1), 0.0), 1.0)
            self.set_split(pos)
            if self.on_moved is not None:
                self.on_moved(pos)
            return True
        if self.active() and not event.buttons():
            if self.near(x):
                self.view.viewport().setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.view.viewport().unsetCursor()
        return False

    def release(self, event: Any) -> bool:  # noqa: ARG002 - same signature as the others
        if self._dragging:
            self._dragging = False
            self.view.viewport().unsetCursor()
            return True
        return False

    def _scene_x(self, event: Any) -> float:
        return float(self.view.mapToScene(event.position().toPoint()).x())


def compare_action(parent: Any, on_toggle: Callable[..., Any]) -> QAction:
    """The toolbar's 卷帘 switch (checkable; ``on_toggle`` on a click), the same in every module."""
    from vexel.ui.icons import icon

    act = QAction(icon("split"), tr("左右对比卷帘"), parent)
    act.setIconText(tr("卷帘"))
    act.setToolTip(tr("左右对比卷帘：黄线左侧显示原图，右侧显示处理后的图；在每个步骤都可以开关，切换步骤时保持"))
    act.setCheckable(True)
    act.triggered.connect(on_toggle)
    return act


__all__ = ["CompareCurtain", "GRAB_PX", "LINE_COLOUR", "compare_action"]
