"""The 图层 panel on the left of the image windows: everything drawn on the image as a list of
named layers, each with an eye to show or hide it and, when picked, its own settings underneath
(colour, display range, gamma, opacity, drawing style).

``LayerDock(window)`` is a ``QDockWidget`` the window adds on the left; it folds away from its
title bar or 视图 → 图层 (``toggle_action``) and remembers that per window (config
``layers_open``; ``default_open`` until the person changes it). The window owns what a layer does: ``add(key, name, visible=..., on_visible=...,
swatch=..., controls=...)`` gives a row whose eye calls ``on_visible(bool)``; ``controls`` is a
widget shown under the list while that layer is picked.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtWidgets import (
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import _config_path, tr

EYE_ON, EYE_OFF = "◉", "○"  # the eye's accessible name; it shows an eye icon (struck through while hidden)


def _config() -> dict[str, Any]:
    from vexel.core.config import load_config

    return load_config()


def _remember(window_key: str, on: bool) -> None:
    from vexel.core.config import load_config, set_config

    layers = dict(load_config().get("layers_open") or {})
    layers[window_key] = bool(on)
    set_config("layers_open", layers)


class LayerRow(QFrame):
    """One layer: eye, colour swatch, name (and a short note under it)."""

    clicked = Signal(str)

    def __init__(self, key: str, name: str, *, visible: bool, on_visible: Callable[[bool], Any] | None, swatch: str | None, note: str,
                 indent: bool = False) -> None:  # fmt: skip
        super().__init__()
        self.key, self._on_visible = key, on_visible
        self.indent = indent  # a layer inside another (one segmentation run under 分割结果)
        self.setObjectName("layerRow")
        self.setProperty("picked", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        h = QHBoxLayout(self)
        h.setContentsMargins(24 if indent else 6, 4, 8, 4)
        h.setSpacing(6)
        self.eye = QToolButton()
        self.eye.setObjectName("layerEye")
        self.eye.setCheckable(True)
        self.eye.setChecked(visible)
        self.eye.setToolTip(tr("显示或隐藏这一层"))
        from vexel.ui.icons import icon

        self.eye.setIcon(icon("eye"))  # a button with an eye, not a bare glyph (the left panel's buttons read as buttons)
        self.eye.setIconSize(QSize(16, 16))
        self.eye.setFixedSize(26, 24)
        self.eye.setCursor(Qt.CursorShape.PointingHandCursor)
        self.eye.setVisible(on_visible is not None)  # a layer that is always there (the image) has no eye
        self.eye.toggled.connect(self._toggled)
        h.addWidget(self.eye)
        self.swatch = QLabel()
        self.swatch.setFixedSize(12, 12)
        h.addWidget(self.swatch)
        self.set_swatch(swatch)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.name = QLabel(name)
        self.name.setObjectName("layerName")
        self.name.setWordWrap(True)  # a longer (English) name wraps instead of being cut (UI6)
        text.addWidget(self.name)
        self.note = QLabel(note)
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        self.note.setVisible(bool(note))
        text.addWidget(self.note)
        h.addLayout(text, 1)
        self._eye_text()

    def _eye_text(self) -> None:
        self.eye.setAccessibleName(EYE_ON if self.eye.isChecked() else EYE_OFF)
        self.name.setEnabled(self.eye.isChecked() or self.eye.isHidden())

    def _toggled(self, on: bool) -> None:
        self._eye_text()
        if self._on_visible is not None:
            self._on_visible(bool(on))

    def set_visible(self, on: bool) -> None:
        """Show the state without calling back (the window changed it some other way)."""
        self.eye.blockSignals(True)
        self.eye.setChecked(bool(on))
        self.eye.blockSignals(False)
        self._eye_text()

    def set_swatch(self, colour: str | None) -> None:
        self.swatch.setVisible(bool(colour))
        if colour:
            self.swatch.setStyleSheet(f"background: {colour}; border-radius: 3px;")

    def set_note(self, note: str) -> None:
        self.note.setText(note)
        self.note.setVisible(bool(note))

    def set_picked(self, on: bool) -> None:
        self.setProperty("picked", bool(on))
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self.clicked.emit(self.key)
        super().mousePressEvent(event)


class LayerDock(QDockWidget):
    """The 图层 panel. ``window_key`` names the window in the config (``sem``, ``fluo``)."""

    WIDTH = 230  # the narrowest; every module opens at DEFAULT_WIDTH (UI6: the same in every window)
    DEFAULT_WIDTH = 260

    def __init__(self, window: Any, window_key: str, *, default_open: bool = True) -> None:
        super().__init__(tr("图层"), window)
        self.setObjectName("layerDock")
        self.window_key = window_key
        self.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea)
        body = QWidget()
        body.setObjectName("layerPanel")
        v = QVBoxLayout(body)
        v.setContentsMargins(8, 6, 8, 8)
        v.setSpacing(6)
        self.rows_box = QVBoxLayout()
        self.rows_box.setSpacing(2)
        self.rows_box.addStretch(1)  # rows keep their height and stack from the top
        rows = QWidget()
        rows.setLayout(self.rows_box)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(rows)
        v.addWidget(scroll, 3)
        self.props_title = QLabel("")
        self.props_title.setObjectName("layerPropsTitle")
        v.addWidget(self.props_title)
        self.props = QStackedWidget()
        self.empty = QLabel(tr("选中一层，在这里调整它的显示"))
        self.empty.setObjectName("muted")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.props.addWidget(self.empty)
        v.addWidget(self.props, 2)
        self.setWidget(body)
        self.setMinimumWidth(self.WIDTH)
        self.setMaximumWidth(self.WIDTH + 80)
        self.rows: dict[str, LayerRow] = {}
        self._controls: dict[str, QWidget] = {}
        self.picked: str | None = None
        self.toggle_action = self.toggleViewAction()
        self.toggle_action.setText(tr("图层面板"))
        self.toggle_action.setToolTip(tr("显示或收起左侧的图层列表"))
        self.setVisible(bool(_config().get("layers_open", {}).get(window_key, default_open)))
        self.visibilityChanged.connect(self._remember)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt: the width every module opens at, whatever its controls ask for
        return QSize(self.DEFAULT_WIDTH, super().sizeHint().height())

    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        """The first time it shows: DEFAULT_WIDTH in every module (a dock otherwise opens as wide as its
        widest control asks: the 荧光 channel controls, the SEM histogram); dragging it changes it after."""
        super().showEvent(event)
        win = self.parentWidget()
        if not getattr(self, "_sized", False) and isinstance(win, QMainWindow):
            self._sized = True
            win.resizeDocks([self], [self.DEFAULT_WIDTH], Qt.Orientation.Horizontal)
    def _remember(self, on: bool) -> None:
        if self.parent() is not None and self.parent().isVisible():  # not when the window itself closes
            _remember(self.window_key, on)

    def add(self, key: str, name: str, *, visible: bool = True, on_visible: Callable[[bool], Any] | None = None,
            swatch: str | None = None, controls: QWidget | None = None, note: str = "", under: str | None = None) -> LayerRow:  # fmt: skip
        """A layer at the bottom of the list (the list reads top to bottom: drawn last first), or,
        with ``under``, indented after that layer and the layers already under it."""
        if key in self.rows:
            self.remove(key)
        row = LayerRow(key, name, visible=visible, on_visible=on_visible, swatch=swatch, note=note, indent=under is not None)
        row.clicked.connect(self.pick)
        at = self.rows_box.count() - 1
        if under is not None and under in self.rows:
            at = self.rows_box.indexOf(self.rows[under]) + 1
            while at < self.rows_box.count() - 1:
                w = self.rows_box.itemAt(at).widget()
                if not (isinstance(w, LayerRow) and w.indent):
                    break
                at += 1
        self.rows_box.insertWidget(at, row)
        self.rows[key] = row
        if controls is not None:
            self.props.addWidget(controls)
            self._controls[key] = controls
        if self.picked is None:
            self.pick(key)
        return row

    def remove(self, key: str) -> None:
        row = self.rows.pop(key, None)
        if row is not None:
            row.setParent(None)
            row.deleteLater()
        ctl = self._controls.pop(key, None)
        if ctl is not None:
            self.props.removeWidget(ctl)
            ctl.setParent(None)
            ctl.deleteLater()
        if self.picked == key:
            self.picked = None
            self.pick(next(iter(self.rows), None))

    def clear(self, keep: tuple[str, ...] = ()) -> None:
        for key in [k for k in self.rows if k not in keep]:
            self.remove(key)

    def pick(self, key: str | None) -> None:
        self.picked = key if key in self.rows else None
        for k, row in self.rows.items():
            row.set_picked(k == self.picked)
        ctl = self._controls.get(self.picked) if self.picked else None
        self.props.setCurrentWidget(ctl if ctl is not None else self.empty)
        self.props_title.setText(self.rows[self.picked].name.text() if self.picked else "")

    def set_visible(self, key: str, on: bool) -> None:
        if key in self.rows:
            self.rows[key].set_visible(on)

    def is_visible(self, key: str) -> bool:
        return key in self.rows and self.rows[key].eye.isChecked()


# -- building blocks for a layer's settings ---------------------------------------------------------


def controls_box() -> tuple[QWidget, QVBoxLayout]:
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 2, 0, 0)
    v.setSpacing(6)
    return w, v


def slider_row(label: str, lo: int, hi: int, value: int, on_change: Callable[[int], Any], suffix: str = "%",
               scale: float = 1.0) -> tuple[QWidget, Any]:  # fmt: skip
    """``label`` over a slider with its value at the right (shown as ``value * scale`` + suffix)."""
    from qtpy.QtWidgets import QSlider

    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(2)
    v.addWidget(QLabel(label))
    h = QHBoxLayout()
    h.setSpacing(6)
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    shown = QLabel("")
    shown.setMinimumWidth(40)
    shown.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def show(x: int) -> None:
        shown.setText(f"{x * scale:g}{suffix}" if scale != 1.0 else f"{x}{suffix}")

    def changed(x: int) -> None:
        show(x)
        on_change(x)

    show(value)
    s.valueChanged.connect(changed)
    h.addWidget(s, 1)
    h.addWidget(shown)
    v.addLayout(h)
    s.shown = shown  # type: ignore[attr-defined]
    s.show_value = show  # type: ignore[attr-defined]
    return w, s
