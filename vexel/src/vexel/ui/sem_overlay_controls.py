"""Modular overlay & display preference helpers extracted from SemWindow.

Keeps overlay style, outline opacity, independent mask fill opacity (default 60%),
and canvas layer-menu slider synchronization in one focused module backed by
``shared/ui_contract/visual_tokens.json``.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QHBoxLayout, QLabel, QSlider, QWidget, QWidgetAction

from vexel.i18n import tr
from vexel.ui.visual_tokens import (
    DEFAULT_MASK_FILL_OPACITY,
    DEFAULT_OVERLAY_OPACITY,
    DEFAULT_OVERLAY_STYLE,
)


def build_fill_opacity_menu_action(parent: Any, initial_opacity: float, on_change: Any) -> tuple[QWidgetAction, QSlider, QLabel]:
    """Build a compact horizontal slider action for QMenu to adjust mask fill opacity (0–95%)."""
    container = QWidget(parent)
    row = QHBoxLayout(container)
    row.setContentsMargins(10, 6, 10, 6)
    row.setSpacing(8)
    title = QLabel(tr("填充透明度"))
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 95)
    slider.setMinimumWidth(110)
    pct = max(0, min(95, int(round(float(initial_opacity) * 100))))
    slider.setValue(pct)
    val_lbl = QLabel(f"{pct}%")
    val_lbl.setMinimumWidth(34)

    def _changed(val: int) -> None:
        val_lbl.setText(f"{val}%")
        on_change(round(val / 100.0, 2))

    slider.valueChanged.connect(_changed)
    row.addWidget(title)
    row.addWidget(slider, 1)
    row.addWidget(val_lbl)
    act = QWidgetAction(parent)
    act.setDefaultWidget(container)
    return act, slider, val_lbl


def apply_display_prefs(view: Any, prefs: dict[str, Any]) -> None:
    """Apply overlay opacity, independent mask fill opacity, and style from prefs to ImageView."""
    view.set_overlay_opacity(float(prefs.get("overlay_opacity", DEFAULT_OVERLAY_OPACITY)))
    if hasattr(view, "set_fill_opacity"):
        view.set_fill_opacity(float(prefs.get("mask_fill_opacity", DEFAULT_MASK_FILL_OPACITY)))
    view.set_auto_style(str(prefs.get("overlay_style", DEFAULT_OVERLAY_STYLE)))


__all__ = ["apply_display_prefs", "build_fill_opacity_menu_action"]
