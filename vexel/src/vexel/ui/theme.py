"""The look of the desktop app: colour tokens for a light and a dark theme, the Fusion style with
a matching palette, and one stylesheet built from the tokens.

``apply(app)`` sets all three. Dark is the default (images read better on a dark surround);
``VEXEL_THEME=light|dark|system`` or 视图 → 外观 (config ``theme``) chooses another.
``colors()`` gives the tokens in use (for icons and painted widgets).

Design: quiet blue-grey surfaces with soft contrast, so the image is the brightest thing on
screen; one accent (blue) for the current choice and the main action; teal-blue section
headings; green only for "done" ticks, amber for "check this", red for errors; rounded corners,
thin borders instead of bevels.

Type: one family per platform (``FONTS``), tabular figures so numbers line up, three sizes:
12 px notes, 13 px text, 15 px section headings (bigger only for titles and key figures).
"""

from __future__ import annotations

import os
from typing import Any

LIGHT = {
    "bg": "#f3f5f8", "surface": "#ffffff", "surface2": "#f7f9fb", "hover": "#eef2f7",
    "border": "#e3e8ef", "border2": "#cdd5e0", "text": "#0f172a", "muted": "#56657a", "faint": "#94a3b8",
    "accent": "#2563eb", "accent_hover": "#1d4ed8", "accent_soft": "rgba(37, 99, 235, 0.10)", "accent_soft2": "rgba(37, 99, 235, 0.18)",
    "on_accent": "#ffffff", "good": "#16a34a", "good_soft": "rgba(22, 163, 74, 0.10)", "warn": "#d97706",
    "warn_soft": "rgba(245, 158, 11, 0.14)", "bad": "#dc2626", "canvas": "#e9edf2", "tooltip": "#1e293b", "tooltip_text": "#f8fafc",
    "heading": "#1d6a80",
}  # fmt: skip
DARK = {
    "bg": "#1f2329", "surface": "#262b33", "surface2": "#2c323b", "hover": "#343b46",
    "border": "#3a424d", "border2": "#4a5361", "text": "#e1e6ec", "muted": "#a3adba", "faint": "#7a8594",
    "accent": "#3b78c9", "accent_hover": "#4f8ad6", "accent_soft": "rgba(79, 138, 214, 0.18)", "accent_soft2": "rgba(79, 138, 214, 0.32)",
    "on_accent": "#ffffff", "good": "#4ac26b", "good_soft": "rgba(74, 194, 107, 0.14)", "warn": "#e0a43a",
    "warn_soft": "rgba(224, 164, 58, 0.16)", "bad": "#f07c7c", "canvas": "#14171b", "tooltip": "#e1e6ec", "tooltip_text": "#1f2329",
    "heading": "#7cc0d3",
}  # fmt: skip

_current: dict[str, str] = dict(LIGHT)


FONTS = {  # the interface font per platform, first one present wins (Chinese and Latin both covered)
    "darwin": [],  # Qt's default is already the system font with PingFang for Chinese; naming them shrinks ①②③
    "win32": ["Microsoft YaHei UI", "Segoe UI", "Microsoft YaHei"],
    "linux": ["Noto Sans CJK SC", "Noto Sans", "DejaVu Sans"],
}
THEMES = ("dark", "light", "system")


def choice() -> str:
    """``dark`` (default), ``light`` or ``system``: ``VEXEL_THEME``, else the saved choice."""
    want = os.environ.get("VEXEL_THEME", "").strip().lower()
    if want in THEMES:
        return want
    try:
        import json

        from vexel.i18n import _config_path

        saved = json.loads(_config_path().read_text(encoding="utf-8")).get("theme", "dark")
    except (OSError, ValueError):
        saved = "dark"
    return saved if saved in THEMES else "dark"


def set_choice(value: str) -> None:
    """Remember ``dark``, ``light`` or ``system`` (takes effect when Vexel starts again)."""
    import json

    from vexel.i18n import _config_path

    if value not in THEMES:
        raise ValueError(value)
    p = _config_path()
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    cfg["theme"] = value
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def is_dark(app: Any = None) -> bool:
    want = choice()
    if want in ("light", "dark"):
        return want == "dark"
    try:
        from qtpy.QtCore import Qt
        from qtpy.QtGui import QGuiApplication

        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except Exception:  # noqa: BLE001 - older Qt: light
        return False


def colors() -> dict[str, str]:
    return dict(_current)


def _glyph(name: str, colour: str) -> str:
    """The path of a small SVG "−", "+" or "chevron" (a ▾) in ``colour`` for the number boxes' buttons
    and the toolbar's split buttons (written once per colour into a cache folder; style sheets can only
    take pictures from files)."""
    import tempfile
    from pathlib import Path

    folder = Path(tempfile.gettempdir()) / "vexel-theme"
    path = folder / f"{name}_{colour.lstrip('#')}.svg"
    if not path.exists():
        bar = '<rect x="1" y="4.25" width="8" height="1.5" rx="0.75"/>'
        stem = '<rect x="4.25" y="1" width="1.5" height="8" rx="0.75"/>' if name == "plus" else ""
        if name == "chevron":
            bar, stem = '<path d="M2 3.5 L5 6.5 L8 3.5" fill="none" stroke="' + colour + '" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>', ""
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" fill="{colour}">{bar}{stem}</svg>', encoding="utf-8")
        except OSError:
            return ""
    return path.as_posix()


def _split_button_rules(c: dict[str, str]) -> str:
    """A toolbar button with a menu arrow beside it (标注 ▾): a thin divider and a ▾ (UI7)."""
    arrow = _glyph("chevron", c["muted"])
    if not arrow:
        return ""
    return f"""
QToolBar QToolButton[popupMode="1"] {{ padding-right: 22px; }}
QToolBar QToolButton::menu-button {{ border: none; border-left: 1px solid {c['border']}; width: 16px; margin: 4px 0; }}
QToolBar QToolButton::menu-button:hover {{ background: {c['hover']}; border-radius: 4px; }}
QToolBar QToolButton::menu-arrow {{ image: url("{arrow}"); width: 10px; height: 10px; }}
"""


def _spin_rules(c: dict[str, str]) -> str:
    """Number boxes: "−" on the left, "+" on the right, the value and its unit in between."""
    minus, plus = _glyph("minus", c["muted"]), _glyph("plus", c["muted"])
    minus_off, plus_off = _glyph("minus", c["faint"]), _glyph("plus", c["faint"])
    if not (minus and plus):
        return ""
    boxes = ("QSpinBox", "QDoubleSpinBox")
    sel = lambda part: ", ".join(f"{b}::{part}" for b in boxes)  # noqa: E731
    return f"""
{', '.join(boxes)} {{ padding-left: 24px; padding-right: 24px; qproperty-alignment: 'AlignCenter'; }}
{sel('down-button')} {{ subcontrol-origin: border; subcontrol-position: top left; position: absolute; left: 0px; top: 0px; bottom: 0px; width: 22px; border: none;
    border-right: 1px solid {c['border']}; border-top-left-radius: 7px; border-bottom-left-radius: 7px; }}
{sel('up-button')} {{ subcontrol-origin: border; subcontrol-position: top right; position: absolute; right: 0px; top: 0px; bottom: 0px; width: 22px; border: none;
    border-left: 1px solid {c['border']}; border-top-right-radius: 7px; border-bottom-right-radius: 7px; }}
{sel('down-button:hover')}, {sel('up-button:hover')} {{ background: {c['hover']}; }}
{sel('down-button:pressed')}, {sel('up-button:pressed')} {{ background: {c['accent_soft2']}; }}
{sel('down-arrow')} {{ image: url("{minus}"); width: 10px; height: 10px; }}
{sel('up-arrow')} {{ image: url("{plus}"); width: 10px; height: 10px; }}
{sel('down-arrow:disabled')}, {sel('down-arrow:off')} {{ image: url("{minus_off}"); }}
{sel('up-arrow:disabled')}, {sel('up-arrow:off')} {{ image: url("{plus_off}"); }}
"""


def stylesheet(c: dict[str, str] | None = None) -> str:
    c = c or _current
    return f"""
* {{ outline: 0; }}
QMainWindow, QDialog {{ background: {c['bg']}; }}
QWidget {{ color: {c['text']}; font-size: 13px; }}
QGraphicsView {{ background: {c['canvas']}; border: none; }}
QFrame#sidePanel {{ background: {c['surface']}; border: none; border-left: 1px solid {c['border']}; }}
QFrame#sidebar {{ background: transparent; border: none; }}
QMainWindow::separator {{ background: {c['border']}; width: 1px; height: 1px; }}
QMainWindow::separator:hover {{ background: {c['accent']}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QStatusBar {{ background: {c['surface']}; color: {c['muted']}; border-top: 1px solid {c['border']}; }}
QStatusBar QLabel {{ color: {c['muted']}; }}
QMenuBar {{ background: {c['surface']}; border-bottom: 1px solid {c['border']}; }}
QMenuBar::item {{ padding: 4px 10px; border-radius: 6px; background: transparent; }}
QMenuBar::item:selected {{ background: {c['hover']}; }}
QMenu {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {c['accent_soft2']}; color: {c['text']}; }}
QMenu::item:disabled {{ color: {c['faint']}; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 5px 8px; }}
QToolTip {{ background: {c['tooltip']}; color: {c['tooltip_text']}; border: none; border-radius: 6px; padding: 6px 8px; }}

/* qproperty-indent: 0 where a label has padding or a margin: Qt would indent its text by 4 px on the left only */
QLabel#heading {{ font-weight: 650; font-size: 15px; margin-top: 4px; color: {c['heading']}; qproperty-indent: 0; }}
QLabel#muted {{ color: {c['muted']}; font-size: 12px; }}
QLabel#fileName {{ font-weight: 600; }}
QLabel#title {{ font-size: 18px; font-weight: 650; }}
QLabel#emptyTitle {{ font-size: 20px; font-weight: 650; }}
QLabel#cardValue {{ font-size: 22px; font-weight: 650; }}
QFrame#card, QLabel#card {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px; }}
QLabel#card {{ padding: 8px 10px; qproperty-indent: 0; }}
QLabel[tone="good"] {{ color: {c['good']}; }}
QLabel[tone="warn"] {{ color: {c['warn']}; }}
QLabel[tone="bad"] {{ color: {c['bad']}; }}
QLabel[tone="accent"] {{ color: {c['accent']}; }}
QLabel[tone="muted"] {{ color: {c['muted']}; }}
QLabel#notes {{ background: {c['warn_soft']}; border-radius: 8px; padding: 8px 10px; qproperty-indent: 0; }}
QFrame#guide {{ background: {c['accent_soft']}; border: 1px solid {c['accent_soft2']}; border-radius: 12px; }}
QLabel#guideTitle {{ font-weight: 650; font-size: 15px; }}
QPushButton#guideClose {{ border: none; background: transparent; font-size: 16px; }}

QPushButton {{
    background: {c['surface']}; border: 1px solid {c['border2']}; border-radius: 8px; padding: 5px 12px; min-height: 18px;
}}
QPushButton:hover {{ background: {c['hover']}; border-color: {c['accent']}; }}
QPushButton:pressed {{ background: {c['accent_soft2']}; }}
QPushButton:checked {{ background: {c['accent_soft2']}; border-color: {c['accent']}; color: {c['accent']}; font-weight: 600; }}
QPushButton::menu-indicator {{ subcontrol-origin: padding; subcontrol-position: right center; right: 6px; }}
QPushButton#dotsButton::menu-indicator {{ image: none; width: 0px; }}
QPushButton#dotsButton {{ padding-left: 8px; padding-right: 8px; }}
QPushButton:disabled {{ color: {c['faint']}; background: {c['surface2']}; border-color: {c['border']}; }}
QPushButton#primary {{ background: {c['accent']}; color: {c['on_accent']}; border: 1px solid {c['accent']}; font-weight: 600; padding: 6px 16px; }}
QPushButton#primary:hover {{ background: {c['accent_hover']}; border-color: {c['accent_hover']}; }}
QPushButton#primary:disabled {{ background: {c['border2']}; border-color: {c['border2']}; color: {c['surface']}; }}
QPushButton#toggle {{ padding: 6px 10px; }}
QPushButton#disclosure, QPushButton#disclosure:checked, QPushButton#disclosure:pressed {{
    border: none; background: transparent; text-align: left; padding: 4px 2px; font-weight: 650; color: {c['text']};
}}
QPushButton#disclosure:hover {{ color: {c['accent']}; background: transparent; }}
QPushButton#toggle:checked {{ background: {c['accent']}; color: {c['on_accent']}; border-color: {c['accent']}; }}
QPushButton#toggle[current="true"] {{ border: 2px solid {c['text']}; }}
QFrame#prepDetail {{ background: {c['surface2']}; border: 1px solid {c['border']}; border-radius: 8px; }}
QLabel#prepDetailTitle {{ qproperty-indent: 0; }}

QToolButton {{ border: none; background: transparent; padding: 2px 0; font-weight: 600; }}
QToolBar {{ background: {c['surface']}; border: none; border-bottom: 1px solid {c['border']}; spacing: 2px; padding: 4px 8px; }}
QToolBar::separator {{ width: 1px; background: {c['border']}; margin: 6px 6px; }}
QToolBar QToolButton {{ border: 1px solid transparent; border-radius: 8px; padding: 5px 10px; margin: 1px; font-weight: 500; }}
QToolBar QToolButton:hover {{ background: {c['hover']}; }}
QToolBar QToolButton:pressed {{ background: {c['accent_soft2']}; }}
QToolBar QToolButton:checked, QToolBar QToolButton[active="true"] {{ background: {c['accent_soft2']}; color: {c['accent']}; font-weight: 600; }}
QToolBar QToolButton:disabled {{ color: {c['faint']}; background: transparent; }}
QToolBar QToolButton::menu-indicator {{ subcontrol-position: right center; right: 4px; }}

QFrame#stepRow {{ border-top: 1px solid {c['border']}; background: transparent; }}
QFrame#stepRow[open="true"] {{ background: {c['surface2']}; }}
QPushButton#step {{ border: none; background: transparent; text-align: left; padding: 6px 2px; font-size: 13px; font-weight: 600; color: {c['muted']}; }}
QPushButton#step:hover {{ color: {c['accent']}; }}
QPushButton#step:checked {{ color: {c['accent']}; }}
QPushButton#step[done="true"]:!checked {{ color: {c['good']}; }}
QPushButton#step[skipped="true"]:!checked {{ color: {c['faint']}; }}
QLabel#stepSummary {{ color: {c['muted']}; font-size: 12px; }}
QLabel#importStep {{ padding: 6px 2px; qproperty-indent: 0; }}
QPushButton#substep {{ border: 1px solid {c['border']}; border-radius: 8px; padding: 3px 8px; background: {c['surface2']}; color: {c['muted']}; font-size: 12px; }}
QPushButton#substep:checked {{ background: {c['accent_soft2']}; color: {c['accent']}; border-color: {c['accent']}; }}

QToolButton#recipeTile {{
    background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 10px; padding: 6px 2px 4px 2px; font-weight: 500; font-size: 12px;
}}
QToolButton#recipeTile:hover {{ border-color: {c['accent']}; background: {c['hover']}; }}
QToolButton#recipeTile:pressed {{ background: {c['accent_soft2']}; }}
QToolButton#recipeTile:checked {{ border: 2px solid {c['accent']}; background: {c['accent_soft']}; color: {c['accent']}; font-weight: 600; }}
QToolButton#recipeTile[recommended="true"] {{ border: 1px dashed {c['accent']}; }}
QToolButton#recipeTile[recommended="true"]:checked {{ border: 2px solid {c['accent']}; }}
QToolButton#overlayToggle {{
    background: rgba(15, 23, 42, 0.72); color: white; border: 1px solid rgba(255, 255, 255, 0.22); border-radius: 8px; padding: 4px 10px; font-weight: 600;
}}
QToolButton#overlayToggle:hover {{ background: rgba(37, 99, 235, 0.88); }}
QToolButton#overlayToggle:!checked {{ background: rgba(217, 119, 6, 0.88); }}
QToolButton#rowDelete {{ color: {c['faint']}; font-weight: 600; padding: 0 6px; border-radius: 5px; }}
QToolButton#rowDelete:hover {{ color: white; background: {c['bad']}; }}
QToolButton#infoButton {{ color: {c['faint']}; border: none; padding: 0 2px; font-size: 13px; font-weight: 400; }}
QToolButton#infoButton:hover, QToolButton#infoButton:focus {{ color: {c['accent']}; }}
QToolButton#sectionHead {{ font-weight: 650; font-size: 15px; padding: 4px 2px; color: {c['heading']}; }}
QToolButton#sectionHead:hover {{ color: {c['accent']}; }}
QToolButton#sectionBadge {{ background: {c['accent_soft']}; color: {c['accent']}; border-radius: 9px; padding: 1px 8px; font-size: 12px; font-weight: 600; }}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QKeySequenceEdit {{
    background: {c['surface']}; border: 1px solid {c['border2']}; border-radius: 7px; padding: 4px 8px; min-height: 18px;
    selection-background-color: {c['accent_soft2']}; selection-color: {c['text']};
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {c['faint']}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {c['accent']}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {c['faint']}; background: {c['surface2']}; border-color: {c['border']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 8px; padding: 4px;
    selection-background-color: {c['accent_soft2']}; selection-color: {c['text']}; }}
{_spin_rules(c)}
{_split_button_rules(c)}

QListWidget, QTableWidget, QTableView, QTreeView {{
    background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 10px; gridline-color: {c['border']};
    alternate-background-color: {c['surface2']}; selection-background-color: {c['accent_soft2']}; selection-color: {c['text']};
}}
QListWidget::item {{ padding: 4px 6px; border-radius: 6px; }}
QListWidget::item:selected {{ background: {c['accent_soft2']}; color: {c['text']}; }}
QHeaderView::section {{ background: {c['surface2']}; color: {c['muted']}; border: none; border-bottom: 1px solid {c['border']};
    padding: 5px 6px; font-weight: 600; font-size: 12px; }}
QTableCornerButton::section {{ background: {c['surface2']}; border: none; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {c['border2']}; border-radius: 4px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {c['faint']}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; height: 0; width: 0; }}

QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ padding: 6px 12px; border: none; border-bottom: 2px solid transparent; color: {c['muted']}; }}
QTabBar::tab:selected {{ color: {c['text']}; border-bottom-color: {c['accent']}; font-weight: 600; }}
QProgressBar {{ border: none; border-radius: 4px; background: {c['border']}; text-align: center; color: {c['text']}; min-height: 14px; }}
QProgressBar::chunk {{ border-radius: 4px; background: {c['accent']}; }}
QSlider::groove:horizontal {{ height: 4px; background: {c['border2']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; background: {c['accent']}; }}
QCheckBox {{ spacing: 7px; }}
QDockWidget#layerDock {{ color: {c['heading']}; font-weight: 650; }}
QDockWidget#layerDock::title {{ background: {c['surface']}; padding: 6px 10px; border-bottom: 1px solid {c['border']}; }}
QWidget#layerPanel {{ background: {c['surface']}; border: none; }}
QWidget#layerPanel QToolButton {{
    background: {c['surface2']}; border: 1px solid {c['border2']}; border-radius: 6px; padding: 3px 10px; font-weight: 500; min-height: 16px;
}}
QWidget#layerPanel QToolButton:hover {{ background: {c['hover']}; border-color: {c['accent']}; }}
QWidget#layerPanel QToolButton:pressed {{ background: {c['accent_soft2']}; }}
QWidget#layerPanel QToolButton:checked {{ background: {c['accent_soft2']}; border-color: {c['accent']}; color: {c['accent']}; }}
QWidget#layerPanel QToolButton:disabled {{ color: {c['faint']}; background: {c['surface']}; border-color: {c['border']}; }}
QFrame#layerRow {{ background: {c['surface2']}; border: 1px solid {c['border']}; border-radius: 7px; }}
QFrame#layerRow:hover {{ background: {c['hover']}; border-color: {c['border2']}; }}
QFrame#layerRow[picked="true"] {{ background: {c['accent_soft2']}; border-color: {c['accent']}; }}
QWidget#layerPanel QToolButton#layerEye {{ padding: 2px; min-height: 0; border-radius: 6px; }}
QWidget#layerPanel QToolButton#layerEye:checked {{ background: {c['accent_soft']}; border-color: {c['accent']}; }}
QWidget#layerPanel QToolButton#layerEye:!checked {{ background: transparent; border-color: {c['border2']}; }}
QWidget#layerPanel QToolButton#layerEye:hover {{ border-color: {c['accent']}; background: {c['hover']}; }}
QFrame#overlayControl {{ background: {c['surface']}; border: 1px solid {c['border2']}; border-radius: 8px; }}
QToolButton#overlayEye {{ border: 1px solid transparent; border-radius: 6px; padding: 2px 6px; font-weight: 600; color: {c['text']}; }}
QToolButton#overlayEye:hover {{ background: {c['hover']}; border-color: {c['accent']}; }}
QToolButton#overlayEye:pressed {{ background: {c['accent_soft2']}; }}
QToolButton#overlayEye:checked {{ color: {c['accent']}; }}
QToolButton#overlayEye:!checked {{ color: {c['warn']}; }}
QLabel#overlayValue {{ color: {c['muted']}; font-size: 12px; }}
QLabel#overlayValue:disabled {{ color: {c['faint']}; }}
QLabel#layerName:disabled {{ color: {c['faint']}; }}
QLabel#layerPropsTitle {{ color: {c['heading']}; font-weight: 650; padding-top: 4px; border-top: 1px solid {c['border']}; qproperty-indent: 0; }}
"""


def apply(app: Any, dark: bool | None = None) -> dict[str, str]:
    """Fusion style, a palette from the tokens and the stylesheet. Returns the tokens."""
    from qtpy.QtGui import QColor, QFont, QPalette

    global _current
    dark = is_dark(app) if dark is None else dark
    c = dict(DARK if dark else LIGHT)
    _current = c
    app.setStyle("Fusion")
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: c["bg"], QPalette.ColorRole.WindowText: c["text"], QPalette.ColorRole.Base: c["surface"],
        QPalette.ColorRole.AlternateBase: c["surface2"], QPalette.ColorRole.Text: c["text"], QPalette.ColorRole.Button: c["surface"],
        QPalette.ColorRole.ButtonText: c["text"], QPalette.ColorRole.Highlight: c["accent"], QPalette.ColorRole.HighlightedText: c["on_accent"],
        QPalette.ColorRole.ToolTipBase: c["tooltip"], QPalette.ColorRole.ToolTipText: c["tooltip_text"], QPalette.ColorRole.PlaceholderText: c["faint"],
        QPalette.ColorRole.Link: c["accent"], QPalette.ColorRole.Mid: c["border2"], QPalette.ColorRole.Midlight: c["border"],
        QPalette.ColorRole.Light: c["surface"], QPalette.ColorRole.Dark: c["border2"],
    }  # fmt: skip
    for role, value in roles.items():
        pal.setColor(role, QColor(value))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(c["faint"]))
    app.setPalette(pal)
    import sys

    f = app.font()
    plat = "darwin" if sys.platform == "darwin" else "win32" if sys.platform.startswith("win") else "linux"
    if FONTS[plat]:
        f.setFamilies(FONTS[plat] + list(f.families()))
    try:  # tabular figures: numbers in tables and results line up (Qt 6.7+)
        f.setFeature(QFont.Tag("tnum"), 1)
    except (AttributeError, TypeError, ValueError):
        pass
    f.setPixelSize(13)  # pixels, like the stylesheet: the same size on every platform and screen
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(f)
    app.setStyleSheet(stylesheet(c))
    qt_translations(app)
    return c


def qt_translations(app: Any) -> bool:
    """Qt's own texts (the standard Close, Cancel, OK, Yes and No buttons, file dialogs) in the
    interface language: Chinese from the translations that ship with Qt, English as built in.
    Installed once per application; returns whether a translation is installed."""
    from qtpy.QtCore import QLibraryInfo, QLocale, QTranslator

    from vexel.i18n import language

    if getattr(app, "_vexel_qt_translator", None) is not None:
        return True
    if language() != "zh":
        return False
    t = QTranslator(app)
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if not t.load(QLocale(QLocale.Language.Chinese, QLocale.Country.China), "qtbase", "_", folder):
        return False
    app.installTranslator(t)
    app._vexel_qt_translator = t  # keep it alive with the application
    return True


__all__ = ["DARK", "LIGHT", "apply", "apply_live", "colors", "is_dark", "on_change", "qt_translations", "set_tone", "stylesheet"]

_listeners: list[tuple[Any, Any]] = []  # (weak reference to the owner, callback) run after a live change of theme


def on_change(owner: Any, fn: Any) -> None:
    """Run ``fn()`` after 视图 → 外观 changes the theme, while ``owner`` (a widget) is alive. For what
    the stylesheet cannot reach: colours written into rich text or painted from saved values."""
    import weakref

    _listeners.append((weakref.ref(owner), fn))


def _notify() -> None:
    alive = []
    for ref, fn in _listeners:
        if ref() is None:
            continue
        try:
            fn()
        except RuntimeError:  # the Qt object is gone
            continue
        alive.append((ref, fn))
    _listeners[:] = alive


def set_tone(widget: Any, tone: str | None) -> None:
    """Colour a label by meaning (good, warn, bad, accent, muted) through the stylesheet, so it
    follows a change of theme. ``None`` takes the tone off."""
    if widget.property("tone") == tone:
        return
    widget.setProperty("tone", tone)
    st = widget.style()
    if st is not None:
        st.unpolish(widget)
        st.polish(widget)


def apply_live(value: str, app: Any = None) -> dict[str, str]:
    """Persist ``value`` ('dark', 'light', 'system') and immediately re-theme all live windows."""
    from qtpy.QtWidgets import QApplication

    set_choice(value)
    qapp = app or QApplication.instance()
    if qapp is None:
        return dict(DARK if value == "dark" else LIGHT)
    c = apply(qapp)
    for w in qapp.topLevelWidgets():
        st = w.style()
        if st is not None:
            st.unpolish(w)
            st.polish(w)
        w.update()
    _notify()
    return c


def add_appearance_menu(menu: Any, window: Any) -> Any:
    """视图 → 外观: 深色 (default), 浅色, 跟随系统; applies immediately without restarting."""
    from qtpy.QtGui import QActionGroup

    from vexel.i18n import tr

    sub = menu.addMenu(tr("外观"))
    group = QActionGroup(sub)
    now = choice()
    for key, label in (("dark", "深色"), ("light", "浅色"), ("system", "跟随系统")):
        act = sub.addAction(tr(label))
        act.setCheckable(True)
        act.setChecked(key == now)
        act.setData(key)
        group.addAction(act)

        def chosen(_on: bool = False, key: str = key) -> None:
            apply_live(key)
            if hasattr(window, "statusBar"):
                window.statusBar().showMessage(tr("已切换主题"), 4000)

        act.triggered.connect(chosen)
    sub.setToolTipsVisible(True)
    sub.menuAction().setToolTip(tr("即时切换深色或浅色外观"))
    return sub
