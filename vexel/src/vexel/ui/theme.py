"""The look of the desktop app: colour tokens for a light and a dark theme, the Fusion style with
a matching palette, and one stylesheet built from the tokens.

``apply(app)`` sets all three; it follows the system's light or dark setting (Qt 6.5+), or
``VEXEL_THEME=light|dark``. ``colors()`` gives the tokens in use (for icons and painted widgets).

Design: quiet surfaces (white cards on a light grey window; layered greys in dark), one accent
(blue) for the current choice and the main action, green for done, amber for "check this",
red for errors; rounded corners, generous padding, thin borders instead of bevels.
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
}  # fmt: skip
DARK = {
    "bg": "#0e1217", "surface": "#161b22", "surface2": "#1c232c", "hover": "#222b36",
    "border": "#27303b", "border2": "#364252", "text": "#e6ebf1", "muted": "#94a3b8", "faint": "#64748b",
    "accent": "#3b82f6", "accent_hover": "#60a5fa", "accent_soft": "rgba(59, 130, 246, 0.16)", "accent_soft2": "rgba(59, 130, 246, 0.28)",
    "on_accent": "#ffffff", "good": "#22c55e", "good_soft": "rgba(34, 197, 94, 0.14)", "warn": "#f59e0b",
    "warn_soft": "rgba(245, 158, 11, 0.18)", "bad": "#f87171", "canvas": "#0b0e12", "tooltip": "#e6ebf1", "tooltip_text": "#0f172a",
}  # fmt: skip

_current: dict[str, str] = dict(LIGHT)


def is_dark(app: Any = None) -> bool:
    want = os.environ.get("VEXEL_THEME", "").strip().lower()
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


def stylesheet(c: dict[str, str] | None = None) -> str:
    c = c or _current
    return f"""
* {{ outline: 0; }}
QMainWindow, QDialog {{ background: {c['bg']}; }}
QWidget {{ color: {c['text']}; font-size: 13px; }}
QGraphicsView {{ background: {c['canvas']}; border: none; }}
QFrame#sidebar {{ background: {c['surface']}; border-left: 1px solid {c['border']}; }}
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

QLabel#heading {{ font-weight: 650; font-size: 14px; margin-top: 4px; }}
QLabel#muted {{ color: {c['muted']}; font-size: 12px; }}
QLabel#fileName {{ font-weight: 600; }}
QLabel#title {{ font-size: 18px; font-weight: 650; }}
QLabel#emptyTitle {{ font-size: 20px; font-weight: 650; }}
QLabel#cardValue {{ font-size: 22px; font-weight: 650; }}
QFrame#card, QLabel#card {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px; }}
QLabel#card {{ padding: 8px 10px; }}
QLabel#notes {{ background: {c['warn_soft']}; border-radius: 8px; padding: 8px 10px; }}
QFrame#guide {{ background: {c['accent_soft']}; border: 1px solid {c['accent_soft2']}; border-radius: 12px; }}
QLabel#guideTitle {{ font-weight: 650; font-size: 14px; }}
QPushButton#guideClose {{ border: none; background: transparent; font-size: 16px; }}

QPushButton {{
    background: {c['surface']}; border: 1px solid {c['border2']}; border-radius: 8px; padding: 5px 12px; min-height: 18px;
}}
QPushButton:hover {{ background: {c['hover']}; border-color: {c['accent']}; }}
QPushButton:pressed {{ background: {c['accent_soft2']}; }}
QPushButton:checked {{ background: {c['accent_soft2']}; border-color: {c['accent']}; color: {c['accent']}; font-weight: 600; }}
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

QToolButton {{ border: none; background: transparent; padding: 2px 0; font-weight: 600; }}
QToolBar {{ background: {c['surface']}; border: none; border-bottom: 1px solid {c['border']}; spacing: 2px; padding: 4px 8px; }}
QToolBar::separator {{ width: 1px; background: {c['border']}; margin: 6px 6px; }}
QToolBar QToolButton {{ border: 1px solid transparent; border-radius: 8px; padding: 5px 10px; margin: 1px; font-weight: 500; }}
QToolBar QToolButton:hover {{ background: {c['hover']}; }}
QToolBar QToolButton:pressed {{ background: {c['accent_soft2']}; }}
QToolBar QToolButton:checked, QToolBar QToolButton[active="true"] {{ background: {c['accent_soft2']}; color: {c['accent']}; font-weight: 600; }}
QToolBar QToolButton:disabled {{ color: {c['faint']}; background: transparent; }}
QToolBar QToolButton::menu-indicator {{ subcontrol-position: right center; right: 4px; }}

QPushButton#step {{ border: 1px solid {c['border2']}; border-radius: 13px; padding: 3px 7px; background: {c['surface']}; font-size: 12px; min-height: 16px; }}
QPushButton#step:hover {{ border-color: {c['accent']}; background: {c['hover']}; }}
QPushButton#step:checked {{ background: {c['accent']}; color: {c['on_accent']}; border-color: {c['accent']}; font-weight: 600; }}
QPushButton#step[done="true"]:!checked {{ color: {c['good']}; border-color: {c['good']}; background: {c['good_soft']}; }}
QPushButton#step[skipped="true"]:!checked {{ color: {c['faint']}; border-style: dashed; }}
QPushButton#substep {{ border: 1px solid {c['border']}; border-radius: 8px; padding: 3px 8px; background: {c['surface2']}; color: {c['muted']}; font-size: 12px; }}
QPushButton#substep:checked {{ background: {c['accent_soft2']}; color: {c['accent']}; border-color: {c['accent']}; }}

QToolButton#recipeTile {{
    background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 10px; padding: 6px 2px 4px 2px; font-weight: 500; font-size: 11px;
}}
QToolButton#recipeTile:hover {{ border-color: {c['accent']}; background: {c['hover']}; }}
QToolButton#recipeTile:pressed {{ background: {c['accent_soft2']}; }}
QToolButton#recipeTile:checked {{ border: 2px solid {c['accent']}; background: {c['accent_soft']}; color: {c['accent']}; font-weight: 600; }}
QToolButton#recipeTile[recommended="true"] {{ border: 2px solid {c['good']}; background: {c['good_soft']}; }}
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
QToolButton#sectionHead {{ font-weight: 650; font-size: 13px; padding: 4px 2px; color: {c['text']}; }}
QToolButton#sectionHead:hover {{ color: {c['accent']}; }}
QToolButton#sectionBadge {{ background: {c['accent_soft']}; color: {c['accent']}; border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600; }}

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
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ border: none; width: 16px; }}

QListWidget, QTableWidget, QTableView, QTreeView {{
    background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 10px; gridline-color: {c['border']};
    alternate-background-color: {c['surface2']}; selection-background-color: {c['accent_soft2']}; selection-color: {c['text']};
}}
QListWidget::item {{ padding: 4px 6px; border-radius: 6px; }}
QListWidget::item:selected {{ background: {c['accent_soft2']}; color: {c['text']}; }}
QHeaderView::section {{ background: {c['surface2']}; color: {c['muted']}; border: none; border-bottom: 1px solid {c['border']};
    padding: 5px 6px; font-weight: 600; font-size: 11px; }}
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
    f = app.font()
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


__all__ = ["DARK", "LIGHT", "apply", "colors", "is_dark", "qt_translations", "stylesheet"]
