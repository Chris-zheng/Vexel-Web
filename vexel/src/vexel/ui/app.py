"""Desktop entry point: ``vexel gui`` or ``vexel-gui``."""

from __future__ import annotations

import sys

STYLE = """
QFrame#sidebar { border-right: 1px solid rgba(128, 128, 128, 0.28); }
QLabel#heading { font-weight: 600; font-size: 13px; margin-top: 2px; }
QLabel#muted { color: #8a8f98; font-size: 12px; }
QLabel#fileName { font-weight: 600; }
QLabel#title { font-size: 18px; font-weight: 600; }
QLabel#emptyTitle { font-size: 20px; font-weight: 600; }
QLabel#cardValue { font-size: 22px; font-weight: 600; }
QFrame#card { border: 1px solid rgba(128, 128, 128, 0.35); border-radius: 8px; }
QToolButton { border: none; background: transparent; padding: 2px 0; font-weight: 600; }
QToolBar QToolButton {
    border: 1px solid transparent; border-radius: 6px; padding: 4px 10px; margin: 2px 1px; font-weight: 500;
}
QToolBar QToolButton:hover { background: rgba(128, 128, 128, 0.16); border-color: rgba(128, 128, 128, 0.30); }
QToolBar QToolButton:pressed { background: rgba(37, 99, 235, 0.30); border-color: #2563eb; }
QToolBar QToolButton:checked { background: #2563eb; color: white; border-color: #1d4ed8; font-weight: 600; }
QToolBar QToolButton:checked:hover { background: #1d4ed8; }
QToolBar QToolButton[active="true"] { background: #2563eb; color: white; border-color: #1d4ed8; font-weight: 600; }
QToolBar QToolButton:disabled { color: palette(mid); background: transparent; border-color: transparent; }
QToolBar QToolButton::menu-indicator { subcontrol-position: right center; right: 4px; }
QPushButton#toggle {
    border: 1px solid rgba(128, 128, 128, 0.45); border-radius: 6px; padding: 5px 10px; background: palette(button);
}
QPushButton#toggle:hover { border-color: #2563eb; }
QPushButton#toggle:pressed { background: rgba(37, 99, 235, 0.30); }
QPushButton#toggle:checked { background: #2563eb; color: white; border-color: #1d4ed8; font-weight: 600; }
QPushButton#toggle:disabled { color: palette(mid); }
QPushButton#step {
    border: 1px solid rgba(128, 128, 128, 0.35); border-radius: 12px; padding: 3px 8px; background: transparent; font-size: 12px;
}
QPushButton#step:hover { border-color: #2563eb; }
QPushButton#step:checked { background: #2563eb; color: white; border-color: #1d4ed8; font-weight: 600; }
QPushButton#step[done="true"]:!checked { color: #16a34a; border-color: #16a34a; }
QToolButton#recipeTile {
    border: 1px solid rgba(128, 128, 128, 0.35); border-radius: 8px; padding: 4px 1px 3px 1px; font-weight: 500; font-size: 11px;
}
QToolButton#recipeTile:hover { border-color: #2563eb; background: rgba(37, 99, 235, 0.08); }
QToolButton#recipeTile:pressed { background: rgba(37, 99, 235, 0.25); }
QToolButton#recipeTile:checked { border: 2px solid #2563eb; background: rgba(37, 99, 235, 0.16); font-weight: 600; }
QToolButton#overlayToggle {
    background: rgba(17, 24, 39, 0.72); color: white; border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 6px; padding: 4px 9px; font-weight: 600;
}
QToolButton#overlayToggle:hover { background: rgba(37, 99, 235, 0.85); }
QToolButton#overlayToggle:!checked { background: rgba(217, 119, 6, 0.85); }
QToolButton#rowDelete { color: #9ca3af; font-weight: 600; padding: 0 6px; border-radius: 4px; }
QToolButton#rowDelete:hover { color: white; background: #dc2626; }
QLabel#card { border: 1px solid rgba(128, 128, 128, 0.35); border-radius: 8px; }
QLabel#notes { background: rgba(245, 158, 11, 0.16); border-radius: 6px; padding: 8px 10px; }
QPushButton#primary {
    background: #2563eb; color: white; border: none; border-radius: 6px;
    padding: 7px 16px; font-weight: 600;
}
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:disabled { background: palette(mid); color: palette(window); }
QFrame#guide { background: rgba(37, 99, 235, 0.10); border: 1px solid rgba(37, 99, 235, 0.35); border-radius: 8px; }
QLabel#guideTitle { font-weight: 600; font-size: 14px; }
QPushButton#guideClose { border: none; background: transparent; font-size: 16px; }
QProgressBar { border: none; border-radius: 3px; background: palette(mid); }
QProgressBar::chunk { border-radius: 3px; background: #2563eb; }
"""


def app_icon():
    """The Vexel icon (window title bars, the Dock and the taskbar); see ``scripts/make_icon.py``."""
    from pathlib import Path

    from qtpy.QtGui import QIcon

    return QIcon(str(Path(__file__).with_name("assets") / "vexel.png"))


def main(argv: list[str] | None = None) -> int:
    """``vexel gui [file] [--module ID] [--preview]``: the module named, else the one the file belongs
    to, else the module launcher (see :mod:`vexel.ui.launcher`)."""
    import argparse

    from qtpy.QtWidgets import QApplication

    from vexel.ui.launcher import start

    parser = argparse.ArgumentParser(prog="vexel-gui")
    parser.add_argument("input", nargs="?")
    parser.add_argument("--module", help="open this module directly (see `vexel modules`)")
    parser.add_argument("--preview", action="store_true", help="also open modules still in preview (SEM); same as VEXEL_PREVIEW=1")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.preview:
        import os

        os.environ["VEXEL_PREVIEW"] = "1"
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Vexel")
    app.setOrganizationName("Vexel")
    app.setStyleSheet(STYLE)
    app.setWindowIcon(app_icon())
    if sys.platform == "win32":  # the taskbar groups by this id; without it Windows shows Python's icon
        import ctypes

        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Vexel.Desktop")
        except (AttributeError, OSError):
            pass
    from vexel.ui.crash import install

    install()  # an uncaught error is logged and shown, not silent (0.8 phase 2)
    start(args.input, args.module)
    return int(app.exec())


if __name__ == "__main__":
    sys.exit(main())
