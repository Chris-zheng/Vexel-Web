"""Desktop entry point: ``vexel gui`` or ``vexel-gui``."""

from __future__ import annotations

import sys

from vexel.ui.theme import LIGHT, stylesheet

STYLE = stylesheet(LIGHT)  # the light theme's stylesheet; ``theme.apply`` picks light or dark and sets the style and palette too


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
    from vexel.ui.theme import apply as apply_theme

    apply_theme(app)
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
