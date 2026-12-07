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


def release_freed_memory() -> None:
    """On macOS, start once more with the allocator's cache of freed large blocks turned off.

    macOS keeps freed large blocks (every full-size image array is one) for reuse and counts them
    as the app's memory. A 50 MP SEM image run through every measurement then holds 4-6 GB that
    is free, and the peak reaches 6.5 GB; without the cache it is 3.9 GB and the window rests at
    about 1.5 GB, for 5-10 % more time (measured 2026-12-07, docs/verification_0.8_phase0-2.md
    2.4). The allocator reads ``MallocLargeCache`` only when the process starts, hence the
    restart. Not inside tests or a running Qt application; ``VEXEL_KEEP_MALLOC_CACHE=1`` keeps it."""
    import os

    if sys.platform != "darwin" or "MallocLargeCache" in os.environ or os.environ.get("VEXEL_KEEP_MALLOC_CACHE"):
        return
    if "pytest" in sys.modules:
        return
    from qtpy.QtWidgets import QApplication

    if QApplication.instance() is not None:
        return
    os.environ["MallocLargeCache"] = "0"
    try:
        os.execv(sys.executable, list(sys.orig_argv))
    except OSError:  # could not restart: run on with the cache
        pass


def main(argv: list[str] | None = None) -> int:
    """``vexel gui [file] [--module ID] [--preview]``: the module named, else the one the file belongs
    to, else the module launcher (see :mod:`vexel.ui.launcher`)."""
    import argparse

    release_freed_memory()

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
