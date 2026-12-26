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


def macos_app_name(name: str = "Vexel") -> None:
    """On macOS, show ``name`` instead of "python3" / "Python 3.12" in the menu bar's application
    menu, the Dock and the app switcher when Vexel runs from Python (an installed app has its own
    Info.plist). Call it right after ``QApplication(...)``: the process must already be registered
    with LaunchServices. Two steps, both in memory only:

    - the name LaunchServices shows for this process (``_LSSetApplicationInformationItem`` with
      ``_kLSDisplayNameKey``, the private call Chromium uses for the same purpose); this is what the
      menu bar and the Dock read for a Python without an app bundle (uv's Python);
    - ``CFBundleName`` of the main bundle, for a framework Python whose bundle is Python.app.

    No PyObjC: plain calls through ctypes. Does nothing elsewhere or when a call is missing."""
    if sys.platform != "darwin":
        return
    import ctypes

    c_void_p, c_char_p = ctypes.c_void_p, ctypes.c_char_p
    try:
        cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cf.CFStringCreateWithCString.restype = c_void_p
        cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, ctypes.c_uint32]
        utf8 = 0x08000100  # kCFStringEncodingUTF8
        value = cf.CFStringCreateWithCString(None, name.encode(), utf8)
        cs = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreServices.framework/CoreServices")
        cs._LSGetCurrentApplicationASN.restype = c_void_p
        cs._LSSetApplicationInformationItem.restype = ctypes.c_int32
        cs._LSSetApplicationInformationItem.argtypes = [ctypes.c_int, c_void_p, c_void_p, c_void_p, c_void_p]
        asn = cs._LSGetCurrentApplicationASN()
        if asn:
            key = c_void_p.in_dll(cs, "_kLSDisplayNameKey").value
            cs._LSSetApplicationInformationItem(-2, asn, key, value, None)  # -2: kLSDefaultSessionID
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.restype = c_void_p
        objc.objc_getClass.argtypes = [c_char_p]
        objc.sel_registerName.restype = c_void_p
        objc.sel_registerName.argtypes = [c_char_p]
        send = ("objc_msgSend", objc)
        call0 = ctypes.CFUNCTYPE(c_void_p, c_void_p, c_void_p)(send)
        asks = ctypes.CFUNCTYPE(ctypes.c_bool, c_void_p, c_void_p, c_void_p)(send)
        put = ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_void_p, c_void_p)(send)
        sel = objc.sel_registerName
        info = call0(call0(objc.objc_getClass(b"NSBundle"), sel(b"mainBundle")), sel(b"infoDictionary"))
        if info and asks(info, sel(b"respondsToSelector:"), sel(b"setObject:forKey:")):
            for key_name in (b"CFBundleName", b"CFBundleDisplayName"):
                put(info, sel(b"setObject:forKey:"), value, cf.CFStringCreateWithCString(None, key_name, utf8))
    except (OSError, AttributeError, TypeError, ValueError):
        pass


def release_freed_memory() -> None:
    """On macOS, start once more with the allocator's cache of freed large blocks turned off.

    macOS keeps freed large blocks (every full-size image array is one) for reuse and counts them
    as the app's memory. A 50 MP SEM image run through every measurement then holds 4-6 GB that
    is free, and the peak reaches 6.5 GB; without the cache it is 3.9 GB and the window rests at
    about 1.5 GB, for 5-10 % more time (measured 2026-12-07, docs/archive/verification_0.8_phase0-2.md
    2.4). The allocator reads ``MallocLargeCache`` only when the process starts, hence the
    restart. Not inside tests or a running Qt application; ``VEXEL_KEEP_MALLOC_CACHE=1`` keeps it."""
    import os

    if sys.platform != "darwin" or "MallocLargeCache" in os.environ or os.environ.get("VEXEL_KEEP_MALLOC_CACHE"):
        return
    if getattr(sys, "frozen", False):  # PyInstaller .app sets MallocLargeCache=0 via Info.plist LSEnvironment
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
    import multiprocessing

    multiprocessing.freeze_support()
    release_freed_memory()

    from qtpy.QtWidgets import QApplication

    from vexel.ui.launcher import start

    parser = argparse.ArgumentParser(prog="vexel-gui")
    parser.add_argument("input", nargs="?")
    parser.add_argument("--module", help="open this module directly (see `vexel modules`)")
    parser.add_argument("--preview", action="store_true", help="also open modules still in preview; same as VEXEL_PREVIEW=1")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.preview:
        import os

        os.environ["VEXEL_PREVIEW"] = "1"
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from vexel.ui.shared.garbage import collect_on_this_thread

    collect_on_this_thread()
    macos_app_name()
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
