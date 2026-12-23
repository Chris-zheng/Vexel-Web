"""Self-check of a packaged Vexel build (``packaging/``): opens every module window offscreen,
round-trips the SEM text-recognition helper (started as ``sys.executable -m vexel.packs.sem.ocr``,
so it also checks that the packaged executable runs ``-m``), and checks that the microscope-file
readers (CZI, ND2, LIF) are registered and that the Modal client (online training) imports. The build scripts run it with the packaged executable:

    Vexel.app/Contents/MacOS/Vexel -m vexel.ui.selfcheck --smoke
    Vexel.exe -m vexel.ui.selfcheck --smoke --log smoke.txt    (the Windows app has no console)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from vexel.frozen import is_frozen


def smoke(log: str | None = None) -> int:
    """Check a packaged build; returns 0 when everything works. Each line also goes to ``log``."""
    lines: list[str] = []

    def say(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    failed = False
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        if not os.environ.get("VEXEL_HOME"):  # never touch the tester's own settings and models
            import tempfile

            os.environ["VEXEL_HOME"] = tempfile.mkdtemp(prefix="vexel-selfcheck-")
        from vexel import __version__

        say(f"vexel {__version__}, frozen={is_frozen()}, executable={sys.executable}")
        from qtpy.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([sys.argv[0]])
        from vexel.ui.droplet.window import DropletWindow
        from vexel.ui.fluo_window import FluoWindow
        from vexel.ui.sem_window import SemWindow

        for cls in (DropletWindow, SemWindow, FluoWindow):
            w = cls()
            w.show()
            app.processEvents()
            w.close()
            say(f"ok  window {cls.__name__}")
    except Exception as e:  # noqa: BLE001 - reported
        failed = True
        say(f"FAIL windows: {type(e).__name__}: {e}")
    try:
        import numpy as np

        from vexel.packs.sem import ocr

        ok, why = ocr.available()
        if not ok:
            raise RuntimeError(why)
        ocr._worker(np.zeros((40, 200), np.uint8))  # the helper process: sys.executable -m vexel.packs.sem.ocr --serve
        say("ok  text recognition helper")
    except Exception as e:  # noqa: BLE001
        failed = True
        say(f"FAIL text recognition: {type(e).__name__}: {e}")
    try:
        import importlib
        from importlib.metadata import entry_points

        import bioio  # noqa: F401  # type: ignore[import-not-found]

        found = {ep.name: ep for ep in entry_points(group="bioio.readers")}  # how bioio finds its readers
        missing = [p for p in ("bioio-czi", "bioio-lif", "bioio-nd2") if p not in found]
        if missing:
            raise RuntimeError(f"readers not registered: {', '.join(missing)} (found {', '.join(sorted(found)) or 'none'})")
        for name in ("bioio-czi", "bioio-lif", "bioio-nd2"):
            importlib.import_module(found[name].value.split(":")[0])
        say("ok  microscope-file readers (CZI, ND2, LIF)")
    except Exception as e:  # noqa: BLE001
        failed = True
        say(f"FAIL microscope-file readers: {type(e).__name__}: {e}")
    try:
        import importlib
        import importlib.util

        importlib.import_module("modal")
        if importlib.util.find_spec("modal.__main__") is None:  # `sys.executable -m modal token new`
            raise RuntimeError("modal.__main__ is missing")
        say("ok  Modal client (online training)")
    except Exception as e:  # noqa: BLE001
        failed = True
        say(f"FAIL Modal client: {type(e).__name__}: {e}")
    say("smoke FAILED" if failed else "smoke ok")
    if log:
        Path(log).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="vexel.ui.selfcheck", description="Self-check of a packaged Vexel build.")
    p.add_argument("--smoke", action="store_true", help="open the windows, run the text-recognition helper, check the file readers")
    p.add_argument("--log", help="also write the results to this file (the Windows app has no console)")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if not args.smoke:
        p.print_help()
        return 0
    return smoke(args.log)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "smoke"]
