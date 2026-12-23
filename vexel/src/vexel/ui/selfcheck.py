"""Self-check of a packaged Vexel build (``packaging/``): opens every module window offscreen,
round-trips the SEM text-recognition helper (started as ``sys.executable -m vexel.packs.sem.ocr``,
so it also checks that the packaged executable runs ``-m``), and checks that the microscope-file
readers (CZI, ND2, LIF) are registered and that the Modal client (online training) imports. It
also runs preprocessing and deconvolution once on tiny images: those import compiled scikit-image
and SciPy modules only when used, so a build missing one would otherwise fail at the first click.
The build scripts run it with the packaged executable:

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
    try:
        restoration_check()
        say("ok  preprocessing and deconvolution (denoising, background, PSFs, RL, Wiener)")
    except Exception as e:  # noqa: BLE001
        failed = True
        say(f"FAIL preprocessing and deconvolution: {type(e).__name__}: {e}")
    say("smoke FAILED" if failed else "smoke ok")
    if log:
        Path(log).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if failed else 0


def restoration_check() -> None:
    """Every denoising, background and deconvolution path once, on tiny images (well under a
    second): the compiled modules they import lazily must be in the build. Raises on a failure."""
    import numpy as np

    from vexel.ops.prep import background, decon, noise
    from vexel.ops.prep import psf as P
    from vexel.packs.sem import process

    rng = np.random.default_rng(0)
    img = (rng.random((48, 48)) * 50 + 100).astype(np.float32)
    img[20:28, 20:28] += 400
    for method in ("nlm", "bilateral", "median", "gaussian"):
        out = noise.denoise(img, method=method)
        if out.shape != img.shape or not np.isfinite(out).all():
            raise RuntimeError(f"denoise {method}: bad output")
    noise.denoise(rng.random((5, 24, 24)).astype(np.float32), method="nlm")  # the 3-D path
    background.background_under(img, radius=10)
    background.rolling_ball_scaled(img, 5)
    kernels = {
        "widefield": P.widefield_psf(1.2, 520, 0.1, 0.3, shape=(5, 9, 9)),
        "confocal": P.confocal_psf(1.2, 488, 520, 0.1, 0.3, shape=(5, 9, 9)),
        "two-photon": P.twophoton_psf(1.0, 920, 0.1, 0.3, n=1.333, shape=(5, 9, 9)),
    }
    stack = np.repeat(img[None], 8, axis=0)
    for name, k in kernels.items():
        if not (np.isfinite(k).all() and abs(float(k.sum()) - 1) < 1e-6):
            raise RuntimeError(f"{name} PSF: bad kernel")
    decon.richardson_lucy(stack, kernels["widefield"], 3, pad=(1.0, 0.5, 0.5), tv=0.002)
    decon.wiener(stack, kernels["confocal"], 0.01)
    for method in ("rl", "wiener"):
        process.deconvolve(img, method=method, sigma=1.5, iterations=3)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="vexel.ui.selfcheck", description="Self-check of a packaged Vexel build.")
    p.add_argument("--smoke", action="store_true", help="open the windows, run the text-recognition helper, check the file readers and restoration")
    p.add_argument("--log", help="also write the results to this file (the Windows app has no console)")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if not args.smoke:
        p.print_help()
        return 0
    return smoke(args.log)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "restoration_check", "smoke"]
