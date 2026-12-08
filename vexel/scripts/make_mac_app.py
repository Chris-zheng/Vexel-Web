"""Make a small macOS app bundle that starts Vexel from this checkout: ``uv run python scripts/make_mac_app.py``.

Run from Python, Vexel is a "Python" process: the Dock, its hover label and the app switcher
take the name and icon from the app bundle the process starts from, and a plain Python has
none (``ui.app.macos_app_name`` renames the process later, which the Dock does not pick up). This
bundle gives Vexel its own:

- ``Contents/Info.plist``: name "Vexel", the icon ``Contents/Resources/vexel.icns``;
- ``Contents/MacOS/Vexel``: a shell script that starts ``vexel.ui.app`` with the Python below;
- ``Contents/MacOS/vexel-python``: this checkout's Python interpreter (a hard link, or a copy), so
  the running process lives inside the bundle;
- ``Contents/pyvenv.cfg`` and ``Contents/lib/pythonX.Y/site-packages``: a link to this checkout's
  virtual environment, so the bundle runs the code and packages of ``.venv`` (edits show at the
  next start; nothing is copied).

Default destination ``build/Vexel.app`` (not in the repository); ``--dest ~/Applications`` puts it
where Spotlight and Launchpad find it. Open it with ``open build/Vexel.app`` or drag it to the Dock.
Run the script again after ``uv`` changes the Python version.
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ICON = ROOT / "src" / "vexel" / "ui" / "assets" / "vexel.icns"

LAUNCHER = """#!/bin/bash
# Starts Vexel from {root} (made by scripts/make_mac_app.py).
here="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME"
exec "$here/vexel-python" -m vexel.ui.app "$@"
"""


def build(dest: Path) -> Path:
    venv = ROOT / ".venv"
    if sys.prefix != str(venv) and Path(sys.prefix).resolve() != venv.resolve():
        raise SystemExit(f"run this with the checkout's Python ({venv}/bin/python), not {sys.executable}")
    python = Path(os.path.realpath(sys.executable))  # the base interpreter the venv points at
    site = Path(sysconfig.get_paths()["purelib"])
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"

    app = dest / "Vexel.app"
    if app.exists():
        shutil.rmtree(app)
    contents = app / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    (contents / "Resources").mkdir()
    (contents / "lib" / ver).mkdir(parents=True)

    with open(contents / "Info.plist", "wb") as f:
        plistlib.dump({
            "CFBundleName": "Vexel",
            "CFBundleDisplayName": "Vexel",
            "CFBundleIdentifier": "app.vexel.desktop.dev",
            "CFBundleExecutable": "Vexel",
            "CFBundleIconFile": "vexel.icns",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": "0.8-dev",
            "CFBundleVersion": "0.8",
            "NSHighResolutionCapable": True,
            "NSPrincipalClass": "NSApplication",
            "LSMinimumSystemVersion": "11.0",
        }, f)  # fmt: skip
    shutil.copy2(ICON, contents / "Resources" / "vexel.icns")

    launcher = contents / "MacOS" / "Vexel"
    launcher.write_text(LAUNCHER.format(root=ROOT), encoding="utf-8")
    launcher.chmod(0o755)
    interp = contents / "MacOS" / "vexel-python"
    try:
        os.link(python, interp)
    except OSError:  # another volume
        shutil.copy2(python, interp)

    # a virtual environment rooted at Contents: the base Python's standard library, .venv's packages
    (contents / "pyvenv.cfg").write_text(
        f"home = {python.parent}\ninclude-system-site-packages = false\nversion = {sys.version.split()[0]}\n", encoding="utf-8"
    )
    (contents / "lib" / ver / "site-packages").symlink_to(site, target_is_directory=True)
    os.utime(app)  # Finder and the Dock read the icon again
    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dest", default=str(ROOT / "build"), help="folder for Vexel.app (default: build/)")
    args = p.parse_args()
    if sys.platform != "darwin":
        raise SystemExit("macOS only")
    app = build(Path(args.dest).expanduser())
    print(f"wrote {app}\nopen it with: open '{app}'")


if __name__ == "__main__":
    main()
