"""PyInstaller entry point for the Vexel desktop executable (macOS .app / Windows .exe).

- Default (double-clicking ``Vexel.app`` / ``Vexel.exe``): launches ``vexel.ui.app:main``.
- ``-m <module> [args]``: runs that module, as Python would (``vexel.frozen.run_module``). Vexel
  starts helpers with ``sys.executable -m ...`` (the SEM text recognition, ``modal token new``),
  and in the packaged app ``sys.executable`` is this executable.
- ``--cli ...``: dispatches to ``vexel.cli:main``; the sibling ``vexel-cli`` executable is the
  usual way to run the command line from an installed bundle.
"""

from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    argv = sys.argv[1:]
    from vexel.frozen import run_module

    code = run_module(argv)
    if code is not None:
        return code
    if argv and argv[0] == "--cli":
        from vexel.cli import main as cli_main

        return int(cli_main(argv[1:]) or 0)
    from vexel.ui.app import main as gui_main

    return int(gui_main(argv) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
