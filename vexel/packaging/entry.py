"""PyInstaller entry point for Vexel desktop executables (macOS .app / Windows .exe).

- Default (double-clicking ``Vexel.app`` / ``Vexel.exe``): launches ``vexel.ui.app:main``.
- CLI mode (``--cli ...`` or invoking the sibling ``vexel`` CLI executable): dispatches to
  ``vexel.cli:main`` so ``vexel rerun``, ``vexel batch`` and ``vexel fluo models --install``
  work directly from the installed desktop bundle.
"""

from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    argv = sys.argv[1:]
    if argv and argv[0] == "--cli":
        from vexel.cli import main as cli_main

        return int(cli_main(argv[1:]))
    from vexel.ui.app import main as gui_main

    return int(gui_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
