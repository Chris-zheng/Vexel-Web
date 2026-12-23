"""PyInstaller entry point of ``vexel-cli``, bundled next to the Vexel GUI in the same onedir folder.
``-m <module> [args]`` runs that module (see ``packaging/entry.py``)."""

from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    from vexel.frozen import run_module

    code = run_module(sys.argv[1:])
    if code is not None:
        return code
    from vexel.cli import main as cli_main

    return int(cli_main(sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
