"""Vexel as a packaged app (PyInstaller, ``packaging/``): there ``sys.executable`` is Vexel itself, not
a Python interpreter, so code that starts a helper with ``sys.executable -m <module>`` (the SEM
text recognition, ``modal token new``) needs the executable to understand ``-m``.

- ``run_module(argv)``: ``-m <module> [args]`` runs the module as ``__main__`` (both packaged
  executables call it first); anything else returns None and the app starts as usual.
- ``cli_command()``: how to call the command line on this installation (``vexel`` from a checkout,
  the full path of ``vexel-cli`` next to the app when packaged), for hints shown to the user.
- The packaged build's self-check is ``vexel.ui.selfcheck`` (``Vexel -m vexel.ui.selfcheck``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def run_module(argv: list[str]) -> int | None:
    """``-m <module> [args]``: run ``module`` as ``__main__`` with ``args`` and return its exit code;
    None for any other command line."""
    if len(argv) < 2 or argv[0] != "-m":
        return None
    import runpy

    sys.argv = [argv[1], *argv[2:]]
    try:
        runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
    except SystemExit as e:
        code = e.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    return 0


def cli_command() -> str:
    """The command that runs Vexel's command line here: ``vexel``, or the packaged ``vexel-cli``."""
    if not is_frozen():
        return "vexel"
    exe = Path(sys.executable).with_name("vexel-cli.exe" if os.name == "nt" else "vexel-cli")
    text = str(exe)
    return f'"{text}"' if " " in text else text


__all__ = ["cli_command", "is_frozen", "run_module"]
