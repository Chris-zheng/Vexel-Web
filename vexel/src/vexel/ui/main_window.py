"""The droplet window under its old name (``vexel.ui.main_window.MainWindow``), for scripts and the
tests written against it. The window itself is ``vexel.ui.droplet.window.DropletWindow`` (UI4)."""

from __future__ import annotations

from qtpy.QtGui import QDesktopServices  # noqa: F401  (tests patch QDesktopServices.openUrl through here)

from vexel.ui.droplet.common import (  # noqa: F401
    ADVANCED,
    AUTO_KEYS,
    FLAG_SHORT,
    PREVIEW_FRAMES,
    RECIPE,
    RECIPE_CELLS,
    RECIPE_FLUO,
    RECIPE_FLUO_CELLS,
    RECIPES,
    _conc,
    _fmt,
    _number_edit,
    _open_error,
    _parse_positive,
    recipe_defaults,
)
from vexel.ui.droplet.window import DropletWindow

MainWindow = DropletWindow

__all__ = ["PREVIEW_FRAMES", "MainWindow", "recipe_defaults"]
