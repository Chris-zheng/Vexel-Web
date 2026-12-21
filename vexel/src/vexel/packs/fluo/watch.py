"""Quick per-file metrics for the hot-folder watcher (``vexel hotfolder --mode fluo``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def quick_metrics(path: Path) -> dict[str, float]:
    """Mean and maximum over all channels, and the number of channels."""
    from vexel.packs.fluo.io import read

    img = read(path)
    arr = np.asarray(img.channels, dtype=np.float64)
    return {
        "mean_intensity": float(np.nanmean(arr)),
        "max_intensity": float(np.nanmax(arr)),
        "n_channels": float(img.n_channels),
    }
