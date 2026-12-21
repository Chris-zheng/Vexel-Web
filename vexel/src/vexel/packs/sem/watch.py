"""Quick per-file metrics for the hot-folder watcher (``vexel hotfolder --mode sem``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def quick_metrics(path: Path) -> dict[str, float]:
    """Mean and spread of the grey values and the pixel size (no OCR, so it stays fast)."""
    from vexel.packs.sem.calibrate import for_file, load_image

    arr = np.asarray(load_image(path), dtype=np.float64)
    cal = for_file(path, use_ocr=False)
    return {
        "mean_intensity": float(np.nanmean(arr)),
        "std_intensity": float(np.nanstd(arr)),
        "pixel_size_nm": float(cal.pixel_size * 1e9) if cal.pixel_size else float("nan"),
    }
