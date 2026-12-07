"""How likely a file is a multichannel fluorescence image (0..1).

- Zeiss CZI, Nikon ND2, Leica LIF: light-microscope formats, 0.9.
- TIFF with a channel axis (OME-TIFF, ImageJ hyperstack) of 2-8 channels and no time axis: 0.8;
  0.95 when the channel names or emission wavelengths look like fluorescence (DAPI, GFP, 488 ...).
- Electron microscopes' TIFFs (their private tags): 0.
- Anything else (single-channel images, RGB pictures, recordings): low.
"""

from __future__ import annotations

import re
from pathlib import Path

from vexel.packs.fluo.io import BIOIO_SUFFIXES

_FLUO_WORDS = re.compile(r"dapi|hoechst|gfp|fitc|tritc|cy[2357]|alexa|af\d{3}|mcherry|rfp|yfp|cfp|\b4\d\d\b|\b5\d\d\b|\b6\d\d\b", re.I)
_EM_TAGS = (34680, 34682, 34118, 50431)


def tiff_channels(path: Path) -> tuple[int, int, bool, str]:
    """(channels, time points, electron-microscope tags, OME/ImageJ text) of a TIFF; channels 0
    when the file has no channel axis or cannot be read."""
    import tifffile

    try:
        with tifffile.TiffFile(path) as tf:
            s = tf.series[0]
            axes = s.axes
            shape = dict(zip(axes, s.shape, strict=False))
            em = any(code in tf.pages[0].tags for code in _EM_TAGS)
            text = (tf.ome_metadata or "") if tf.is_ome else str(tf.imagej_metadata or "")
            c = int(shape.get("C", 0))
            if not c and "S" in shape and s.dtype.itemsize > 1:  # samples of a 16-bit image: channels, not RGB
                c = int(shape["S"])
            return c, int(shape.get("T", 1)), em, text
    except Exception:  # noqa: BLE001
        return 0, 0, False, ""


def score(path: Path) -> float:
    path = Path(path)
    if path.is_dir():
        return 0.0
    suffix = path.suffix.lower()
    if suffix in BIOIO_SUFFIXES:
        return 0.9
    if suffix not in (".tif", ".tiff"):
        return 0.05 if suffix in (".png", ".jpg", ".jpeg") else 0.0
    c, t, em, text = tiff_channels(path)
    if em:
        return 0.0
    if 2 <= c <= 8 and t <= 1:
        return 0.95 if _FLUO_WORDS.search(text) else 0.8
    if 2 <= c <= 8:
        return 0.4  # a multichannel time series: fluorescence, but this module reads one time point
    return 0.05


__all__ = ["score", "tiff_channels"]
