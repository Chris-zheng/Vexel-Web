"""What a TIFF holds, without reading its pixels: channel and time axes, electron-microscope tags.

Shared by the modules' file detectors (``vexel.packs.*.detect``), so they need not import
each other.
"""

from __future__ import annotations

from pathlib import Path

EM_TAGS = (34680, 34682, 34118, 50431)  # FEI/Thermo, FEI, Zeiss SEM, Hitachi private tags


def tiff_channels(path: Path) -> tuple[int, int, bool, str]:
    """(channels, time points, electron-microscope tags, OME/ImageJ text) of a TIFF; channels 0
    when the file has no channel axis or cannot be read."""
    import tifffile

    try:
        with tifffile.TiffFile(path) as tf:
            s = tf.series[0]
            axes = s.axes
            shape = dict(zip(axes, s.shape, strict=False))
            em = any(code in tf.pages[0].tags for code in EM_TAGS)
            text = (tf.ome_metadata or "") if tf.is_ome else str(tf.imagej_metadata or "")
            c = int(shape.get("C", 0))
            if not c and "S" in shape and s.dtype.itemsize > 1:  # samples of a 16-bit image: channels, not RGB
                c = int(shape["S"])
            return c, int(shape.get("T", 1)), em, text
    except Exception:  # noqa: BLE001
        return 0, 0, False, ""


__all__ = ["EM_TAGS", "tiff_channels"]
