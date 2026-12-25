"""Pure-NumPy rendering of fluorescence channels: display ranges, colour composites, outlines
and tile montages. Shared by the window (``vexel.ui.fluo_canvas``) and the HTML report, so
reports can be made without Qt.

``composite(channels, colours, ranges, visible)`` mixes channels additively in their display
colours, each stretched over its display range (as on a microscope: black to full colour).
"""

from __future__ import annotations

import numpy as np


def hex_rgb(colour: str) -> tuple[float, float, float]:
    c = colour.lstrip("#")
    return int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255


def auto_range(channel: np.ndarray) -> tuple[float, float]:
    """Display range: 0.5th to 99.8th percentile (a sample of the pixels for big images)."""
    a = np.asarray(channel)
    step = max(1, int(np.sqrt(a.size / 1_000_000)))
    lo, hi = np.percentile(a[::step, ::step], (0.5, 99.8))
    return float(lo), float(max(hi, lo + 1e-3))


def composite(channels: np.ndarray, colours: list[str], ranges: list[tuple[float, float]], visible: list[bool],
              gammas: list[float] | None = None) -> np.ndarray:  # fmt: skip
    """RGB uint8 ``(Y, X, 3)``: the visible channels added in their colours. ``gammas``: per
    channel, the scaled value is raised to this power (1: linear; below 1 brightens faint signal)."""
    c = np.asarray(channels, np.float32)
    out = np.zeros(c.shape[1:] + (3,), np.float32)
    for i in range(c.shape[0]):
        if not visible[i]:
            continue
        lo, hi = ranges[i]
        v = np.clip((c[i] - lo) / max(hi - lo, 1e-6), 0, 1)
        if gammas is not None and abs(gammas[i] - 1.0) > 1e-3:
            v = v ** gammas[i]
        r, g, b = hex_rgb(colours[i])
        out[..., 0] += v * r
        out[..., 1] += v * g
        out[..., 2] += v * b
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def outline_rgba(labels: np.ndarray, colour: str, alpha: int = 230) -> np.ndarray:
    """RGBA uint8 with the boundaries of ``labels`` in ``colour``, transparent elsewhere."""
    from skimage.segmentation import find_boundaries

    lab = np.asarray(labels)
    edge = find_boundaries(lab, mode="inner") & (lab > 0)
    r, g, b = (int(255 * x) for x in hex_rgb(colour))
    out = np.zeros(lab.shape + (4,), np.uint8)
    out[edge] = (r, g, b, alpha)
    return out


TILE_GAP = 6  # pixels between the tiles of the side-by-side view


def tile_layout(n: int) -> int:
    """Columns for ``n`` tiles: one row up to 4, then two rows, then a square-ish grid."""
    if n <= 4:
        return n
    if n <= 8:
        return (n + 1) // 2
    return int(np.ceil(np.sqrt(n)))


def montage(tiles: list[np.ndarray], gap: int = TILE_GAP) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """RGB tiles of one size in a grid (``tile_layout``), black between them. Returns the picture
    and each tile's top-left corner ``(x, y)``."""
    h, w = tiles[0].shape[:2]
    cols = tile_layout(len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    out = np.zeros((rows * h + (rows - 1) * gap, cols * w + (cols - 1) * gap, 3), np.uint8)
    corners = montage_corners(len(tiles), (h, w), gap)
    for (x, y), t in zip(corners, tiles):
        out[y : y + h, x : x + w] = t[..., :3]
    return out, corners


def montage_corners(n: int, shape: tuple[int, int], gap: int = TILE_GAP) -> list[tuple[int, int]]:
    """Where ``montage`` puts each of ``n`` tiles of ``shape`` (h, w): top-left corners ``(x, y)``."""
    h, w = shape
    cols = tile_layout(n)
    return [((k % cols) * (w + gap), (k // cols) * (h + gap)) for k in range(n)]


__all__ = ["TILE_GAP", "auto_range", "composite", "hex_rgb", "montage", "montage_corners", "outline_rgba", "tile_layout"]
