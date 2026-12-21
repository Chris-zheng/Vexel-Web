"""Editing cell and nucleus labels by hand (U6): the result's labels with a cell deleted, two cells
merged, a cell cut along a line, or a new cell drawn. Each function returns new label images and
keeps the rule the measurements rely on: nucleus ``i`` lies inside cell ``i``.

``cells`` is the label image the measurements use (the cells, or the nuclei when there is no
cell segmentation); ``nuclei`` is None in that case. Nothing here changes its inputs.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _copy(cells: np.ndarray, nuclei: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    return np.array(cells, copy=True), None if nuclei is None else np.array(nuclei, copy=True)


def delete(cells: np.ndarray, nuclei: np.ndarray | None, ids: list[int] | set[int]) -> tuple[np.ndarray, np.ndarray | None]:
    """The cells ``ids`` (and their nuclei) removed."""
    c, n = _copy(cells, nuclei)
    gone = np.isin(c, list(ids))
    c[gone] = 0
    if n is not None:
        n[np.isin(n, list(ids))] = 0
    return c, n


def merge(cells: np.ndarray, nuclei: np.ndarray | None, keep: int, other: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Cell ``other`` joined to cell ``keep`` (with the gap between them filled when they touch
    across a one-pixel line). Their nuclei become one nucleus label ``keep``."""
    if keep == other:
        return _copy(cells, nuclei)
    c, n = _copy(cells, nuclei)
    both = (c == keep) | (c == other)
    closed = ndi.binary_closing(both, structure=np.ones((3, 3), bool))
    c[closed & ((c == 0) | both)] = keep
    if n is not None:
        n[n == other] = keep
    return c, n


def split(cells: np.ndarray, nuclei: np.ndarray | None, cell: int, p0: tuple[float, float], p1: tuple[float, float],
          width: float = 1.5) -> tuple[np.ndarray, np.ndarray | None, int]:  # fmt: skip
    """Cell ``cell`` cut along the line ``p0``-``p1`` ((y, x) points, the line extended across
    the cell). The larger part keeps the label, the other gets a new one; the nucleus is cut the
    same way. Returns the labels and the new label (0 when the line does not cut the cell in two)."""
    c, n = _copy(cells, nuclei)
    m = c == cell
    if not m.any():
        return c, n, 0
    (y0, x0), (y1, x1) = p0, p1
    dy, dx = y1 - y0, x1 - x0
    norm = float(np.hypot(dy, dx))
    if norm < 1e-6:
        return c, n, 0
    ys, xs = np.nonzero(m)
    side = (xs - x0) * dy - (ys - y0) * dx  # signed distance (times norm) from the line
    cut = np.abs(side) / norm <= width / 2
    a = side > 0
    pa, pb = (a & ~cut), (~a & ~cut)
    if pa.sum() < 3 or pb.sum() < 3:
        return c, n, 0
    new = int(max(c.max(), 0 if n is None else n.max())) + 1
    big_is_a = pa.sum() >= pb.sum()
    other = pb if big_is_a else pa
    c[ys[cut], xs[cut]] = 0
    c[ys[other], xs[other]] = new
    # parts of a non-convex cell on the same side but not connected stay with the side's label: fine
    if n is not None:
        nm = n == cell
        if nm.any():
            nys, nxs = np.nonzero(nm)
            ns = (nxs - x0) * dy - (nys - y0) * dx
            ncut = np.abs(ns) / norm <= width / 2
            na = ns > 0
            n_other = (~na & ~ncut) if big_is_a else (na & ~ncut)
            n[nys[ncut], nxs[ncut]] = 0
            n[nys[n_other], nxs[n_other]] = new
    return c, n, new


def add(cells: np.ndarray, nuclei: np.ndarray | None, polygon: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray | None, int]:
    """A new cell where the polygon ((y, x) points) covers background (existing cells keep their
    pixels). Returns the labels and the new label (0 when it covers no free pixel)."""
    from skimage.draw import polygon as fill

    c, n = _copy(cells, nuclei)
    pts = np.asarray(polygon, np.float64)
    if len(pts) < 3:
        return c, n, 0
    rr, cc = fill(pts[:, 0], pts[:, 1], shape=c.shape)
    free = c[rr, cc] == 0
    if free.sum() < 3:
        return c, n, 0
    new = int(max(c.max(), 0 if n is None else n.max())) + 1
    c[rr[free], cc[free]] = new
    return c, n, new


def cell_at(cells: np.ndarray, y: int, x: int) -> int:
    return int(cells[y, x]) if 0 <= y < cells.shape[0] and 0 <= x < cells.shape[1] else 0


__all__ = ["add", "cell_at", "delete", "merge", "split"]
