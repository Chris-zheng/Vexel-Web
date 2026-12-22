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


def add_mask(cells: np.ndarray, nuclei: np.ndarray | None, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, int]:
    """A new cell on the free pixels of ``mask`` (existing cells keep theirs); as ``add``."""
    c, n = _copy(cells, nuclei)
    free = np.asarray(mask, bool) & (c == 0)
    if free.sum() < 3:
        return c, n, 0
    new = int(max(c.max(), 0 if n is None else n.max())) + 1
    c[free] = new
    return c, n, new


def pick_region(image: np.ndarray, y: float, x: float, tolerance: float = 0.5, max_fraction: float = 0.2) -> np.ndarray | None:
    """点选轮廓 without Segment Anything: the bright region around the click (the magic wand on the
    channel the cells were found in). None when the click finds no edge (the region would cover
    more than ``max_fraction`` of the image: a click on the background)."""
    from scipy import ndimage as ndi

    img = ndi.gaussian_filter(np.asarray(image, np.float64), 1.0)
    yi, xi = int(round(y)), int(round(x))
    if not (0 <= yi < img.shape[0] and 0 <= xi < img.shape[1]):
        return None
    lo, hi = np.percentile(img, (1, 99))
    v = img[yi, xi]
    span = max(hi - lo, abs(v - lo), abs(v - hi), 1e-12)  # the click's contrast against the image (as SEM's magic wand)
    lab, _ = ndi.label(np.abs(img - v) <= tolerance * span)
    region = ndi.binary_fill_holes(lab == lab[yi, xi])
    if not region.any() or region.mean() > max_fraction:
        return None
    return region


def cell_at(cells: np.ndarray, y: int, x: int) -> int:
    return int(cells[y, x]) if 0 <= y < cells.shape[0] and 0 <= x < cells.shape[1] else 0


class OutlineEditor:
    """Editing a result's outlines by hand before measuring again: the logic behind ③ 结果 →
    在图上修改轮廓, without any window. Each change replaces the labels (the functions above copy),
    so undo is a stack of earlier label images. ``message`` says what happened, in the window's
    words (the window translates it)."""

    def __init__(self, cells: np.ndarray, nuclei: np.ndarray | None) -> None:
        from vexel.core.command_stack import CommandStack

        self.cells, self.nuclei = _copy(cells, nuclei)
        self.history: CommandStack[tuple[np.ndarray, np.ndarray | None]] = CommandStack(max_depth=200)
        self.first = 0  # merge: the cell picked first (0: none yet)
        self.message = ""

    @property
    def n_changes(self) -> int:
        return len(self.history.undo_stack)

    def _push(self, cells: np.ndarray, nuclei: np.ndarray | None) -> bool:
        self.history.push((self.cells, self.nuclei))
        self.cells, self.nuclei = cells, nuclei
        return True

    def click(self, tool: str, y: int, x: int) -> bool:
        """A click with ``tool`` ("delete" or "merge"); True when the labels changed."""
        k = cell_at(self.cells, y, x)
        if not k:
            return False
        if tool == "delete":
            return self._push(*delete(self.cells, self.nuclei, [k]))
        if tool == "merge":
            if not self.first or self.first == k:
                self.first = k
                self.message = f"已选细胞 {k}：再点要并进来的细胞"
                return False
            first, self.first = self.first, 0
            self.message = f"细胞 {k} 已并入细胞 {first}"
            return self._push(*merge(self.cells, self.nuclei, first, k))
        return False

    def cut(self, y0: float, x0: float, y1: float, x1: float) -> bool:
        """Cut the cell most of the line ``(y0, x0) - (y1, x1)`` runs through."""
        t = np.linspace(0, 1, 64)
        ys = np.clip(np.round(y0 + t * (y1 - y0)).astype(int), 0, self.cells.shape[0] - 1)
        xs = np.clip(np.round(x0 + t * (x1 - x0)).astype(int), 0, self.cells.shape[1] - 1)
        under = self.cells[ys, xs]
        under = under[under > 0]
        if not under.size:
            self.message = "这条线没有经过细胞"
            return False
        k = int(np.bincount(under).argmax())
        c2, n2, new = split(self.cells, self.nuclei, k, (y0, x0), (y1, x1))
        if not new:
            self.message = "这条线没有把细胞切成两块：从细胞外拖到细胞外"
            return False
        self.message = f"细胞 {k} 已切开"
        return self._push(c2, n2)

    def draw(self, polygon: list[tuple[float, float]]) -> bool:
        """A new cell inside ``polygon`` (only where there is no cell yet)."""
        c2, n2, new = add(self.cells, self.nuclei, polygon)
        if not new:
            self.message = "轮廓里没有空白处：新细胞不能盖住已有的细胞"
            return False
        self.message = f"已添加细胞 {new}"
        return self._push(c2, n2)

    def draw_mask(self, mask: np.ndarray | None, y: int, x: int) -> bool:
        """点选轮廓: a new cell from ``mask`` (found around the click ``y, x``)."""
        k = cell_at(self.cells, y, x)
        if k:
            self.message = f"这里已经是细胞 {k}：点在没有轮廓的细胞里面"
            return False
        if mask is None:
            self.message = "这里找不到清楚的边界：点在细胞里面，或用“添加”逐点勾画"
            return False
        c2, n2, new = add_mask(self.cells, self.nuclei, mask)
        if not new:
            self.message = "找到的区域已经都是细胞"
            return False
        self.message = f"已添加细胞 {new}"
        return self._push(c2, n2)

    def undo(self) -> bool:
        return self._step(self.history.undo)

    def redo(self) -> bool:
        return self._step(self.history.redo)

    def _step(self, step) -> bool:
        state = step((self.cells, self.nuclei))
        if state is None:
            return False
        self.cells, self.nuclei = state
        self.first = 0
        return True

    def apply(self, result):  # -> vexel.packs.fluo.analysis.Result
        """The result measured again on the edited labels (same image, settings and corrections)."""
        from vexel.packs.fluo import analysis as an

        return an.remeasure(result, self.cells, self.nuclei, note=f"labels edited by hand: {self.n_changes} changes")


__all__ = ["OutlineEditor", "add", "cell_at", "delete", "merge", "split"]
