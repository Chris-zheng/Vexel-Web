"""Refine particle outlines with Segment Anything, prompted automatically.

A classical method or the model finds the particles; SAM then draws each one's outline from
the particle's own prompt: its centre (a positive point) and its box (enlarged a little, as
SAM's two box corners). SAM recognises an object by its whole appearance - the bright SE rim,
the dark centre and the substrate around it - rather than by one grey level, so the outline
follows the particle's outer edge.

Safeguards: a refined outline replaces the original only when SAM rates it well and it
overlaps the original (IoU at least ``MIN_IOU``); otherwise the original stays. Particles
never take pixels already given to a neighbour that SAM rated higher.

SAM sees square crops of the image (one encoder run each, about 0.5 s on a laptop CPU), sized
so a typical particle is large enough for it; each particle then costs one decoder run
(about 20 ms).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MIN_IOU = 0.5  # a refined outline must overlap the original at least this much
MIN_SCORE = 0.5  # ...and SAM must rate it at least this
BOX_PAD = 0.15  # the box prompt: the particle's box enlarged by this share of its size per side


@dataclass
class Refined:
    labels: np.ndarray
    changed: int  # particles whose outline SAM replaced
    kept: int  # particles left as they were (SAM unsure, or too different)
    crops: int  # encoder runs
    seconds: float
    notes: list[str] = field(default_factory=list)


def crop_side(diameter: float, shape: tuple[int, int]) -> int:
    """The crop SAM sees: a typical particle about 40-60 SAM pixels wide (of 1024), at least
    256 and at most 1024 image pixels, never more than the image."""
    side = int(round(min(max(20.0 * diameter, 256.0), 1024.0)))
    return int(min(side, max(shape)))


def _crops(shape: tuple[int, int], side: int) -> list[tuple[int, int, int, int]]:
    """Overlapping square crops covering the image (x0, y0, x1, y1), a quarter side of overlap."""
    h, w = shape
    step = max(1, int(side * 0.75))

    def starts(n: int) -> list[int]:
        if n <= side:
            return [0]
        s = list(range(0, n - side, step)) + [n - side]
        return sorted(set(s))

    return [(x, y, x + side, y + side) for y in starts(h) for x in starts(w)]


def _local_mask(logits: np.ndarray, at: tuple[float, float]) -> np.ndarray:
    """SAM's candidate above 0, the connected part under the centre point, holes filled."""
    from scipy import ndimage as ndi

    m = logits > 0
    lab, _ = ndi.label(m)
    x, y = int(at[0]), int(at[1])
    k = int(lab[y, x]) if 0 <= y < m.shape[0] and 0 <= x < m.shape[1] else 0
    if k == 0:
        return np.zeros_like(m)
    return ndi.binary_fill_holes(lab == k)


def refine(sam: Any, image: np.ndarray, labels: np.ndarray, *, diameter: float | None = None,
           mask: np.ndarray | None = None) -> Refined:  # fmt: skip
    """SAM-refined instance labels for ``labels`` (0 background, 1..n particles) on ``image``.
    ``sam``: a ``runtime.prompt.SamOnnx``; ``diameter``: typical particle diameter in pixels
    (from the labels when not given); ``mask``: pixels to leave out."""
    from scipy import ndimage as ndi

    t0 = time.monotonic()
    a = np.asarray(image, np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    lab = np.asarray(labels, np.int32)
    h, w = lab.shape
    n = int(lab.max())
    if n == 0:
        return Refined(lab.copy(), 0, 0, 0, 0.0)
    objs = ndi.find_objects(lab)
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    if diameter is None:
        diameter = float(np.median(2 * np.sqrt(areas[1:][areas[1:] > 0] / math.pi)))
    side = crop_side(diameter, (h, w))
    crops = _crops((h, w), side)
    # each particle to the crop where it sits furthest from the edge
    best_crop: dict[int, int] = {}
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        cy, cx = (sl[0].start + sl[0].stop) / 2, (sl[1].start + sl[1].stop) / 2
        margins = [min(cx - x0, x1 - cx, cy - y0, y1 - cy) for x0, y0, x1, y1 in crops]
        best_crop[i] = int(np.argmax(margins))
    gain = tuple(np.percentile(a if mask is None else a[~mask], (0.5, 99.5)))
    out = np.zeros_like(lab)
    score_map = np.full(lab.shape, -np.inf, np.float32)
    changed = kept = 0
    used = sorted(set(best_crop.values()))
    for c in used:
        crop = crops[c]
        x0, y0, x1, y1 = crop
        for i in [k for k, v in best_crop.items() if v == c]:
            sl = objs[i - 1]
            own = lab[sl] == i
            ys, xs = np.nonzero(own)
            cy, cx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
            if lab[int(cy), int(cx)] != i:  # not convex: the pixel of the particle nearest its centre
                k = int(np.argmin((ys + sl[0].start - cy) ** 2 + (xs + sl[1].start - cx) ** 2))
                cy, cx = ys[k] + sl[0].start, xs[k] + sl[1].start
            bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            py, px = BOX_PAD * bh + 1, BOX_PAD * bw + 1
            box = [(sl[1].start - px, sl[0].start - py), (sl[1].stop + px, sl[0].stop + py)]
            logits, quality = sam.decode(a, [(cx + 0.5, cy + 0.5), *box], [1, 2, 3], crop=crop, gain=gain)
            # only a window around the particle (its box, doubled), sampled from SAM's 256 x 256 logits
            wy0, wx0 = max(int(sl[0].start - bh), 0, y0), max(int(sl[1].start - bw), 0, x0)
            wy1, wx1 = min(int(sl[0].stop + bh), h, y1), min(int(sl[1].stop + bw), w, x1)
            win = (slice(wy0, wy1), slice(wx0, wx1))
            gy = (np.arange(wy0, wy1) + 0.5 - y0) / (y1 - y0) * logits.shape[1] - 0.5
            gx = (np.arange(wx0, wx1) + 0.5 - x0) / (x1 - x0) * logits.shape[2] - 0.5
            orig = lab[win] == i
            n_orig = int(areas[i])
            choice, choice_score = None, 0.0
            for k in range(logits.shape[0]):
                up = ndi.map_coordinates(logits[k], np.meshgrid(gy, gx, indexing="ij"), order=1, mode="nearest")
                m = _local_mask(up, (cx - wx0, cy - wy0))
                if mask is not None:
                    m &= ~mask[win]
                inter = float((m & orig).sum())
                iou = inter / max(float(m.sum()) + n_orig - inter, 1.0)
                score = float(quality[k])
                if iou >= MIN_IOU and score >= MIN_SCORE and score > choice_score:
                    choice, choice_score = m, score
            if choice is None:
                kept += 1
                win, choice, choice_score = sl, lab[sl] == i, 0.0
            else:
                changed += 1
            sm_, o_ = score_map[win], out[win]
            take = choice & (sm_ < choice_score)
            o_[take & (o_ > 0)] = 0
            o_[take] = i
            sm_[take] = choice_score
    # a particle split into pieces by a neighbour keeps its largest piece
    for i, sl in enumerate(ndi.find_objects(out), 1):
        if sl is None:
            continue
        pl, k = ndi.label(out[sl] == i)
        if k > 1:
            sizes = np.bincount(pl.ravel())[1:]
            drop = (pl > 0) & (pl != int(np.argmax(sizes)) + 1)
            out[sl][drop] = 0
    return Refined(out, changed, kept, len(used), time.monotonic() - t0)


__all__ = ["Refined", "crop_side", "refine"]
