"""Instance label images in general: matching found objects to outlined truth, and training
weights for objects nobody reviewed. Used by every module that trains or scores a
segmentation (moved from ``packs.sem.annotate``, which still re-exports them)."""

from __future__ import annotations

from typing import Any

import numpy as np

UNREVIEWED_WEIGHT = 0.5  # training weight of particles found automatically that nobody changed or confirmed
REVIEW_MARGIN = 2  # px around an unreviewed particle that get its weight too (its outline is what is uncertain)


def unreviewed_ids(labels: np.ndarray, reviewed: np.ndarray | None) -> list[int]:
    """Labels of the particles nobody reviewed (``corrections.Applied.reviewed``)."""
    if reviewed is None:
        return []
    n = int(labels.max()) if labels.size else 0
    return [k for k in range(1, n + 1) if k < len(reviewed) and not reviewed[k]]


def weight_map(labels: np.ndarray, reviewed: np.ndarray | None) -> np.ndarray | None:
    """(H, W) float32 training weights: ``UNREVIEWED_WEIGHT`` on unreviewed particles and
    ``REVIEW_MARGIN`` px around them, 1 elsewhere; None when every particle was reviewed."""
    from scipy import ndimage as ndi

    ids = unreviewed_ids(labels, reviewed)
    if not ids:
        return None
    m = np.isin(labels, ids)
    if REVIEW_MARGIN:
        m = ndi.binary_dilation(m, iterations=REVIEW_MARGIN) & ~((labels > 0) & ~np.isin(labels, ids))
    w = np.ones(labels.shape, np.float32)
    w[m] = UNREVIEWED_WEIGHT
    return w


def evaluate(pred: np.ndarray, truth: np.ndarray, iou: float = 0.5, ignore: Any = None, detail: bool = False) -> dict[str, Any]:
    """Objects found against the outlined truth: matched when their overlap (IoU) is at least
    ``iou``. Precision, recall, F1, the mean IoU of the matches and the median relative error of
    the equivalent diameter of matched objects.

    ``ignore``: truth labels left out (particles nobody reviewed): they are not counted as missed,
    and a found object matching one, or lying mostly on them, is not counted as a false detection.
    ``detail``: also ``"truth_objects"`` [(y, x, matched)] and ``"found_objects"`` [(y, x, is_match)]
    of the counted objects (centres in pixels), for ``vexel.train.gate``."""
    import math

    pred = np.asarray(pred, np.int64)
    truth = np.asarray(truth, np.int64)
    ign = {int(k) for k in (ignore or []) if int(k) > 0}
    if ign:
        on_ignored = np.isin(truth, sorted(ign))
    np_, nt = int(pred.max()), int(truth.max())
    if nt == 0 and np_ == 0:
        out0: dict[str, Any] = {"precision": 1.0, "recall": 1.0, "f1": 1.0, "mean_iou": 1.0, "diameter_error": 0.0, "objects": 0}
        return out0 | ({"truth_objects": [], "found_objects": []} if detail else {})
    both = (pred > 0) & (truth > 0)
    pairs, counts = np.unique(pred[both] * (nt + 1) + truth[both], return_counts=True)
    area_p = np.bincount(pred.ravel(), minlength=np_ + 1)
    area_t = np.bincount(truth.ravel(), minlength=nt + 1)
    cand = []
    for key, inter in zip(pairs, counts):
        i, j = int(key // (nt + 1)), int(key % (nt + 1))
        union = area_p[i] + area_t[j] - inter
        cand.append((inter / union, i, j))
    cand.sort(reverse=True)
    used_p, used_t, ious, derr = set(), set(), [], []
    match_of_p: dict[int, int] = {}
    for v, i, j in cand:
        if v < iou or i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        match_of_p[i] = j
        if j in ign:
            continue
        ious.append(v)
        dp, dt = 2 * math.sqrt(area_p[i] / math.pi), 2 * math.sqrt(area_t[j] / math.pi)
        derr.append(abs(dp - dt) / dt)
    skip_p: set[int] = set()
    if ign:
        on = np.bincount(pred[on_ignored].ravel(), minlength=np_ + 1)
        skip_p = {i for i in range(1, np_ + 1) if area_p[i] and (match_of_p.get(i) in ign or (i not in match_of_p and on[i] * 2 > area_p[i]))}
    tp = len(ious)
    n_pred = int((area_p[1:] > 0).sum()) - len(skip_p)
    n_true = int(sum(1 for j in range(1, nt + 1) if area_t[j] > 0 and j not in ign))
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_true if n_true else 0.0
    out = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
           "mean_iou": float(np.mean(ious)) if ious else 0.0, "diameter_error": float(np.median(derr)) if derr else 0.0,
           "objects": n_true, "found": n_pred}  # fmt: skip
    if detail:
        from scipy import ndimage as ndi

        matched_t = {j for i, j in match_of_p.items()}
        t_ids = [j for j in range(1, nt + 1) if area_t[j] > 0 and j not in ign]
        p_ids = [i for i in range(1, np_ + 1) if area_p[i] > 0 and i not in skip_p]
        tc = ndi.center_of_mass(np.ones_like(truth), truth, t_ids) if t_ids else []
        pc = ndi.center_of_mass(np.ones_like(pred), pred, p_ids) if p_ids else []
        out["truth_objects"] = [(float(c[0]), float(c[1]), j in matched_t) for j, c in zip(t_ids, tc)]
        out["found_objects"] = [(float(c[0]), float(c[1]), i in match_of_p and match_of_p[i] not in ign) for i, c in zip(p_ids, pc)]
    return out


__all__ = ["REVIEW_MARGIN", "UNREVIEWED_WEIGHT", "evaluate", "unreviewed_ids", "weight_map"]
