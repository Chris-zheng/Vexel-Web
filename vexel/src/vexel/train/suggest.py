"""Where to label next (docs/plan_next_phase.md 2.1b, Q5).

A person's labelling time is worth most where the methods disagree: boxes of the image where the
particle model and the classical method find different particles (object F1 between the two, IoU
>= 0.5), or where the model is unsure (foreground probability between 0.3 and 0.7). The boxes are
the size of a training region, away from the regions already drawn and from each other.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MIN_OBJECTS = 3  # a box needs this many particles in one of the two results
MIN_SCORE = 0.15  # weaker disagreement than this is not worth a suggestion


def box_size(shape: tuple[int, int]) -> int:
    """A training region's size for this image: a quarter of its short side, 96 to 256 px."""
    return int(min(256, max(96, min(shape) // 4)) // 16 * 16)


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def suggest(base: np.ndarray, other: np.ndarray, *, prob: np.ndarray | None = None, k: int = 3, size: int | None = None,
            avoid: list[tuple[int, ...]] | None = None) -> list[tuple[int, int, int, int, float, str]]:  # fmt: skip
    """Up to ``k`` boxes (x0, y0, x1, y1, score 0..1, reason) where ``base`` (the classical
    method's labels) and ``other`` (the model's, or a second method's) disagree most, or ``prob``
    (the model's foreground probability) is unsure; boxes overlapping ``avoid`` by more than a
    quarter are skipped."""
    from vexel.packs.sem.annotate import evaluate

    base = np.asarray(base, np.int32)
    other = np.asarray(other, np.int32)
    h, w = base.shape
    size = size or box_size((h, w))
    size = min(size, h, w)
    step = max(16, size // 2)
    avoid_boxes = [tuple(int(v) for v in b[:4]) for b in (avoid or []) if len(b) >= 4]
    cand = []
    ys = sorted(set(list(range(0, max(h - size, 0) + 1, step)) + [max(h - size, 0)]))
    xs = sorted(set(list(range(0, max(w - size, 0) + 1, step)) + [max(w - size, 0)]))
    for y0 in ys:
        for x0 in xs:
            b = (x0, y0, x0 + size, y0 + size)
            if any(_overlap(b, a) * 4 > size * size for a in avoid_boxes):
                continue
            ba, ob = base[y0 : y0 + size, x0 : x0 + size], other[y0 : y0 + size, x0 : x0 + size]
            n_b, n_o = len(np.unique(ba)) - 1, len(np.unique(ob)) - 1
            if max(n_b, n_o) < MIN_OBJECTS:
                continue
            f1 = evaluate(ob, ba)["f1"]
            score, reason = 1.0 - f1, f"分歧：F1 {f1:.2f}"
            if prob is not None and prob.shape == base.shape:
                p = prob[y0 : y0 + size, x0 : x0 + size]
                fg = p > 0.3
                u = float(((p < 0.7) & fg).sum() / max(int(fg.sum()), 1))
                score = 0.7 * score + 0.3 * u
                reason += f"，模型拿不准的像素 {u:.0%}"
            cand.append((score, b, reason))
    cand.sort(key=lambda c: -c[0])
    out: list[tuple[int, int, int, int, float, str]] = []
    for score, b, reason in cand:
        if score < MIN_SCORE or len(out) >= k:
            break
        if any(_overlap(b, o[:4]) for o in out):
            continue
        out.append((*b, round(float(score), 3), reason))
    return out


def as_dicts(boxes: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    return [{"box": list(b[:4]), "score": b[4], "reason": b[5]} for b in boxes]


def predictive_entropy(prob: np.ndarray) -> np.ndarray:
    """Pixel-wise binary Shannon entropy in ``[0, 1]`` (bits) for foreground probabilities."""
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def boundary_uncertainty_score(prob: np.ndarray) -> float:
    """Mean uncertainty focused on high-gradient object boundaries + mid-confidence foreground."""
    from scipy import ndimage as ndi

    p = np.asarray(prob, dtype=np.float64)
    if p.size == 0:
        return 0.0
    ent = predictive_entropy(p)
    gx = ndi.sobel(p, axis=-1)
    gy = ndi.sobel(p, axis=-2)
    grad = np.hypot(gx, gy)
    weights = 0.25 + grad
    return float(np.sum(ent * weights) / max(float(np.sum(weights)), 1e-12))


def rank_active_learning_samples(
    samples: list[dict[str, Any]],
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Rank candidate images/ROIs by active-learning information gain (P2 M2.3).

    Each item in ``samples`` has ``{"id": str, "prob": np.ndarray}`` and optional
    ``"base_labels"`` / ``"model_labels"`` for model-vs-classical disagreement fusion.
    Returns up to ``top_k`` prioritized items sorted descending by ``score``.
    """
    from vexel.packs.sem.annotate import evaluate

    ranked: list[dict[str, Any]] = []
    for item in samples:
        prob = np.asarray(item["prob"], dtype=np.float64)
        ent_mean = float(np.mean(predictive_entropy(prob)))
        bnd_score = boundary_uncertainty_score(prob)
        disagree = 0.0
        if "base_labels" in item and "model_labels" in item:
            f1 = float(evaluate(np.asarray(item["model_labels"], np.int32), np.asarray(item["base_labels"], np.int32))["f1"])
            disagree = max(0.0, 1.0 - f1)
            score = 0.45 * bnd_score + 0.20 * ent_mean + 0.35 * disagree
            reason = f"边界不确定度 {bnd_score:.2f}，熵 {ent_mean:.2f}，模型分歧 {disagree:.2f}"
        else:
            score = 0.65 * bnd_score + 0.35 * ent_mean
            reason = f"边界不确定度 {bnd_score:.2f}，预测熵 {ent_mean:.2f}"
        ranked.append(
            {
                "id": str(item["id"]),
                "score": round(float(score), 4),
                "entropy": round(ent_mean, 4),
                "boundary_uncertainty": round(bnd_score, 4),
                "disagreement": round(disagree, 4),
                "reason": reason,
            }
        )
    ranked.sort(key=lambda r: -r["score"])
    return ranked[: max(1, int(top_k))]


__all__ = [
    "MIN_OBJECTS",
    "MIN_SCORE",
    "as_dicts",
    "boundary_uncertainty_score",
    "box_size",
    "predictive_entropy",
    "rank_active_learning_samples",
    "suggest",
]
