"""Whether a newly trained model is switched in: the gate after training (docs/plan_next_phase.md
2.1b, Q1).

The new model, the classical method and the model in use (when there is one) are scored on the
same held-back data (``vexel.packs.sem.annotate.evaluate``). The new model is switched in only
when

- its F1 is not lower than the classical method's, nor than the model in use (lower: not switched
  in, however little was held back), and
- the held-back data has at least ``MIN_OBJECTS`` reviewed objects (fewer: "unverified", the
  person decides).

How sure the comparison is: a paired bootstrap over tiles of the held-back images. Objects are
counted in the tile of their centre (found, missed, false), the same tiles are drawn for every
method, and the 2.5-97.5 % range of the F1 difference is reported. A range that holds 0 is "no
clear difference"; the model can still be switched in (it is not worse), and the text says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MIN_OBJECTS = 30  # reviewed objects in the held-back data below which a result is "unverified"
TILE = 64  # px: the bootstrap's unit (nearby objects are not independent)
DRAWS = 1000

VERDICTS = {  # {base}: the baseline's name, {also}: "和正在用的模型" when there is one
    "better": "比{base}{also}更好",
    "same": "与{base}{also}没有明显差别",
    "worse_classical": "不如{base}",
    "worse_current": "不如正在用的模型",
    "unverified": "留出的数据太少，无法验证",
}


def tile_counts(detail: dict[str, Any], shape: tuple[int, int], offset: int = 0) -> dict[int, np.ndarray]:
    """{tile index: [found and right, false, missed]} of one held-back sample's ``evaluate(...,
    detail=True)``; tiles are numbered from ``offset`` (one numbering over all samples)."""
    cols = max(1, int(np.ceil(shape[1] / TILE)))

    def tile(y: float, x: float) -> int:
        return offset + int(y // TILE) * cols + int(x // TILE)

    out: dict[int, np.ndarray] = {}
    for y, x, matched in detail["truth_objects"]:
        c = out.setdefault(tile(y, x), np.zeros(3, np.int64))
        c[0 if matched else 2] += 1
    for y, x, right in detail["found_objects"]:
        if not right:
            out.setdefault(tile(y, x), np.zeros(3, np.int64))[1] += 1
    return out


def n_tiles(shape: tuple[int, int]) -> int:
    return max(1, int(np.ceil(shape[0] / TILE))) * max(1, int(np.ceil(shape[1] / TILE)))


def _f1(c: np.ndarray) -> np.ndarray:
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)


def bootstrap(tiles: dict[str, dict[int, np.ndarray]], total_tiles: int, a: str, b: str, seed: int = 0) -> tuple[float, float]:
    """2.5 and 97.5 % of F1(a) - F1(b) over ``DRAWS`` resamplings of the tiles (paired)."""
    rng = np.random.default_rng(seed)
    keys = sorted(set(tiles[a]) | set(tiles[b]))
    if not keys:
        return 0.0, 0.0
    A = np.stack([tiles[a].get(k, np.zeros(3, np.int64)) for k in keys])
    B = np.stack([tiles[b].get(k, np.zeros(3, np.int64)) for k in keys])
    # tiles with no object anywhere add nothing to any count; drawing among the others is the same
    idx = rng.integers(0, len(keys), size=(DRAWS, len(keys)))
    d = _f1(A[idx].sum(1)) - _f1(B[idx].sum(1))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def decide(scores: dict[str, dict[str, Any]], tiles: dict[str, dict[int, np.ndarray]] | None = None, total_tiles: int = 0,
           min_objects: int = MIN_OBJECTS) -> dict[str, Any]:  # fmt: skip
    """The gate's answer for ``scores`` {"model", "classical", optionally "current"}: each the pooled
    ``evaluate`` result. Returns ``{"enabled", "verdict", "objects", "ci": {baseline: [lo, hi]}}``;
    ``verdict`` is a ``VERDICTS`` key."""
    objects = int(scores["model"].get("objects", 0))
    out: dict[str, Any] = {"objects": objects, "ci": {}, "min_objects": min_objects}
    bases = [b for b in ("classical", "current") if b in scores]
    if tiles is not None:
        for b in bases:
            out["ci"][b] = list(bootstrap(tiles, total_tiles, "model", b))
    f = scores["model"]["f1"]
    # worse is worse however little was held back (never switched in); only "not worse" needs enough objects
    if objects and f < scores["classical"]["f1"]:
        return out | {"enabled": False, "verdict": "worse_classical"}
    if objects and "current" in scores and f < scores["current"]["f1"]:
        return out | {"enabled": False, "verdict": "worse_current"}
    if objects < min_objects:
        return out | {"enabled": False, "verdict": "unverified"}
    clear = all(out["ci"].get(b, [0, 0])[0] > 0 for b in bases) if tiles is not None else False
    return out | {"enabled": True, "verdict": "better" if clear else "same"}


def describe(gate: dict[str, Any], has_current: bool = False, noun: str = "颗粒", base: str = "经典方法") -> str:
    """One sentence for the training panel (Chinese; ``vexel.i18n.tr`` translates it)."""
    v = gate["verdict"]
    if v == "unverified":
        return f"留出的数据只有 {gate['objects']} 个看过的{noun}（至少要 {gate['min_objects']} 个），无法验证，可以自己看结果决定是否使用"
    text = VERDICTS[v].format(base=base, also="和正在用的模型" if has_current else "")
    return text + ("：建议使用" if gate["enabled"] else "：不建议使用")


__all__ = ["DRAWS", "MIN_OBJECTS", "TILE", "VERDICTS", "bootstrap", "decide", "describe", "n_tiles", "tile_counts"]
