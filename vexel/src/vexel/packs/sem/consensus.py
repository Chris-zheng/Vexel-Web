"""The particle methods as candidates for consensus selection (``vexel.core.consensus``,
docs/plan_segmentation_quality.md S1).

Candidates are built as the window would run them: each method of the 颗粒 tile (灰度阈值,
亮边屏障, 环形, 球形匹配) with its preset adjusted to the image (``adapt``), in both polarities
(the one the appearance check points to first), and the particle model when one is given. Each
is run on the image as its measurement would segment it (its own preprocessing first; no SAM
refinement, no outer-edge rule: those redraw outlines, they do not change which particles are
found), and the results are ranked by how much the others agree with them.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

POLARITY = {"feature": ("bright", "dark"), "rim_polarity": ("bright_rim", "dark_rim")}
LABEL = {("particles", "bright"): "颗粒·亮", ("particles", "dark"): "颗粒·暗", ("particles_edge", "bright"): "叠压晶体·亮",
         ("particles_edge", "dark"): "叠压晶体·暗", ("particles_rim", "bright_rim"): "环形·亮边", ("particles_rim", "dark_rim"): "环形·暗边",
         ("particles_spheres", None): "球形颗粒"}  # fmt: skip


@dataclass
class Candidate:
    key: str  # unique: preset key, polarity or model
    preset: str  # the workflow (``analysis.PRESETS``) it runs
    params: dict[str, Any]  # the recipe's settings (the adjusted preset's, the polarity, the model)
    prep: list[dict[str, Any]]  # the adjusted preset's own preprocessing (Step dicts)
    label: str
    labels: np.ndarray | None = None
    seconds: float = 0.0
    error: str = ""
    score: float = -1.0  # consensus: mean agreement with the other candidates; -1 none found
    same_as: list[str] = field(default_factory=list)  # keys of candidates with (nearly) the same result

    @property
    def count(self) -> int:
        return 0 if self.labels is None or not self.labels.max() else int(len(np.unique(self.labels)) - 1)


def candidates(a: np.ndarray, mask: np.ndarray | None = None, *, model: str | None = None, prof: Any = None, app: Any = None) -> list[Candidate]:
    """The candidates for image ``a`` (the segmentation image, data bar cut off). ``prof``,
    ``app``: its ``adapt.profile`` and ``appearance`` when already measured."""
    from vexel.packs.sem.adapt import adapt, profile
    from vexel.packs.sem.analysis import PRESETS, RECIPES, variants

    prof = prof if prof is not None else profile(a, mask)
    if app is None:
        from vexel.packs.sem.appearance import appearance

        try:
            app = appearance(a, mask=mask)
        except Exception:  # noqa: BLE001 - the appearance only orders the polarities
            app = False
    rec = RECIPES["particles"]
    out: list[Candidate] = []
    for key in variants("particles"):
        pr = adapt(PRESETS[key], a, mask, prof=prof, app=app).preset
        params = dict(pr.params)
        sep = rec.resolve(params)["separation"]
        name = {"rim": "rim_polarity", "spheres": None}.get(sep, "feature")
        if name is None:
            out.append(Candidate(key, key, params, list(pr.prep), LABEL.get((key, None), key)))
            continue
        first = rec.resolve(params)[name]
        for v in sorted(POLARITY[name], key=lambda v: v != first):
            out.append(Candidate(f"{key}:{v}", key, params | {name: v}, list(pr.prep), LABEL.get((key, v), f"{key} {v}")))
    if model:
        out.append(Candidate(f"model:{model}", "particles", {"model": model}, [], "模型"))
    return out


def _prepared(a: np.ndarray, mask: np.ndarray | None, prep: list[dict[str, Any]], cache: dict[str, np.ndarray]) -> np.ndarray:
    from vexel.packs.sem.analysis import IMAGE_DTYPE
    from vexel.packs.sem.process import OPS

    steps = [s for s in prep if s.get("enabled", True)]
    key = json.dumps([[s["op"], s.get("params", {})] for s in steps], sort_keys=True, default=str)
    if key not in cache:
        x = np.asarray(a, IMAGE_DTYPE)
        for s in steps:
            op = OPS[s["op"]]
            x = np.asarray(op.func(x, mask=mask, **op.resolve(s.get("params", {}))), IMAGE_DTYPE)
        cache[key] = x
    return cache[key]


def find(c: Candidate, a: np.ndarray, mask: np.ndarray | None = None, *, pixel_size: float | None = None,
         cache: dict[str, np.ndarray] | None = None) -> np.ndarray:  # fmt: skip
    """The particles candidate ``c`` finds in ``a`` (labels, before any correction)."""
    from vexel.packs.sem.analysis import RECIPES, particle_base_labels, pixel_size_of
    from vexel.packs.sem.objects import particles

    x = _prepared(a, mask, c.prep, {} if cache is None else cache)
    p = RECIPES["particles"].resolve(c.params) | {"refine_sam": False, "edge_rule": "method"}
    with pixel_size_of(pixel_size):
        labels, _ = particle_base_labels(x, mask, p)
    if labels is None:
        labels = particles(x, feature=p["feature"], threshold=p["threshold"], split=p["split"], min_diameter=p["min_diameter"],
                           smooth=p["smooth"], mask=mask)["labels"]  # fmt: skip
    return np.asarray(labels, np.int32)


def choose(a: np.ndarray, mask: np.ndarray | None = None, *, model: str | None = None, pixel_size: float | None = None, prof: Any = None,
           app: Any = None, cands: list[Candidate] | None = None, progress: Callable[[Candidate], None] | None = None,
           cancelled: Callable[[], bool] = lambda: False) -> list[Candidate]:  # fmt: skip
    """Run every candidate on ``a`` and rank them, best first. ``progress`` is called after each
    one; ``cancelled`` is checked between them (an empty list when it says so)."""
    from vexel.core.consensus import rank

    cands = cands if cands is not None else candidates(a, mask, model=model, prof=prof, app=app)
    cache: dict[str, np.ndarray] = {}
    for c in cands:
        if cancelled():
            return []
        t = time.monotonic()
        try:
            c.labels = find(c, a, mask, pixel_size=pixel_size, cache=cache)
        except Exception as e:  # noqa: BLE001 - one method failing does not stop the others
            c.labels, c.error = np.zeros(a.shape[:2], np.int32), f"{type(e).__name__}: {e}"
        c.seconds = time.monotonic() - t
        if progress is not None:
            progress(c)
    by_key = {c.key: c for c in cands}
    out = []
    for r in rank({c.key: c.labels for c in cands}):
        c = by_key[r.key]
        c.score, c.same_as = r.score, r.same_as
        out.append(c)
    return out


__all__ = ["Candidate", "LABEL", "candidates", "choose", "find"]
