"""Fluorescence segmentation methods as candidates for consensus selection
(``vexel.core.consensus``, docs/plan_segmentation_quality.md S1).

Candidates: the classical route, and each installed model that can work on the chosen channels
(StarDist and InstanSeg need a nuclear channel: on a cytoplasm-only image InstanSeg finds about
one cell in ten, StarDist does not run). CellSAM only when ``models.available`` allows it (terms
accepted, token, policy). Each runs through ``segment.segment`` exactly as 运行 would; the
results compared are the cells when a cytoplasm/membrane channel is chosen, else the nuclei.

Candidates come in the order ``segment.auto_order`` prefers (then classical), and cells grown from
the nuclei by the classical watershed (the classical route, StarDist + classical) are one family
(``core.consensus.rank``): they share the step that draws the cell outlines, so they do not count
as two opinions. With fewer than three families the preferred order stands (BBBC007 whole cells:
InstanSeg, AP50 0.50, instead of the grown cells' 0.24).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

NEEDS_NUCLEAR = {"stardist", "instanseg"}


@dataclass
class Candidate:
    method: str  # "classical" or a model id (``models.MODELS``)
    label: str
    seg: Any = None  # segment.Segmentation
    seconds: float = 0.0
    error: str = ""
    score: float = -1.0
    same_as: list[str] = field(default_factory=list)

    def labels(self, cells: bool) -> np.ndarray | None:
        if self.seg is None:
            return None
        lab = self.seg.cells if cells else self.seg.nuclei
        return lab if lab is not None else (self.seg.nuclei if cells else self.seg.cells)


def methods(nuclear: int | None, cytoplasm: int | None, *, pixel_size: float | None = None,
            available: Callable[[str], tuple[bool, str]] | None = None) -> list[str]:  # fmt: skip
    """The methods worth comparing on these channels, preferred first: each usable installed model
    in ``segment.auto_order``'s order, then classical."""
    from vexel.packs.fluo import models
    from vexel.packs.fluo.segment import auto_order

    avail = available or models.available
    out = [m for m in auto_order(nuclear, cytoplasm, pixel_size) if not (m in NEEDS_NUCLEAR and nuclear is None) and avail(m)[0]]
    return out + ["classical"]


def family(c: Candidate, cells: bool) -> str:
    """The step that draws the compared outlines: the classical watershed for grown cells."""
    used = getattr(c.seg, "used", c.method) or c.method
    grown = c.method == "classical" or used.split("+classical nuclei")[0].endswith("+classical")  # not "instanseg+classical nuclei"
    return "grown" if cells and grown else c.method


def choose(channels: np.ndarray, nuclear: int | None, cytoplasm: int | None, *, pixel_size: float | None = None, diameter: float | None = None,
           expand: float = 10.0, use: list[str] | None = None, run_model=None, progress: Callable[[Candidate], None] | None = None,
           cancelled: Callable[[], bool] = lambda: False) -> list[Candidate]:  # fmt: skip
    """Segment with every candidate method and rank them, best first (an empty list when
    ``cancelled`` says so between two methods). ``use``: the methods (default ``methods``);
    ``run_model``: as ``segment.segment``'s (tests)."""
    from vexel.core.consensus import rank
    from vexel.packs.fluo import models
    from vexel.packs.fluo.segment import segment

    cands = [Candidate(m, "经典方法" if m == "classical" else models.MODELS[m].name) for m in (use or methods(nuclear, cytoplasm, pixel_size=pixel_size))]
    for c in cands:
        if cancelled():
            return []
        t = time.monotonic()
        try:
            c.seg = segment(channels, nuclear, cytoplasm, method=c.method, diameter=diameter, expand=expand, pixel_size=pixel_size, run_model=run_model)
        except Exception as e:  # noqa: BLE001 - one method failing does not stop the others
            c.error = f"{type(e).__name__}: {e}"
        c.seconds = time.monotonic() - t
        if progress is not None:
            progress(c)
    cells = cytoplasm is not None
    shape = np.asarray(channels).shape[-2:]
    by = {c.method: c for c in cands}
    out = []
    results = {c.method: (c.labels(cells) if c.labels(cells) is not None else np.zeros(shape, np.int32)) for c in cands}
    for r in rank(results, families={c.method: family(c, cells) for c in cands}):
        c = by[r.key]
        c.score, c.same_as = r.score, r.same_as
        out.append(c)
    return out


__all__ = ["Candidate", "NEEDS_NUCLEAR", "choose", "family", "methods"]
