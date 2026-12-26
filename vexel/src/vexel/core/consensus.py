"""Consensus selection: of several segmentations of the same image, the one the others agree
with most (docs/plan_segmentation_quality.md, S1).

Every candidate's objects are matched against every other candidate's (F1 at IoU 0.5, as
``core.instances.evaluate``, averaged over both directions); a candidate's score is its mean F1
against the other candidates that found something. Ties go to the earlier candidate (put the
preferred one first). Candidates with no objects score -1 and come last.

Two different methods finding the same objects is the evidence, so near-identical results are
not joined before scoring: joining them was tried and lost the right answer whenever two methods
found it and two wrong ones agreed on a little noise. They are only marked (``same_as``, F1 at
least ``same``) so a list of candidates can show them as one.

Candidates that share a step that decides their outlines are not independent (fluorescence cells
grown from the nuclei by the same watershed, whatever found the nuclei): ``families`` names that
step, and a candidate's score then counts each other family once (its mean agreement with that
family's members) and its own family not at all. With fewer than three families that found
something, agreement cannot decide between them (two opinions, no majority): the candidates keep
the order they were given in (put the prior preference first). On BBBC007 whole cells the
classical cells and StarDist's grown cells otherwise outvoted InstanSeg (AP50 0.24 against 0.50).

No ground truth and no clicks: on the EMPS test set (99 TEM images) this picked a method with
mean F1 0.64 against the hand outlines, against 0.48 for the appearance-based recommendation;
on 153 SEM images (NFFA) 0.67 against 0.50 (simulated with the benchmark's methods). With the
candidates the window makes (no true particle size): EMPS 0.59 against 0.44, NFFA 0.66 against
0.50 (docs/plan_segmentation_quality.md 1.5).

numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SAME = 0.9  # F1 between two candidates at or above which they count as the same result


@dataclass
class Ranked:
    key: str
    score: float  # mean F1 against the other candidates that found something; -1: found nothing
    objects: int
    same_as: list[str] = field(default_factory=list)  # other candidates with (nearly) the same result


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """F1 at IoU 0.5 between two label maps (0 background); 0 when either is empty."""
    from vexel.core.instances import evaluate

    if not a.max() or not b.max():
        return 0.0
    return float(evaluate(a, b)["f1"])


def rank(results: dict[str, np.ndarray], same: float = SAME, families: dict[str, str] | None = None) -> list[Ranked]:
    """``results``: candidate key -> label map, all of the same image. Best first. ``families``:
    candidate key -> the shared step it depends on (default: each its own)."""
    keys = list(results)
    found = {k: int(len(np.unique(results[k])) - 1) if results[k].max() else 0 for k in keys}
    live = [k for k in keys if found[k]]
    f1 = np.eye(len(live))
    for i in range(len(live)):
        for j in range(i + 1, len(live)):
            v = 0.5 * (agreement(results[live[i]], results[live[j]]) + agreement(results[live[j]], results[live[i]]))
            f1[i, j] = f1[j, i] = v
    n = len(live)
    fam = [(families or {}).get(k, k) for k in live]
    groups = {f: [j for j in range(n) if fam[j] == f] for f in dict.fromkeys(fam)}

    def vote(i: int) -> float:
        others = [float(np.mean([f1[i, j] for j in g])) for f, g in groups.items() if f != fam[i]]
        if not others:  # one family: how much its members agree, for display only
            others = [float(f1[i, j]) for j in range(n) if j != i]
        return float(np.mean(others)) if others else 1.0

    score = [vote(i) for i in range(n)]
    decides = len(groups) >= 3
    order = sorted(range(n), key=lambda i: (-score[i], i)) if decides else list(range(n))
    out = [Ranked(live[i], round(score[i], 4), found[live[i]], [live[j] for j in range(n) if j != i and f1[i, j] >= same]) for i in order]
    return out + [Ranked(k, -1.0, 0) for k in keys if not found[k]]


def best(results: dict[str, np.ndarray], same: float = SAME, families: dict[str, str] | None = None) -> str | None:
    """The first-ranked candidate, or None when every candidate found nothing."""
    r = rank(results, same, families)
    return r[0].key if r and r[0].score >= 0 else None


__all__ = ["SAME", "Ranked", "agreement", "best", "rank"]
