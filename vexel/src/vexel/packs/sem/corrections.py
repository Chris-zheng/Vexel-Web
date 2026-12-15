"""Corrections to an automatic particle measurement: the person's edits to the particles found
(by the threshold or a model), kept in the analysis (``AnalysisSpec.edits``) and applied every
time it is recomputed, so image + settings + corrections always give the same particles. The
corrected particles are also annotations: ``vexel.packs.sem.annotate`` packs them for training.

Edits, in image pixels ``[x, y]`` (objects named by a point on them, never by number):

==========  ==========================================================================
delete      remove the particle under ``at`` (dust, a false detection)
merge       join the particles under ``points`` (one particle found as two)
add         a new particle with the outline ``polygon`` (missed; from a click with
            Segment Anything, the magic wand, or drawn): it is on top of what was there
erase       clear the pixels inside ``polygon`` (trim an outline)
split       cut along the line ``line`` (two touching particles found as one): each
            particle the line crosses is split into its pieces, the line's pixels go to
            the nearest piece
classify    give the particle under ``at`` the class ``cls``
background  the pixels inside ``polygon`` (less its ``holes``) are background, said so by the person: the
            particles there are cleared (as ``erase``) and, in a region not marked
            complete, these pixels are known background for training
confirm     the person looked at the particle under ``at`` (or every particle mostly inside
            ``polygon``) and it is right as found: it counts as reviewed
==========  ==========================================================================

Reviewed particles (``Applied.reviewed``): a particle a person added, changed (merged, split,
trimmed, given a class) or confirmed; particles found automatically and left alone are not,
unless the base outlines themselves came from a person (``base_reviewed``: imported ground
truth). Training gives unreviewed particles less weight, and held-back testing leaves them out
(``vexel.packs.sem.annotate``): an automatic result nobody looked at is not ground truth.

Classes (``vexel.packs.sem.classes``): 0 is the background, 1.. the record's particle classes. An
added particle has the class ``cls`` (default 1); found particles start as class 1, or as the
class a model with a class output gave them; pieces of a split particle keep its class, merged
particles take the first one's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["delete", "merge", "add", "erase", "split", "classify", "background", "confirm"]
KIND_NAMES = {"delete": "删除", "merge": "合并", "add": "添加", "erase": "擦除", "split": "切开", "classify": "改类别", "background": "背景", "confirm": "确认"}


class ParticleEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Kind
    at: tuple[float, float] | None = None
    points: list[tuple[float, float]] | None = None
    polygon: list[tuple[float, float]] | None = None
    line: list[tuple[float, float]] | None = None
    source: str = Field("", description="how an added outline was made: 'sam:<model ref>', 'wand', 'drawn'")
    cls: int | None = Field(None, ge=1, le=63, description="add, classify: the particle's class (1.. the record's classes)")
    holes: list[list[tuple[float, float]]] | None = Field(None, description="background: parts inside ``polygon`` that were not painted")

    def model_post_init(self, _ctx: Any) -> None:
        need = {"delete": "at", "merge": "points", "add": "polygon", "erase": "polygon", "split": "line", "classify": "at",
                "background": "polygon", "confirm": "at" if self.polygon is None else "polygon"}[self.kind]  # fmt: skip
        if self.kind == "classify" and self.cls is None:
            raise ValueError("classify needs cls")
        value = getattr(self, need)
        if value is None or (need == "points" and len(value) < 2) or (need == "polygon" and len(value) < 3) or (need == "line" and len(value) < 2):
            raise ValueError(f"{self.kind} needs {need}")


def _at(labels: np.ndarray, p: tuple[float, float]) -> int:
    x, y = int(round(p[0])), int(round(p[1]))
    return int(labels[y, x]) if 0 <= y < labels.shape[0] and 0 <= x < labels.shape[1] else 0


def _polygon_mask(poly: list[tuple[float, float]], shape: tuple[int, int]) -> np.ndarray:
    from skimage.draw import polygon

    pts = np.asarray(poly, float)
    rr, cc = polygon(pts[:, 1], pts[:, 0], shape=shape)
    m = np.zeros(shape, bool)
    m[rr, cc] = True
    return m


def _line_mask(line: list[tuple[float, float]], shape: tuple[int, int]) -> np.ndarray:
    from scipy import ndimage as ndi
    from skimage.draw import line as draw_line

    m = np.zeros(shape, bool)
    for (x0, y0), (x1, y1) in zip(line[:-1], line[1:]):
        rr, cc = draw_line(int(round(y0)), int(round(x0)), int(round(y1)), int(round(x1)))
        ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        m[rr[ok], cc[ok]] = True
    return ndi.binary_dilation(m, structure=np.ones((2, 2), bool))  # 8-connected objects cannot leak through a 1-px line


@dataclass
class Applied:
    labels: np.ndarray  # (H, W) int32, 1..n
    status: list[str]  # per edit: "applied" or why not
    classes: np.ndarray  # (n + 1,) class of each particle (index 0: background, 0)
    background: np.ndarray  # (H, W) bool: painted as background by the person (no particle there)
    reviewed: np.ndarray | None = None  # (n + 1,) bool: a person added, changed or confirmed the particle (index 0: False)


def apply(labels: np.ndarray, edits: list[ParticleEdit | dict[str, Any]], offset: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, list[str]]:
    """Apply ``edits`` (image coordinates) to ``labels`` of a region whose top-left pixel is
    ``offset`` [x, y] in the image. Returns the new labels (1..n) and, per edit, 'applied' or
    why not."""
    a = apply_full(labels, edits, offset)
    return a.labels, a.status


def apply_full(labels: np.ndarray, edits: list[ParticleEdit | dict[str, Any]], offset: tuple[float, float] = (0.0, 0.0),
               classes: np.ndarray | None = None, base_reviewed: bool = False) -> Applied:  # fmt: skip
    """``apply``, keeping each particle's class (``classes``: of the given labels, index = label;
    default all 1), the pixels painted as background and which particles a person reviewed
    (``base_reviewed``: the given labels already are, e.g. imported ground truth)."""
    from scipy import ndimage as ndi

    out = np.array(labels, np.int32, copy=True)
    n0 = int(out.max()) if out.size else 0
    cls = np.ones(n0 + 1, np.int32)
    if classes is not None:
        given = np.asarray(classes, np.int32)[: n0 + 1]
        cls[: len(given)] = np.maximum(given, 1)
    cls[0] = 0
    rev = np.full(n0 + 1, bool(base_reviewed))
    rev[0] = False
    bg = np.zeros(out.shape, bool)
    ox, oy = offset
    status = []

    def loc(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] - ox, p[1] - oy)

    def grow(n: int) -> None:
        nonlocal cls, rev
        if n >= len(cls):
            cls = np.concatenate([cls, np.ones(n + 1 - len(cls), np.int32)])
        if n >= len(rev):
            rev = np.concatenate([rev, np.zeros(n + 1 - len(rev), bool)])

    for raw in edits:
        e = raw if isinstance(raw, ParticleEdit) else ParticleEdit.model_validate(raw)
        if e.kind == "delete":
            k = _at(out, loc(e.at))
            if k:
                out[out == k] = 0
            status.append("applied" if k else "no particle at the point")
        elif e.kind == "merge":
            ks = sorted({_at(out, loc(p)) for p in e.points} - {0})
            for k in ks[1:]:
                out[out == k] = ks[0]
            if len(ks) >= 2:
                rev[ks[0]] = True
            status.append("applied" if len(ks) >= 2 else "fewer than two particles at the points")
        elif e.kind == "add":
            m = _polygon_mask([loc(p) for p in e.polygon], out.shape)
            k = int(out.max()) + 1
            out[m] = k
            grow(k)
            cls[k] = e.cls or 1
            rev[k] = True
            bg[m] = False
            status.append("applied" if m.any() else "outside the region")
        elif e.kind == "classify":
            k = _at(out, loc(e.at))
            if k:
                cls[k] = int(e.cls)
                rev[k] = True
            status.append("applied" if k else "no particle at the point")
        elif e.kind == "confirm":
            if e.polygon is not None:
                m = _polygon_mask([loc(p) for p in e.polygon], out.shape)
                ids, inside = np.unique(out[m], return_counts=True)
                sizes = np.bincount(out.ravel(), minlength=int(out.max()) + 1)
                ks = [int(k) for k, c in zip(ids, inside) if k and c * 2 >= sizes[k]]
            else:
                k = _at(out, loc(e.at))
                ks = [k] if k else []
            for k in ks:
                rev[k] = True
            status.append("applied" if ks else "no particle at the point")
        elif e.kind in ("erase", "background"):
            m = _polygon_mask([loc(p) for p in e.polygon], out.shape)
            for hole in e.holes or []:
                if len(hole) >= 3:
                    m &= ~_polygon_mask([loc(p) for p in hole], out.shape)
            hit = set(np.unique(out[m]).tolist()) - {0}
            out[m] = 0
            for k in hit:
                if (out == k).any():  # trimmed, not cleared: the person shaped what is left
                    rev[k] = True
            if e.kind == "background":
                bg |= m
            status.append("applied" if m.any() else "outside the region")
        else:  # split
            cut = _line_mask([loc(p) for p in e.line], out.shape)
            done = 0
            for k in sorted(set(np.unique(out[cut]).tolist()) - {0}):
                obj = out == k
                pieces, n = ndi.label(obj & ~cut)
                if n < 2:
                    continue
                sizes = np.bincount(pieces.ravel())[1:]
                big = np.nonzero(sizes >= 4)[0] + 1  # crumbs along the line go back to the nearest piece
                if len(big) < 2:
                    continue
                keep = np.where(np.isin(pieces, big), pieces, 0)
                _, (iy, ix) = ndi.distance_transform_edt(keep == 0, return_indices=True)
                nearest = keep[iy, ix]
                base = int(out.max())
                grow(base + len(big))
                for j, p in enumerate(big):
                    out[obj & (nearest == p)] = k if j == 0 else base + j
                    cls[k if j == 0 else base + j] = cls[k]
                    rev[k if j == 0 else base + j] = True
                done += 1
            status.append("applied" if done else "the line does not cut a particle in two")
    ids = np.unique(out)
    ids = ids[ids > 0]
    lut = np.zeros(int(out.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    grow(int(out.max()))
    return Applied(lut[out], status, np.concatenate([[0], cls[ids]]).astype(np.int32), bg & (out == 0),
                   np.concatenate([[False], rev[ids]]).astype(bool))  # fmt: skip


__all__ = ["KIND_NAMES", "Applied", "ParticleEdit", "apply", "apply_full"]
