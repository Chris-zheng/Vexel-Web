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
==========  ==========================================================================
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["delete", "merge", "add", "erase", "split"]
KIND_NAMES = {"delete": "删除", "merge": "合并", "add": "添加", "erase": "擦除", "split": "切开"}


class ParticleEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Kind
    at: tuple[float, float] | None = None
    points: list[tuple[float, float]] | None = None
    polygon: list[tuple[float, float]] | None = None
    line: list[tuple[float, float]] | None = None
    source: str = Field("", description="how an added outline was made: 'sam:<model ref>', 'wand', 'drawn'")

    def model_post_init(self, _ctx: Any) -> None:
        need = {"delete": "at", "merge": "points", "add": "polygon", "erase": "polygon", "split": "line"}[self.kind]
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


def apply(labels: np.ndarray, edits: list[ParticleEdit | dict[str, Any]], offset: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, list[str]]:
    """Apply ``edits`` (image coordinates) to ``labels`` of a region whose top-left pixel is
    ``offset`` [x, y] in the image. Returns the new labels (1..n) and, per edit, 'applied' or
    why not."""
    from scipy import ndimage as ndi

    out = np.array(labels, np.int32, copy=True)
    ox, oy = offset
    status = []

    def loc(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] - ox, p[1] - oy)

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
            status.append("applied" if len(ks) >= 2 else "fewer than two particles at the points")
        elif e.kind == "add":
            m = _polygon_mask([loc(p) for p in e.polygon], out.shape)
            out[m] = int(out.max()) + 1
            status.append("applied" if m.any() else "outside the region")
        elif e.kind == "erase":
            m = _polygon_mask([loc(p) for p in e.polygon], out.shape)
            out[m] = 0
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
                for j, p in enumerate(big):
                    out[obj & (nearest == p)] = k if j == 0 else base + j
                done += 1
            status.append("applied" if done else "the line does not cut a particle in two")
    ids = np.unique(out)
    ids = ids[ids > 0]
    lut = np.zeros(int(out.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[out], status


__all__ = ["KIND_NAMES", "ParticleEdit", "apply"]
