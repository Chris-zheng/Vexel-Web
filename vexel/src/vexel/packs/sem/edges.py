"""One definition of a particle's edge, whatever found the particle.

In a secondary-electron image a particle's edge is not a step between two grey levels: the
yield peaks on the steep rim and falls off outside it over the electrons' interaction range,
which grows with the beam energy. A threshold, a watershed or SAM each put the outline
somewhere on that flank, so the same particle measures differently with different methods,
microscopes and voltages.

Vexel's rule (recorded with every measurement that uses it): along rays from the particle's
centre, the edge is where the grey level, going outwards from the rim's crest (or the
particle's plateau), has fallen **a quarter of the way to the level just outside**.

Why a quarter, not the half maximum used for blurred steps: the SE rim is a narrow bright
line at the edge rather than a step, and blurring a line moves its half maximum outwards by
about 1.2 blur widths - more at higher voltage. On simulated SE images of the same particles
at three interaction ranges (0.5, 1.5, 3 px; docs/sem_segmentation_review.md) the quarter
level kept each particle's diameter within 2.5-5.8 % across them (bias within +-4.5 %), the
half maximum within 8-15 % and the crest itself within 1-4.5 % but 6-12 % too small.

On real images outlined by hand (EMPS, mostly TEM) the rule raised the median diameter
error from 9 % to 16 %: people draw the visible outer edge. So it is a setting
(``edge_rule``), off by default - for comparing the same kind of sample across voltages and
microscopes - until real reference particles of known size settle it.

``outer_edge`` redraws each particle's outline this way and keeps the original radius in
directions where the flank is not clear (a neighbour, a gap, noise).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

LEVEL = 0.25  # share of the fall from the crest to the outside level
RULE = "外缘统一定义：沿颗粒中心向外的射线，从亮边（或颗粒内部）的峰值向外侧灰度下降 1/4 处"
K = 64  # rays per particle
STEP = 0.25  # px along a ray
MIN_STEP = 3.0  # the flank must fall by at least this many noise units


def _noise(g: np.ndarray) -> float:
    d = np.diff(g, axis=1)
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2)


def outer_edge(image: np.ndarray, labels: np.ndarray, *, feature: str = "bright", mask: np.ndarray | None = None,
               level: float = LEVEL) -> tuple[np.ndarray, dict[str, Any]]:  # fmt: skip
    """Labels with every particle's outline at ``level`` of its outer flank's fall, and a
    summary (particles redrawn, share of rays where the flank was clear). ``feature``: the
    particles (or their rims) are "bright" or "dark" against what lies outside."""
    from scipy import ndimage as ndi
    from skimage.draw import polygon

    g = np.asarray(image, np.float32)
    if g.ndim == 3:
        g = g[..., :3].mean(-1)
    g = ndi.gaussian_filter(g, 0.7)
    sign = 1.0 if feature != "dark" else -1.0
    noise = max(_noise(g), 1e-6)
    lab = np.asarray(labels, np.int32)
    h, w = lab.shape
    out = np.zeros_like(lab)
    dist = np.full(lab.shape, np.inf, np.float32)  # normalised distance to the owning centre, for overlaps
    ang = np.arange(K) * 2 * math.pi / K
    ca, sa = np.cos(ang), np.sin(ang)
    redrawn, clear_rays, all_rays = 0, 0, 0
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        own = lab[sl] == i
        area = float(own.sum())
        if area < 12:
            out[sl][own] = i
            continue
        ys, xs = np.nonzero(own)
        cy, cx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
        r0 = math.sqrt(area / math.pi)
        rs = np.arange(0.0, 2.0 * r0 + 2.0, STEP)
        X = cx + ca[:, None] * rs[None, :]
        Y = cy + sa[:, None] * rs[None, :]
        P = sign * ndi.map_coordinates(g, [Y.ravel(), X.ravel()], order=1, mode="nearest").reshape(K, len(rs))
        L = ndi.map_coordinates((lab == i).astype(np.float32), [Y.ravel(), X.ravel()], order=0, mode="constant").reshape(K, len(rs))
        # the original outline's radius per ray (the last sample still inside)
        inside = L > 0.5
        orig = np.where(inside.any(axis=1), rs[np.maximum(inside.shape[1] - 1 - np.argmax(inside[:, ::-1], axis=1), 0)], r0)
        radii = orig.copy()
        lo, hi = np.searchsorted(rs, 0.3 * r0), np.searchsorted(rs, 1.35 * r0)
        ok = np.zeros(K, bool)
        for k in range(K):
            if hi <= lo + 1:
                break
            j = lo + int(np.argmax(P[k, lo:hi]))  # the rim's peak (or the plateau's brightest point)
            peak = P[k, j]
            end = min(len(rs), j + int(0.8 * r0 / STEP) + 2)
            if end <= j + 2:
                continue
            seg = P[k, j + 1 : end]
            m = int(np.argmin(seg))
            outside = seg[m]
            if peak - outside < MIN_STEP * noise:
                continue
            half = peak - level * (peak - outside)
            below = np.nonzero(seg[: m + 1] <= half)[0]
            if below.size == 0:
                continue
            q = int(below[0]) + j + 1
            a0, a1 = P[k, q - 1], P[k, q]
            t = (a0 - half) / (a0 - a1) if a0 != a1 else 0.0
            r = rs[q - 1] + t * STEP
            if 0.5 * orig[k] <= r <= 1.6 * orig[k] + 2:  # far from the method's outline: a neighbour, not this edge
                radii[k] = r
                ok[k] = True
        all_rays += K
        clear_rays += int(ok.sum())
        if ok.sum() < K // 2:  # the flank is unclear in most directions: keep the outline as found
            take = own & (dist[sl] > 0)
            out[sl][take] = i
            continue
        # smooth along the outline (a circular median, then a mean), rays without a clear flank keep their own radius
        pad = np.concatenate([radii[-2:], radii, radii[:2]])
        med = np.array([np.median(pad[k : k + 5]) for k in range(K)])
        radii = np.convolve(np.concatenate([med[-1:], med, med[:1]]), np.ones(3) / 3, mode="valid")
        py, px = cy + sa * radii, cx + ca * radii
        rr, cc = polygon(py + 0.5, px + 0.5, (h, w))  # pixel centres inside the polygon
        if rr.size == 0:
            continue
        d = np.hypot(rr - cy, cc - cx) / max(r0, 1.0)
        better = d < dist[rr, cc]
        rr, cc, d = rr[better], cc[better], d[better]
        out[rr, cc] = i
        dist[rr, cc] = d
        redrawn += 1
    if mask is not None:
        out[np.asarray(mask, bool)] = 0
    return out, {"rule": RULE if level == LEVEL else f"{RULE}（此处 {level:g}）", "redrawn": redrawn, "clear_rays": clear_rays / all_rays if all_rays else 0.0}


__all__ = ["LEVEL", "RULE", "outer_edge"]
