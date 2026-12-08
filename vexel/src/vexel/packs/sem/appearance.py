"""How the particles in an SEM (or TEM) image look, before a method is chosen.

Secondary-electron images rarely show particles as uniformly bright or dark: the yield rises
with the surface tilt (about 1/cos), so a sphere has a bright rim and a centre that can be
close to, or darker than, the substrate. Thresholding such an image finds the rims, not the
particles. This module finds candidate particles without assuming either, reads each one's
radial profile (centre, rim band, surroundings) and votes:

===============  =========================================  ==========================
kind             profile                                    method
===============  =========================================  ==========================
filled_bright    centre and rim both above the surroundings  颗粒, bright
filled_dark      centre and rim both below                   颗粒, dark
bright_rim       rim above the surroundings, centre near it  环形颗粒, bright_rim
                 or below (much less above than the rim)
dark_rim         rim below the surroundings, centre above    环形颗粒, dark_rim
                 the rim
===============  =========================================  ==========================

It also says whether the particles are dispersed or densely packed, and their typical
diameter. Deterministic, offline, no model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

KINDS = ("filled_bright", "filled_dark", "bright_rim", "dark_rim")
KIND_NAMES = {"filled_bright": "整颗亮", "filled_dark": "整颗暗", "bright_rim": "亮边暗心", "dark_rim": "暗边亮心", "unclear": "无法确定"}
MAX_SIDE = 768  # works on a copy no larger than this
MIN_CANDIDATES = 4  # fewer than this: no judgement
MIN_SHARE = 0.55  # the winning kind's share of the votes


@dataclass
class Appearance:
    kind: str  # one of KINDS or "unclear"
    confidence: float  # the winning kind's share of the (weighted) votes
    votes: dict[str, float]
    packing: str  # "dispersed" or "dense"
    diameter: float | None  # typical particle diameter in pixels of the full image (area-weighted median)
    count: int  # candidates that voted
    coverage: float = 0.0  # share of the image the candidates cover
    reasons: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def polarity(self) -> str | None:
        """Bright or dark particles by the votes (a rim counts for its own side), even when
        the kind is unclear; None without votes."""
        b = self.votes.get("filled_bright", 0) + self.votes.get("bright_rim", 0)
        d = self.votes.get("filled_dark", 0) + self.votes.get("dark_rim", 0)
        return None if b == d == 0 else "bright" if b >= d else "dark"

    @property
    def name(self) -> str:
        return KIND_NAMES.get(self.kind, self.kind)


def _small(a: np.ndarray) -> tuple[np.ndarray, float]:
    from scipy import ndimage as ndi

    f = max(a.shape[:2]) / MAX_SIDE
    if f <= 1:
        return (a[..., :3].astype(np.float32).mean(axis=2) if a.ndim == 3 else a.astype(np.float32)), 1.0
    # Pre-decimate large images (e.g. 50 MP) via zero-copy strided slice before float32 cast & smoothing
    k = max(1, int(f // 2))
    sub = a[::k, ::k] if k > 1 else a
    if sub.ndim == 3:
        sub = sub[..., :3].astype(np.float32).mean(axis=2)
    else:
        sub = sub.astype(np.float32)
    rem = f / k
    if rem <= 1.05:
        return sub, float(k)
    return ndi.zoom(ndi.gaussian_filter(sub, 0.5 * rem), 1.0 / rem, order=1), f


def _noise(a: np.ndarray) -> float:
    d = np.diff(a, axis=1)
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2)


def _candidates(sm: np.ndarray, min_d: float) -> list[tuple[float, float, float]]:
    """Compact objects that stand out from their surroundings, either way: (cy, cx, radius).

    Both polarities are thresholded at several levels; a bright ring fills into its disc, a
    dark particle comes from the dark side. Objects found twice (same centre) keep the
    larger radius."""
    from scipy import ndimage as ndi

    lo, hi = np.percentile(sm, (2, 98))
    out: list[tuple[float, float, float]] = []
    min_area = math.pi * (0.5 * min_d) ** 2
    max_area = 0.08 * sm.size
    for q in (0.35, 0.5, 0.65):
        t = lo + q * (hi - lo)
        for fg in (sm > t, sm < t):
            if fg.mean() > 0.6:  # the background itself
                continue
            fg = ndi.binary_opening(fg, iterations=1)
            filled = ndi.binary_fill_holes(fg)
            for comp in (filled, filled & ~fg):  # the objects, and what they enclose (the centres of rims joined into a network)
                out += _compact(comp, sm, min_area, max_area)
    # merge duplicates (one particle seen at several levels or from both sides)
    out.sort(key=lambda c: -c[2])
    kept: list[tuple[float, float, float]] = []
    # Each kept disc is filed under every grid cell its bounding box touches, so a candidate is
    # compared only with the kept ones that can contain its centre. Sorted by radius, a kept one is
    # never smaller (max(k_r, 0.6 c_r) = k_r): any k with distance <= k_r has c's cell in its box.
    cell = max(8.0, float(min_d))
    grid: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    for c in out:
        near = grid.get((int(c[0] // cell), int(c[1] // cell)), ())
        if all(math.hypot(c[0] - k[0], c[1] - k[1]) > max(k[2], 0.6 * c[2]) for k in near):  # not a part of a larger one
            kept.append(c)
            r = max(c[2], 0.0)
            for gy in range(int((c[0] - r) // cell), int((c[0] + r) // cell) + 1):
                for gx in range(int((c[1] - r) // cell), int((c[1] + r) // cell) + 1):
                    grid.setdefault((gy, gx), []).append(c)
    return kept


NB = 25  # profile rings (0.1 r each) out to 2.5 r
NS = 8  # directions


def _compact(comp: np.ndarray, sm: np.ndarray, min_area: float, max_area: float) -> list[tuple[float, float, float]]:
    """The compact components of ``comp`` clear of the image border: (cy, cx, radius)."""
    from scipy import ndimage as ndi

    lab, n = ndi.label(comp)
    out: list[tuple[float, float, float]] = []
    if n == 0:
        return out
    areas = ndi.sum_labels(np.ones_like(sm), lab, np.arange(1, n + 1))
    for i, (area, s) in enumerate(zip(areas, ndi.find_objects(lab)), 1):
        if area < min_area or area > max_area or s is None:
            continue
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        if s[0].start == 0 or s[1].start == 0 or s[0].stop == sm.shape[0] or s[1].stop == sm.shape[1]:
            continue  # cut by the image border
        if area / max(h * w, 1) < 0.5 or max(h, w) / max(min(h, w), 1) > 2.5:
            continue  # not compact: a network of gaps, a clump, a streak
        cy, cx = ndi.center_of_mass(lab[s] == i)
        out.append((cy + s[0].start, cx + s[1].start, math.sqrt(area / math.pi)))
    return out


def _profile(sm: np.ndarray, occupied: np.ndarray, cy: float, cx: float, r: float) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Mean grey in rings of 0.1 r out to 2.5 r: overall and per direction (NS sectors; NaN
    off the image), and the surroundings' level (1.35-2.5 r, without other candidates'
    pixels; None when hardly any are free)."""
    R = int(math.ceil(2.5 * r)) + 1
    y0, y1 = max(int(cy) - R, 0), min(int(cy) + R + 1, sm.shape[0])
    x0, x1 = max(int(cx) - R, 0), min(int(cx) + R + 1, sm.shape[1])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    t = np.hypot(yy - cy, xx - cx) / r
    p = sm[y0:y1, x0:x1]
    rb = np.minimum((t / 0.1).astype(int), NB)
    sb = ((np.arctan2(yy - cy, xx - cx) + math.pi) / (2 * math.pi) * NS).astype(int) % NS
    k = (sb * (NB + 1) + rb).ravel()
    sums = np.bincount(k, p.ravel(), NS * (NB + 1)).reshape(NS, NB + 1)
    cnt = np.bincount(k, None, NS * (NB + 1)).reshape(NS, NB + 1)
    sect = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)[:, :NB]
    tot = cnt.sum(axis=0)
    prof = np.where(tot > 0, sums.sum(axis=0) / np.maximum(tot, 1), np.nan)[:NB]
    ring = (t >= 1.35) & (t < 2.5) & ~occupied[y0:y1, x0:x1]
    bg = float(np.median(p[ring])) if ring.sum() >= max(8, 0.15 * (t >= 1.35).sum()) else None
    return prof, sect, bg


def _ring(sect: np.ndarray, centre: float, sign: int, s: float, bg: float | None = None) -> tuple[float, float] | None:
    """A concentric bright (sign 1) or dark (-1) rim around the centre: in most directions the
    profile peaks at about the same radius (0.5-1.9 r), clearly above the centre and above a
    dip just past it, and beyond the background ``bg`` (when known). Returns (the rim's radius, its height over the higher of centre and
    dip, in noise units) or None."""
    radii, heights, outs = [], [], []
    for q in sign * sect:
        seg = q[5:19]
        if np.isnan(seg).all():
            continue
        j = int(np.nanargmax(seg)) + 5
        after = q[j + 1 : j + 8]
        if after.size == 0 or np.isnan(after).all():
            continue
        dip = float(np.nanmin(after))
        if q[j] - sign * centre > 2.5 * s and q[j] - dip > 2.0 * s:
            radii.append(j)
            heights.append(q[j] - max(sign * centre, dip))
            outs.append(dip)
    if len(radii) < 0.75 * NS:
        return None
    rr = np.array(radii, float)
    if np.percentile(rr, 75) - np.percentile(rr, 25) > max(2.0, 0.25 * np.median(rr)):
        return None  # peaks at scattered radii: the gaps between neighbours, not a rim
    peak = float(np.median(sign * sect[:, int(np.median(rr))]))
    out = float(np.median(outs))
    if sign * centre - out >= 0.5 * (peak - out):
        return None  # the centre is nearly as bright (dark) as the rim: a filled particle with an edge
    if bg is not None and peak - sign * bg < 2.5 * s:
        return None  # the "rim" is no brighter (darker) than the background: gaps between packed particles, not a rim
    if out - sign * centre > peak - out:
        return None  # the centre lies further below the outside than the rim above it: a dark (bright) particle with a fringe (TEM defocus)
    return (float(np.median(rr)) + 1.5) / 10, float(np.median(heights)) / s


def _classify(prof: np.ndarray, sect: np.ndarray, bg: float | None, noise: float) -> tuple[str, float, float]:
    """One candidate's kind, its weight (how clearly it shows, 0-1) and its outer radius (in r).

    A concentric rim (see ``_ring``) makes it rimmed: the candidate was the rim's disc or
    the inner part of the particle, whose outer edge lies past the rim. Otherwise the
    candidate is filled and compared with its surroundings (centre 0-0.4 r)."""
    s = max(noise, 1e-6)
    centre = float(np.nanmean(prof[0:4]))
    found = [(k, _ring(sect, centre, sign, s, bg)) for sign, k in ((1, "bright_rim"), (-1, "dark_rim"))]
    found = [(k, v) for k, v in found if v is not None]
    if found:
        k, (edge, h) = max(found, key=lambda kv: kv[1][1])
        return k, min(h / 4, 1.0), edge
    if bg is None:
        return "unclear", 0.0, 1.0
    c = centre - bg
    if c > 2 * s:
        return "filled_bright", min(c / (4 * s), 1.0), 1.0
    if c < -2 * s:
        return "filled_dark", min(-c / (4 * s), 1.0), 1.0
    return "unclear", 0.0, 1.0


def appearance(image: np.ndarray, *, mask: np.ndarray | None = None, min_diameter: float = 6.0) -> Appearance:
    """Classify how the particles in ``image`` (the micrograph without its data bar) look.
    ``mask``: pixels to leave out (True = ignore). ``min_diameter`` in pixels of ``image``."""
    from scipy import ndimage as ndi

    raw_shape = image.shape[:2]
    a, f = _small(image)
    lo, hi = np.percentile(a, (1, 99))
    a = (a - lo) / max(hi - lo, 1e-12)
    noise = _noise(a)
    sm = ndi.gaussian_filter(a, 1.5)
    noise_sm = max(noise / 3.0, 1e-4)  # a 1.5-px Gaussian divides white noise by about 3 (per pixel)
    if mask is not None:
        m = np.asarray(mask, bool)
        if m.shape != raw_shape:
            return Appearance("unclear", 0.0, {}, "dispersed", None, 0, 0.0, ["掩膜大小与图像不符"])
        if f > 1:
            ys = np.linspace(0, m.shape[0] - 1, a.shape[0]).round().astype(int)
            xs = np.linspace(0, m.shape[1] - 1, a.shape[1]).round().astype(int)
            m = m[np.ix_(ys, xs)]
    cands = _candidates(sm, max(min_diameter / f, 4.0))
    if mask is not None:
        cands = [c for c in cands if not m[min(int(c[0]), m.shape[0] - 1), min(int(c[1]), m.shape[1] - 1)]]
    if len(cands) < MIN_CANDIDATES:
        return Appearance("unclear", 0.0, {}, "dispersed", None, len(cands), 0.0, [f"只找到 {len(cands)} 个候选颗粒，无法判断外观"])
    occupied = np.zeros(sm.shape, bool)
    yy, xx = np.ogrid[: sm.shape[0], : sm.shape[1]]
    for cy, cx, r in cands:
        y0, y1, x0, x1 = int(max(cy - r - 1, 0)), int(min(cy + r + 2, sm.shape[0])), int(max(cx - r - 1, 0)), int(min(cx + r + 2, sm.shape[1]))
        occupied[y0:y1, x0:x1] |= (yy[y0:y1] - cy) ** 2 + (xx[:, x0:x1] - cx) ** 2 <= (1.1 * r) ** 2
    global_bg = float(np.median(sm[~occupied])) if (~occupied).sum() > 0.1 * sm.size else None
    votes = {k: 0.0 for k in KINDS}
    free = []
    sizes: list[float] = []
    for cy, cx, r in cands:
        prof, sect, bg = _profile(sm, occupied, cy, cx, r)
        free.append(bg is not None)
        if bg is None:
            bg = global_bg
        if np.isnan(prof[:11]).any():
            continue
        kind, w, edge = _classify(prof, sect, bg, noise_sm)
        if kind in votes:
            votes[kind] += w * (edge * r) ** 2  # by area: a few large particles outweigh specks
            sizes.append(edge * r)
    total = sum(votes.values())
    radii = np.sort(np.array(sizes or [c[2] for c in cands]))
    w = np.cumsum(radii**2)
    diameter = float(2 * radii[int(np.searchsorted(w, 0.5 * w[-1]))] * f)  # area-weighted median: specks do not set it
    covered = float(occupied.mean())
    dense = covered > 0.35 or float(np.mean(free)) < 0.5
    packing = "dense" if dense else "dispersed"
    reasons = [f"{len(cands)} 个候选颗粒，典型直径约 {diameter:.0f} 像素，{'排列密集' if dense else '分散'}（覆盖 {covered:.0%}）"]
    if total <= 0:
        return Appearance("unclear", 0.0, votes, packing, diameter, len(cands), covered, reasons + ["候选颗粒与周围的灰度差接近噪声"])
    shares = {k: round(v / total, 3) for k, v in votes.items()}
    k1 = max(shares, key=shares.get)
    kind = k1 if shares[k1] >= MIN_SHARE else "unclear"
    ranked = sorted(shares.items(), key=lambda kv: -kv[1])
    reasons.append("外观投票：" + "、".join(f"{KIND_NAMES[k]} {v:.0%}" for k, v in ranked if v > 0))
    return Appearance(kind, float(shares[k1]), shares, packing, diameter, len(cands), covered, reasons)


SPARSE = 0.05  # candidates covering less than this share of the image: sparse specks


def recommendation(app: Appearance) -> tuple[str, dict[str, Any], str] | None:
    """The method (a preset key), its parameters and the reason, for this appearance; None
    when it is unclear.

    Measured on EMPS and synthetic SE images (docs/sem_segmentation_review.md): bright
    filled particles are outlined best by the edge barrier (叠压晶体), except sparse specks,
    where it misses the small ones and a threshold is better; dark filled particles by a
    threshold (the edge barrier on dark particles scores the same on average); rimmed
    particles by the ring method."""
    if app.kind == "unclear":
        return None
    d = app.diameter or 0.0
    share = f"{app.confidence:.0%} 的候选颗粒如此"
    if app.kind == "filled_bright" and app.coverage >= SPARSE:
        p: dict[str, Any] = {"feature": "bright"}
        if d:
            p["min_diameter"] = round(max(4.0, 0.35 * d), 1)
        return "particles_edge", p, f"颗粒整颗亮（{share}），占图 {app.coverage:.0%}：按亮边与缝隙划界比灰度阈值更稳，挨在一起的颗粒也能分开"
    if app.kind == "filled_bright":
        return "particles", {"feature": "bright"}, f"颗粒整颗亮（{share}），颗粒稀疏：按灰度阈值分割亮色颗粒"
    if app.kind == "filled_dark":
        return "particles", {"feature": "dark"}, f"颗粒整颗暗（{share}）：按灰度阈值分割暗色颗粒"
    p = {"rim_polarity": app.kind}
    if d:
        p["min_diameter"] = round(max(4.0, 0.35 * d), 1)
    if app.kind == "bright_rim":
        return "particles_rim", p, f"颗粒亮边暗心（{share}）：灰度阈值只会分出亮边，用环形颗粒方法沿亮边找外缘"
    return "particles_rim", p, f"颗粒暗边亮心（{share}）：灰度阈值只会分出暗边，用环形颗粒方法沿暗边找外缘"


__all__ = ["Appearance", "KINDS", "KIND_NAMES", "appearance", "recommendation"]
