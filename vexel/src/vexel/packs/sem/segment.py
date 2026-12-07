"""Segmentation built for secondary-electron images of packed, overlapping particles, and for
cells bounded by a dark membrane ring (ported from the web workbench's engine, ``web/src/
engine/semParticles.ts`` and ``hierarchicalSeg.ts``, then tuned on real micrographs).

**Edge-barrier watershed** (``edge_labels``). In an SE image a particle's outline is a bright
rim (edge effect) next to a dark crevice or cast shadow, not a step between two flat greys: a
threshold either joins packed particles or cuts their shaded faces apart. Here every pixel
gets a *barrier* strength in 0-1 from three cues, each normalised by its 95th percentile:

- the grey-level gradient (fine and coarse scale),
- a bright ridge (the SE rim) or a dark valley (the crevice between touching particles), at
  two scales, plus how much brighter or darker the pixel is than its neighbourhood.

Particle cores are where the barrier is low; the largest cores give seeds (peaks of their
distance map, merged when no barrier lies between them), and a marker watershed on the
barrier grows each seed to the strongest edge around it. Finally neighbouring pieces whose
shared border is weak - two halves of one shaded crystal face - are merged (region
adjacency, weakest borders first).

**Ring-shaped particles** (``rim_labels``): a bright rim around a dark centre or the reverse
(hollow spheres, capsids, vesicles): the rim as a ridge, gaps closed, each enclosed centre
grown out to the rim's outer edge.

**Membrane rings** (``ring_parents``): large cells outlined by a dark membrane. Circles whose
rim is darker than both sides (a valley) over most of their length are searched on a reduced
image; each is then snapped to the membrane by dynamic programming in polar coordinates (the
closed path through the darkest valley with a smooth radius), and kept when the valley holds
along most of the path.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from vexel.packs.sem.process import IMAGE_DTYPE


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """a[y + dy, x + dx] with the edges repeated."""
    p = max(abs(dy), abs(dx))
    if p == 0:
        return a
    ap = np.pad(a, p, mode="edge")
    h, w = a.shape
    return ap[p + dy : p + dy + h, p + dx : p + dx + w]


def _p(v: np.ndarray, q: float) -> float:
    step = max(1, v.size // 1_000_000)
    return float(np.percentile(v.ravel()[::step], q))


def _noise(sm: np.ndarray, fg: np.ndarray) -> float:
    """The smoothed image's pixel noise (robust, from neighbouring-pixel differences on the
    foreground, else everywhere)."""
    d = np.diff(sm, axis=1)
    m = fg[:, 1:] & fg[:, :-1]
    v = d[m] if m.sum() > 1000 else d.ravel()
    if v.size > 2_000_000:
        v = v[:: v.size // 1_000_000]
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) / math.sqrt(2)


def _scale(x: np.ndarray, fg: np.ndarray, floor: float) -> float:
    """95th percentile of ``x`` on the foreground, at least ``floor`` and 8 (grey levels)."""
    v = x[fg]
    if v.size > 2_000_000:
        v = v[:: v.size // 1_000_000]
    return max(8.0, floor, float(np.percentile(v, 95)) if v.size else 0.0)


def to_grey255(a: np.ndarray, feature: str = "bright") -> np.ndarray:
    """0-255 (0.5 and 99.5 percentiles), the feature bright."""
    a = np.asarray(a, np.float32)
    lo, hi = _p(a, 0.5), _p(a, 99.5)
    g = np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255
    return 255 - g if feature == "dark" else g


BAND_PIXELS = 4_000_000  # the local cues of larger images are computed a band of rows at a time (memory)
HALO = 64  # rows around a band: more than the cues reach (the neighbourhood mean: 42 + 5 rows)


def _bands(rows: int, cols: int, halo: int) -> list[tuple[int, int, int, int]]:
    """(y0, y1, a0, a1): band rows [y0, y1) computed from rows [a0, a1) (the band and its halo,
    clipped to the image, so the image's own edges are treated as before)."""
    step = max(256, BAND_PIXELS // max(cols, 1))
    return [(y0, min(rows, y0 + step), max(0, y0 - halo), min(rows, y0 + step + halo)) for y0 in range(0, rows, step)]


def barrier_map(g: np.ndarray, *, min_diameter: float = 16.0, edge_strength: float = 0.7, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(barrier 0-1, foreground, smoothed grey) of a 0-255 image whose particles are bright.

    The image-wide numbers (thresholds, percentiles, noise, the cues' scales) come from the
    whole image; the local cues are computed a band of rows at a time with a halo wider than
    they reach, so the result is the same as computing them on the whole image at once, with a
    few full-size arrays instead of about 25 (50 MP: about 5 GB less)."""
    from scipy import ndimage as ndi

    sm = ndi.gaussian_filter(ndi.median_filter(g, 3), 1.0).astype(np.float32)  # edge-preserving enough at this radius
    coarse = ndi.gaussian_filter(sm, 1.0)
    r = int(max(10, min(42, round(min_diameter * 1.1))))
    local = ndi.uniform_filter(sm, 2 * r + 1)
    # foreground: everything but deep crevices (and, where particles pack edge to edge, cast shadows)
    from skimage.filters import threshold_otsu

    t_otsu = float(threshold_otsu(sm[:: max(1, sm.shape[0] // 1000), :: max(1, sm.shape[1] // 1000)]))
    p05, p10, p50, p90 = (_p(sm, q) for q in (5, 10, 50, 90))
    dyn = max(12.0, p90 - p10)
    packed = (p50 - p10) / dyn > 0.34
    if packed:
        crevice = p05 + 0.26 * max(10.0, t_otsu - p05)
        fg = (sm >= crevice) & ~((sm < local - max(20.0, dyn * 0.22)) & (sm < t_otsu * 0.78))
    else:
        fg = sm >= t_otsu
    if mask is not None:
        fg &= ~mask
    rows, cols = sm.shape
    bands = _bands(rows, cols, HALO)
    # cues, band by band
    grad = np.empty_like(sm)
    rim = np.empty_like(sm)
    valley = np.empty_like(sm)
    for y0, y1, a0, a1 in bands:
        s_, c_, l_ = sm[a0:a1], coarse[a0:a1], local[a0:a1]
        i0, i1 = y0 - a0, y1 - a0
        gx = (_shift(s_, 0, 1) - _shift(s_, 0, -1)) * 0.5
        gy = (_shift(s_, 1, 0) - _shift(s_, -1, 0)) * 0.5
        g_fine = np.hypot(gx, gy)
        g_coarse = np.hypot(_shift(c_, 0, 2) - _shift(c_, 0, -2), _shift(c_, 2, 0) - _shift(c_, -2, 0)) * 0.25
        grad[y0:y1] = np.maximum(g_fine, 0.95 * g_coarse)[i0:i1]
        del gx, gy, g_fine, g_coarse
        c2 = 2 * s_

        def ridges(d: int, dd: int, s_: np.ndarray = s_, c2: np.ndarray = c2) -> list[np.ndarray]:
            return [c2 - _shift(s_, 0, -d) - _shift(s_, 0, d), c2 - _shift(s_, -d, 0) - _shift(s_, d, 0),
                    c2 - _shift(s_, -dd, -dd) - _shift(s_, dd, dd), c2 - _shift(s_, -dd, dd) - _shift(s_, dd, -dd)]  # fmt: skip

        r2, r4 = ridges(2, 2), ridges(4, 3)
        ridge2 = np.maximum.reduce([np.maximum(x, 0) for x in r2])
        ridge4 = np.maximum.reduce([np.maximum(x, 0) for x in r4])
        val2 = np.maximum.reduce([np.maximum(-x, 0) for x in r2])
        val4 = np.maximum.reduce([np.maximum(-x, 0) for x in r4])
        rim[y0:y1] = (np.maximum(ridge2, 0.85 * ridge4) * 0.62 + np.maximum(s_ - l_, 0) * 0.38)[i0:i1]
        valley[y0:y1] = (np.maximum(val2, 0.85 * val4) * 0.65 + np.maximum(l_ - s_, 0) * 0.35)[i0:i1]
        del r2, r4, ridge2, ridge4, val2, val4, c2
    del coarse, local
    for x in (grad, rim, valley):
        x[~fg] = 0
    # each cue is scaled by its strong values on the particles (not the whole image: where they
    # are separate, most of the image is background and its percentile would be the noise),
    # and never below a few times what the noise alone gives that cue
    noise = _noise(sm, fg)
    sg, sr, sv = (_scale(x, fg, 4.0 * noise) for x in (grad, rim, valley))
    s = float(edge_strength)
    b = grad  # reused band by band: grad[y0:y1] is read before b[y0:y1] is written
    for y0, y1, _, _ in bands:
        gn = np.minimum(1, grad[y0:y1] / sg)
        rn = np.minimum(1, rim[y0:y1] / sr)
        vn = np.minimum(1, valley[y0:y1] / sv)
        dipole = np.maximum(rn, 0.92 * vn)
        bb = gn * (0.58 - 0.24 * s) + s * (0.42 * dipole + 0.38 * np.minimum(1, gn * (0.6 + 0.8 * dipole)))
        b[y0:y1] = np.clip(bb, 0, 1).astype(np.float32)
    del rim, valley
    b[~fg] = 1
    # close one- and two-pixel gaps in the rims, so the flooding does not leak through them
    out = b.copy()
    for y0, y1, a0, a1 in _bands(rows, cols, 1):
        b_ = b[a0:a1]
        i0, i1 = y0 - a0, y1 - a0
        bridge = np.maximum.reduce([np.minimum(_shift(b_, 0, -1), _shift(b_, 0, 1)), np.minimum(_shift(b_, -1, 0), _shift(b_, 1, 0)),
                                    np.minimum(_shift(b_, -1, -1), _shift(b_, 1, 1)), np.minimum(_shift(b_, -1, 1), _shift(b_, 1, -1))])[i0:i1]  # fmt: skip
        bo = b[y0:y1]
        fix = fg[y0:y1] & (bo < 0.65) & (bridge > 0.42) & (bridge * 0.88 > bo)
        out[y0:y1][fix] = bridge[fix] * 0.88
    return out, fg, sm


def _h_maxima_by_strips(d: np.ndarray, core: np.ndarray, h: float) -> np.ndarray:
    """``h_maxima(d, h) & core``, where ``d`` is 0 outside ``core``. Images over
    ``2 * BAND_PIXELS`` are done in strips of whole core regions (each region in exactly one
    strip, the others set to 0), as ``objects._split_touching`` does: the h-maxima search needs
    several full-size double-precision arrays (50 MP: about 2 GB)."""
    from scipy import ndimage as ndi
    from skimage.morphology import h_maxima

    if d.size <= 2 * BAND_PIXELS:
        return h_maxima(d, h) & core
    rows, cols = d.shape
    comp, _ = ndi.label(core, structure=np.ones((3, 3)))
    boxes = ndi.find_objects(comp)
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0].start if boxes[i] is not None else rows)
    height = max(256, BAND_PIXELS // max(cols, 1))
    out = np.zeros(d.shape, bool)
    i = 0
    while i < len(order) and boxes[order[i]] is not None:
        start = boxes[order[i]][0].start
        end, ids = start, []
        while i < len(order) and boxes[order[i]] is not None and (not ids or boxes[order[i]][0].start < start + height):
            ids.append(order[i] + 1)
            end = max(end, boxes[order[i]][0].stop)
            i += 1
        m = np.isin(comp[start:end], ids)
        out[start:end] |= h_maxima(np.where(m, d[start:end], 0), h).astype(bool) & m
    return out


def edge_labels(a: np.ndarray, *, feature: str = "bright", min_diameter: float = 16.0, edge_strength: float = 0.7, split: float = 0.55,
                merge: float = 0.5, mask: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Instance labels of particles by the edge-barrier watershed (module docstring).

    ``edge_strength`` (0-1): how much the rims and crevices count against the plain gradient.
    ``split`` (0-1): higher finds more, smaller pieces (lower core threshold, closer seeds).
    ``merge`` (0-1): higher joins more neighbouring pieces whose shared border is weak."""
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    g = to_grey255(a, feature)
    b, fg, sm = barrier_map(g, min_diameter=min_diameter, edge_strength=edge_strength, mask=mask)
    h, w = g.shape
    del g  # full-size arrays no longer needed are freed as soon as possible (50 MP: 200 MB each)
    core_t = float(np.clip(0.60 - 0.30 * split, 0.24, 0.76))
    core = fg & (b < core_t)
    core = ndi.binary_opening(core, iterations=1)
    d_core = ndi.distance_transform_edt(core).astype(np.float32)
    d_core = ndi.convolve(d_core, np.array([[1, 1, 1], [1, 2, 1], [1, 1, 1]], np.float32) / 10, mode="nearest") * core
    d_fg = ndi.distance_transform_edt(fg).astype(np.float32)
    # seeds: each core region bounded by rims is one particle, unless it has a clear neck (two
    # distance maxima more than ``h`` above the saddle between them)
    min_area = math.pi * (min_diameter / 2) ** 2
    cl, nc = ndi.label(core)
    if nc:
        sizes = np.bincount(cl.ravel(), minlength=nc + 1)
        small = sizes < 0.15 * min_area
        small[0] = True
        core &= ~small[cl]
        d_core *= core
        del sizes, small
    del cl
    hh = max(1.0, min_diameter * (0.32 - 0.22 * split))
    peaks_mask = _h_maxima_by_strips(d_core, core, hh) if core.any() else core
    markers, nseed = ndi.label(peaks_mask, structure=np.ones((3, 3)))
    del peaks_mask, d_core, core
    if not nseed:
        return np.zeros((h, w), np.int32)
    s = float(edge_strength)
    bar_w = 0.62 + 0.32 * s
    cost = b * bar_w + (1 - d_fg / max(float(d_fg.max()), 1.0)) * (1 - bar_w)
    del d_fg
    lab = watershed(cost, markers, mask=fg)
    del cost, markers
    return merge_weak(lab, b, sm, cutoff=float(np.clip(0.42 - 0.22 * split + 0.2 * (merge - 0.5), 0.12, 0.6)))


def merge_weak(lab: np.ndarray, b: np.ndarray, sm: np.ndarray, *, cutoff: float, grey_step: float = 26.0, strong_level: float = 0.44) -> np.ndarray:
    """Join neighbouring labels whose shared border is weak (mean barrier below ``cutoff``,
    under 30 % of it strong) and whose mean greys (0-255) differ by at most ``grey_step``;
    weakest borders first."""
    from scipy import ndimage as ndi

    n = int(lab.max())
    if n < 2:
        return lab
    pairs = []
    for l1, l2, bb in ((lab[:, :-1], lab[:, 1:], np.maximum(b[:, :-1], b[:, 1:])), (lab[:-1], lab[1:], np.maximum(b[:-1], b[1:]))):
        m = (l1 != l2) & (l1 > 0) & (l2 > 0)
        lo, hi = np.minimum(l1[m], l2[m]), np.maximum(l1[m], l2[m])
        pairs.append((lo.astype(np.int64) * (n + 1) + hi, bb[m]))
    keys = np.concatenate([p[0] for p in pairs])
    vals = np.concatenate([p[1] for p in pairs])
    if not keys.size:
        return lab
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    mean_b = np.bincount(inv, vals) / cnt
    strong = np.bincount(inv, (vals >= strong_level).astype(float)) / cnt
    idx = np.arange(n + 1)
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
    gsum = np.asarray(ndi.sum(sm, lab, idx), float)
    parent = np.arange(n + 1)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged = False
    for k in np.argsort(mean_b, kind="stable"):
        if cnt[k] < 4 or mean_b[k] > cutoff or strong[k] > 0.3:
            continue
        a_, b_ = find(int(uk[k] // (n + 1))), find(int(uk[k] % (n + 1)))
        if a_ == b_:
            continue
        if abs(gsum[a_] / max(area[a_], 1) - gsum[b_] / max(area[b_], 1)) > grey_step:
            continue
        if area[a_] < area[b_]:
            a_, b_ = b_, a_
        parent[b_] = a_
        area[a_] += area[b_]
        gsum[a_] += gsum[b_]
        merged = True
    if not merged:
        return lab
    roots = np.array([find(i) for i in range(n + 1)])
    return roots[lab].astype(np.int32)


def _sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    return img[np.clip(np.rint(y).astype(np.int64), 0, h - 1), np.clip(np.rint(x).astype(np.int64), 0, w - 1)]


def ring_parents(a: np.ndarray, *, min_radius: float = 0.14, max_radius: float = 0.44, sensitivity: float = 0.58, min_area: float = 800.0,
                 max_cells: int = 12) -> list[np.ndarray]:  # fmt: skip
    """Closed outlines (N x 2 arrays of x, y) of large cells bounded by a dark membrane ring
    (module docstring). Radii are fractions of the image's smaller side."""
    from scipy import ndimage as ndi
    from skimage.transform import resize

    g = to_grey255(a)
    H, W = g.shape
    work = ndi.uniform_filter(g, 2 * max(1, round(min(W, H) / 480)) + 1)
    scale = max(1.0, W / 192)
    cw, ch = max(32, round(W / scale)), max(32, round(H / scale))
    cg = resize(work, (ch, cw), anti_aliasing=True, preserve_range=True).astype(np.float32)
    cs = ndi.uniform_filter(cg, 5)
    mind = min(cw, ch)
    rmin = max(8, round(mind * min_radius))
    rmax = max(rmin + 3, round(mind * max_radius))
    K = 40
    ang = np.arange(K) / K * 2 * np.pi
    ct, st = np.cos(ang), np.sin(ang)
    cands = []
    rstep = max(2, round((rmax - rmin) / 16))
    xy = max(2, round(mind / 56))
    for r in range(rmin, rmax + 1, rstep):
        pad = r + 3
        ys, xs = np.mgrid[pad : ch - pad : xy, pad : cw - pad : xy]
        if not ys.size:
            continue
        cy, cx = ys.ravel()[:, None].astype(np.float32), xs.ravel()[:, None].astype(np.float32)
        best = np.zeros((cy.shape[0], K), np.float32)
        for dr in (-1, 0, 1):
            rr = r + dr
            mid = _sample(cg, cx + rr * ct, cy + rr * st)
            din = _sample(cg, cx + (rr - 2.5) * ct, cy + (rr - 2.5) * st) - mid
            dout = _sample(cg, cx + (rr + 2.5) * ct, cy + (rr + 2.5) * st) - mid
            v = np.where((din > 0) & (dout > 0), np.minimum(din, dout) + 0.35 * np.maximum(din, dout), np.maximum(0, din * 0.35))
            best = np.maximum(best, v)
        cov = (best >= 13).mean(1)
        ins = _sample(cs, cx + r * 0.72 * ct[::2], cy + r * 0.72 * st[::2])
        q25, q50, q75 = np.percentile(ins, (25, 50, 75), axis=1)
        ok = (cov >= 0.54) & (q50 >= 65) & (q50 <= 235)
        score = cov**2 * best.mean(1) / (1 + ((q75 - q25) / 28) ** 2)
        for i in np.flatnonzero(ok):
            cands.append((float(score[i]), float(cx[i, 0]) * scale, float(cy[i, 0]) * scale, r * scale))
    cands.sort(reverse=True)
    picked: list[tuple[float, float, float, float]] = []
    for c in cands:
        if any(math.hypot(c[1] - p[1], c[2] - p[2]) < (c[3] + p[3]) * 0.78 for p in picked):
            continue
        picked.append(c)
        if len(picked) >= max_cells:
            break
    N, R = 128, 56
    min_cov = 0.88 - sensitivity * 0.32
    min_dv = 64 - sensitivity * 38
    out = []
    th = np.arange(N) / N * 2 * np.pi
    ca, sa = np.cos(th)[:, None], np.sin(th)[:, None]
    def snap(cx0: float, cy0: float, r0: float, lo: float, hi: float) -> tuple[np.ndarray, float, float, float]:
        r_lo, r_hi = max(10.0, r0 * lo), r0 * hi
        rr = r_lo + np.arange(R)[None, :] * (r_hi - r_lo) / (R - 1)
        d = max(5.0, round(r0 * 0.045))

        def at(off: float) -> np.ndarray:
            return _sample(work, cx0 + (rr + off) * ca, cy0 + (rr + off) * sa)

        mid = at(0)
        vin = 0.6 * at(-d) + 0.4 * at(-1.8 * d)
        vout = 0.6 * at(d) + 0.4 * at(1.8 * d)
        din, dout = vin - mid, vout - mid
        dv = np.where((din > 0) & (dout > 0), np.minimum(din, dout) + 0.4 * np.maximum(din, dout), np.maximum(0, din * 0.3))
        energy = -dv - (165 - mid) * 0.18 + ((rr - r0) / r0) ** 2 * 18
        # cyclic dynamic programming: the closed path of smallest energy, radius changing by at most 2 steps per angle
        jj = np.arange(R)
        prev = np.zeros((N, R), np.int64)
        dp = energy[0].copy()
        for rnd in range(2):
            for i in range(1, N):
                opts = np.full((5, R), np.inf)
                for k, sft in enumerate(range(-2, 3)):
                    src = jj + sft
                    valid = (src >= 0) & (src < R)
                    opts[k, valid] = dp[src[valid]] + 5.5 * sft * sft
                kbest = np.argmin(opts, 0)
                prev[i] = jj + kbest - 2
                dp = opts[kbest, jj] + energy[i]
            if rnd == 0:
                dp = dp - dp.min() + energy[0]
        idx = np.zeros(N, np.int64)
        idx[-1] = int(np.argmin(dp))
        for i in range(N - 1, 0, -1):
            idx[i - 1] = prev[i, idx[i]]
        dvs, mids = dv[np.arange(N), idx], mid[np.arange(N), idx]
        rad = r_lo + idx * (r_hi - r_lo) / (R - 1)
        rad = np.convolve(np.concatenate([rad[-2:], rad, rad[:2]]), np.ones(5) / 5, "valid")
        pts = np.stack([np.clip(cx0 + rad * np.cos(th), 1, W - 2), np.clip(cy0 + rad * np.sin(th), 1, H - 2)], 1)
        return pts, float((dvs >= 22).mean()), float(((mids < 135) & (dvs >= 14)).mean()), float(dvs.mean())

    def area(pts: np.ndarray) -> float:
        x, y = pts[:, 0], pts[:, 1]
        return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2

    for _sc, cx0, cy0, r0 in picked:
        pts, snapped, darkc, mean_dv = snap(cx0, cy0, r0, 0.76, 1.24)
        if not (snapped >= min_cov and darkc >= min_cov * 0.9 and mean_dv >= min_dv):
            continue
        # again from the outline's centre with a wider radius range: cells are not circles (lobes, tails)
        c = pts.mean(0)
        r1 = float(np.hypot(*(pts - c).T).mean())
        p2 = snap(float(c[0]), float(c[1]), r1, 0.55, 1.7)
        if p2[1] >= min_cov and p2[2] >= min_cov * 0.9 and p2[3] >= min_dv:
            pts = p2[0]
        if area(pts) >= min_area:
            out.append(pts)
    out.sort(key=lambda p: float(p[:, 0].mean()))
    return out


def rim_labels(a: np.ndarray, *, polarity: str = "bright_rim", rim_width: float = 3.0, gap: float = 2.0, min_diameter: float = 8.0,
               sensitivity: float = 0.5, merge: float = 0.0, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Particles seen as a ring: a bright rim around a darker centre (``bright_rim``: hollow
    spheres, capsids, vesicles in negative stain) or a dark rim around a brighter centre
    (``dark_rim``). Returns (labels, centres): each particle is its rim plus what it encloses,
    ``centres`` the enclosed part (for inner diameters and wall thickness).

    1. The rim as a ridge (bright line) - the Hessian's strongest negative curvature at a
       scale of half the rim width - thresholded with hysteresis (``sensitivity`` 0-1: higher
       keeps fainter rim);
    2. gaps in the rim up to ``gap`` pixels closed, then each enclosed region is a centre
       (at least a third of ``min_diameter`` across, not touching the region's edge);
    3. centres split by a wall much weaker than a real rim (texture inside a large particle)
       are joined (``merge`` 0-1, off by default: it also joins touching rings);
    4. every centre grows outward over the filled ring to the middle of any wall it shares
       with a neighbour (watershed on the distance from the centres), at most about one rim
       width past the centre, and its outline is smoothed.

    A ring with a wider gap than ``gap`` encloses nothing and is not found."""
    from scipy import ndimage as ndi
    from skimage.filters import apply_hysteresis_threshold
    from skimage.morphology import disk
    from skimage.segmentation import watershed

    g = to_grey255(a, "bright" if polarity == "bright_rim" else "dark")
    s = max(0.8, rim_width / 2.0)
    g32 = g.astype(np.float32)
    hrr = ndi.gaussian_filter(g32, s, order=(2, 0))
    hcc = ndi.gaussian_filter(g32, s, order=(0, 2))
    hrc = ndi.gaussian_filter(g32, s, order=(1, 1))
    tr_, dif = (hrr + hcc) / 2, np.hypot((hrr - hcc) / 2, hrc)
    ridge = np.maximum(0.0, -(tr_ - dif)) * s * s  # bright line across: the smaller eigenvalue strongly negative
    del hrr, hcc, hrc, tr_, dif
    valid = ~mask if mask is not None else np.ones(g.shape, bool)
    vals = ridge[valid]
    # thresholds from what the ridge filter gives on pure noise of this image's strength (its pixel
    # noise, from neighbouring-pixel differences): the same meaning on sparse and crowded images
    dn = np.diff(g, axis=1)
    sigma = 1.4826 * float(np.median(np.abs(dn - np.median(dn)))) / math.sqrt(2)
    nz = np.random.default_rng(0).normal(0.0, max(sigma, 1e-6), (256, 256)).astype(np.float32)
    nrr = ndi.gaussian_filter(nz, s, order=(2, 0))
    ncc = ndi.gaussian_filter(nz, s, order=(0, 2))
    nrc = ndi.gaussian_filter(nz, s, order=(1, 1))
    nridge = np.maximum(0.0, -((nrr + ncc) / 2 - np.hypot((nrr - ncc) / 2, nrc))) * s * s
    sens = float(np.clip(sensitivity, 0, 1))
    hi = float(np.percentile(nridge, 99.97 - 0.6 * sens)) * (1.6 - 0.6 * sens)
    lo = float(np.percentile(nridge, 99.0))
    rim = apply_hysteresis_threshold(ridge, lo, hi) & valid
    if gap >= 1:
        rim = ndi.binary_closing(rim, structure=disk(int(round(gap))), border_value=0)
    filled = ndi.binary_fill_holes(rim)
    centres = filled & ~rim
    cl, n = ndi.label(centres)
    h, w = g.shape
    d = np.diff(g, axis=1)
    noise = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2)
    margin = (1.6 - 1.2 * float(np.clip(sensitivity, 0, 1))) * noise
    if n:
        sizes = np.bincount(cl.ravel(), minlength=n + 1)
        min_c = math.pi * (max(min_diameter / 3.0, 1.5) / 2) ** 2
        objs = ndi.find_objects(cl)
        keep = np.zeros(n + 1, bool)
        for k, sl in enumerate(objs, start=1):
            if sl is None or sizes[k] < min_c:
                continue
            if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w:
                continue  # open to the region's edge: not enclosed
            keep[k] = True
        # a real ring is brighter than both what it encloses and what lies around it, by more than the
        # noise; loops traced through noise are not (``sensitivity`` lowers the margin)
        cand = np.where(keep[cl], cl, 0)
        if cand.any():
            from skimage.segmentation import expand_labels

            band = expand_labels(cand, distance=rim_width)
            outer = expand_labels(cand, distance=2 * rim_width + 2)
            ring_zone = np.where(band != cand, band, 0)
            out_zone = np.where((outer != band) & ~filled, outer, 0)
            idx = np.arange(n + 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                c_mean = np.asarray(ndi.mean(g, cand, idx))
                r_mean = np.asarray(ndi.mean(g, ring_zone, idx))
                o_mean = np.asarray(ndi.mean(g, np.where(out_zone > 0, out_zone, 0), idx))
            ok = np.nan_to_num(r_mean - c_mean, nan=-1) > margin
            # what a real rim encloses is compact; a loop traced through noise is ragged
            from skimage.measure import regionprops

            solid = np.zeros(n + 1)
            for rp in regionprops(cand):
                solid[rp.label] = rp.solidity
            ok &= solid >= 0.75
            has_out = np.asarray(ndi.sum(np.ones_like(g), out_zone, idx)) > 0
            # not darker than its surroundings (packed rings are surrounded by other bright rims)
            ok &= ~has_out | (np.nan_to_num(r_mean - o_mean, nan=1) > -0.5 * noise)
            keep &= ok
        centres = keep[cl]
    markers, n = ndi.label(centres)
    if not n:
        return np.zeros(g.shape, np.int32), centres
    # the wall reaches about one rim width past the centre (plus the closed gap): no further, so
    # spurs of the ridge and neighbouring rims are not taken in; the outline is then smoothed
    dist = ndi.distance_transform_edt(~centres)
    if merge > 0 and n > 1:
        # texture inside a large particle forms faint inner "rims" that cut its centre in pieces:
        # pieces whose shared wall is much weaker than a real rim are one centre
        pieces = watershed(dist, markers, mask=filled)
        # wall strength relative to a typical rim of this image (its median along the rims): 1
        typical = max(float(np.median(ridge[rim])), 1e-9) if rim.any() else max(hi, 1e-9)
        strength = (ridge / typical).astype(np.float32)
        joined = merge_weak(pieces, strength, g, cutoff=0.5 + 0.4 * float(merge), grey_step=60.0, strong_level=1.0)
        markers = np.where(centres, joined, 0).astype(np.int32)
    reach = 1.3 * rim_width + 1.0
    region = (filled | ndi.binary_dilation(centres, iterations=int(math.ceil(reach)))) & (dist <= reach)
    lab = watershed(dist, markers, mask=region)
    # each particle's two edges at half contrast: the centre ends halfway between rim and centre; the
    # outside starts halfway between rim and surroundings where those are clearly darker (packed among
    # other bright rims, the wall's reach alone); outlines smoothed
    gs = ndi.gaussian_filter(g, 1.0)
    sm = np.zeros_like(lab)
    inner = np.zeros(g.shape, bool)
    pad = int(math.ceil(rim_width + 3))
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        r0, c0 = max(sl[0].start - pad, 0), max(sl[1].start - pad, 0)
        r1, c1 = min(sl[0].stop + pad, h), min(sl[1].stop + pad, w)
        mine = lab[r0:r1, c0:c1] == k
        cen = mine & centres[r0:r1, c0:c1]
        if not cen.any():
            continue
        loc = gs[r0:r1, c0:c1]
        wall = mine & ~cen
        out = ndi.binary_dilation(mine, iterations=max(2, int(round(rim_width)))) & ~filled[r0:r1, c0:c1] & (lab[r0:r1, c0:c1] == 0)
        c_m = float(loc[cen].mean())
        r_m = float(loc[wall].mean()) if wall.any() else c_m
        new_cen = mine & (loc < (r_m + c_m) / 2)
        lc, _ = ndi.label(new_cen)
        ids = np.unique(lc[cen & (lc > 0)])
        new_cen = ndi.binary_fill_holes(np.isin(lc, ids[ids > 0])) if len(ids) else cen
        one = mine
        if out.sum() >= 8:
            o_m = float(loc[out].mean())
            if r_m - o_m > margin:
                one = mine & ((loc >= (r_m + o_m) / 2) | new_cen)
        one = ndi.binary_opening(one, structure=disk(max(1, int(round(rim_width / 3)))))
        one = ndi.binary_fill_holes(one | new_cen)
        lo_, _ = ndi.label(one)
        keep_ids = np.unique(lo_[new_cen & (lo_ > 0)])
        one = np.isin(lo_, keep_ids[keep_ids > 0]) & mine if len(keep_ids) else mine
        tgt = sm[r0:r1, c0:c1]
        tgt[one] = k
        inner[r0:r1, c0:c1] |= new_cen & one
    centres = inner
    return sm.astype(np.int32), centres


__all__ = ["barrier_map", "edge_labels", "merge_weak", "rim_labels", "ring_parents", "to_grey255"]
