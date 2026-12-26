"""Round particles of similar size that touch or pack densely in negative stain: protein cages
(encapsulins, ferritin), virus-like particles, liposomes. A threshold or the ring mode fails on
them (``tests/benchmarks``: F1 0.03 on synthetic cages): stain pools between touching
particles, the shell is faint and the centre textured. This follows the particle-picking
protocol of electron microscopy (as in RELION / cryoSPARC template picking and crYOLO: the
particle diameter is the one setting) with the shell as the template:

1. **Shell ridge**: the bright line of the protein shell (Hessian, a few widths around the shell
   width), in units of the image's own noise.
2. **Ring matching**: for every radius in 0.55-1.5x the typical radius, the mean ridge along a
   circle centred at each pixel, minus the ridge inside it (texture) and just outside; plus a
   grey-level term (shell brighter than the centre and the stain outside).
3. **Picks**: strongest first, at least ``min_sep`` x the summed radii apart. A pick needs a shell
   brighter than its centre and than the darker part of the stain around it (trying the next best
   radius at the same point when a texture ring scored best), and is dropped when most of its circle
   lies inside particles already picked (a gap ringed by particles). Two passes: the typical
   particle's score from the first, then only picks scoring at least 0.3-0.7 of it (``sensitivity``).
4. **Outline**: in polar coordinates around each pick (dynamic programming, smooth and closed),
   the shell's centre line, then the steepest fall from the shell into the stain just outside it;
   where outlines of touching particles overlap, a pixel goes to the outline it lies deeper in.

Without a diameter, ``typical_diameter`` picks at sizes over a range and keeps the size whose picks
score best. Synthetic cages (70 per image, 44-88 px, touching, textured, uneven stain): F1 0.99,
contour IoU 0.89, diameter error 5.7 %; the ring mode 0.03.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Pick:
    x: float
    y: float
    r: float  # outline's mean radius, px
    score: float


def _grey(a: np.ndarray) -> np.ndarray:
    g = np.asarray(a, np.float32)
    if g.ndim == 3:
        g = g[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = np.percentile(g, (0.5, 99.5))
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def polar_outline(g: np.ndarray, cx: float, cy: float, r0: float, sign: int, r_lo: float, r_hi: float, K: int = 72) -> np.ndarray:
    """Radius per angle (K angles) of the strongest step of ``sign`` between r_lo and r_hi, smooth
    (dynamic programming: at most one radius step between neighbouring angles), closed."""
    from scipy import ndimage as ndi

    rs = np.arange(max(2.0, r_lo), r_hi + 0.5, 0.5)
    ang = np.arange(K) * 2 * math.pi / K
    X = cx + np.cos(ang)[:, None] * rs[None, :]
    Y = cy + np.sin(ang)[:, None] * rs[None, :]
    P = ndi.map_coordinates(g, [Y.ravel(), X.ravel()], order=1, mode="nearest").reshape(K, len(rs))
    D = P if sign == 0 else np.gradient(ndi.gaussian_filter1d(P, 1.0, axis=1), axis=1) * sign
    D = D + 0.02 * D.std() * -np.abs(rs - r0)[None, :] / max(r0, 1)  # a mild pull towards the template's radius
    n = len(rs)
    steps = (-2, -1, 0, 1, 2)
    best: list[int] | None = None
    for _pass in range(2):  # the second pass starts where the first ended, so the outline closes
        cost = D[0].copy() if best is None else np.where(np.arange(n) == best[-1], D[0], -1e9)
        back = np.zeros((K, n), int)
        for k in range(1, K):
            pad = np.pad(cost, 2, constant_values=-1e9)
            stack = np.stack([pad[2 + st : 2 + st + n] for st in steps])  # cost of coming from j + st
            j = np.argmax(stack, axis=0)
            back[k] = np.arange(n) + np.asarray(steps)[j]
            cost = stack[j, np.arange(n)] + D[k]
        path = [int(np.argmax(cost))]
        for k in range(K - 1, 0, -1):
            path.append(int(back[k, path[-1]]))
        best = path[::-1]
    return rs[np.asarray(best)]


def ridge_map(g: np.ndarray, widths: tuple[float, ...]) -> np.ndarray:
    """Bright line strength (Hessian: the smaller eigenvalue strongly negative), the best of several
    line widths, in units of the image's own noise."""
    from scipy import ndimage as ndi

    out = np.zeros(g.shape, np.float32)
    for w in widths:
        s = max(0.8, w / 2)
        hrr = ndi.gaussian_filter(g, s, order=(2, 0))
        hcc = ndi.gaussian_filter(g, s, order=(0, 2))
        hrc = ndi.gaussian_filter(g, s, order=(1, 1))
        r = np.maximum(0.0, -((hrr + hcc) / 2 - np.hypot((hrr - hcc) / 2, hrc))) * s * s
        out = np.maximum(out, r / (np.median(r) + r.std() + 1e-9))
    return out


def _ring_kernel(r: float, width: float = 1.5) -> np.ndarray:
    h = int(math.ceil(r + 2 * width))
    yy, xx = np.mgrid[-h : h + 1, -h : h + 1]
    k = np.exp(-0.5 * ((np.hypot(yy, xx) - r) / width) ** 2)
    return (k / k.sum()).astype(np.float32)


def _disc_kernel(r: float) -> np.ndarray:
    h = int(math.ceil(r))
    yy, xx = np.mgrid[-h : h + 1, -h : h + 1]
    k = (np.hypot(yy, xx) <= r).astype(np.float32)
    return k / k.sum()


def ring_scores(R: np.ndarray, radii: np.ndarray, g: np.ndarray | None = None, contrast: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(score, radius) per pixel: how strongly a circle of some radius centred there runs along the
    shell ridge - the mean ridge on the circle, minus the ridge inside it (textured centres) and
    just outside it, normalised per radius - and the score of every radius (radii x H x W)."""
    from scipy.signal import fftconvolve

    best = np.full(R.shape, -np.inf, np.float32)
    arg = np.zeros(R.shape, np.float32)
    stack = np.zeros((len(radii),) + R.shape, np.float32)
    for ri, r in enumerate(radii):
        on = fftconvolve(R, _ring_kernel(r), mode="same")
        inner = fftconvolve(R, _disc_kernel(0.55 * r), mode="same")
        outer = fftconvolve(R, _ring_kernel(1.3 * r, 1.0), mode="same")
        sc = on - 0.5 * inner - 0.3 * outer
        sc = sc / (np.median(np.abs(sc - np.median(sc))) * 1.4826 + 1e-9)
        if g is not None:  # negative stain: the shell brighter than the centre and than the stain just outside
            g_on = fftconvolve(g, _ring_kernel(r, 2.0), mode="same")
            g_in = fftconvolve(g, _disc_kernel(0.5 * r), mode="same")
            g_out = fftconvolve(g, _ring_kernel(1.25 * r, 1.5), mode="same")
            c = np.minimum(g_on - g_in, 2 * (g_on - g_out)) / (g.std() + 1e-9)
            sc = sc + contrast * 4.0 * np.clip(c, -1.0, 0.5)
        stack[ri] = sc
        win = sc > best
        best[win], arg[win] = sc[win], r
    return best, arg, stack


def pick(a: np.ndarray, *, diameter: float | None = None, d_min: float = 16.0, d_max: float = 240.0, sensitivity: float = 0.5,
         shell: float | None = None, min_sep: float = 0.8, contrast: float = 1.0, enclosed: float = 0.3, exclude_border: bool = False,
         work_radius: float = 40.0, outline: bool = True,
         mask: np.ndarray | None = None) -> tuple[np.ndarray, list[Pick], dict[str, Any]]:  # fmt: skip
    """See the module docstring. ``diameter``: typical particle diameter in px (the range is then
    0.6-1.4 x it); otherwise ``d_min``-``d_max``. Returns (labels, picks, info)."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.transform import rescale

    g0 = _grey(a)
    lo, hi = (0.55 * diameter / 2, 1.5 * diameter / 2) if diameter else (d_min / 2, d_max / 2)
    f = min(1.0, work_radius / hi)  # the largest radius ~40 px at working scale
    g = rescale(g0, f, anti_aliasing=True).astype(np.float32) if f < 1 else g0
    g = g - ndi.gaussian_filter(g, 3 * hi * f)  # flatten uneven staining
    rlo, rhi = max(3.0, lo * f), max(4.0, hi * f)
    sw = shell * f if shell else max(2.0, 0.18 * rlo)  # shell (bright line) width at working scale
    R = ridge_map(g, (0.7 * sw, sw, 1.4 * sw))
    radii = np.unique(np.round(np.geomspace(rlo, rhi, max(4, int(math.log(rhi / rlo) / math.log(1.06)) + 1)), 1))
    S, _rad, stack = ring_scores(R, radii, g, contrast)
    pts = peak_local_max(S, min_distance=max(2, int(0.5 * rlo)), exclude_border=False)
    vals = S[pts[:, 0], pts[:, 1]]
    order = np.argsort(vals)[::-1]
    # threshold: real rings stand far above the noise of the score map (robust z), sensitivity 0..1
    t_floor = 6.0 - 4.0 * sensitivity  # robust z: far above the score map's noise
    K = 48
    ca, sa = np.cos(np.arange(K) * 2 * math.pi / K), np.sin(np.arange(K) * 2 * math.pi / K)
    gs = g.std() + 1e-9

    def greedy(t: float) -> tuple[list[tuple[float, float, float, float]], dict[str, int]]:
        acc: list[tuple[float, float, float, float]] = []  # y, x, r, score at working scale
        rejected = {"contrast": 0, "enclosed": 0}
        for i in order:
            v = float(vals[i])
            if v < t:
                break
            y, x = float(pts[i, 0]), float(pts[i, 1])
            # the radii at this point from the best score down, while still over the threshold: a ring
            # in a large particle's texture may score best and fail the checks below, the particle's own next
            col = stack[:, pts[i, 0], pts[i, 1]]
            found = None
            for ri in np.argsort(col)[::-1]:
                if col[ri] < t:
                    break
                r = float(radii[ri])
                if not all(math.hypot(y - yy, x - xx) > min_sep * (r + rr) for yy, xx, rr, _v in acc):
                    continue
                # negative stain: the shell brighter than the centre and the stain right outside it
                ring = [ndi.map_coordinates(g, [y + q * r * sa, x + q * r * ca], order=1, mode="nearest") for q in (0.3, 0.95, 1.25)]
                # outside: the darker part of the circle (in a packed cluster the rest crosses neighbouring shells)
                centre, shell_v, outside = float(np.mean(ring[0])), float(np.mean(ring[1])), float(np.percentile(ring[2], 30))
                if shell_v - centre >= 0.15 * gs * contrast and shell_v - outside >= 0.0:
                    found = (r, float(col[ri]))
                    break
            if found is None:
                rejected["contrast"] += 1
                continue
            r, v = found
            # a gap ringed by particles already picked: most of its circle lies inside them
            cy_, cx_ = y + 0.9 * r * sa, x + 0.9 * r * ca
            inside = np.zeros(K, bool)
            for yy, xx, rr, _v in acc:
                if math.hypot(y - yy, x - xx) < r + rr + 2:
                    inside |= np.hypot(cy_ - yy, cx_ - xx) < rr
            if inside.mean() > enclosed:
                rejected["enclosed"] += 1
                continue
            acc.append((y, x, r, v))
        return acc, rejected

    # two passes: the typical particle's score from a permissive pass, then only rings that score at
    # least ``rel`` of it (sensitivity 0..1 -> 0.7..0.3), so weak rings in gaps or inside a particle's
    # texture can neither be kept nor block a real particle
    first, _r = greedy(t_floor)
    top = sorted((v for *_x, v in first), reverse=True)
    typical = float(np.median(top[: max(1, len(top) // 2)])) if top else t_floor
    t = max(t_floor, (0.7 - 0.4 * sensitivity) * typical)
    # no particles at all (an empty film, or only texture): the best rings hardly stand out of the
    # ordinary peaks of the score map (empty film 1.2x; real negative-stain images ~2x; clean cages 6x)
    peak_median = float(np.median(vals)) if len(vals) else 0.0
    acc, rejected = greedy(t) if typical >= 1.5 * peak_median else ([], {"contrast": 0, "enclosed": 0, "no_particles": 1})
    H, W = g0.shape
    if outline:
        Rf = R if f == 1 else ndi.zoom(R, (H / R.shape[0], W / R.shape[1]), order=1)
        gsm = ndi.gaussian_filter(g0, max(0.8, 0.3 * sw / f))
    picks: list[Pick] = []
    polys: list[np.ndarray] = []
    for y, x, r, v in acc:
        X, Y, Rr = x / f, y / f, r / f
        if mask is not None and mask[min(H - 1, int(Y)), min(W - 1, int(X))]:
            continue
        if not outline:  # picks only (the size scan)
            picks.append(Pick(float(X), float(Y), float(Rr), v))
            continue
        mid = polar_outline(Rf, X, Y, Rr, 0, 0.8 * Rr, 1.2 * Rr)  # the shell's centre line
        # the particle's edge: the steepest fall from the bright shell into the stain, just outside it
        m0 = float(np.median(mid))
        rad = polar_outline(gsm, X, Y, m0 + sw / f, -1, m0, m0 + 3.0 * sw / f)
        rad = np.maximum(rad, mid)
        if exclude_border and (X - rad.max() < 0 or Y - rad.max() < 0 or X + rad.max() >= W or Y + rad.max() >= H):
            continue
        picks.append(Pick(float(X), float(Y), float(rad.mean()), v))
        polys.append(rad)
    labels = _rasterise(picks, polys, (H, W)) if outline else np.zeros((H, W), np.int32)
    if mask is not None:
        labels[mask] = 0
    return labels, picks, {"scale": f, "shell_px": sw / f, "threshold": t, "peak_median": peak_median, "typical": typical, "radii_px": (lo, hi), "rejected": rejected}


def _rasterise(picks: list[Pick], polys: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Labels from the outlines; a pixel inside two outlines goes to the one it lies deeper in."""
    H, W = shape
    labels = np.zeros(shape, np.int32)
    depth = np.full(shape, -np.inf, np.float32)
    for i, (p, rad) in enumerate(zip(picks, polys), start=1):
        K = len(rad)
        R = float(rad.max()) + 1
        x0, x1 = max(0, int(p.x - R)), min(W, int(p.x + R) + 2)
        y0, y1 = max(0, int(p.y - R)), min(H, int(p.y + R) + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx - p.x, yy - p.y
        k = (np.arctan2(dy, dx) % (2 * math.pi)) / (2 * math.pi) * K
        k0 = np.floor(k).astype(int) % K
        w = k - np.floor(k)
        edge = rad[k0] * (1 - w) + rad[(k0 + 1) % K] * w
        dep = 1 - np.hypot(dx, dy) / edge  # 1 at the centre, 0 on the outline
        sub_d, sub_l = depth[y0:y1, x0:x1], labels[y0:y1, x0:x1]
        win = (dep > 0) & (dep > sub_d)
        sub_d[win], sub_l[win] = dep[win], i
    return labels


def spheres_labels(a: np.ndarray, *, diameter: float | None = None, min_diameter: float = 16.0, max_diameter: float = 240.0,
                   sensitivity: float = 0.5, mask: np.ndarray | None = None) -> tuple[np.ndarray, None]:  # fmt: skip
    if diameter is not None:
        return pick(a, diameter=diameter, sensitivity=sensitivity, mask=mask)[0], None
    d = typical_diameter(a, min_diameter, max_diameter, mask=mask)
    if d is None:
        return np.zeros(np.shape(a)[:2], np.int32), None
    labels, picks, _i = pick(a, diameter=d, sensitivity=sensitivity, mask=mask)
    seen = pick(a, diameter=d, mask=mask, work_radius=24.0, outline=False)[1]  # as the size scan saw them
    want = float(np.median([q.score for q in seen])) if seen else 0.0
    if len(picks) < 3 or float(np.median([q.score for q in picks])) < 0.6 * want:
        # on noisy images the scan's best size can lie up to a third too small: at full resolution the
        # rings are then the particles' texture (many, scoring low). Look a little above it
        tries = [(dd, *pick(a, diameter=dd, sensitivity=sensitivity, mask=mask)[:2]) for dd in (1.2 * d, 1.45 * d)]
        d, labels, picks = max(tries + [(d, labels, picks)], key=lambda t: len(t[2]) >= 3 and float(np.median([q.score for q in t[2]])))
    if picks:  # once more at the outlined particles' own median size when the scan's size is off by over 10 %
        d2 = float(2 * np.median([q.r for q in picks]))
        if abs(d2 / d - 1) > 0.1:
            labels = pick(a, diameter=d2, sensitivity=sensitivity, mask=mask)[0]
    return labels, None


def typical_diameter(a: np.ndarray, d_min: float, d_max: float, mask: np.ndarray | None = None) -> float | None:
    """The typical particle diameter: picked at sizes from ``d_min`` to ``d_max``, the size whose picks
    score best (median). At the wrong size the picks are rings in the particles' texture or in the
    gaps, and score low (synthetic cages and two real negative-stain images: the peak lies within
    15 % of the true size). None when nothing is found."""
    sizes = np.geomspace(d_min, d_max, max(3, int(round(math.log(d_max / d_min) / math.log(1.3))) + 1))
    med = np.full(len(sizes), -np.inf)
    for i, d in enumerate(sizes):
        _l, picks, _i = pick(a, diameter=float(d), mask=mask, work_radius=24.0, outline=False)
        if len(picks) >= 3:
            med[i] = float(np.median([q.score for q in picks]))
    if not np.isfinite(med).any():
        return None
    i = int(np.argmax(med))
    if 0 < i < len(sizes) - 1 and np.isfinite(med[i - 1]) and np.isfinite(med[i + 1]):  # between the scanned sizes (log scale)
        y0, y1, y2 = med[i - 1], med[i], med[i + 1]
        den = y0 - 2 * y1 + y2
        x = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if den < 0 else 0.0
        return float(sizes[i] * (sizes[1] / sizes[0]) ** x)
    return float(sizes[i])


__all__ = ["Pick", "pick", "polar_outline", "ring_scores", "spheres_labels", "typical_diameter"]
