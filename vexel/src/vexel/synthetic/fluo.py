"""Synthetic multichannel fluorescence images of cells with known truth (for tests and checks).

Cells are non-overlapping ellipses with an elliptical nucleus inside. Channels (dyes):

0. ``DAPI``: nuclei;
1. ``Actin``: whole cell (cytoplasm marker, dimmer over the nucleus);
2. ``GFP``: a marker positive in a known set of cells, nuclear in a known subset (known
   nucleus/cytoplasm ratio), with sub-cellular texture;
3. ``Cy5``: partly colocalised with GFP's texture (known pixel correlation) plus spots
   (known count per cell).

The optics then blur (Gaussian PSF), multiply by a flat field (vignetting), add bleed-through
(``mixing``), background, camera offset and Poisson / read noise, and clip at 12 bits.
``truth`` holds every ingredient so tests can check each correction and measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

NAMES = ["DAPI", "Actin", "GFP", "Cy5"]


@dataclass
class Truth:
    cells: np.ndarray  # labels
    nuclei: np.ndarray  # labels, nucleus i in cell i
    dyes: np.ndarray  # (4, Y, X) dye amounts after blur, before flat/bleed-through/background/noise
    mixing: np.ndarray  # observed = mixing @ dyes
    flat: np.ndarray  # mean 1
    offset: float
    background: np.ndarray  # (4,) per-channel background (photons) added before noise
    gfp_positive: set[int] = field(default_factory=set)
    gfp_nuclear: set[int] = field(default_factory=set)
    gfp_nc_ratio: dict[int, float] = field(default_factory=dict)  # dye amount ratio, nucleus / cytoplasm
    spots: dict[int, int] = field(default_factory=dict)  # cell -> spots
    texture_correlation: float = 0.0  # Pearson of GFP and Cy5 texture (no spots, no noise) in GFP+ cells


def _ellipse(h: int, w: int, cy: float, cx: float, ry: float, rx: float, ang: float) -> np.ndarray:
    y0, y1 = max(0, int(cy - max(ry, rx)) - 1), min(h, int(cy + max(ry, rx)) + 2)
    x0, x1 = max(0, int(cx - max(ry, rx)) - 1), min(w, int(cx + max(ry, rx)) + 2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    c, s = np.cos(ang), np.sin(ang)
    u = (xx - cx) * c + (yy - cy) * s
    v = -(xx - cx) * s + (yy - cy) * c
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = (u / rx) ** 2 + (v / ry) ** 2 <= 1
    return m


def cells_image(size: int = 384, n_cells: int = 30, *, seed: int = 0, cell_radius: float = 20.0, nucleus_radius: float = 9.0,
                psf_sigma: float = 1.2, bleed: float = 0.15, flat_depth: float = 0.25, offset: float = 100.0,
                photons: float = 1.0, coloc_mix: float = 0.6, spots_max: int = 6, touching: bool = False,
                pixel_size: float = 0.325) -> tuple[np.ndarray, Truth]:  # fmt: skip
    """``(image (4, Y, X) uint16, truth)``. ``bleed``: fraction of DAPI light in the Actin channel and
    of GFP light in the Cy5 channel; ``flat_depth``: corner darkening; ``coloc_mix``: share of
    Cy5's texture copied from GFP; ``touching``: cells packed closely so neighbours touch."""
    rng = np.random.default_rng(seed)
    h = w = size
    cells = np.zeros((h, w), np.int32)
    nuclei = np.zeros((h, w), np.int32)
    centres: list[tuple[float, float, float]] = []
    gap = -2.0 if touching else 3.0
    tries = 0
    while len(centres) < n_cells and tries < 20000:
        tries += 1
        r = cell_radius * rng.uniform(0.85, 1.15)
        cy, cx = rng.uniform(r + 2, h - r - 2), rng.uniform(r + 2, w - r - 2)
        if all((cy - y) ** 2 + (cx - x) ** 2 > (r + rr + gap) ** 2 for y, x, rr in centres):
            centres.append((cy, cx, r))
    for k, (cy, cx, r) in enumerate(centres, start=1):
        ang = rng.uniform(0, np.pi)
        m = _ellipse(h, w, cy, cx, r, r * rng.uniform(0.8, 1.0), ang) & (cells == 0)
        cells[m] = k
        rn = nucleus_radius * rng.uniform(0.85, 1.15)
        mn = _ellipse(h, w, cy + rng.uniform(-2, 2), cx + rng.uniform(-2, 2), rn, rn * rng.uniform(0.75, 1.0), ang) & (cells == k)
        nuclei[mn] = k
    ids = np.arange(1, len(centres) + 1)
    cyto = (cells > 0) & (nuclei == 0)

    # textures: smooth random fields (sub-cellular structure)
    def texture() -> np.ndarray:
        t = ndi.gaussian_filter(rng.standard_normal((h, w)), 4.0)
        t = (t - t.mean()) / t.std()
        return np.clip(1.0 + 0.6 * t, 0.05, None)

    tex_g, tex_q = texture(), texture()
    tex_c = coloc_mix * tex_g + (1 - coloc_mix) * tex_q

    dapi = np.zeros((h, w))
    actin = np.zeros((h, w))
    gfp = np.zeros((h, w))
    cy5 = np.zeros((h, w))
    positive = set(int(i) for i in ids[rng.random(len(ids)) < 0.5])
    nuclear = set(int(i) for i in positive if rng.random() < 0.5)
    nc: dict[int, float] = {}
    spots: dict[int, int] = {}
    for k in ids:
        k = int(k)
        cm, nm = cells == k, nuclei == k
        dapi[nm] = 800 * rng.uniform(0.8, 1.2)
        a = 300 * rng.uniform(0.8, 1.2)
        actin[cm & ~nm] = a
        actin[nm] = 0.4 * a
        if k in positive:
            level = 600 * rng.uniform(0.7, 1.3)
            ratio = 3.0 if k in nuclear else 1.0
            gfp[cm & ~nm] = level * tex_g[cm & ~nm]
            gfp[nm] = level * ratio * tex_g[nm]
            nc[k] = ratio * float(tex_g[nm].mean()) / float(tex_g[cm & ~nm].mean())
            cy5[cm] = 400 * tex_c[cm]
        else:
            gfp[cm] = 25 * tex_g[cm]
        # spots inside the cytoplasm, at least 5 px apart
        n_sp = int(rng.integers(0, spots_max + 1))
        ys, xs = np.nonzero(cm & ~nm)
        placed: list[tuple[int, int]] = []
        for _ in range(200):
            if len(placed) >= n_sp or ys.size == 0:
                break
            j = int(rng.integers(ys.size))
            p = (int(ys[j]), int(xs[j]))
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= 36 for q in placed):
                placed.append(p)
        for py, px in placed:
            cy5[py, px] += 2500 * 2 * np.pi * 1.3**2 * 0.6  # integrated spot, blurred below
        spots[k] = len(placed)
    pos_mask = np.isin(cells, list(positive))
    texture_corr = float(np.corrcoef(tex_g[pos_mask], tex_c[pos_mask])[0, 1]) if pos_mask.any() else 0.0
    # spots are blurred more than the PSF (a spot of ~1.3 px sigma)
    spot_layer = ndi.gaussian_filter(cy5 * (cy5 > 1000), 1.3)
    cy5 = np.where(cy5 > 1000, 0, cy5) + spot_layer
    dyes = np.stack([dapi, actin, gfp, cy5]).astype(np.float64)
    dyes = np.stack([ndi.gaussian_filter(d, psf_sigma) for d in dyes])

    mixing = np.eye(4)
    mixing[1, 0] = bleed  # DAPI light in the Actin channel
    mixing[3, 2] = bleed  # GFP light in the Cy5 channel
    yy, xx = np.mgrid[0:h, 0:w]
    rr = ((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / ((h / 2) ** 2 + (w / 2) ** 2)
    flat = 1 - flat_depth * rr
    flat = flat / flat.mean()
    bg = np.array([20.0, 30.0, 15.0, 10.0])
    observed = np.tensordot(mixing, dyes, axes=1)
    observed = (observed + bg[:, None, None]) * flat[None]
    noisy = rng.poisson(np.maximum(observed * photons, 0)) / photons + rng.normal(0, 3.0, observed.shape)
    img = np.clip(np.round(noisy + offset), 0, 4095).astype(np.uint16)
    truth = Truth(cells, nuclei, dyes.astype(np.float32), mixing, flat.astype(np.float32), offset, bg, positive, nuclear, nc, spots, texture_corr)
    truth.pixel_size = pixel_size  # type: ignore[attr-defined]
    return img, truth


def single_stain_control(dye: int, size: int = 256, *, seed: int = 1, bleed: float = 0.15, offset: float = 100.0) -> np.ndarray:
    """An image of cells stained with one dye only (``dye`` 0-3), through the same optics: for
    measuring bleed-through. Returns ``(4, Y, X)`` uint16."""
    img, t = cells_image(size, 15, seed=seed, bleed=bleed, flat_depth=0.0, offset=offset, spots_max=0)
    keep = np.zeros_like(t.dyes)
    keep[dye] = t.dyes[dye] if dye != 2 else ndi.gaussian_filter((t.cells > 0) * 600.0, 1.2)
    rng = np.random.default_rng(seed + 7)
    obs = np.tensordot(t.mixing, keep, axes=1) + t.background[:, None, None]
    noisy = rng.poisson(np.maximum(obs, 0)) + rng.normal(0, 3.0, obs.shape)
    return np.clip(np.round(noisy + offset), 0, 4095).astype(np.uint16)


VIABILITY_NAMES = ["Hoechst", "Calcein", "PI"]


@dataclass
class ViabilityTruth:
    cells: np.ndarray
    nuclei: np.ndarray
    dead: set[int]  # PI-stained, no Calcein
    dying: set[int]  # PI-stained with Calcein left (double)
    live: set[int]


def viability_image(size: int = 256, n_cells: int = 24, *, dead_fraction: float = 0.3, dying: int = 0, seed: int = 0,
                    offset: float = 100.0, nuclear: bool = True) -> tuple[np.ndarray, ViabilityTruth]:  # fmt: skip
    """A live/dead stain: ``Hoechst`` (all nuclei), ``Calcein`` (cytoplasm and nucleus of live
    cells; esterase activity), ``PI`` (nuclei of dead cells; broken membrane). ``dying`` cells
    have PI and some Calcein. Without ``nuclear`` the Hoechst channel is left out (a two-colour
    kit). Returns ``(image (C, Y, X) uint16, truth)``."""
    _, t = cells_image(size, n_cells, seed=seed, bleed=0.0, flat_depth=0.0, spots_max=0)
    rng = np.random.default_rng(seed + 11)
    ids = [int(k) for k in np.unique(t.cells) if k]
    rng.shuffle(ids)
    n_dead = int(round(dead_fraction * len(ids)))
    dead = set(ids[:n_dead])
    dying_set = set(ids[n_dead:n_dead + dying])
    live = set(ids) - dead - dying_set
    h = w = size
    hoechst = np.where(t.nuclei > 0, 900.0, 0.0)
    calcein = np.zeros((h, w))
    pi = np.zeros((h, w))
    for k in ids:
        cell, nuc = t.cells == k, t.nuclei == k
        b = rng.uniform(0.7, 1.3)
        if k in live:
            calcein[cell] = 800.0 * b
        elif k in dying_set:
            calcein[cell] = 250.0 * b
            pi[nuc] = 700.0 * b
        else:
            pi[nuc] = 1000.0 * b
            hoechst[nuc] *= 1.4  # condensed chromatin
    chans = [hoechst, calcein, pi] if nuclear else [calcein, pi]
    dyes = np.stack([ndi.gaussian_filter(c, 1.2) for c in chans])
    bg = np.array([20.0, 40.0, 15.0] if nuclear else [40.0, 15.0])
    obs = dyes + bg[:, None, None]
    noisy = rng.poisson(np.maximum(obs, 0)) + rng.normal(0, 3.0, obs.shape)
    img = np.clip(np.round(noisy + offset), 0, 4095).astype(np.uint16)
    return img, ViabilityTruth(t.cells, t.nuclei, dead, dying_set, live)


def cells_stack(size: int = 256, n_cells: int = 20, *, planes: int = 24, depth_sigma: float = 2.0, seed: int = 0,
                **kw: object) -> tuple[np.ndarray, Truth, np.ndarray]:  # fmt: skip
    """A z-stack ``(4, Z, Y, X)`` uint16 of the cells of ``cells_image`` lying on a tilted layer: each
    pixel's signal is in focus at a depth that rises from left to right (a quarter to three
    quarters of the stack) and fades over ``depth_sigma`` planes. Returns the stack, the truth of
    the 2D image and the in-focus depth of every column ``(X,)``."""
    img, truth = cells_image(size, n_cells, seed=seed, **kw)  # type: ignore[arg-type]
    rng = np.random.default_rng(seed + 1)
    signal = img.astype(np.float32) - truth.offset
    focus = planes * (0.25 + 0.5 * np.arange(size) / max(size - 1, 1))
    z = np.arange(planes, dtype=np.float32)[:, None]
    weight = np.exp(-0.5 * ((z - focus[None, :]) / depth_sigma) ** 2)  # (Z, X)
    stack = signal[:, None] * weight[None, :, None, :]
    noisy = rng.poisson(np.clip(stack, 0, None)).astype(np.float32) + rng.normal(0, 2.0, stack.shape)
    return np.clip(np.round(noisy + truth.offset), 0, 4095).astype(np.uint16), truth, focus


@dataclass
class VolumeTruth:
    nuclei: np.ndarray  # (Z, Y, X) labels
    cells: np.ndarray  # (Z, Y, X) labels, nucleus i in cell i
    z_ratio: float  # z step / pixel size
    gfp_positive: set[int] = field(default_factory=set)
    gfp_nc_ratio: dict[int, float] = field(default_factory=dict)  # GFP dye amount, nucleus / cytoplasm


def cells_volume(size: int = 128, n_cells: int = 12, *, planes: int = 24, z_ratio: float = 3.0, seed: int = 0,
                 nucleus_radius: float = 9.0, touching: bool = True) -> tuple[np.ndarray, VolumeTruth]:  # fmt: skip
    """A z-stack ``(3, Z, Y, X)`` uint16 (``DAPI``, ``Actin``, ``GFP``) of cells in 3D: ellipsoidal
    nuclei (radius ``nucleus_radius`` pixels in x and y; one z step is ``z_ratio`` pixels), each in
    a cell grown about 0.7 nucleus radii around it, some touching (``touching``). GFP is positive in
    about half the cells, nuclear in some of them (known nucleus / cytoplasm ratio). Blurred more
    in z than in x and y, with background, offset 100 and Poisson / read noise."""
    from skimage.segmentation import expand_labels

    rng = np.random.default_rng(seed)
    r = float(nucleus_radius)
    rz = r / z_ratio
    nuc = np.zeros((planes, size, size), np.int32)
    zz, yy, xx = np.mgrid[:planes, :size, :size].astype(np.float32)
    centres: list[tuple[float, float, float]] = []
    gap = (1.6 if touching else 2.6) * r  # centre spacing in x / y pixels (z scaled)
    tries = 0
    while len(centres) < n_cells and tries < 5000:
        tries += 1
        c = (rng.uniform(rz + 1, planes - rz - 1), rng.uniform(r + 2, size - r - 2), rng.uniform(r + 2, size - r - 2))
        if all(np.hypot(np.hypot((c[0] - o[0]) * z_ratio, c[1] - o[1]), c[2] - o[2]) >= gap for o in centres):
            centres.append(c)
    for i, (cz, cy, cx) in enumerate(centres, start=1):
        ry, rx = r * rng.uniform(0.85, 1.15), r * rng.uniform(0.85, 1.15)
        inside = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        nuc[inside & (nuc == 0)] = i
    cells = expand_labels(nuc, distance=0.7 * r, spacing=(z_ratio, 1, 1)).astype(np.int32)
    truth = VolumeTruth(nuc, cells, float(z_ratio))
    gfp = np.zeros(nuc.shape, np.float32)
    for i in range(1, len(centres) + 1):
        if rng.random() < 0.5:
            continue
        truth.gfp_positive.add(i)
        n_amt, c_amt = (900.0, 300.0) if rng.random() < 0.5 else (300.0, 600.0)
        truth.gfp_nc_ratio[i] = n_amt / c_amt
        gfp[nuc == i] = n_amt
        gfp[(cells == i) & (nuc != i)] = c_amt
    actin = np.where((cells > 0) & (nuc == 0), 500.0, np.where(nuc > 0, 150.0, 0.0)).astype(np.float32)
    dapi = np.where(nuc > 0, 1200.0, 0.0).astype(np.float32)
    sigma = (0.6, 1.0, 1.0)  # in planes, y, x: the PSF is about 2 x longer in z than across (0.6 planes = 1.8 px at z_ratio 3)
    out = []
    for dye, bg in ((dapi, 40.0), (actin, 60.0), (gfp, 50.0)):
        sig = ndi.gaussian_filter(dye, sigma) + bg
        noisy = rng.poisson(sig).astype(np.float32) + rng.normal(0, 3.0, sig.shape)
        out.append(np.clip(np.round(noisy + 100), 0, 4095).astype(np.uint16))
    return np.stack(out), truth


def dividing_series(size: int = 192, frames: int = 8, *, n_cells: int = 6, divide: dict[int, int] | None = None, step: float = 2.0,
                    nucleus_radius: float = 7.0, seed: int = 0) -> tuple[np.ndarray, list[tuple[int, int, int, float, float]]]:  # fmt: skip
    """A time series ``(T, 2, Y, X)`` uint16 (DAPI nuclei, Actin cells) of cells drifting by about
    ``step`` pixels a frame; the cells in ``divide`` (cell index -> frame, default {0: frames // 2})
    become two daughters at that frame, ±1.8 nucleus radii apart. Truth: ``(frame, track, parent,
    y, x)`` rows, tracks numbered in order of first appearance, parent -1 for none."""
    rng = np.random.default_rng(seed)
    divide = {0: frames // 2} if divide is None else divide
    grid = int(np.ceil(np.sqrt(n_cells)))
    pitch = size / grid
    cells = []  # [track, parent, y, x, vy, vx]
    for k in range(n_cells):
        cy, cx = (k // grid + 0.5) * pitch, (k % grid + 0.5) * pitch
        ang = rng.uniform(0, 2 * np.pi)
        cells.append([k, -1, cy, cx, step * np.sin(ang), step * np.cos(ang)])
    origin = {k: k for k in range(n_cells)}  # track -> the starting cell it came from
    next_id = n_cells
    out = np.zeros((frames, 2, size, size), np.float32)
    truth: list[tuple[int, int, int, float, float]] = []
    yy, xx = np.mgrid[:size, :size]
    for t in range(frames):
        nxt = []
        for c in cells:
            if divide.get(origin[c[0]]) == t and c[1] == -1:
                d = 1.8 * nucleus_radius
                a = rng.uniform(0, np.pi)
                for sgn in (-1, 1):
                    origin[next_id] = origin[c[0]]
                    nxt.append([next_id, c[0], c[2] + sgn * d * np.sin(a), c[3] + sgn * d * np.cos(a), c[4], c[5]])
                    next_id += 1
            else:
                nxt.append(c)
        cells = nxt
        for c in cells:
            c[2], c[3] = c[2] + c[4] + rng.normal(0, 0.3), c[3] + c[5] + rng.normal(0, 0.3)
            r2 = (yy - c[2]) ** 2 + (xx - c[3]) ** 2
            out[t, 0][r2 <= nucleus_radius**2] = 1000.0
            out[t, 1][r2 <= (2.0 * nucleus_radius) ** 2] += 300.0
            truth.append((t, int(c[0]), int(c[1]), float(c[2]), float(c[3])))
        cells = [c for c in cells if 0 <= c[2] < size and 0 <= c[3] < size]
    out = ndi.gaussian_filter(out, (0, 0, 1.0, 1.0)) + 100.0
    out = rng.poisson(out).astype(np.float32)
    return np.clip(out, 0, 4095).astype(np.uint16), truth


__all__ = ["NAMES", "Truth", "VolumeTruth", "cells_image", "cells_stack", "cells_volume", "dividing_series", "single_stain_control"]
