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


__all__ = ["NAMES", "Truth", "cells_image", "single_stain_control"]
