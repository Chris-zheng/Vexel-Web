"""Synthetic brightfield frames of droplets with cells inside, with exact truth for both: the
training and test data of the droplet model (0.8 plan, step B).

Unlike ``vexel.synthetic.droplets`` (calibrated videos for the measurement benchmarks), these are
single frames made to cover what the classical route gets wrong (``docs/eval_cell_counting.md``):

- scenes: a single-file train in a channel with walls and junction edges, a packed emulsion
  (touching droplets with shared walls), a static array, scattered droplets;
- droplet outlines: thin or thick dark rings, darker or brighter interiors, refraction shading,
  a bright halo outside, slightly squeezed (elliptical) droplets;
- cells: dark discs, beads (dark ring with a bright centre) or dark cells with a bright halo;
  touching and overlapping cells, cells pressed against the droplet outline (partly hidden),
  a few loose cells in the oil;
- clutter that must not be counted: specks clearly smaller than the cells (dust, debris; often
  against a droplet's inner outline), short scratches, flow streaks and a lighter band inside
  the outline, and in channels closed rounded outlines of posts and chambers (not droplets);
- optics and files: uneven light, blur, motion blur along the flow, noise, JPEG compression.

``sample`` returns ``(image float32 0-255, droplet labels int32, cell labels int32, spec)``.
Labels are visible pixels; a cell mostly hidden under the droplet outline is left out of the
truth (nobody could count it). The true count of a droplet is the number of cells whose
centroid lies in it (``counts``).
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

SCENES = ("channel", "dense", "array", "scattered")
CELL_STYLES = ("disc", "bead", "halo")


@dataclass(frozen=True)
class FrameSpec:
    scene: str
    droplet_d: float  # typical droplet diameter, px
    cell_d: float  # typical cell diameter, px
    cell_style: str
    cells_per_droplet: float  # Poisson mean
    n_droplets: int
    n_cells: int
    jpeg: int  # JPEG quality, 0 = not compressed


@dataclass
class _Drop:
    cy: float
    cx: float
    r: float
    e: float  # x stretch (1 = round)


def _q(drops: list[_Drop], ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Owner (1..n, 0 = oil) of every grid point (rows ``ys``, columns ``xs``): a point belongs to
    the droplet it is deepest in (smallest d / r), which gives touching droplets a straight shared
    wall."""
    best = np.full((len(ys), len(xs)), np.inf, np.float32)
    owner = np.zeros(best.shape, np.int32)
    for i, d in enumerate(drops, start=1):
        r0, r1 = np.searchsorted(ys, [d.cy - d.r - 1, d.cy + d.r + 1])
        c0, c1 = np.searchsorted(xs, [d.cx - d.r * d.e - 1, d.cx + d.r * d.e + 1])
        if r0 >= r1 or c0 >= c1:
            continue
        q = np.sqrt(((xs[None, c0:c1] - d.cx) / (d.r * d.e)) ** 2 + ((ys[r0:r1, None] - d.cy) / d.r) ** 2).astype(np.float32)
        b, o = best[r0:r1, c0:c1], owner[r0:r1, c0:c1]
        better = (q < 1) & (q < b)
        b[better] = q[better]
        o[better] = i
    return owner


def _layout(scene: str, h: int, w: int, dd: float, rng: np.random.Generator) -> tuple[list[_Drop], dict]:
    cv = rng.uniform(0.01, 0.08)
    e = rng.uniform(1.0, 1.25) if rng.random() < 0.3 else 1.0
    geo: dict = {}
    centres: list[tuple[float, float]] = []
    if scene == "channel":
        band = dd * rng.uniform(1.05, 1.6)
        cy = rng.uniform(band / 2, h - band / 2) if h > band else h / 2
        geo["band"] = (cy - band / 2, cy + band / 2)
        x = rng.uniform(-dd, dd * 0.5)
        while x < w + dd:
            centres.append((cy + rng.normal(0, 0.04 * dd), x))
            x += dd * e * rng.uniform(1.08, 2.5)
    elif scene == "dense":
        s = dd * rng.uniform(0.93, 1.12)
        row = s * np.sqrt(3) / 2
        oy, ox = rng.uniform(-s, 0), rng.uniform(-s, 0)
        for j in range(int((h - oy) / row) + 2):
            for i in range(int((w - ox) / (s * e)) + 2):
                if rng.random() < 0.06:
                    continue
                centres.append((oy + j * row + rng.normal(0, 0.03 * s), ox + (i + 0.5 * (j % 2)) * s * e + rng.normal(0, 0.03 * s)))
    elif scene == "array":
        s = dd * rng.uniform(1.3, 2.0)
        oy, ox = rng.uniform(-s / 2, s / 2), rng.uniform(-s / 2, s / 2)
        for y in np.arange(oy, h + s, s):
            for x in np.arange(ox, w + s, s * e):
                if rng.random() < 0.9:
                    centres.append((y + rng.normal(0, 0.05 * dd), x + rng.normal(0, 0.05 * dd)))
        geo["traps"] = s
    else:  # scattered
        want = rng.uniform(0.15, 0.45) * h * w / (np.pi * dd * dd / 4)
        tries = 0
        while len(centres) < want and tries < 4000:
            tries += 1
            p = (rng.uniform(-dd / 3, h + dd / 3), rng.uniform(-dd / 3, w + dd / 3))
            if all(np.hypot(p[0] - c[0], (p[1] - c[1]) / e) > dd * 1.05 for c in centres):
                centres.append(p)
    drops = [_Drop(cy, cx, max(6.0, dd / 2 * (1 + rng.normal(0, cv))), e) for cy, cx in centres]
    drops = [d for d in drops if -d.r * d.e < d.cx < w + d.r * d.e and -d.r < d.cy < h + d.r]
    return drops, geo


def _disc(yy: np.ndarray, xx: np.ndarray, cy: float, cx: float, r: float, ss: int) -> np.ndarray:
    """Coverage of a disc on a grid (a ramp one output pixel wide)."""
    return np.clip(r - np.hypot(yy - cy, xx - cx) + 0.5, 0, 1).astype(np.float32)


def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf), np.float32)


def sample(size: int | tuple[int, int] = 256, seed: int = 0, *, scene: str | None = None,
           cell_style: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, FrameSpec]:  # fmt: skip
    rng = np.random.default_rng(seed)
    h, w = (size, size) if isinstance(size, int) else size
    scene = scene or str(rng.choice(SCENES, p=[0.35, 0.2, 0.2, 0.25]))
    style = cell_style or str(rng.choice(CELL_STYLES, p=[0.45, 0.35, 0.2]))
    dd = float(np.exp(rng.uniform(np.log(16), np.log(min(130, 0.7 * min(h, w))))))
    cd = float(np.clip(dd * rng.uniform(0.07, 0.22), 4, 16))
    lam = rng.uniform(0.2, 2.5)
    drops, geo = _layout(scene, h, w, dd, rng)

    ss = 2
    ys = (np.arange(h * ss) + 0.5) / ss
    xs = (np.arange(w * ss) + 0.5) / ss
    YY, XX = np.meshgrid(ys, xs, indexing="ij")
    owner_s = _q(drops, ys, xs)
    yn, xn = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    owner = _q(drops, np.arange(h) + 0.5, np.arange(w) + 0.5)

    # -- background: light, PDMS outside a channel, walls, junction edges
    level = rng.uniform(120, 200)
    bg = level + rng.uniform(-20, 20) * (XX / w - 0.5) + rng.uniform(-20, 20) * (YY / h - 0.5)
    bg -= rng.uniform(0, 30) * (((XX / w - 0.5) ** 2 + (YY / h - 0.5) ** 2) * 2)
    wall_w, wall_c = rng.uniform(1.5, 5), rng.uniform(40, 100)
    if "band" in geo:
        top, bot = geo["band"]
        outside = (YY < top) | (YY > bot)
        bg[outside] += rng.uniform(-40, 20)
        for edge in (top, bot):
            bg -= wall_c * np.clip(wall_w / 2 - np.abs(YY - edge) + 0.5, 0, 1)
        if rng.random() < 0.5:  # a junction: arcs of large radius outside the band
            for _ in range(rng.integers(1, 4)):
                R = rng.uniform(0.2, 0.8) * max(h, w)
                cy = rng.choice([top - R * rng.uniform(0.6, 1.1), bot + R * rng.uniform(0.6, 1.1)])
                cx = rng.uniform(0, w)
                ring = np.clip(wall_w / 2 - np.abs(np.hypot(YY - cy, XX - cx) - R) + 0.5, 0, 1)
                bg -= wall_c * ring * outside
        if rng.random() < 0.5:  # posts and chambers: closed rounded outlines that are not droplets
            for _ in range(rng.integers(1, 5)):
                py, px = rng.choice([top, bot]) + rng.choice([-1, 1]) * rng.uniform(0.3, 1.5) * dd, rng.uniform(0, w)
                hh, hw = rng.uniform(0.3, 1.5) * dd, rng.uniform(0.3, 1.5) * dd
                rr = rng.uniform(0.1, 0.9) * min(hh, hw)
                qy, qx = np.abs(YY - py) - hh + rr, np.abs(XX - px) - hw + rr
                sdf = np.hypot(np.maximum(qy, 0), np.maximum(qx, 0)) + np.minimum(np.maximum(qy, qx), 0) - rr
                ow = rng.uniform(2, 8)
                bg -= wall_c * np.clip(ow / 2 - np.abs(sdf) + 0.5, 0, 1) * outside
    elif "traps" in geo and rng.random() < 0.4:
        s = geo["traps"]
        gy, gx = np.mod(YY, s), np.mod(XX, s)
        bg -= 0.5 * wall_c * (np.clip(1.5 - np.minimum(gy, gx), 0, 1))
    if rng.random() < 0.25:  # a stray straight edge (scratch, chip edge)
        a, c = rng.uniform(0, np.pi), rng.uniform(0, min(h, w))
        bg -= wall_c * 0.6 * np.clip(wall_w / 2 - np.abs(XX * np.cos(a) + YY * np.sin(a) - c) + 0.5, 0, 1)

    # -- droplets: inside distance to the own outline (also along a shared wall)
    from skimage.segmentation import find_boundaries

    inside = owner_s > 0
    rim = find_boundaries(owner_s, mode="inner") & inside
    t = ndi.distance_transform_edt(inside & ~rim) / ss  # px from the own outline
    out_d = ndi.distance_transform_edt(~inside) / ss  # px from the nearest droplet (oil side)
    ring_w = rng.uniform(1.5, 5.0)
    ring_c = rng.uniform(35, 110)
    interior = rng.uniform(-25, 15)
    ring = np.clip(ring_w - t + 0.5, 0, 1) * inside
    img = bg + interior * inside * (1 - ring) - ring_c * ring
    if rng.random() < 0.5:  # refraction: shading that fades towards the middle
        img -= rng.uniform(10, 50) * np.exp(-t / rng.uniform(2, max(3, 0.2 * dd))) * inside * (1 - ring)
    if rng.random() < 0.5:  # a lighter band just inside a thick outline
        img += rng.uniform(5, 25) * np.exp(-np.maximum(t - ring_w, 0) / rng.uniform(1, 4)) * inside * (1 - ring)
    if rng.random() < 0.3:  # faint flow streaks inside droplets
        for _ in range(rng.integers(1, 2 * len(drops) + 2)):
            R, cy, cx = rng.uniform(0.3, 2) * dd, rng.uniform(0, h), rng.uniform(0, w)
            img -= rng.uniform(4, 18) * np.clip(0.6 - np.abs(np.hypot(YY - cy, XX - cx) - R), 0, 1) * inside * (1 - ring)
    if rng.random() < 0.4:  # bright halo just outside
        img += rng.uniform(10, 40) * np.clip(1.0 - np.abs(out_d - 1.0), 0, 1) * (~inside)

    # -- cells
    cells_s = np.zeros_like(img)
    cell_lab = np.zeros((h, w), np.int32)
    contrast = rng.uniform(30, 90)
    centre_gain = rng.uniform(10, 50)
    placed: list[tuple[float, float, float]] = []

    def put(cy: float, cx: float, r: float) -> None:
        cov = _disc(YY, XX, cy, cx, r, ss)
        if style == "disc":
            prof = -contrast * cov
        elif style == "bead":
            core = _disc(YY, XX, cy, cx, r * rng.uniform(0.35, 0.55), ss)
            prof = -contrast * (cov - core) + centre_gain * core
        else:  # halo
            halo = _disc(YY, XX, cy, cx, r + 1.5, ss) - cov
            prof = -contrast * cov + centre_gain * halo
        nonlocal cells_s
        cells_s = np.where(cov > 0, prof, cells_s) if style != "halo" else cells_s + prof
        placed.append((cy, cx, r))

    rc = cd / 2
    for i, d in enumerate(drops, start=1):
        k = int(rng.poisson(lam))
        mine: list[tuple[float, float, float]] = []
        for _ in range(k):
            r = rc * (1 + rng.normal(0, 0.08))
            for _try in range(40):
                touching = bool(mine) and rng.random() < 0.35
                if touching:  # touching or overlapping a cell already there
                    oy, ox, orr = mine[rng.integers(len(mine))]
                    a = rng.uniform(0, 2 * np.pi)
                    dist = (orr + r) * rng.uniform(0.75, 1.1)
                    cy, cx = oy + dist * np.sin(a), ox + dist * np.cos(a)
                elif rng.random() < 0.25:  # pressed against the outline
                    a = rng.uniform(0, 2 * np.pi)
                    rad = d.r - ring_w - r * rng.uniform(-0.3, 0.6)
                    cy, cx = d.cy + rad * np.sin(a), d.cx + rad * d.e * np.cos(a)
                else:
                    a, rad = rng.uniform(0, 2 * np.pi), (d.r - ring_w - r) * np.sqrt(rng.random())
                    cy, cx = d.cy + rad * np.sin(a), d.cx + rad * d.e * np.cos(a)
                iy, ix = int(cy), int(cx)
                if not (0 <= iy < h and 0 <= ix < w) or owner[iy, ix] != i:
                    continue
                if any(np.hypot(cy - p[0], cx - p[1]) < (p[2] + r) * 0.7 for p in mine):
                    continue
                if not touching and any(np.hypot(cy - p[0], cx - p[1]) < (p[2] + r) * 1.15 for p in mine):
                    continue
                mine.append((cy, cx, r))
                put(cy, cx, r)
                break
    for _ in range(int(rng.poisson(0.4))):  # loose cells in the oil
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        if owner[int(cy), int(cx)] == 0 and out_d[int(cy * ss), int(cx * ss)] > rc + 2:
            put(cy, cx, rc)
    img += cells_s * (1 - ring)

    # cell labels at pixel centres: later cells are in front; hidden under the outline -> not visible
    ring_n = ring[ss // 2 :: ss, ss // 2 :: ss]
    n_cells = 0
    for cy, cx, r in placed:
        m = (np.hypot(yn - cy, xn - cx) <= r) & (ring_n < 0.5)
        full = np.pi * r * r
        if m.sum() < max(4, 0.35 * full):
            continue
        n_cells += 1
        cell_lab[m] = n_cells

    # -- clutter that is not a cell: specks clearly smaller than the cells (anywhere, often against
    # a droplet's inner outline), short scratches
    for _ in range(int(rng.poisson(rng.uniform(0, 12) * h * w / 65536))):
        r = rng.uniform(0.5, max(0.6, 0.6 * rc))
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        if drops and rng.random() < 0.3:
            d = drops[rng.integers(len(drops))]
            a = rng.uniform(0, 2 * np.pi)
            rad = d.r - ring_w - r * rng.uniform(0, 1.5)
            cy, cx = d.cy + rad * np.sin(a), d.cx + rad * d.e * np.cos(a)
        sign = -1 if rng.random() < 0.85 else 1
        img += sign * rng.uniform(10, 70) * _disc(YY, XX, cy, cx, r, ss)
    for _ in range(int(rng.poisson(rng.uniform(0, 2) * h * w / 65536))):
        cy, cx, a, ln = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(0, np.pi), rng.uniform(1.5, 4) * cd
        u = (XX - cx) * np.cos(a) + (YY - cy) * np.sin(a)
        v = -(XX - cx) * np.sin(a) + (YY - cy) * np.cos(a)
        img -= rng.uniform(10, 50) * np.clip(0.8 - np.abs(v), 0, 1) * (np.abs(u) < ln / 2)

    # -- optics and file
    img = img.reshape(h, ss, w, ss).mean(axis=(1, 3))
    img = ndi.gaussian_filter(img, rng.uniform(0.3, 1.3))
    if rng.random() < 0.15:
        img = ndi.uniform_filter1d(img, int(rng.integers(2, 6)), axis=1)
    img = img + rng.normal(0, rng.uniform(1.5, 8), img.shape)
    q = int(rng.integers(35, 91)) if rng.random() < 0.5 else 0
    img = _jpeg(img, q) if q else np.clip(img, 0, 255)

    # renumber droplets 1..n (some may have no visible pixels at the native grid)
    ids = np.unique(owner)
    ids = ids[ids > 0]
    lut = np.zeros(len(drops) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    drop_lab = lut[owner]
    cell_lab = _clean(cell_lab, 4)
    spec = FrameSpec(scene, round(dd, 2), round(cd, 2), style, round(float(lam), 3), int(drop_lab.max()), int(cell_lab.max()), q)
    return img.astype(np.float32), drop_lab, cell_lab, spec


def _clean(labels: np.ndarray, min_area: int) -> np.ndarray:
    area = np.bincount(labels.ravel())
    keep = np.nonzero(area >= min_area)[0]
    keep = keep[keep > 0]
    lut = np.zeros(len(area), np.int32)
    lut[keep] = np.arange(1, len(keep) + 1)
    return lut[labels]


def counts(droplets: np.ndarray, cells: np.ndarray) -> dict[int, int]:
    """Cells per droplet: a cell belongs to the droplet its centroid lies in (every droplet
    listed, empty ones with 0)."""
    out = {int(i): 0 for i in np.unique(droplets) if i > 0}
    n = int(cells.max())
    if n:
        com = ndi.center_of_mass(np.ones_like(cells), cells, range(1, n + 1))
        for y, x in com:
            d = int(droplets[min(int(round(y)), droplets.shape[0] - 1), min(int(round(x)), droplets.shape[1] - 1)])
            if d:
                out[d] = out.get(d, 0) + 1
    return out


__all__ = ["CELL_STYLES", "SCENES", "FrameSpec", "counts", "sample"]
