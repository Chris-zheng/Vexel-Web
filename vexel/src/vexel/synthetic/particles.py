"""Synthetic SEM particle images with exact instance truth, for training and testing the
particle segmentation model (0.8 plan, step B).

Each sample is a grey image and an instance label map (0 background, 1..n particles, each
particle's *visible* pixels: a particle drawn later lies on top of earlier ones). What varies,
per sample, so a model learns the cases the threshold route gets wrong:

- **layout**: isolated particles, touching pairs and chains, overlapping particles (a later one
  partly covers an earlier one), dense agglomerates; coverage 5-45 %;
- **particles**: equivalent diameter 6-60 pixels (log-normal), ellipses up to 1.8:1, irregular
  outlines (low-order Fourier harmonics), each with its own brightness;
- **SEM contrast**: either the classic look (each particle's own brightness, weak bright rims,
  a shading direction) or (``se_fraction``) the physical secondary-electron edge effect: the
  yield rises as 1/cos of the surface tilt, blurred over the electrons' interaction range,
  times the particle material's yield relative to the substrate - from darker than the
  substrate to brighter, so the centre can be near or below the background while the rim is
  bright; bright particles on a darker substrate or (``dark`` fraction) the image inverted
  (dark particles, or dark rims with bright centres);
- **image**: substrate texture and gradient, blur, Gaussian and shot noise, scan stripes.

Everything is drawn in local windows (cost grows with the particles, not with the image).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

LAYOUTS = ("isolated", "touching", "overlapping", "agglomerate", "mixed")


@dataclass(frozen=True)
class SampleSpec:
    """What one sample was drawn with (stored next to it; the truth is the label map)."""

    layout: str
    d_median: float
    d_spread: float
    coverage: float
    elongation: float
    irregular: float
    dark: bool
    blur: float
    noise: float
    stripes: float
    seed: int
    se: bool = False  # physical SE edge effect (below)
    material: float = 1.0  # SE: the particles' yield over the substrate's (centre brightness)
    tilt_power: float = 1.0  # SE: yield ~ (1/cos tilt) ** tilt_power
    interaction: float = 1.0  # SE: blur of the yield (interaction range), pixels


def _spec(rng: np.random.Generator, seed: int, layout: str | None, dark_fraction: float, se_fraction: float = 0.0) -> SampleSpec:
    spec = SampleSpec(
        layout=layout or str(rng.choice(LAYOUTS, p=[0.15, 0.2, 0.2, 0.2, 0.25])),
        d_median=float(math.exp(rng.uniform(math.log(8.0), math.log(40.0)))),
        d_spread=float(rng.uniform(0.08, 0.35)),
        coverage=float(rng.uniform(0.05, 0.45)),
        elongation=float(rng.uniform(1.0, 1.8) if rng.random() < 0.5 else 1.0),
        irregular=float(rng.uniform(0.0, 0.12) if rng.random() < 0.5 else 0.0),
        dark=bool(rng.random() < dark_fraction),
        blur=float(rng.uniform(0.4, 1.6)),
        noise=float(math.exp(rng.uniform(math.log(0.01), math.log(0.12)))),
        stripes=float(rng.uniform(0.0, 0.05) if rng.random() < 0.25 else 0.0),
        seed=seed,
    )
    if se_fraction > 0:  # its own stream: the other settings of a seed stay as they were
        r2 = np.random.default_rng([seed, 7])
        if r2.random() < se_fraction:
            from dataclasses import replace

            # material yield: a third below the substrate (dark centres), a third near it (hollow look), a third above
            spec = replace(spec, se=True, material=float(r2.choice([r2.uniform(0.55, 0.9), r2.uniform(0.9, 1.15), r2.uniform(1.15, 1.8)])),
                           tilt_power=float(r2.uniform(0.8, 1.3)), interaction=float(r2.uniform(0.5, 2.0)))  # fmt: skip
    return spec


@dataclass
class _Particle:
    cx: float
    cy: float
    r: float  # equivalent radius
    aspect: float
    angle: float
    harm: np.ndarray  # (k, 2) Fourier amplitudes and phases of the outline
    level: float

    def radius_at(self, theta: np.ndarray) -> np.ndarray:
        """Outline radius in direction ``theta`` (image frame)."""
        t = theta - self.angle
        a, b = self.r * math.sqrt(self.aspect), self.r / math.sqrt(self.aspect)
        base = a * b / np.sqrt((b * np.cos(t)) ** 2 + (a * np.sin(t)) ** 2)
        wob = np.ones_like(t)
        for k, (amp, ph) in enumerate(self.harm, start=2):
            wob = wob + amp * np.cos(k * t + ph)
        return base * wob

    @property
    def reach(self) -> float:
        return self.r * math.sqrt(self.aspect) * (1 + float(np.abs(self.harm[:, 0]).sum())) + 2


def _new_particle(rng: np.random.Generator, spec: SampleSpec, cx: float, cy: float, r: float) -> _Particle:
    k = 3
    amps = rng.uniform(0, spec.irregular, k) / np.arange(1, k + 1) if spec.irregular else np.zeros(k)
    harm = np.column_stack([amps, rng.uniform(0, 2 * np.pi, k)])
    aspect = 1.0 + (spec.elongation - 1.0) * rng.random()
    return _Particle(cx, cy, r, aspect, float(rng.uniform(0, np.pi)), harm, float(rng.uniform(0.75, 1.0)))


def _radius(rng: np.random.Generator, spec: SampleSpec) -> float:
    return float(np.clip(spec.d_median * math.exp(rng.normal(0, spec.d_spread)), 6.0, 60.0)) / 2


def _layout(rng: np.random.Generator, spec: SampleSpec, rows: int, cols: int) -> list[_Particle]:
    """Centres and sizes: free placement, or against / partly over an existing particle."""
    target = spec.coverage * rows * cols
    parts: list[_Particle] = []
    area = 0.0
    p_contact = {"isolated": 0.0, "touching": 0.6, "overlapping": 0.6, "agglomerate": 0.85, "mixed": 0.45}[spec.layout]
    tries = 0
    while area < target and tries < 4000:
        tries += 1
        r = _radius(rng, spec)
        if parts and rng.random() < p_contact:
            q = parts[int(rng.integers(len(parts)))]
            ang = rng.uniform(0, 2 * np.pi)
            if spec.layout == "overlapping" or (spec.layout in ("agglomerate", "mixed") and rng.random() < 0.4):
                depth = rng.uniform(0.15, 0.45)  # a fraction of the smaller radius covered
            else:
                depth = rng.uniform(-0.02, 0.12)  # just touching
            dist = q.radius_at(np.array([ang]))[0] + r - depth * min(r, q.r)
            cx, cy = q.cx + dist * math.cos(ang), q.cy + dist * math.sin(ang)
            # not deep into a third particle (it would vanish under the new one)
            if any(o is not q and math.hypot(cx - o.cx, cy - o.cy) < 0.75 * (r + o.r) for o in parts):
                continue
        else:
            cx, cy = rng.uniform(-r, cols + r), rng.uniform(-r, rows + r)
            gap = 3.0 if spec.layout == "isolated" else 1.5
            if any(math.hypot(cx - o.cx, cy - o.cy) < r + o.r + gap for o in parts):
                continue
        if not (-r < cx < cols + r and -r < cy < rows + r):
            continue
        parts.append(_new_particle(rng, spec, cx, cy, r))
        area += math.pi * r * r
    return parts


def render(rows: int, cols: int, parts: list[_Particle], spec: SampleSpec, rng: np.random.Generator,
           ss: int = 2) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Grey image (float32) and instance labels (int32) of the particles in drawing order."""
    from scipy import ndimage as ndi

    labels = np.zeros((rows, cols), np.int32)
    height = np.zeros((rows, cols), np.float32)  # top surface: dome of the visible particle
    height_px = np.zeros((rows, cols), np.float32)  # the same in pixels (for the SE tilt)
    level = np.zeros((rows, cols), np.float32)
    cover = np.zeros((rows, cols), np.float32)
    off = (np.arange(ss) + 0.5) / ss - 0.5
    for i, p in enumerate(parts, start=1):
        reach = p.reach
        y0, y1 = max(int(p.cy - reach), 0), min(int(p.cy + reach) + 2, rows)
        x0, x1 = max(int(p.cx - reach), 0), min(int(p.cx + reach) + 2, cols)
        if y0 >= y1 or x0 >= x1:
            continue
        yy = (np.arange(y0, y1)[:, None] + 0.5 + off[None, :]).reshape(-1)
        xx = (np.arange(x0, x1)[:, None] + 0.5 + off[None, :]).reshape(-1)
        dy, dx = yy[:, None] - p.cy, xx[None, :] - p.cx
        rho = np.hypot(dx, dy)
        edge = p.radius_at(np.arctan2(dy, dx))
        u = np.clip(rho / np.maximum(edge, 1e-6), 0, 1)
        inside = rho <= edge
        frac = inside.reshape(y1 - y0, ss, x1 - x0, ss).mean(axis=(1, 3))
        dome = np.where(inside, np.sqrt(1 - u**2), 0).reshape(y1 - y0, ss, x1 - x0, ss).mean(axis=(1, 3))
        own = frac >= 0.5
        sl = (slice(y0, y1), slice(x0, x1))
        labels[sl][own] = i
        height[sl] = np.where(own, dome, height[sl])
        height_px[sl] = np.where(own, dome * p.r, height_px[sl])
        level[sl] = np.where(frac > 0, p.level, level[sl])
        cover[sl] = np.maximum(cover[sl], frac)
    if spec.se:
        img = _se_image(rows, cols, height_px, cover, spec, rng)
    else:
        img = _classic(rows, cols, height, level, cover, labels, rng)
    if spec.dark:
        img = 1.0 - img
    img = ndi.gaussian_filter(img, spec.blur)
    if spec.stripes:
        from vexel.synthetic.sem import add_stripes

        img = add_stripes(img, spec.stripes, vary=0.5)
    shot = np.sqrt(np.clip(img, 0, None)) * rng.normal(0, 1, img.shape) * spec.noise * 0.5
    img = img + rng.normal(0, spec.noise, img.shape) + shot
    return img.astype(np.float32), labels


def _substrate(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    from vexel.synthetic.sem import surface_texture

    substrate = 0.15 + 0.15 * surface_texture(rows, cols, seed=int(rng.integers(1 << 30)))
    yy, xx = np.mgrid[0:rows, 0:cols] / max(rows, cols)
    return substrate + rng.uniform(-0.12, 0.12) * xx + rng.uniform(-0.12, 0.12) * yy


def _se_image(rows: int, cols: int, height_px: np.ndarray, cover: np.ndarray, spec: SampleSpec, rng: np.random.Generator) -> np.ndarray:
    """Secondary-electron image: yield ~ (1/cos tilt) ** k on the particles (tilt from the
    surface slope, capped where the wall is nearly vertical), times the material's yield over
    the substrate's, blurred over the interaction range; the flat substrate yields 1."""
    from scipy import ndimage as ndi

    gy, gx = np.gradient(ndi.gaussian_filter(height_px, 0.6))
    sec = np.minimum(np.sqrt(1 + gx * gx + gy * gy), 6.0)
    y = np.where(cover > 0, spec.material * sec**spec.tilt_power, 1.0)
    y = (1 - cover) + cover * y  # partly covered pixels
    y = ndi.gaussian_filter(y.astype(np.float32), spec.interaction)
    sub = _substrate(rows, cols, rng)
    scale = rng.uniform(0.12, 0.2)  # substrate grey per unit yield: rims (yield up to ~6) stay below saturation
    return sub + scale * (y - 1.0)


def _classic(rows: int, cols: int, height: np.ndarray, level: np.ndarray, cover: np.ndarray, labels: np.ndarray,
             rng: np.random.Generator) -> np.ndarray:  # fmt: skip
    """Each particle's own brightness, weak bright rims where the surface is steep, a shading side."""
    from scipy import ndimage as ndi

    shade_dir = rng.uniform(0, 2 * np.pi)
    gy, gx = np.gradient(ndi.gaussian_filter(height, 0.7))
    slope = np.hypot(gx, gy)
    rim = np.clip(slope / max(float(np.percentile(slope[labels > 0], 90)) if (labels > 0).any() else 1.0, 1e-3), 0, 1.5)
    shading = 0.5 * (gx * math.cos(shade_dir) + gy * math.sin(shade_dir)) / max(float(slope.max()), 1e-3)
    substrate = _substrate(rows, cols, rng)
    contrast = rng.uniform(0.25, 0.55)
    top = substrate + contrast * level * (0.75 + 0.25 * height) + 0.25 * contrast * rim + 0.2 * contrast * shading
    return (1 - cover) * substrate + cover * top


def _clean(labels: np.ndarray, min_area: int = 12) -> np.ndarray:
    """Drop tiny visible fragments (a particle almost covered, or a sliver at the border) to
    background and number the rest 1..n."""
    if not labels.any():
        return labels
    area = np.bincount(labels.ravel())
    keep = area >= min_area
    keep[0] = False
    new = np.zeros(len(area), np.int32)
    new[keep] = np.arange(1, int(keep.sum()) + 1)
    return new[labels]


def sample(size: int | tuple[int, int] = 256, seed: int = 0, *, layout: str | None = None,
           dark_fraction: float = 0.15, se_fraction: float = 0.0) -> tuple[np.ndarray, np.ndarray, SampleSpec]:  # fmt: skip
    """One training sample: grey image (float32, about 0-1), instance labels (int32), spec.
    ``se_fraction``: share of samples drawn with the physical SE edge effect."""
    rows, cols = (size, size) if isinstance(size, int) else size
    rng = np.random.default_rng(seed)
    spec = _spec(rng, seed, layout, dark_fraction, se_fraction)
    parts = _layout(rng, spec, rows, cols)
    img, labels = render(rows, cols, parts, spec, rng)
    return img, _clean(labels), spec


def spec_dict(spec: SampleSpec) -> dict:
    return asdict(spec)


__all__ = ["LAYOUTS", "SampleSpec", "render", "sample", "spec_dict"]
