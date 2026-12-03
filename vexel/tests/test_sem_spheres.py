"""Negative-stain round particles (protein cages): ring matching on the shell, picks, outlines,
the size without a diameter, and the analysis preset."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from vexel.packs.sem.annotate import evaluate
from vexel.packs.sem.spheres import pick, spheres_labels, typical_diameter


def cages(seed: int = 0, shape: tuple[int, int] = (420, 420), n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Touching cages: light shells, textured centres, stain pooled around them on a light film."""
    rng = np.random.default_rng(seed)
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    circles: list[tuple[float, float, float]] = []
    for _ in range(20000):
        if len(circles) >= n:
            break
        r = rng.uniform(24, 36)
        cx, cy = rng.normal(W / 2, W / 4), rng.normal(H / 2, H / 4)
        if r < cx < W - r and r < cy < H - r and all(math.hypot(cx - x, cy - y) > r + q - 2 for x, y, q in circles):
            circles.append((cx, cy, r))
    truth = np.zeros(shape, np.int32)
    dist = np.full(shape, np.inf)
    for i, (cx, cy, r) in enumerate(circles, 1):
        d = np.hypot(xx - cx, yy - cy)
        dist = np.minimum(dist, d - r)
        truth[d < r + 1] = i
    img = 0.85 - 0.45 * np.exp(-np.clip(dist, 0, None) / 10.0) * (dist > -1)
    tex = ndi.gaussian_filter(rng.normal(0, 1, shape), 2.5) * 4
    for cx, cy, r in circles:
        d = np.hypot(xx - cx, yy - cy)
        img[d < r - 4] = rng.uniform(0.3, 0.55) + 0.12 * tex[d < r - 4]
        sh = np.exp(-0.5 * ((d - (r - 3.5)) / 2.2) ** 2) * (d < r + 4)
        img = img * (1 - sh) + 0.68 * sh
    img = ndi.gaussian_filter(img, 1.3) + rng.normal(0, 0.035, shape)
    return (np.clip(img, 0, 1) * 255).astype(np.float32), truth


def test_cages_found_and_outlined_with_a_diameter():
    img, truth = cages()
    labels, picks, info = pick(img, diameter=60)
    s = evaluate(labels, truth)
    assert s["f1"] > 0.93 and s["mean_iou"] > 0.8 and s["diameter_error"] < 0.1, s
    assert len(picks) == int(labels.max())


def test_size_found_without_a_diameter():
    img, truth = cages(seed=1)
    d = typical_diameter(img, 20, 160)
    assert d is not None and 45 < d < 80, d
    s = evaluate(spheres_labels(img, min_diameter=20, max_diameter=160)[0], truth)
    assert s["f1"] > 0.9, s


def test_empty_film_has_no_cages():
    rng = np.random.default_rng(3)
    img = (0.8 + ndi.gaussian_filter(rng.normal(0, 0.05, (300, 300)), 2)) * 255
    labels, picks, _ = pick(img.astype(np.float32), diameter=60)
    assert len(picks) <= 1


def test_analysis_preset_measures_cages():
    from vexel.packs.sem.analysis import PRESETS, RECIPES, particle_base_labels

    assert "particles_spheres" in PRESETS
    img, truth = cages(seed=2)
    p = RECIPES["particles"].resolve({"separation": "spheres", "min_diameter": 20.0, "sphere_diameter": 60.0})
    labels, centres = particle_base_labels(img, None, p)
    assert centres is None and evaluate(labels, truth)["f1"] > 0.9
