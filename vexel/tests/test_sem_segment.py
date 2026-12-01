"""Preset workflows: preprocessing run before a measurement segments, the edge-barrier
watershed for packed bright-rim particles, and cells found along their membrane ring."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage as ndi

from vexel.packs.sem import analysis
from vexel.packs.sem.analysis import PRESETS, RECIPES, AnalysisSpec
from vexel.packs.sem.measure import Scale


def _packed_particles(seed: int = 0, shape: tuple[int, int] = (360, 480)) -> tuple[np.ndarray, int]:
    """Touching discs as in a secondary-electron image: grey faces shaded from one side, a
    bright rim at each edge, dark crevices between them, noise. Returns (image, count)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    img = np.full(shape, 40.0)
    centres: list[tuple[float, float, float]] = []
    tries = 0
    while len(centres) < 40 and tries < 4000:
        tries += 1
        r = rng.uniform(16, 30)
        cx, cy = rng.uniform(r + 2, w - r - 2), rng.uniform(r + 2, h - r - 2)
        if all(math.hypot(cx - x, cy - y) > (r + q) * 0.92 for x, y, q in centres):  # touching, slightly overlapping
            centres.append((cx, cy, r))
    for cx, cy, r in centres:  # later ones on top
        d = np.hypot(xx - cx, yy - cy)
        inside = d < r
        face = 120 + 50 * ((xx - cx) / r)  # shading across the face
        rim = 90 * np.exp(-(((d - r + 2.0) / 1.6) ** 2))
        img[inside] = (face + rim)[inside]
    img = ndi.gaussian_filter(img, 0.8) + rng.normal(0, 6, shape)
    return img.astype(np.float32), len(centres)


def _labels_count(lab: np.ndarray, min_area: float) -> int:
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return int((sizes >= min_area).sum())


def test_edge_barrier_watershed_finds_packed_particles():
    from vexel.packs.sem.segment import edge_labels

    img, n = _packed_particles()
    lab = edge_labels(img, min_diameter=16)
    found = _labels_count(lab, math.pi * 8**2)
    assert abs(found - n) <= max(3, 0.12 * n), (found, n)
    # the plain threshold joins packed particles into a few blobs
    thr, _ = ndi.label(ndi.gaussian_filter(img, 1) > 80)
    assert _labels_count(thr, math.pi * 8**2) < 0.6 * n


def test_particles_recipe_edge_separation_and_preset():
    img, n = _packed_particles(seed=3)
    pr = PRESETS["particles_edge"]
    assert pr.recipe == "particles" and pr.params["separation"] == "edge" and [s.op for s in pr.steps()] == ["denoise"]
    spec = AnalysisSpec(id=1, recipe="particles", params=dict(pr.params), prep=pr.steps(), preset=pr.key)
    an = analysis.run(spec, img, Scale())
    assert an.error is None
    total = an.value("particles") + an.value("at_border")
    assert abs(total - n) <= max(4, 0.15 * n), (total, n)


def _cell(shape: tuple[int, int] = (480, 560), seed: int = 1) -> tuple[np.ndarray, float, float]:
    """One large lobed cell with a dark membrane ring and a darker textured nucleus on a light
    background. Returns (image, cell area, nucleus area) in pixels."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    th = np.arctan2(yy - 240, xx - 280)
    rad = 150 + 18 * np.cos(2 * th) + 10 * np.sin(3 * th)
    d = np.hypot(xx - 280, yy - 240)
    cell = d < rad
    nucleus = np.hypot((xx - 250) / 55, (yy - 225) / 45) < 1
    img = np.full(shape, 190.0)
    img[cell] = 160
    img[nucleus] = 95
    img += np.where(cell, rng.normal(0, 14, shape), 0)  # texture inside
    img -= 110 * np.exp(-(((d - rad) / 3.0) ** 2))  # the membrane
    img = ndi.gaussian_filter(img, 1.0) + rng.normal(0, 5, shape)
    return img.astype(np.float32), float(cell.sum()), float(nucleus.sum())


def test_ring_parents_outline_a_lobed_cell():
    from skimage.draw import polygon

    from vexel.packs.sem.segment import ring_parents

    img, area, _ = _cell()
    outs = ring_parents(img)
    assert len(outs) == 1
    rr, _cc = polygon(outs[0][:, 1], outs[0][:, 0], img.shape)
    assert abs(len(rr) - area) / area < 0.06


def test_nested_cell_preset_measures_nucleus_ratio():
    img, area, nuc = _cell()
    pr = PRESETS["nested_cell"]
    spec = AnalysisSpec(id=1, recipe="nested", params=dict(pr.params), prep=pr.steps(), preset=pr.key)
    an = analysis.run(spec, img, Scale())
    assert an.error is None and an.value("parents") == 1 and an.value("with_child") == 1
    assert abs(an.value("ratio_mean") - nuc / area) < 0.03


def test_presets_and_preprocessing_are_valid_and_kept_in_records():
    from vexel.packs.sem.process import OPS

    for key, pr in PRESETS.items():
        RECIPES[pr.recipe].resolve(pr.params)
        for st in pr.steps():
            assert OPS[st.op].role in ("correct", "prep"), (key, st.op)
            OPS[st.op].resolve(st.params)
    assert {"particles_edge", "layers_curved", "nested_cell"} <= set(PRESETS)
    assert all(k in PRESETS for k in RECIPES)  # each recipe has its own preset (same key)
    from vexel.packs.sem.measure import MeasurementSet

    ms = MeasurementSet(image={"file": "a.tif", "sha256": "0", "shape": [100, 100]})
    spec = ms.add_analysis("particles", None, prep=PRESETS["particles_edge"].steps(), preset="particles_edge", separation="edge")
    assert spec.prep[0].op == "denoise" and spec.preset == "particles_edge"
    back = MeasurementSet.model_validate_json(ms.to_json())
    assert back.analyses[0].prep == spec.prep and back.analyses[0].preset == "particles_edge"
    with pytest.raises(ValueError):
        ms.add_analysis("particles", None, prep=[{"op": "contrast"}])  # display steps never feed a measurement
    with pytest.raises(ValueError):
        ms.add_analysis("particles", None, prep=[{"op": "denoise", "params": {"strength": 99}}])


def test_preprocessing_changes_what_is_measured_and_is_cached():
    from vexel.packs.sem.process import Step

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:200, 0:260].astype(float)
    img = 100 + 0.6 * xx  # strong brightness ramp
    for cx, cy in ((60, 60), (130, 120), (200, 70), (90, 160)):
        img[np.hypot(xx - cx, yy - cy) < 14] += 60
    img = (img + rng.normal(0, 3, img.shape)).astype(np.float32)
    plain = AnalysisSpec(id=1, recipe="particles", params={"min_diameter": 6.0})
    levelled = AnalysisSpec(id=2, recipe="particles", params={"min_diameter": 6.0}, prep=[Step(op="background", params={"order": 1})])
    a0 = analysis.run(plain, img, Scale())
    a1 = analysis.run(levelled, img, Scale())
    assert a1.value("particles") == 4 and a0.value("particles") != 4  # the ramp spoils the global threshold
    out1 = analysis.preprocess(img, (0, 0, 260, 200), levelled.prep)
    assert analysis.preprocess(img, (0, 0, 260, 200), levelled.prep) is out1  # cached for previews
    off = [Step(op="background", params={"order": 1}, enabled=False)]
    assert analysis.run(AnalysisSpec(id=3, recipe="particles", params={"min_diameter": 6.0}, prep=off), img, Scale()).value(
        "particles") == a0.value("particles")  # fmt: skip


def test_local_contrast_evens_out_brightness():
    from vexel.packs.sem.process import local_contrast

    yy, xx = np.mgrid[0:200, 0:200].astype(float)
    img = (50 + xx) * (1 + 0.3 * np.sin(yy / 6))  # contrast grows to the right
    out = local_contrast(img, window=24)
    left, right = out[:, 20:60], out[:, 140:180]
    assert abs(left.std() - right.std()) / right.std() < 0.25
    assert np.isfinite(out).all()


def test_multiscale_fusion_lifts_low_contrast_shaded_particles():
    from vexel.packs.sem.plan import make_plan
    from vexel.packs.sem.process import OPS, Step, assess_low_contrast, multiscale_fusion

    h, w = 192, 192
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shading = 68.0 + (xx / w) * 46.0 + (yy / h) * 10.0
    centers = [(40, 44, 13), (96, 48, 14), (152, 46, 13), (44, 140, 14), (100, 142, 13), (152, 138, 14)]
    img = shading.copy()
    for cx, cy, r in centers:
        d = np.hypot(xx - cx, yy - cy)
        inside = d <= r
        img[inside] += 18.0 * np.maximum(0.45, 1.0 - 0.35 * (d[inside] / r) ** 2)
    rng = np.random.default_rng(7)
    img = np.clip(img + rng.normal(0.0, 1.8, img.shape), 0, 255).astype(np.float32)

    assert "multiscale_fusion" in OPS and OPS["multiscale_fusion"].role == "prep"
    lc = assess_low_contrast(img)
    assert lc["is_low_contrast"] is True and lc["dynamic_range"] < 92.0

    fused = multiscale_fusion(img, base_scale=16.0, fusion_strength=0.82, auto_adapt=True)
    assert np.isfinite(fused).all()
    gap_before = float(np.mean([img[cy, cx] - img[cy, min(w - 1, cx + r + 8)] for cx, cy, r in centers]))
    gap_after = float(np.mean([fused[cy, cx] - fused[cy, min(w - 1, cx + r + 8)] for cx, cy, r in centers]))
    # the particles stand out more against the shading: the gap relative to each image's own grey range
    rng_before = float(np.subtract(*np.percentile(img, (99, 1))))
    rng_after = float(np.subtract(*np.percentile(fused, (99, 1))))
    assert gap_after / rng_after > 1.5 * gap_before / rng_before

    # after background levelling (which alone already finds all six here) it keeps all six
    spec_fused = AnalysisSpec(id=1, recipe="particles", params={"min_diameter": 8.0}, prep=[Step(op="background"), Step(op="multiscale_fusion")])
    an = analysis.run(spec_fused, img, Scale())
    assert an.error is None and an.value("particles") == len(centers)

    # optional only: the planner and the presets do not switch it on (not yet shown to help on real images)
    plan = make_plan(img, goal="颗粒分割", models=False)
    assert not any(s["op"] == "multiscale_fusion" for s in plan.prep)
    from vexel.packs.sem.analysis import PRESETS

    assert not any(st.op == "multiscale_fusion" for pr in PRESETS.values() for st in pr.steps())
    # a chain before it (background levelling leaves values past 255) does not change its scale
    from vexel.packs.sem.process import background

    lev = background(img * 4.0)  # a brighter, 12-bit-like image, levelled
    f1 = multiscale_fusion(lev)
    assert np.isfinite(f1).all() and abs(float(np.ptp(f1)) / float(np.ptp(lev)) - 1) < 0.6


def _rings(polarity: str = "bright_rim", seed: int = 2, shape: tuple[int, int] = (320, 420)) -> tuple[np.ndarray, list[tuple[float, float, float]], float]:
    """Hollow particles: a rim (width 4 px) brighter (or darker) than both the centre and the
    background, some touching. Returns (image, [(x, y, outer radius)], rim width)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    img = np.full(shape, 110.0)
    rings: list[tuple[float, float, float]] = []
    tries = 0
    while len(rings) < 22 and tries < 5000:
        tries += 1
        r = rng.uniform(12, 20)
        cx, cy = rng.uniform(r + 6, w - r - 6), rng.uniform(r + 6, h - r - 6)
        if all(math.hypot(cx - x, cy - y) > (r + q) * 0.97 for x, y, q in rings):
            rings.append((cx, cy, r))
    rim_w = 4.0
    sign = 1 if polarity == "bright_rim" else -1
    for cx, cy, r in rings:
        d = np.hypot(xx - cx, yy - cy)
        img[d < r - rim_w] = 110 - sign * 35  # the centre
        img[(d >= r - rim_w) & (d < r)] = 110 + sign * 70  # the rim
    img = ndi.gaussian_filter(img, 1.0) + rng.normal(0, 6, shape)
    return img.astype(np.float32), rings, rim_w


@pytest.mark.parametrize("polarity", ["bright_rim", "dark_rim"])
def test_ring_particles_found_with_inner_diameter_and_wall(polarity):
    img, rings, rim_w = _rings(polarity)
    spec = AnalysisSpec(id=1, recipe="particles", params={"separation": "rim", "rim_polarity": polarity, "rim_width": rim_w, "min_diameter": 12.0})
    an = analysis.run(spec, img, Scale())
    assert an.error is None
    total = an.value("particles") + an.value("at_border")
    assert abs(total - len(rings)) <= 2, (total, len(rings))
    true_d = np.mean([2 * r for *_xy, r in rings])
    true_in = np.mean([2 * (r - rim_w) for *_xy, r in rings])
    assert abs(an.value("diameter_mean") - true_d) / true_d < 0.1
    assert abs(an.value("inner_diameter_mean") - true_in) / true_in < 0.15
    assert abs(an.value("wall_mean") - rim_w) < 1.5
    assert {"inner_diameter", "wall"} <= set(an.objects.columns)
    # only the ring mode knows the centre: the threshold mode fills the rings and gives no inner diameter
    plain = analysis.run(AnalysisSpec(id=2, recipe="particles", params={"min_diameter": 12.0, "feature": "bright" if polarity == "bright_rim" else "dark"}), img, Scale())
    assert plain.value("inner_diameter_mean") is None
