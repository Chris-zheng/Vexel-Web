"""How the steps hand over: segmentation works on the preprocessed image (whole-image steps plus
the method's own), training uses exactly what the measurement segments, deconvolution, and
presets adjusted to the image's brightness, contrast and noise."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from vexel.packs.sem import annotate
from vexel.packs.sem.adapt import adapt, profile
from vexel.packs.sem.analysis import PRESETS, analysis_input
from vexel.packs.sem.measure import MeasurementSet
from vexel.packs.sem.process import Processing, Step, apply, deconvolve, psf_sigma


def _discs(seed: int = 0, noise: float = 4.0, gradient: float = 0.0, n: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:320, :320]
    truth = np.zeros((320, 320), np.int32)
    img = np.full((320, 320), 60.0)
    c: list[tuple[float, float, float]] = []
    while len(c) < n:
        x, y, r = *rng.uniform(15, 305, 2), rng.uniform(6, 11)
        if all(math.hypot(x - a, y - b) > r + q + 3 for a, b, q in c):
            c.append((x, y, r))
            truth[np.hypot(xx - x, yy - y) < r] = len(c)
    img[truth > 0] = 160
    img = ndi.gaussian_filter(img, 1.0) + rng.normal(0, noise, img.shape) + gradient * xx / 320
    return img.astype(np.float32), truth


def test_segmentation_preprocessing_reaches_segmentation_not_manual_tools():
    img, _ = _discs()
    plain = apply(img, Processing())
    r = apply(img, Processing(steps=[Step(op="multiscale_fusion"), Step(op="denoise", params={"method": "gaussian"})]))
    assert r.segment is not None and not np.allclose(r.seg, r.analysis)  # fusion feeds segmentation
    assert not np.allclose(r.analysis, plain.analysis)  # the correction (denoise) feeds everything
    only_fusion = apply(img, Processing(steps=[Step(op="multiscale_fusion")]))
    assert np.allclose(only_fusion.analysis, plain.analysis)  # manual grey-level tools keep the corrected image
    assert not np.array_equal(only_fusion.display, plain.display)  # the picture shows what segmentation sees
    assert plain.segment is None and plain.seg is plain.analysis


def test_training_and_measuring_use_the_same_preprocessed_region():
    img, _ = _discs()
    ms = MeasurementSet(image={"file": "a.tif", "sha256": "0", "shape": list(img.shape)})
    spec = ms.add_analysis("particles", [0, 0, 200, 200], min_diameter=6.0)
    spec.prep = [Step(op="denoise", params={"method": "gaussian", "strength": 2.0})]
    a, _m, region = analysis_input(spec, img)
    assert region == (0, 0, 200, 200) and not np.allclose(a, img[:200, :200])  # the method's own preprocessing applied
    spec.purpose, spec.checked = "train", True
    train, test, _notes = annotate.split_samples(ms, img)
    whole = np.concatenate([train[0].image, test[0].image], axis=1)
    assert np.allclose(whole, a)  # the model learns from exactly the image it will be given


def test_deconvolution_estimates_the_blur_and_sharpens():
    rng = np.random.default_rng(0)
    t = np.zeros((256, 256), np.float32)
    for i in range(6):
        for j in range(6):
            t[20 + i * 38 : 45 + i * 38, 20 + j * 38 : 45 + j * 38] = 200
    for s in (1.5, 2.5):
        b = ndi.gaussian_filter(t, s) + rng.normal(0, 2, t.shape)
        assert abs(psf_sigma(b) - s) < 0.5
    b = ndi.gaussian_filter(t, 2.0) + rng.normal(0, 2, t.shape)
    d = deconvolve(b)
    slope = lambda im: float(np.abs(np.diff(im[32, 5:40])).max())  # noqa: E731
    assert slope(d) > 1.2 * slope(b)
    flat = rng.normal(100, 2, (128, 128)).astype(np.float32)
    assert np.std(deconvolve(flat)) < 1.5 * np.std(flat)  # noise is not blown up on flat areas


def test_presets_adjusted_to_noise_and_uneven_background():
    clean, _ = _discs(noise=2.0)
    noisy, _ = _discs(noise=25.0)
    uneven, _ = _discs(noise=2.0, gradient=150.0)
    assert profile(noisy).noise > 3 * profile(clean).noise and profile(uneven).gradient > 0.3
    edge = PRESETS["particles_edge"]  # its workflow denoises first
    s_clean = adapt(edge, clean).preset.prep[0]["params"].get("strength", 0.75)
    s_noisy = adapt(edge, noisy).preset.prep[0]["params"].get("strength", 0.75)
    assert s_noisy > s_clean
    ad = adapt(PRESETS["particles"], uneven)
    assert [st["op"] for st in ad.preset.prep] == [st["op"] for st in PRESETS["particles"].prep]  # steps and order unchanged
    assert all(c.why for c in ad.changes)


def test_adjusted_presets_segment_at_least_as_well():
    from vexel.packs.sem.annotate import evaluate

    def score(pr, img, truth):
        ms = MeasurementSet(image={"file": "a", "sha256": "0", "shape": list(img.shape)})
        spec = ms.add_analysis(pr.recipe, None, **pr.params)
        spec.prep = pr.steps()
        return evaluate(annotate.particle_labels(spec, img)[0], truth)["f1"]

    for noise, grad in ((18.0, 120.0), (4.0, 160.0)):
        img, truth = _discs(seed=3, noise=noise, gradient=grad)
        for key in ("particles", "particles_edge"):
            assert score(adapt(PRESETS[key], img).preset, img, truth) >= score(PRESETS[key], img, truth) - 0.02
