"""Shared preprocessing (``vexel.ops.prep``): the SEM, fluorescence and recipe operators that
moved there give the numbers they gave before (fingerprints in ``golden/prep_golden_v1.json``,
taken from the code before the move on 2026-12-23), and the FFT deconvolution behaves."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

GOLDEN = json.loads((Path(__file__).parent / "golden" / "prep_golden_v1.json").read_text())


def _sem_image(h: int = 160, w: int = 200, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    a = 80 + 0.15 * xx + 0.1 * yy
    for _ in range(18):
        cy, cx, r = rng.uniform(10, h - 10), rng.uniform(10, w - 10), rng.uniform(3, 9)
        a = a + 90 * (((yy - cy) ** 2 + (xx - cx) ** 2) < r * r)
    a = a + 1.8 * np.sin(np.arange(h) / 3.0)[:, None]
    a = ndi.gaussian_filter(a, 1.3) + rng.normal(0, 4, (h, w))
    return a.astype(np.float64)


def _fluo_image(seed: int = 0) -> np.ndarray:
    from vexel.synthetic.fluo import cells_image

    img, _ = cells_image(size=128, n_cells=8, seed=seed, cell_radius=14, nucleus_radius=6)
    return img.astype(np.float32)


def _cases() -> dict[str, np.ndarray]:
    from vexel.ops import preprocess as op
    from vexel.ops.registry import Context
    from vexel.packs.fluo import prep as fp
    from vexel.packs.sem import process as sp
    from vexel.synthetic.fluo import single_stain_control

    a = _sem_image()
    mask = np.zeros(a.shape, bool)
    mask[20:30, 40:60] = True
    out: dict[str, np.ndarray] = {"sem.noise_sigma": np.array([sp.noise_sigma(a)])}
    for m in ("nlm", "median", "bilateral", "gaussian"):
        for s in (1.0, 2.5):
            out[f"sem.denoise.{m}.{s}"] = sp.denoise(a, method=m, strength=s)
    for meth in ("polynomial", "gaussian", "rolling_ball"):
        for mode in ("subtract", "divide"):
            for size in (0.0, 30.0):
                out[f"sem.background.{meth}.{mode}.{size}"] = sp.background(a, method=meth, size=size, mode=mode)
        out[f"sem.background.{meth}.mask"] = sp.background(a, method=meth, mask=mask)
    out["sem.background.polynomial.order4"] = sp.background(a, method="polynomial", order=4)
    out["sem.psf_sigma"] = np.array([sp.psf_sigma(a), sp.psf_sigma(a, mask)])
    for sig in (0.0, 1.5):
        for damp in (0.0, 0.5, 1.2):
            out[f"sem.deconvolve.{sig}.{damp}"] = sp.deconvolve(a.astype(np.float32), sigma=sig, damping=damp)
    out["sem.deconvolve.it30.mask"] = sp.deconvolve(a.astype(np.float32), sigma=1.2, iterations=30, mask=mask)
    proc = sp.Processing(steps=[sp.Step(op="background"), sp.Step(op="denoise", params={"method": "median"}), sp.Step(op="deconvolve")])
    r = sp.apply(a, proc)
    out["sem.chain.analysis"] = r.analysis
    out["sem.chain.segment"] = r.segment

    c = _fluo_image()
    out["fluo.estimate_offset"] = np.array([fp.estimate_offset(ch) for ch in c])
    out["fluo.subtract_offset"] = fp.subtract_offset(c, 100.0)
    out["fluo.subtract_offset.noclip"] = fp.subtract_offset(c, np.array([90.0, 100.0, 110.0, 95.0]), clip=False)
    imgs = [_fluo_image(s)[1] for s in range(5)]
    flat = fp.estimate_flatfield(imgs)
    out["fluo.flatfield"] = flat
    out["fluo.flatfield.smooth"] = fp.estimate_flatfield(imgs, smooth=0.1)
    out["fluo.apply_flatfield"] = fp.apply_flatfield(c[1], flat, 100.0)
    out["fluo.apply_flatfield.noclip"] = fp.apply_flatfield(c[1], flat, clip=False)
    for meth in ("rolling_ball", "tophat", "gaussian"):
        for rad in (10.0, 30.0):
            out[f"fluo.background.{meth}.{rad}"] = fp.background(c[0], rad, meth)
    out["fluo.subtract_background"] = fp.subtract_background(c, 25.0)
    out["fluo.background_surface"] = fp.background_surface(c[0], c[0] < np.percentile(c[0], 50), 8.0)
    out["fluo.channel_qc"] = np.array([[q.saturated_fraction, q.noise, q.signal, q.snr] for q in fp.channel_qc(c, 4095.0)])
    ctr = {0: single_stain_control(0, size=128).astype(np.float32), 2: single_stain_control(2, size=128).astype(np.float32)}
    out["fluo.mixing"] = fp.mixing_from_controls(ctr, 4)[0]
    p = fp.Prep(offset_auto=True, flat={1: flat}, background_radius=20.0)
    out["fluo.prep.apply"] = p.apply(c)
    out["fluo.prep.apply.meas"] = p.apply(c, measurement=True)

    ctx = Context(frame_shape=a.shape, n_frames=1)
    a32 = a.astype(np.float32)
    out["ops.gaussian"] = op.gaussian(op.GaussianParams(sigma=1.5), ctx, image=a32).outputs["image"]
    out["ops.median"] = op.median(op.MedianParams(radius=2), ctx, image=a32).outputs["image"]
    for meth in ("tophat", "gaussian"):
        for pol in ("bright", "dark"):
            prm = op.BackgroundCorrectionParams(method=meth, radius=12, polarity=pol)
            out[f"ops.bgcorr.{meth}.{pol}"] = op.background_correction(prm, ctx, image=a32).outputs["image"]
    return out


def test_moved_functions_give_the_numbers_they_gave_before():
    got = _cases()
    assert set(got) == set(GOLDEN)
    for name, ref in GOLDEN.items():
        a = np.asarray(got[name], np.float64).ravel()
        assert a.size == ref["n"], name
        idx = np.linspace(0, a.size - 1, min(a.size, 12)).round().astype(int)
        vals = np.array([a.mean(), a.std(), *a[idx]])
        exp = np.array([ref["mean"], ref["std"], *ref["at"]])
        scale = max(1.0, float(np.abs(exp).max()))
        assert np.allclose(vals, exp, rtol=1e-5, atol=1e-5 * scale), name


# -- deconvolution -------------------------------------------------------------------------------


def _blurred(shape: tuple[int, ...], psf: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Point sources on a faint background, blurred by ``psf``: (truth, blurred, source positions)."""
    rng = np.random.default_rng(seed)
    truth = np.full(shape, 0.05)
    idx = tuple(rng.integers(6, n - 6, 30) for n in shape)
    truth[idx] = 1.0
    return truth, ndi.convolve(truth, psf, mode="reflect"), idx


def test_zero_edges_reproduce_scikit_image():
    from skimage.restoration import richardson_lucy as sk

    from vexel.ops.prep.decon import richardson_lucy
    from vexel.ops.prep.psf import gaussian_psf

    psf = gaussian_psf(1.5)
    _, b, _ = _blurred((57, 73), psf)
    ref = sk(b, psf, num_iter=12, clip=False)
    out = richardson_lucy(b, psf, 12, edges="zero", init=0.5, eps=1e-12, dtype=np.float64)
    assert np.abs(out - ref).max() < 1e-9


@pytest.mark.parametrize("edges", ["reflect", "circular", "zero", "noncirculant"])
def test_richardson_lucy_sharpens_2d_and_3d(edges):
    from vexel.ops.prep.decon import richardson_lucy
    from vexel.ops.prep.psf import gaussian_psf

    for shape, sig in (((64, 80), 1.6), ((16, 40, 44), (1.5, 1.0, 1.0))):
        psf = gaussian_psf(sig, ndim=len(shape))
        _truth, b, idx = _blurred(shape, psf)
        out = richardson_lucy(b, psf, 40, edges=edges)
        assert out.shape == b.shape and out.dtype == np.float32 and out.min() >= 0
        assert out[idx].mean() > 1.5 * b[idx].mean(), (edges, shape)  # the points come back up
        inner = tuple(slice(6, n - 6) for n in shape)
        if edges != "zero":  # zero edges ring far into a thin stack (16 planes); the others keep the light
            assert np.isclose(out[inner].sum(), b[inner].sum(), rtol=0.05), (edges, shape)


def test_mirrored_edges_have_no_bright_rim():
    from vexel.ops.prep.decon import richardson_lucy
    from vexel.ops.prep.psf import gaussian_psf

    psf = gaussian_psf(2.0)
    flat = np.full((60, 60), 0.5)
    zero = richardson_lucy(flat, psf, 20, edges="zero")
    mirror = richardson_lucy(flat, psf, 20, edges="reflect")
    nonc = richardson_lucy(flat, psf, 20, edges="noncirculant")
    assert np.abs(zero - 0.5)[:, :6].max() > 0.3  # zero outside (scikit-image): the borders ring
    assert np.abs(mirror - 0.5).max() < 1e-4
    assert np.abs(nonc - 0.5).max() < 1e-3


def test_tv_keeps_noise_down():
    from vexel.ops.prep.decon import richardson_lucy
    from vexel.ops.prep.psf import gaussian_psf

    rng = np.random.default_rng(1)
    psf = gaussian_psf(1.5)
    b = rng.poisson(np.full((64, 64), 50.0)) / 50.0
    plain = richardson_lucy(b, psf, 60)
    tv = richardson_lucy(b, psf, 60, tv=0.01)
    assert tv.std() < 0.8 * plain.std()


def test_wiener_sharpens_and_balance_smooths():
    from vexel.ops.prep.decon import wiener
    from vexel.ops.prep.psf import gaussian_psf

    psf = gaussian_psf(2.0)
    point = np.zeros((65, 65))
    point[32, 32] = 1.0
    b = ndi.convolve(point, psf, mode="constant")
    sharp = wiener(b, psf, 1e-3)
    soft = wiener(b, psf, 1e-1)
    lap = wiener(b, psf, 1e-3, reg="laplacian")
    for out in (sharp, soft, lap):
        assert out.shape == b.shape and int(np.argmax(out)) == 32 * 65 + 32
    assert sharp[32, 32] > soft[32, 32] > b[32, 32]
    vol = wiener(np.ones((8, 20, 20)), gaussian_psf((1.0, 1.0, 1.0)), 0.01, reg="laplacian")
    assert np.allclose(vol, 1.0, atol=1e-3)  # mirrored edges, Laplacian: a flat stack stays flat
    assert np.allclose(wiener(np.ones((20, 20)), psf, 0.01), 1 / 1.01, atol=1e-4)  # identity: the mean scales by 1/(1+balance)
    with pytest.raises(ValueError):
        wiener(b, psf, edges="zero")


def test_psf_kernels():
    from vexel.ops.prep.psf import gaussian_psf, lorentzian_psf, otf

    g = gaussian_psf(1.5)
    assert g.shape == (11, 11) and np.isclose(g.sum(), 1) and g[5, 5] == g.max()
    assert gaussian_psf((2.0, 1.0, 1.0)).shape == (13, 7, 7)
    lo = lorentzian_psf(1.0)
    assert lo.shape == (17, 17) and np.isclose(lo.sum(), 1)
    g1 = gaussian_psf(1.0)
    assert lo[8, 11] / lo[8, 8] > 2 * g1[3, 6] / g1[3, 3]  # heavier tail at 3 half-widths
    h = otf(g, (32, 32))
    assert np.isclose(h[0, 0].real, 1.0, atol=1e-6) and np.abs(h.imag).max() < 1e-5  # centred: real spectrum


# -- SEM implementation versions ----------------------------------------------------------------


def test_sem_deconvolve_versions():
    from vexel.packs.sem import process as sp

    a = _sem_image(200, 240).astype(np.float32)
    old = sp.deconvolve(a, sigma=1.5)
    assert np.array_equal(old, sp.deconvolve(a, sigma=1.5, impl=1))
    new = sp.deconvolve(a, sigma=1.5, impl=2)
    span = float(np.percentile(a, 99.9) - np.percentile(a, 0.1))
    border = 12  # about the reach of 15 iterations of a 1.5-px blur
    inner = (slice(border, -border),) * 2
    assert np.abs(new - old)[inner].max() < 0.02 * span
    assert np.abs(new - old).max() > np.abs(new - old)[inner].max()  # the differences sit at the borders


def test_sem_steps_record_their_implementation():
    from vexel.packs.sem import process as sp
    from vexel.packs.sem.ops import _params_model

    assert sp.step("deconvolve").params["impl"] == 2  # a new step
    assert sp.parse_step("deconvolve:iterations=10").params == {"impl": 2, "iterations": 10}
    assert sp.step("deconvolve", impl=1).params["impl"] == 1
    old = sp.Step(op="deconvolve", params={"iterations": 10})  # as read from an earlier record
    assert sp.OPS["deconvolve"].resolve(old.params)["impl"] == 1
    assert sp.step("denoise").params == {}  # steps without versions are unchanged
    line = sp.describe(sp.Processing(steps=[sp.step("deconvolve")]))[0]
    assert "实现版本" not in line and "迭代次数" in line
    model = _params_model("X", sp.OPS["deconvolve"].params)
    assert model().impl == 2  # recipe runs are new steps
