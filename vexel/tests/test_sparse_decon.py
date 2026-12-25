"""Sparse deconvolution (ops/prep/sparse.py; 荧光细胞 ② 反卷积 → 稀疏反卷积), 2026-12-25."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from vexel.ops.prep import decon, sparse
from vexel.ops.prep.psf import gaussian_psf


def _filaments(n: int = 256, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.zeros((n, n), np.float32)
    for _ in range(16):
        y0, x0 = rng.uniform(0, n, 2)
        ang, length = rng.uniform(0, np.pi), rng.uniform(40, 140)
        s = np.linspace(0, length, int(length * 3))
        ys, xs = (y0 + s * np.sin(ang)).astype(int), (x0 + s * np.cos(ang)).astype(int)
        ok = (ys >= 0) & (ys < n) & (xs >= 0) & (xs < n)
        t[ys[ok], xs[ok]] = 1.0
    for _ in range(80):
        y, x = rng.integers(0, n, 2)
        t[y, x] = rng.uniform(1, 3)
    return t


def _noisy(truth: np.ndarray, k: np.ndarray, photons: float, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    clean = ndi.convolve(truth, k, mode="reflect") * photons
    img = np.maximum(np.random.default_rng(seed).poisson(clean + 5).astype(np.float32) - 5, 0)  # offset subtracted
    return clean.astype(np.float32), img


def _err(x: np.ndarray, ref: np.ndarray) -> float:
    x = x / max(float(x.sum()), 1e-9) * float(ref.sum())
    return float(np.sqrt(np.mean((x - ref) ** 2)) / ref.std())


def test_the_hessian_step_removes_noise_and_keeps_the_scale():
    k = gaussian_psf(2.0)
    clean, img = _noisy(_filaments(), k, 200)
    g = sparse.sparse_hessian(img, sparsity=0)
    assert g.dtype == np.float32 and g.shape == img.shape and g.min() >= 0
    e = lambda x: float(np.sqrt(np.mean((x - clean) ** 2)) / clean.std())  # noqa: E731
    assert e(g) < 0.6 * e(img)  # less noise than the image
    assert e(g) < e(ndi.gaussian_filter(img, 1.0))  # and less than a Gaussian blur of a pixel
    g10 = sparse.sparse_hessian(img * 10, sparsity=0)  # 8-, 12-, 16-bit: the same result, scaled
    assert np.allclose(g10, g * 10, rtol=1e-3, atol=1e-2 * float(g.max()))
    assert 5 <= sparse.auto_fidelity(img) <= 1000
    assert sparse.auto_fidelity(img) < sparse.auto_fidelity(_noisy(_filaments(), k, 2000)[1])  # noisier: smoother


@pytest.mark.parametrize("photons", [50, 500])
def test_sparse_deconvolution_beats_richardson_lucy_on_noisy_filaments(photons):
    k = gaussian_psf(2.0)
    truth = _filaments()
    _clean, img = _noisy(truth, k, photons)
    ref = ndi.gaussian_filter(truth, 0.7)
    rl = _err(decon.richardson_lucy(img, k, 30), ref)
    sp = _err(sparse.sparse_deconvolution(img, k, 30), ref)
    assert sp < rl  # measured: 0.56 vs 0.59 at 50 photons, 0.27 vs 0.29 at 500 (docs/eval_sparse_deconvolution.md)


def test_richardson_lucy_stays_finite_on_dark_zero_regions():
    """A sparse result is exactly 0 in its dark regions; the FFT's rounding made the blurred
    estimate there slightly negative and the iteration went to ±inf (fixed 2026-12-25)."""
    k = gaussian_psf(2.0)
    _clean, img = _noisy(_filaments(), k, 2000)
    g = sparse.sparse_hessian(img, sparsity=0.05)
    assert (g == 0).mean() > 0.02
    x = decon.richardson_lucy(g, k, 100)
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() < 20 * g.max()


def test_a_stack_and_the_fluorescence_restore_step():
    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo import restore as rs
    from vexel.packs.fluo.io import from_array

    k3 = gaussian_psf((1.5, 1.2, 1.2))
    t = np.zeros((12, 64, 64), np.float32)
    t[3:9, 20, 10:50] = 1
    t[6, 40, 40] = 3
    stack = np.maximum(np.random.default_rng(0).poisson(ndi.convolve(t, k3) * 300 + 3).astype(np.float32) - 3, 0)
    out = sparse.sparse_deconvolution(stack, k3, 10)
    assert out.shape == stack.shape and np.isfinite(out).all() and out.min() >= 0
    img = from_array(np.stack([stack.max(0)] * 2), ["a", "b"], pixel_size=0.1)
    s = an.Settings(decon="sparse", decon_iterations=10, decon_sparsity=0.03, psf_source="theoretical", na=1.2, immersion="water")
    log: list[str] = []
    res = rs.restore(img.channels, img, s, log)
    assert res.shape == img.channels.shape and np.isfinite(res).all()
    assert any("sparse-Hessian (fidelity from the noise, sparsity 0.03, 50 iterations), then Richardson-Lucy 10" in line for line in log)
    assert an.Settings.from_dict({"decon": "rl"}).decon_sparsity == 0.02  # records from before: the defaults
