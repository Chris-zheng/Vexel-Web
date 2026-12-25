"""Sparse deconvolution (Zhao, Li et al., Nat. Biotechnol. 40, 606–617, 2022), for 2-D images and
3-D stacks.

Two steps, as in the paper:

1. :func:`sparse_hessian`, a reconstruction without the PSF. It minimises

       fidelity/2 · ‖g − f‖² + ‖g_yy‖₁ + ‖g_xx‖₁ + 2‖g_xy‖₁
           + ρ‖g_zz‖₁ + 2√ρ(‖g_xz‖₁ + ‖g_yz‖₁) + sparsity · ‖g‖₁

   on the image ``f`` scaled to [0, 1]. The Hessian terms say that a structure continues smoothly
   (noise does not), the ℓ1 term that a fluorescence image is mostly dark. ρ (``z_continuity``)
   weighs continuity along z in a stack. It is solved by split Bregman: every term gets its own
   splitting variable, the quadratic part is solved on the FFT, and the ℓ1 parts are soft
   thresholds.
2. Richardson–Lucy on the result (:func:`vexel.ops.prep.decon.richardson_lucy`). The
   reconstruction keeps noise from being amplified, so the deconvolution can be pushed further
   than on the raw image.

Not taken from the paper: its optional ×2 upsampling (the result keeps the image's pixel grid,
so measurements keep their pixel size) and its wavelet background estimate (② 预处理 subtracts
the background in 均一化/去背景).

The weights are written for an image scaled to [0, 1]. The image is scaled by its 99.9th
percentile and scaled back, so the same fidelity and sparsity work for 8-, 12- and 16-bit data.
The image is mirrored outward by ``PAD`` pixels per side, because the FFT solve wraps around.

Cost of the Hessian step (50 iterations, one channel, float32, an M-series laptop): 0.75 s for
1024², 1.4 s for 2048², 8.6 s for a 40×512² stack and 34 s for 40×1024². Peak memory is about
14× the image in 2-D and 23× in 3-D (3.6 GB for 40×1024²). Richardson–Lucy comes on top.
Measurements are in docs/eval_sparse_deconvolution.md (scripts/eval_sparse_decon.py).
"""

from __future__ import annotations

import numpy as np

PAD = 8  # mirrored pixels per side (the Hessian reaches 1 pixel; the rest keeps the wrap away)


def _fwd(x: np.ndarray, ax: int, out: np.ndarray) -> np.ndarray:
    """x[i+1] − x[i], circular."""
    n = x.shape[ax]
    a = [slice(None)] * x.ndim
    b = [slice(None)] * x.ndim
    a[ax], b[ax] = slice(0, n - 1), slice(1, n)
    np.subtract(x[tuple(b)], x[tuple(a)], out=out[tuple(a)])
    a[ax], b[ax] = slice(n - 1, n), slice(0, 1)
    np.subtract(x[tuple(b)], x[tuple(a)], out=out[tuple(a)])
    return out


def _bwd(x: np.ndarray, ax: int, out: np.ndarray) -> np.ndarray:
    """x[i] − x[i−1], circular."""
    n = x.shape[ax]
    a = [slice(None)] * x.ndim
    b = [slice(None)] * x.ndim
    a[ax], b[ax] = slice(1, n), slice(0, n - 1)
    np.subtract(x[tuple(a)], x[tuple(b)], out=out[tuple(a)])
    a[ax], b[ax] = slice(0, 1), slice(n - 1, n)
    np.subtract(x[tuple(a)], x[tuple(b)], out=out[tuple(a)])
    return out


def _terms(ndim: int, z_continuity: float) -> list[tuple[int, int, float]]:
    """(first axis, second axis, weight) of each Hessian term; axes counted from the end."""
    yx = [(-2, -2, 1.0), (-1, -1, 1.0), (-1, -2, 2.0)]  # yy, xx, xy (fwd along the first, bwd along the second)
    if ndim == 2 or z_continuity <= 0:
        return yx
    r = float(z_continuity)
    return yx + [(-3, -3, r), (-1, -3, 2.0 * np.sqrt(r)), (-2, -3, 2.0 * np.sqrt(r))]


def _symbol(shape: tuple[int, ...], ax1: int, ax2: int) -> np.ndarray:
    """|D̂|² of fwd along ``ax1`` then bwd along ``ax2`` on the real-FFT grid of ``shape``."""
    nd = len(shape)
    out = np.ones([1] * nd, np.float32)
    for ax in (ax1, ax2):
        n = shape[ax]
        w = 2 * np.pi * (np.fft.rfftfreq(n) if (ax % nd) == nd - 1 else np.fft.fftfreq(n))
        s = (2.0 - 2.0 * np.cos(w)).astype(np.float32)
        view = [1] * nd
        view[ax] = s.size
        out = out * s.reshape(view)
    return out


def auto_fidelity(image: np.ndarray) -> float:
    """The fidelity for an image's noise: 0.8 / (noise σ relative to the 99.9th percentile),
    within 5–1000. Fitted on synthetic filaments and puncta under a σ = 2 px blur with Poisson
    noise, 20–2000 photons at the peak: the best fidelity was 0.5–1.0 divided by the relative noise
    (docs/eval_sparse_deconvolution.md)."""
    from vexel.ops.prep.noise import noise_sigma

    a = np.asarray(image, np.float32)
    planes = a if a.ndim == 3 else a[None]
    sigma = float(np.median([noise_sigma(p, axis=-1) for p in planes[:: max(1, len(planes) // 8)]]))
    top = float(np.percentile(a, 99.9)) - float(min(a.min(), 0.0))
    rel = sigma / top if top > 0 else 1.0
    return float(np.clip(0.8 / max(rel, 1e-6), 5.0, 1000.0))


def sparse_hessian(image: np.ndarray, *, fidelity: float = 0.0, sparsity: float = 0.02, iterations: int = 50,
                   z_continuity: float = 1.0) -> np.ndarray:  # fmt: skip
    """The sparse-Hessian reconstruction of a 2-D image or 3-D stack (step 1 of the module).
    ``fidelity``: how closely the result follows the image (larger: less smoothing; 0: from the
    image's noise, :func:`auto_fidelity`). ``sparsity``: the ℓ1 weight relative to fidelity, about
    the fraction of the bright end below which dim signal is pushed to 0 (0: none; the paper's
    150 and 10 are 0.067). ``z_continuity``: the weight of continuity along z in a stack (0: planes
    independent). Returns float32, the image's shape and scale, ≥ 0."""
    from scipy import fft as sfft

    f0 = np.asarray(image, np.float32)
    if f0.ndim not in (2, 3):
        raise ValueError(f"need a 2-D image or a 3-D stack, got {f0.ndim} axes")
    if fidelity < 0 or sparsity < 0 or iterations < 1:
        raise ValueError("fidelity and sparsity must be ≥ 0, iterations ≥ 1")
    if not fidelity:
        fidelity = auto_fidelity(f0)
    lo = float(min(f0.min(), 0.0))
    scale = float(np.percentile(f0, 99.9)) - lo
    if scale <= 0:
        return np.maximum(f0, 0)
    pads = [(PAD, PAD)] * 2 if f0.ndim == 2 else [(min(PAD, f0.shape[0] - 1),) * 2, (PAD, PAD), (PAD, PAD)]
    f = np.pad((f0 - lo) / scale, pads, mode="reflect").astype(np.float32)
    shape = f.shape
    terms = _terms(f.ndim, z_continuity if f.ndim == 3 and shape[0] > 2 else 0.0)
    lam = float(fidelity)
    s = float(sparsity) * lam
    # split Bregman with each term's penalty equal to its weight: every shrink threshold is 1, and
    # with v = Dg + b, shrink(v, 1) = v − clip(v, ±1), so the new b is clip(v, ±1) and d − b is
    # v − 2·clip(v, ±1)
    denom = (lam + s + sum(w * _symbol(shape, a1, a2) for a1, a2, w in terms)).astype(np.float32)
    lam_f = f * np.float32(lam)
    g, f = f, None  # the first g is the image itself
    bs = [np.zeros(shape, np.float32) for _ in range(len(terms) + 1)]  # the Hessian terms', then the ℓ1 term's
    rhs, t1, t2, d = (np.empty(shape, np.float32) for _ in range(4))

    def bregman(v_from: np.ndarray, i: int) -> np.ndarray:
        """b_i ← clip(b_i + v_from, ±1); returns d − b in ``d``."""
        nonlocal t1, d
        b = bs[i]
        b += v_from
        np.clip(b, -1.0, 1.0, out=t1)
        np.subtract(b, t1, out=d)
        d -= t1
        bs[i], t1 = t1, b  # the clipped values are the new b; the old buffer is free
        return d

    for it in range(int(iterations)):
        if it:
            spec = sfft.rfftn(rhs, workers=-1)
            spec /= denom
            g = sfft.irfftn(spec, s=shape, workers=-1).astype(np.float32, copy=False)
            del spec
        np.copyto(rhs, lam_f)
        for i, (a1, a2, w) in enumerate(terms):
            dmb = bregman(_bwd(_fwd(g, a1, t1), a2, t2), i)  # the Hessian entry, then d − b
            adj = _bwd(_fwd(dmb, a2, t1), a1, t2)  # Dᵀ(d − b): fwd along a2, bwd along a1 (two minus signs)
            if w != 1.0:
                adj *= np.float32(w)
            rhs += adj
        dmb = bregman(g, len(terms))
        dmb *= np.float32(s)
        rhs += dmb
    spec = sfft.rfftn(rhs, workers=-1)
    spec /= denom
    g = sfft.irfftn(spec, s=shape, workers=-1)
    crop = tuple(slice(p[0], n - p[1]) for p, n in zip(pads, shape))
    return np.maximum(np.ascontiguousarray(g[crop], np.float32) * scale + lo, 0)


def sparse_deconvolution(image: np.ndarray, psf: np.ndarray, iterations: int = 30, *, fidelity: float = 0.0,
                         sparsity: float = 0.02, hessian_iterations: int = 50, z_continuity: float = 1.0,
                         pad: float | tuple[float, ...] = 1.0, spacing=None) -> np.ndarray:  # noqa: ANN001  # fmt: skip
    """Sparse deconvolution: :func:`sparse_hessian`, then ``iterations`` of Richardson–Lucy with
    ``psf`` (``pad`` and ``spacing`` as there)."""
    from vexel.ops.prep import decon

    g = sparse_hessian(image, fidelity=fidelity, sparsity=sparsity, iterations=hessian_iterations, z_continuity=z_continuity)
    return decon.richardson_lucy(g, psf, iterations, edges="reflect", pad=pad, spacing=spacing)


__all__ = ["auto_fidelity", "sparse_deconvolution", "sparse_hessian"]
