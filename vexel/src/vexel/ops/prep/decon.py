"""Deconvolution on the FFT, for 2-D images and 3-D stacks.

- :func:`wiener`: Wiener / Tikhonov in one FFT pair: about 2 ms for a 1024² image on a laptop
  CPU. Fast and predictable; rings at strong edges; no positivity. For production lines and
  previews.
- :func:`richardson_lucy`: the Richardson-Lucy iteration for Poisson noise (non-negative
  result), on real FFTs in float32: about 2.5 ms per iteration for 1024², 35 ms per iteration
  for a 64×512² stack. Optional total-variation regularisation (Dey et al. 2006) keeps noise
  down when iterating longer.

How the image's borders are treated (``edges``):

- ``"reflect"`` (default): the image is mirrored outward by a kernel width before the FFT, so
  nothing wraps around and borders do not ring;
- ``"circular"``: the FFT's periodic wrap (only for periodic or zero-edged data);
- ``"zero"``: the image is zero outside its frame (linear convolution, what
  ``skimage.restoration.richardson_lucy`` does); borders darken in the model and come out
  brighter;
- ``"noncirculant"`` (Richardson-Lucy only): the object is estimated on a larger frame than
  the data and only the measured pixels are fitted (Bertero & Boccacci 2005), the most
  faithful at borders and the slowest.

Inputs must be non-negative for Richardson-Lucy (negative values are set to 0); scale them
into a positive range first (offset subtracted, background > 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from vexel.ops.prep.psf import otf

EDGES = ("reflect", "circular", "zero", "noncirculant")


@dataclass
class _Grid:
    """Where the image sits on the FFT grid and which pixels are data / unknowns."""

    shape: tuple[int, ...]  # the FFT grid
    region: tuple[slice, ...]  # the image's pixels on the grid
    data: np.ndarray  # the image placed on the grid (padded per ``edges``)
    fit_all: bool  # every grid pixel is data (reflect, circular)
    support_all: bool  # every grid pixel is an unknown (all but "zero")


def _grid(b: np.ndarray, kshape: tuple[int, ...], edges: str, pad: float | tuple[float, ...] = 1.0) -> _Grid:
    from scipy import fft as sfft

    if edges not in EDGES:
        raise ValueError(f"edges must be one of {EDGES}, not {edges!r}")
    n = b.shape
    if edges == "circular":
        return _Grid(n, tuple(slice(0, m) for m in n), b, True, True)
    if edges == "reflect":
        per_axis = pad if isinstance(pad, (tuple, list)) else (pad,) * len(kshape)
        left = tuple(max(k // 2, int(round(f * k))) for f, k in zip(per_axis, kshape))
        ext = tuple(sfft.next_fast_len(m + 2 * lo, real=True) for m, lo in zip(n, left))
    elif edges == "zero":
        ext = tuple(sfft.next_fast_len(m + 2 * (k // 2), real=True) for m, k in zip(n, kshape))
        left = tuple(k // 2 for k in kshape)
    else:  # noncirculant: unknowns reach half a kernel beyond the frame, their blur half a kernel more
        ext = tuple(sfft.next_fast_len(m + 4 * (k // 2), real=True) for m, k in zip(n, kshape))
        left = tuple(2 * (k // 2) for k in kshape)
    pads = [(lo, e - m - lo) for lo, e, m in zip(left, ext, n)]
    region = tuple(slice(lo, lo + m) for lo, m in zip(left, n))
    if edges == "reflect":
        data = np.pad(b, pads, mode="reflect")
        return _Grid(ext, region, data, True, True)
    data = np.zeros(ext, b.dtype)
    data[region] = b
    return _Grid(ext, region, data, False, edges == "noncirculant")


def _axis_diff(a: np.ndarray, axis: int, step: float, out: np.ndarray) -> None:
    """First derivative along ``axis`` (central differences inside, one-sided at borders; same
    values as ``np.gradient(a, step, axis=axis)`` without float64 promotion or extra copies)."""
    n = a.shape[axis]
    if n < 2:
        out.fill(0)
        return
    inv = np.float32(1.0 / step) if out.dtype == np.float32 else (1.0 / step)
    inv2 = np.float32(0.5 / step) if out.dtype == np.float32 else (0.5 / step)
    sl_0 = [slice(None)] * a.ndim
    sl_1 = [slice(None)] * a.ndim
    sl_m1 = [slice(None)] * a.ndim
    sl_m2 = [slice(None)] * a.ndim
    sl_0[axis], sl_1[axis], sl_m1[axis], sl_m2[axis] = 0, 1, -1, -2
    np.subtract(a[tuple(sl_1)], a[tuple(sl_0)], out=out[tuple(sl_0)])
    out[tuple(sl_0)] *= inv
    np.subtract(a[tuple(sl_m1)], a[tuple(sl_m2)], out=out[tuple(sl_m1)])
    out[tuple(sl_m1)] *= inv
    if n > 2:
        sl_mid = [slice(None)] * a.ndim
        sl_lo = [slice(None)] * a.ndim
        sl_hi = [slice(None)] * a.ndim
        sl_mid[axis], sl_lo[axis], sl_hi[axis] = slice(1, -1), slice(None, -2), slice(2, None)
        np.subtract(a[tuple(sl_hi)], a[tuple(sl_lo)], out=out[tuple(sl_mid)])
        out[tuple(sl_mid)] *= inv2


def _tv_divergence(x: np.ndarray, spacing: Sequence[float] | None = None) -> np.ndarray:
    """div(∇x / |∇x|), central differences with optional per-axis physical ``spacing``
    (e.g. ``(z_ratio, 1, 1)`` for anisotropic 3-D z-stacks)."""
    sp = tuple(float(v) for v in spacing) if spacing is not None else (1.0,) * x.ndim
    if len(sp) != x.ndim or any(v <= 0 for v in sp):
        raise ValueError(f"spacing must have {x.ndim} positive values, got {sp}")
    grads = [np.empty_like(x) for _ in range(x.ndim)]
    norm_sq = np.zeros_like(x)
    for i, step in enumerate(sp):
        _axis_diff(x, i, step, grads[i])
        norm_sq += grads[i] * grads[i]
    delta = (1e-4 * float(np.abs(x).max()) + 1e-12) ** 2
    norm_sq += delta
    np.sqrt(norm_sq, out=norm_sq)
    inv_norm = np.reciprocal(norm_sq, out=norm_sq)
    div = np.zeros_like(x)
    tmp = np.empty_like(x)
    for i, step in enumerate(sp):
        grads[i] *= inv_norm
        _axis_diff(grads[i], i, step, tmp)
        div += tmp
    return div


def richardson_lucy(image: np.ndarray, psf: np.ndarray, iterations: int = 30, *, edges: str = "reflect", tv: float = 0.0,
                    init: float | np.ndarray | None = None, eps: float = 1e-12, dtype: type = np.float32,
                    pad: float | tuple[float, ...] = 1.0, spacing: Sequence[float] | None = None) -> np.ndarray:  # fmt: skip
    """Richardson-Lucy deconvolution of a 2-D or 3-D ``image`` by ``psf`` (same number of axes,
    odd sizes; normalised here), ``iterations`` times.

    ``tv`` > 0: total-variation regularisation (Dey et al. 2006), the update divided by
    ``1 - tv·div(∇x/|∇x|)`` (kept above 0.1); 0.001-0.01 is typical and independent of the
    intensity scale. ``init``: the starting estimate (a number or an array the image's shape;
    None: the image's mean everywhere). ``edges``: see the module notes. ``pad``: with
    ``edges="reflect"``, how far the image is mirrored outward, in kernel sizes per side (one
    number or one per axis; at least half a kernel; 1 by default). ``(1, 0.5, 0.5)`` suits
    z-stacks: about 10 % faster and as accurate, while half a kernel in z loses light in thin
    stacks. Returns ``dtype``."""
    from scipy import fft as sfft

    b = np.maximum(np.asarray(image, dtype), 0)
    k = np.asarray(psf, np.float64)
    if k.ndim != b.ndim:
        raise ValueError(f"psf has {k.ndim} axes, the image {b.ndim}")
    k = (k / k.sum()).astype(dtype)
    g = _grid(b, k.shape, edges, pad)
    H = otf(k, g.shape, dtype)
    Hc = np.conj(H)

    def conv(x: np.ndarray, spec: np.ndarray) -> np.ndarray:
        return sfft.irfftn(sfft.rfftn(x, workers=-1) * spec, s=g.shape, workers=-1)

    fit = None if g.fit_all else np.zeros(g.shape, dtype)
    if fit is not None:
        fit[g.region] = 1
    support = None if g.support_all else fit
    norm = None
    if edges == "noncirculant":  # Hᵀ of the data mask: how much of each unknown's light lands in the frame
        norm = np.maximum(conv(fit, Hc), 1e-4).astype(dtype)
    start = float(b.mean()) if init is None else init
    # every unknown needs a positive start (the update is multiplicative: a 0 stays 0)
    if np.ndim(start):
        s = np.asarray(start, dtype)
        if s.shape != b.shape:
            raise ValueError(f"init has shape {s.shape}, the image {b.shape}")
        if edges == "reflect":
            x = np.pad(s, [(r.start, e - r.stop) for r, e in zip(g.region, g.shape)], mode="reflect")
        else:
            x = np.full(g.shape, float(s.mean()), dtype) if support is None else np.zeros(g.shape, dtype)
            x[g.region] = s
    else:
        x = np.full(g.shape, start, dtype) if support is None else np.zeros(g.shape, dtype)
        if support is not None:
            x[g.region] = start
    # the blurred estimate is kept above a floor: where the estimate has gone to 0 (dark regions of
    # an offset-subtracted image) the FFT's rounding makes it slightly negative, and dividing by it
    # sent the iteration to ±inf (2026-12-25)
    floor = max(float(eps), 1e-6 * float(g.data.mean()))
    for _ in range(int(iterations)):
        ratio = g.data / np.maximum(conv(x, H), floor)
        if fit is not None:
            ratio *= fit
        corr = conv(ratio, Hc)
        if norm is not None:
            corr /= norm
        if tv > 0:
            corr /= np.maximum(1.0 - tv * _tv_divergence(x, spacing), 0.1)
        x *= corr
        np.maximum(x, 0, out=x)  # light is not negative (rounding can make it so)
        if support is not None:
            x *= support
    return np.ascontiguousarray(x[g.region], dtype=dtype)


def _laplacian(ndim: int) -> np.ndarray:
    k = np.zeros((3,) * ndim)
    c = (1,) * ndim
    k[c] = -2.0 * ndim
    for ax in range(ndim):
        for d in (0, 2):
            idx = list(c)
            idx[ax] = d
            k[tuple(idx)] = 1.0
    return k


def wiener(image: np.ndarray, psf: np.ndarray, balance: float = 0.01, *, reg: str = "identity", edges: str = "reflect",
           dtype: type = np.float32) -> np.ndarray:  # fmt: skip
    """Wiener / Tikhonov deconvolution in one FFT pair:
    ``X = conj(H)·B / (|H|² + balance·|R|²)``.

    ``reg="identity"`` (R = 1): classic Wiener with a constant noise-to-signal ratio ``balance``
    (about 1/SNR²; larger is smoother); it also scales the mean level by ``1/(1+balance)``.
    ``reg="laplacian"``: Tikhonov with a Laplacian, which damps high frequencies more than low
    ones (less ringing for the same sharpness) and keeps the mean level.
    ``edges``: ``"reflect"`` or ``"circular"``. Works on any real image (no positivity)."""
    from scipy import fft as sfft

    if edges not in ("reflect", "circular"):
        raise ValueError("wiener supports edges 'reflect' or 'circular'")
    if reg not in ("identity", "laplacian"):
        raise ValueError(f"reg must be identity or laplacian, not {reg!r}")
    b = np.asarray(image, dtype)
    k = np.asarray(psf, np.float64)
    if k.ndim != b.ndim:
        raise ValueError(f"psf has {k.ndim} axes, the image {b.ndim}")
    k = (k / k.sum()).astype(dtype)
    g = _grid(b, k.shape, edges)
    H = otf(k, g.shape, dtype)
    R2: np.ndarray | float = 1.0 if reg == "identity" else np.abs(otf(_laplacian(b.ndim).astype(dtype), g.shape, dtype)) ** 2
    denom = np.maximum(np.abs(H) ** 2 + float(balance) * R2, 1e-12)
    X = np.conj(H) * sfft.rfftn(g.data, workers=-1) / denom
    out = sfft.irfftn(X, s=g.shape, workers=-1)
    return np.ascontiguousarray(out[g.region], dtype=dtype)


__all__ = ["EDGES", "richardson_lucy", "wiener"]
