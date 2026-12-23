"""Point spread functions (PSF) for deconvolution, and the blur estimate from an image.

Kernels are odd-sized, centred, normalised to sum 1, for 2-D ``(Y, X)`` or 3-D ``(Z, Y, X)``.

- :func:`gaussian_psf`: a scanning electron beam's spot, or a quick stand-in for an
  optical PSF (per-axis sigmas for a z-stack, where the axial blur is several times wider).
- :func:`lorentzian_psf`: a heavier-tailed spot (Cauchy profile), closer to SEM beams with a
  backscatter halo.
- :func:`edge_sigma`: the Gaussian blur of an image, from its sharpest edges.
- :func:`otf`: a kernel's transfer function on an FFT grid (centre moved to the origin).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _sigmas(sigma: float | Sequence[float], ndim: int) -> tuple[float, ...]:
    s = tuple(float(v) for v in sigma) if isinstance(sigma, (tuple, list, np.ndarray)) else (float(sigma),) * ndim
    if len(s) != ndim or min(s) <= 0:
        raise ValueError(f"need {ndim} positive widths, got {s}")
    return s


def gaussian_psf(sigma: float | Sequence[float], ndim: int = 2, truncate: float = 3.0) -> np.ndarray:
    """A Gaussian kernel (float64, sum 1), cut at ``truncate`` sigmas: radius ``ceil(truncate·σ)``
    per axis. ``sigma`` is one width or one per axis (``(σz, σy, σx)`` for a z-stack)."""
    s = _sigmas(sigma, len(sigma) if isinstance(sigma, (tuple, list, np.ndarray)) else ndim)
    radii = [int(math.ceil(truncate * v)) for v in s]
    grids = np.mgrid[tuple(slice(-r, r + 1) for r in radii)]
    psf = np.exp(-sum(g**2 / (2 * v * v) for g, v in zip(grids, s)))
    return psf / psf.sum()


def lorentzian_psf(gamma: float | Sequence[float], ndim: int = 2, truncate: float = 8.0, max_radius: int = 64) -> np.ndarray:
    """A Cauchy (Lorentzian) kernel ``(1 + Σ (x_i/γ_i)²)^(-(ndim+1)/2)`` (the n-dimensional Cauchy
    profile, which has a finite integral), cut at ``truncate`` half-widths (at most
    ``max_radius`` pixels) and normalised. Its long tail models a beam halo."""
    g = _sigmas(gamma, len(gamma) if isinstance(gamma, (tuple, list, np.ndarray)) else ndim)
    radii = [min(max_radius, int(math.ceil(truncate * v))) for v in g]
    grids = np.mgrid[tuple(slice(-r, r + 1) for r in radii)]
    psf = (1.0 + sum((x / v) ** 2 for x, v in zip(grids, g))) ** (-(len(g) + 1) / 2)
    return psf / psf.sum()


def edge_sigma(a: np.ndarray, mask: np.ndarray | None = None) -> float:
    """The image's blur (Gaussian PSF sigma, px) estimated from its sharpest edges: a step
    of height H blurred by a Gaussian of sigma s has a steepest slope of H / (s * sqrt(2 pi)).
    The median over the strongest edges, 0.5-4 px. ``mask``: pixels to leave out (saturated)."""
    from scipy import ndimage as ndi

    g = np.asarray(a, np.float32)
    g = ndi.gaussian_filter(g, 0.5)
    gy, gx = np.gradient(g)
    grad = np.hypot(gx, gy)
    step = ndi.maximum_filter(g, 17) - ndi.minimum_filter(g, 17)  # the whole step for blurs up to ~3.5 px
    ok = grad > 0
    if mask is not None:
        ok &= ~mask
    if ok.sum() < 50:
        return 1.0
    thr = np.percentile(grad[ok], 99.5)
    sel = ok & (grad >= thr)
    est = step[sel] / (grad[sel] * math.sqrt(2 * math.pi))
    m = float(np.median(est))
    return float(np.clip(math.sqrt(max(m * m - 0.25, 0.0)), 0.5, 4.0))  # less the pre-smoothing's own 0.5 px


def otf(psf: np.ndarray, shape: tuple[int, ...], dtype: type = np.float32) -> np.ndarray:
    """The real-FFT transfer function of ``psf`` on a grid of ``shape``: the kernel zero-padded
    with its centre (index ``k // 2`` per axis) moved to the origin, so multiplying spectra is a
    centred circular convolution."""
    from scipy import fft as sfft

    k = np.asarray(psf, dtype)
    if k.ndim != len(shape) or any(n < m for n, m in zip(shape, k.shape)):
        raise ValueError(f"a {k.shape} kernel does not fit a {shape} grid")
    p = np.zeros(shape, dtype)
    p[tuple(slice(0, m) for m in k.shape)] = k
    p = np.roll(p, [-(m // 2) for m in k.shape], axis=tuple(range(k.ndim)))
    return sfft.rfftn(p, workers=-1)


__all__ = ["edge_sigma", "gaussian_psf", "lorentzian_psf", "otf"]
