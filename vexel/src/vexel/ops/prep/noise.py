"""Pixel-noise level and denoising filters."""

from __future__ import annotations

import math

import numpy as np


def noise_sigma(a: np.ndarray, axis: int = -1, max_samples: int | None = None) -> float:
    """Standard deviation of the pixel noise: the median absolute deviation of differences
    between neighbouring pixels along ``axis`` (structure larger than a pixel cancels out),
    scaled to a Gaussian sigma. Computed in the array's own dtype; pass float64 for the most
    exact value. ``max_samples``: use every n-th difference when there are more (speed on
    large stacks). An empty array gives 0."""
    d = np.diff(a, axis=axis)
    if max_samples and d.size > max_samples:
        d = d.ravel()[:: d.size // max_samples + 1]
    if not d.size:
        return 0.0
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2)


def robust_range(a: np.ndarray) -> tuple[float, float]:
    """The 0.5th and 99.5th percentiles (large 2-D images: from every n-th row, the same range)."""
    step = int(np.ceil(a.size / 4_000_000)) if a.ndim == 2 else 1
    lo, hi = np.percentile(a[::step] if step > 1 else a, (0.5, 99.5))
    return float(lo), float(max(hi, lo + 1e-12))


def denoise(a: np.ndarray, *, method: str = "nlm", strength: float = 1.0) -> np.ndarray:
    """Reduce pixel noise.

    - ``nlm`` (non-local means): averages similar patches; keeps edges best. Filtering
      strength ``strength`` × the estimated noise level.
    - ``median``: a (2·strength+1)-pixel median; removes isolated spikes.
    - ``bilateral``: smooths within similar grey levels (2-D only).
    - ``gaussian``: a blur of ``strength`` pixels; also blurs edges (widths grow).

    ``median`` and ``gaussian`` keep the input's dtype; ``nlm`` and ``bilateral`` work on the
    image scaled to its robust range and map back."""
    from scipy import ndimage as ndi

    if method == "median":
        return ndi.median_filter(a, size=2 * max(1, int(round(strength))) + 1, mode="reflect")
    if method == "gaussian":
        return ndi.gaussian_filter(a, strength, mode="reflect")
    if method not in ("nlm", "bilateral"):
        raise ValueError(f"denoise method must be nlm, median, bilateral or gaussian, not {method!r}")
    lo, hi = robust_range(a)
    span = hi - lo
    x = (a - lo) / span
    sigma = max(noise_sigma(np.asarray(x, np.float64)), 1e-6)
    if method == "bilateral":
        from skimage.restoration import denoise_bilateral

        y = denoise_bilateral(x, sigma_color=2.5 * sigma * strength, sigma_spatial=1.0 + strength, win_size=5, mode="reflect")
    else:
        from skimage.restoration import denoise_nl_means

        y = denoise_nl_means(x, h=0.8 * sigma * strength, sigma=sigma, patch_size=5, patch_distance=6, fast_mode=True)
    return y * span + lo


__all__ = ["denoise", "noise_sigma", "robust_range"]
