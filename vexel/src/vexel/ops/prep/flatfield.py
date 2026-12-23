"""Camera offset (dark image) and flat-field correction.

``(raw - dark) / flat`` with the flat normalised to mean 1, so intensities keep their scale.
The flat can be measured (a uniform fluorescent slide, an empty field) or estimated from a set
of images of the same channel and optics (:func:`estimate_flatfield`: a retrospective median,
not BaSiC's low-rank decomposition).
"""

from __future__ import annotations

import warnings

import numpy as np

from vexel.ops.prep.noise import noise_sigma


def subtract_offset(channels: np.ndarray, offset: float | np.ndarray = 0.0, *, clip: bool = True) -> np.ndarray:
    """Subtract the camera offset (a number per image or per channel) or a dark image ``(Y, X)``
    / ``(C, Y, X)``; with ``clip`` negative values become 0."""
    c = np.asarray(channels, np.float32)
    off = np.asarray(offset, np.float32)
    if off.ndim == 1:
        off = off[:, None, None]
    return np.maximum(c - off, 0.0) if clip else c - off


def estimate_offset(channel: np.ndarray) -> float:
    """The camera offset when no dark image exists: the 0.1st percentile (the darkest pixels are
    offset plus read noise)."""
    return float(np.percentile(channel, 0.1))


def estimate_flatfield(images: list[np.ndarray], *, smooth: float = 0.05) -> np.ndarray:
    """A flat field (mean 1) from several images of one channel taken with the same optics.

    In each image the objects are removed first (pixels more than 4 noise levels above the
    image's background, grown by 3 pixels), the rest is divided by its median; the per-pixel
    median of what remains over the images, filled in where every image had an object and
    smoothed with a Gaussian of ``smooth`` times the image size, is the flat. Needs at least 3
    images; 10 or more is better (objects must sit at different places in different images)."""
    from scipy import ndimage as ndi

    if len(images) < 3:
        raise ValueError("a flat field needs at least 3 images of the same channel")
    layers = []
    for im in images:
        a = np.asarray(im, np.float32)
        noise = noise_sigma(a, axis=1)
        lo = float(np.percentile(a, 30))
        fg = ndi.binary_dilation(a > lo + 4 * max(noise, 1e-6) + 0.5 * lo, iterations=3)
        bg = a[~fg]
        if bg.size < 0.05 * a.size:
            continue  # almost all foreground: no background to learn from
        layers.append(np.where(fg, np.nan, a / max(float(np.median(bg)), 1e-6)))
    if len(layers) < 3:
        raise ValueError("too few images with enough background for a flat field")
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.stack(layers), axis=0)
    have = np.isfinite(med)
    sigma = max(2.0, smooth * max(med.shape))
    num = ndi.gaussian_filter(np.where(have, med, 0.0), sigma)
    den = ndi.gaussian_filter(have.astype(np.float32), sigma)
    flat = num / np.maximum(den, 1e-3)
    return (flat / max(float(flat.mean()), 1e-6)).astype(np.float32)


def apply_flatfield(channel: np.ndarray, flat: np.ndarray, dark: np.ndarray | float = 0.0, *, clip: bool = True) -> np.ndarray:
    """``(channel - dark) / flat`` with the flat normalised to mean 1 (so intensities keep their scale)."""
    f = np.asarray(flat, np.float32)
    f = f / max(float(f.mean()), 1e-6)
    d = np.asarray(channel, np.float32) - np.asarray(dark, np.float32)
    return (np.maximum(d, 0.0) if clip else d) / np.maximum(f, 0.05)


__all__ = ["apply_flatfield", "estimate_flatfield", "estimate_offset", "subtract_offset"]
