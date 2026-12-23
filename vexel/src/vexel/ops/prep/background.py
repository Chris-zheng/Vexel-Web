"""Large-scale background estimates.

Two families, kept apart on purpose (their numbers differ and each module's records depend
on its own):

- full-image surfaces for uneven illumination or detector collection (SEM levelling):
  :func:`polynomial_surface`, :func:`blur_large`, :func:`rolling_ball_scaled`;
- the level under objects on a dark background (fluorescence): :func:`background_under`
  (rolling ball, top-hat or Gaussian in camera units) and :func:`background_surface`
  (interpolated through the background pixels);
- per-frame top-hat or Gaussian subtraction for the recipe operator
  ``preprocess.background_correction``: :func:`tophat_subtract`.
"""

from __future__ import annotations

import math

import numpy as np

from vexel.ops.prep.noise import robust_range

# -- block reduction -----------------------------------------------------------------------------


def reduce_blocks(a: np.ndarray, f: int) -> np.ndarray:
    """Block mean by ``f`` (edges padded by reflection)."""
    if f <= 1:
        return a
    r, c = a.shape
    pr, pc = (-r) % f, (-c) % f
    p = np.pad(a, ((0, pr), (0, pc)), mode="reflect") if pr or pc else a
    return p.reshape(p.shape[0] // f, f, p.shape[1] // f, f).mean(axis=(1, 3))


def expand_blocks(small: np.ndarray, shape: tuple[int, int], f: int) -> np.ndarray:
    """Back to full size: block centres interpolated linearly (inverse of :func:`reduce_blocks`)."""
    from scipy import ndimage as ndi

    if f <= 1:
        return small
    rows = (np.arange(shape[0]) + 0.5) / f - 0.5
    cols = (np.arange(shape[1]) + 0.5) / f - 0.5
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return ndi.map_coordinates(small, [rr, cc], order=1, mode="nearest")


# -- full-image surfaces -------------------------------------------------------------------------


def blur_large(a: np.ndarray, sigma: float, weights: np.ndarray | None = None) -> np.ndarray:
    """Gaussian blur with a large sigma, fast (on a reduced copy) and, with ``weights``,
    normalised so that weight-0 pixels (saturated) do not pull the result."""
    from scipy import ndimage as ndi

    f = max(1, int(sigma // 6))
    w = np.ones_like(a) if weights is None else weights.astype(np.float64)
    num = ndi.gaussian_filter(reduce_blocks(a * w, f), sigma / f, mode="reflect")
    den = ndi.gaussian_filter(reduce_blocks(w, f), sigma / f, mode="reflect")
    small = num / np.maximum(den, 1e-9)
    return expand_blocks(small, a.shape, f)


def polynomial_surface(a: np.ndarray, order: int, weights: np.ndarray | None = None) -> np.ndarray:
    """A smooth polynomial surface of ``order`` fitted to the bulk of the image (on a copy
    reduced to about 160 pixels; outliers beyond 2.5 robust sigmas left out, three passes)."""
    f = max(1, int(math.ceil(max(a.shape) / 160)))
    s = reduce_blocks(a, f)
    w = np.ones_like(s, dtype=bool) if weights is None else reduce_blocks(weights.astype(float), f) > 0.99
    yy, xx = np.mgrid[: s.shape[0], : s.shape[1]]
    yn, xn = yy / max(s.shape[0] - 1, 1) * 2 - 1, xx / max(s.shape[1] - 1, 1) * 2 - 1
    terms = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    A = np.stack([xn.ravel() ** i * yn.ravel() ** j for i, j in terms], 1)
    keep = w.ravel().copy()
    for _ in range(3):  # refit without outliers (particles, defects): the background is the bulk
        coef, *_ = np.linalg.lstsq(A[keep], s.ravel()[keep], rcond=None)
        res = s.ravel() - A @ coef
        sd = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = w.ravel() & (np.abs(res) <= 2.5 * max(sd, 1e-12))
    rows = np.linspace(-1, 1, a.shape[0])[:, None]
    cols = np.linspace(-1, 1, a.shape[1])[None, :]
    return sum(cf * cols**i * rows**j for cf, (i, j) in zip(coef, terms))


def rolling_ball_scaled(a: np.ndarray, radius: float) -> np.ndarray:
    """The surface a ball of ``radius`` pixels reaches from below, with grey levels rescaled so
    the image's robust range equals the radius (the ball then rolls under features whatever the
    detector's units). Computed on a block-mean copy reduced by ``radius // 12``."""
    from skimage.restoration import rolling_ball

    f = max(1, int(radius // 12))
    s = reduce_blocks(a, f)
    rad = radius / f
    lo, hi = robust_range(s)
    scale = rad / (hi - lo)  # grey levels in units of the ball's radius: the ball rolls under the features
    bg = rolling_ball((s - lo) * scale, radius=rad) / scale + lo
    return expand_blocks(bg, a.shape, f)


# -- the level under objects ---------------------------------------------------------------------


def background_under(channel: np.ndarray, radius: float = 50.0, method: str = "rolling_ball") -> np.ndarray:
    """The background under bright objects, ``radius`` in pixels (larger than the largest object):

    - ``rolling_ball``: the surface a ball of that radius rolled under the image touches;
    - ``tophat``: grey opening with a disk (removes everything smaller than the disk);
    - ``gaussian``: a heavily smoothed image of the darker pixels (smooth gradients only).

    Large radii are computed on a decimated image (every ``radius // 12``-th pixel, after a 3-pixel
    mean) and enlarged again. Never above the image."""
    from scipy import ndimage as ndi
    from skimage.transform import resize

    a = np.asarray(channel, np.float32)
    f = max(1, int(radius // 12))
    small = a[::f, ::f] if f > 1 else a
    r = max(1.0, radius / f)
    if method == "rolling_ball":
        from skimage.restoration import rolling_ball

        bg = rolling_ball(ndi.uniform_filter(small, 3), radius=r)
    elif method == "tophat":
        from skimage.morphology import disk

        bg = ndi.grey_opening(ndi.uniform_filter(small, 3), footprint=disk(int(round(r))))
    elif method == "gaussian":
        lo = np.percentile(small, 30)
        masked = np.where(small <= np.percentile(small, 60), small, lo)
        bg = ndi.gaussian_filter(masked, sigma=r)
    else:
        raise ValueError(f"background method must be rolling_ball, tophat or gaussian, not {method!r}")
    if f > 1:
        bg = resize(bg, a.shape, order=1, preserve_range=True, anti_aliasing=False).astype(np.float32)
    return np.minimum(bg.astype(np.float32), a)


def background_surface(channel: np.ndarray, outside: np.ndarray, sigma: float) -> np.ndarray:
    """The background level under every pixel, interpolated smoothly from the pixels outside the
    objects (``outside``): a normalised Gaussian average of width ``sigma``. Unlike the rolling ball
    it follows the middle of the background noise, not its lower edge, so the background left
    after subtracting it averages 0 with symmetric noise (what intensity measurements need)."""
    from scipy import ndimage as ndi

    a = np.asarray(channel, np.float32)
    m = np.asarray(outside, np.float32)
    if m.sum() < 50:
        return np.full(a.shape, float(np.percentile(a, 5)), np.float32)
    num = ndi.gaussian_filter(a * m, sigma)
    den = ndi.gaussian_filter(m, sigma)
    far = den < 1e-3  # far from any background pixel: the overall background level
    out = np.where(far, float(np.median(a[m > 0])), num / np.maximum(den, 1e-3))
    return out.astype(np.float32)


def tophat_subtract(image: np.ndarray, radius: float, *, method: str = "tophat", polarity: str = "bright") -> np.ndarray:
    """Per-frame background removal at full resolution: white/black top-hat with a disk of
    ``radius`` pixels, or subtraction of a Gaussian blur of sigma ``radius``. ``polarity``: whether
    objects are brighter or darker than the background (dark objects come out bright)."""
    from scipy import ndimage as ndi
    from skimage import morphology

    img = np.asarray(image, np.float32)
    if method == "tophat":
        footprint = morphology.disk(int(round(radius)))
        out = morphology.white_tophat(img, footprint) if polarity == "bright" else morphology.black_tophat(img, footprint)
    elif method == "gaussian":
        bg = ndi.gaussian_filter(img, radius)
        out = img - bg if polarity == "bright" else bg - img
    else:
        raise ValueError(f"method must be tophat or gaussian, not {method!r}")
    return out.astype(np.float32)


__all__ = [
    "background_surface", "background_under", "blur_large", "expand_blocks", "polynomial_surface", "reduce_blocks",
    "rolling_ball_scaled", "tophat_subtract",
]  # fmt: skip
