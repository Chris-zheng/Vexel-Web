"""Point spread functions (PSF) for deconvolution, and the blur estimate from an image.

Kernels are odd-sized, centred, normalised to sum 1, for 2-D ``(Y, X)`` or 3-D ``(Z, Y, X)``.

- :func:`gaussian_psf`: a scanning electron beam's spot, or a quick stand-in for an
  optical PSF (per-axis sigmas for a z-stack, where the axial blur is several times wider).
- :func:`lorentzian_psf`: a heavier-tailed spot (Cauchy profile), closer to SEM beams with a
  backscatter halo.
- :func:`widefield_psf` / :func:`confocal_psf` / :func:`twophoton_psf`: a light microscope's theoretical 3-D PSF from
  its optics (numerical aperture, immersion index, wavelengths, voxel size, pinhole), scalar
  diffraction with a non-paraxial defocus (no aberrations).
- :func:`bead_psf`: a measured PSF, the average of isolated beads in a bead image.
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


IMMERSION_INDEX = {"air": 1.0, "water": 1.333, "silicone": 1.406, "glycerol": 1.47, "glycerin": 1.47, "oil": 1.518}


def _radial_profile(na: float, n: float, wavelength_um: float, z_um: np.ndarray, r_um: np.ndarray) -> np.ndarray:
    """|∫₀¹ J0(k·NA·r·ρ)·exp(i·k·z·√(n² − NA²ρ²))·ρ dρ|², shape (len(z), len(r))."""
    from scipy.special import j0

    rho, w = np.polynomial.legendre.leggauss(160)
    rho = 0.5 * (rho + 1.0)
    w = 0.5 * w
    k = 2 * math.pi / wavelength_um
    bessel = j0(k * na * np.outer(r_um, rho))  # (r, ρ)
    phase = np.exp(1j * k * np.outer(z_um, np.sqrt(np.maximum(n * n - (na * rho) ** 2, 0.0))))  # (z, ρ)
    amp = (phase * (rho * w)) @ bessel.T
    return np.abs(amp) ** 2


def _optics_check(na: float, n: float, wavelength_nm: float, pixel_um: float, z_step_um: float) -> None:
    if not 0 < na < n:
        raise ValueError(f"numerical aperture {na} must be between 0 and the immersion index {n}")
    if wavelength_nm <= 0 or pixel_um <= 0 or z_step_um <= 0:
        raise ValueError("wavelength, pixel size and z step must be positive")


def psf_extent(na: float, n: float, wavelength_nm: float, pixel_um: float, z_step_um: float, *,
               max_shape: Sequence[int] | None = None, confocal: bool = False) -> tuple[int, int]:  # fmt: skip
    """Half-sizes ``(rz, rxy)`` in voxels of a theoretical PSF: three axial widths deep and
    as wide as the light cone there (widefield) or two Airy radii (confocal), at most 12 planes
    and 16 pixels and half the stack (``max_shape`` = (Z, Y, X))."""
    lam = wavelength_nm / 1000.0
    axial = 2 * n * lam / (na * na)  # widefield axial FWHM (approx.)
    if confocal:
        axial *= 0.7
    rz = int(math.ceil(1.5 * axial / z_step_um))
    tan = na / math.sqrt(n * n - na * na)
    reach = 1.22 * lam / na + (0.0 if confocal else 0.5 * rz * z_step_um * tan)
    rxy = int(math.ceil(reach / pixel_um))
    rz, rxy = min(max(rz, 1), 12), min(max(rxy, 2), 16)
    if max_shape is not None:
        z, y, x = (int(v) for v in max_shape)
        rz = min(rz, max((z - 1) // 2, 0))
        rxy = min(rxy, max((min(y, x) - 1) // 2, 1))
    return rz, rxy


def _sampled(na: float, n: float, wavelength_um: float, pixel_um: float, z_step_um: float, rz: int, rxy: int,
             oversample: int = 3, power: int = 1) -> np.ndarray:  # fmt: skip
    """The intensity PSF (to ``power``: 2 for two-photon excitation) on the voxel grid (Z, Y, X),
    each pixel the mean of oversample² points."""
    z = np.arange(-rz, rz + 1) * z_step_um
    sub = (np.arange(oversample) + 0.5) / oversample - 0.5
    coords = (np.arange(-rxy, rxy + 1)[:, None] + sub[None, :]).ravel() * pixel_um
    rr = np.hypot(coords[:, None], coords[None, :])
    r_max = float(rr.max())
    step = min(pixel_um / oversample, wavelength_um / (8 * na)) / 2
    r = np.arange(0.0, r_max + 2 * step, step)
    prof = _radial_profile(na, n, wavelength_um, z, r)  # (z, r)
    idx = rr / step
    i0 = np.minimum(idx.astype(int), len(r) - 2)
    f = (idx - i0)[None]
    planes = prof[:, i0] * (1 - f) + prof[:, i0 + 1] * f  # (z, Y·o, X·o)
    if power != 1:
        planes = planes**power
    m = 2 * rxy + 1
    return planes.reshape(len(z), m, oversample, m, oversample).mean(axis=(2, 4))


def widefield_psf(na: float, wavelength_nm: float, pixel_um: float, z_step_um: float, *, n: float = 1.518,
                  shape: Sequence[int] | None = None, max_shape: Sequence[int] | None = None) -> np.ndarray:  # fmt: skip
    """A widefield microscope's 3-D PSF ``(Z, Y, X)`` (float64, sum 1): scalar Born-Wolf
    diffraction of a circular pupil of numerical aperture ``na`` in a medium of index ``n``
    at the emission wavelength. ``shape``: odd kernel size (default from :func:`psf_extent`,
    capped by ``max_shape``, the stack's (Z, Y, X))."""
    _optics_check(na, n, wavelength_nm, pixel_um, z_step_um)
    if shape is None:
        rz, rxy = psf_extent(na, n, wavelength_nm, pixel_um, z_step_um, max_shape=max_shape)
    else:
        rz, rxy = int(shape[0]) // 2, int(shape[-1]) // 2
    h = _sampled(na, n, wavelength_nm / 1000.0, pixel_um, z_step_um, rz, rxy)
    return h / h.sum()


def confocal_psf(na: float, excitation_nm: float, emission_nm: float, pixel_um: float, z_step_um: float, *,
                 n: float = 1.518, pinhole_au: float = 1.0, shape: Sequence[int] | None = None,
                 max_shape: Sequence[int] | None = None) -> np.ndarray:  # fmt: skip
    """A point-scanning confocal microscope's 3-D PSF: the excitation PSF times the emission
    PSF seen through a pinhole of ``pinhole_au`` Airy units (1 AU = 1.22·λ_em/NA across, in the
    sample). Same conventions as :func:`widefield_psf`."""
    from scipy import fft as sfft

    _optics_check(na, n, emission_nm, pixel_um, z_step_um)
    if excitation_nm <= 0 or pinhole_au < 0:
        raise ValueError("excitation wavelength must be positive and the pinhole not negative")
    if shape is None:
        rz, rxy = psf_extent(na, n, emission_nm, pixel_um, z_step_um, max_shape=max_shape, confocal=True)
    else:
        rz, rxy = int(shape[0]) // 2, int(shape[-1]) // 2
    ex = _sampled(na, n, excitation_nm / 1000.0, pixel_um, z_step_um, rz, rxy)
    # the emission PSF on a wider frame so the pinhole sums light from beyond the kernel's edge
    radius = 0.5 * pinhole_au * 1.22 * emission_nm / 1000.0 / na
    pad = int(math.ceil(radius / pixel_um))
    em = _sampled(na, n, emission_nm / 1000.0, pixel_um, z_step_um, rz, rxy + pad)
    if pad > 0 or radius > 0:
        o = 5  # the pinhole disc, anti-aliased by 5×5 sub-samples per pixel
        sub = (np.arange(o) + 0.5) / o - 0.5
        c = (np.arange(-pad - 1, pad + 2)[:, None] + sub[None, :]).ravel() * pixel_um
        disc = (np.hypot(c[:, None], c[None, :]) <= max(radius, 1e-9)).astype(float)
        m = 2 * pad + 3
        disc = disc.reshape(m, o, m, o).mean(axis=(1, 3))
        if disc.sum() == 0:
            disc[pad + 1, pad + 1] = 1.0
        size = [s + d - 1 for s, d in zip(em.shape[1:], disc.shape)]
        fft_shape = [sfft.next_fast_len(v, real=True) for v in size]
        spec = sfft.rfftn(em, s=fft_shape, axes=(1, 2)) * sfft.rfftn(disc, s=fft_shape)[None]
        full = sfft.irfftn(spec, s=fft_shape, axes=(1, 2))
        off = pad + (disc.shape[0] // 2)
        m2 = 2 * rxy + 1
        em = full[:, off:off + m2, off:off + m2]
    h = np.maximum(ex * em, 0.0)
    return h / h.sum()


def twophoton_psf(na: float, excitation_nm: float, pixel_um: float, z_step_um: float, *, n: float = 1.518,
                  shape: Sequence[int] | None = None, max_shape: Sequence[int] | None = None) -> np.ndarray:  # fmt: skip
    """A two-photon microscope's 3-D PSF: the square of the excitation PSF at the laser's
    (infrared) wavelength ``excitation_nm``; the light is collected without a pinhole, so the
    emission wavelength does not enter. Same conventions as :func:`widefield_psf`."""
    _optics_check(na, n, excitation_nm, pixel_um, z_step_um)
    if shape is None:  # about as compact as a confocal PSF at half the laser wavelength
        rz, rxy = psf_extent(na, n, excitation_nm / 1.4, pixel_um, z_step_um, max_shape=max_shape, confocal=True)
    else:
        rz, rxy = int(shape[0]) // 2, int(shape[-1]) // 2
    h = _sampled(na, n, excitation_nm / 1000.0, pixel_um, z_step_um, rz, rxy, power=2)
    return h / h.sum()


def bead_psf(stack: np.ndarray, half_size: Sequence[int] = (8, 8, 8), *, saturation: float | None = None,
             min_separation: float = 2.0, max_beads: int = 200) -> tuple[np.ndarray, int]:  # fmt: skip
    """A measured PSF from an image of sub-resolution beads (2-D or 3-D, one channel): isolated,
    unsaturated bright spots are found, cropped to ``2·half_size + 1`` voxels, aligned on their
    centroids to sub-pixel precision, averaged, their background subtracted and the result
    normalised to sum 1. A spot counts as isolated when no other spot lies within
    ``min_separation`` crop half-sizes. Returns ``(psf, beads used)``; raises ``ValueError`` when no
    bead qualifies."""
    from scipy import ndimage as ndi

    from vexel.ops.prep.noise import noise_sigma

    a = np.asarray(stack, np.float32)
    if a.ndim not in (2, 3):
        raise ValueError("a bead image must be 2-D or 3-D")
    half = tuple(int(v) for v in (half_size[-a.ndim:] if len(half_size) >= a.ndim else (half_size[0],) * a.ndim))
    if any(v < 1 for v in half):
        raise ValueError("half_size must be at least 1 voxel")
    bg = float(np.median(a))
    noise = float(noise_sigma(a, axis=-1)) or float(a.std()) or 1.0
    smooth = ndi.gaussian_filter(a, 1.0)
    peak = smooth == ndi.maximum_filter(smooth, size=tuple(2 * h + 1 for h in half))
    top = float(smooth.max())
    thr = max(bg + 8 * noise, bg + 0.1 * (top - bg))
    cand = np.argwhere(peak & (smooth > thr))
    shape = np.array(a.shape)
    h = np.array(half)
    inside = np.all((cand >= h) & (cand < shape - h), axis=1)
    cand = cand[inside]
    if len(cand) == 0:
        raise ValueError("no bead found away from the image's borders: is this a bead image?")
    # isolated: no other bright spot (above half the threshold; found with a window half the
    # crop's, so two beads closer than a crop are both seen) within min_separation crop sizes
    near_peak = smooth == ndi.maximum_filter(smooth, size=tuple(2 * max(1, v // 2) + 1 for v in half))
    others = np.argwhere(near_peak & (smooth > bg + 0.5 * (thr - bg)))
    keep = []
    for c in cand:
        d = np.abs(others - c) / (min_separation * h)
        near = np.all(d < 1.0, axis=1) & np.any(others != c, axis=1)
        if not near.any():
            keep.append(c)
    if not keep:
        raise ValueError("every bead has a neighbour too close: use a sparser bead image or a smaller crop")
    keep = sorted(keep, key=lambda c: -float(smooth[tuple(c)]))[:max_beads]
    crops = []
    for c in keep:
        win = tuple(slice(int(v) - int(r), int(v) + int(r) + 1) for v, r in zip(c, h))
        crop = a[win].astype(np.float64)
        if saturation is not None and float(crop.max()) >= saturation:
            continue
        edge = np.concatenate([np.moveaxis(crop, ax, 0)[[0, -1]].ravel() for ax in range(crop.ndim)])
        crop = crop - float(np.median(edge))
        w = np.maximum(crop, 0)
        if w.sum() <= 0:
            continue
        grids = np.indices(crop.shape)
        centroid = np.array([(g * w).sum() / w.sum() for g in grids])
        crops.append(ndi.shift(crop, h - centroid, order=1, mode="nearest"))
    if not crops:
        raise ValueError("every bead is saturated: lower the exposure or the laser power")
    psf = np.mean(crops, axis=0)
    edge = np.concatenate([np.moveaxis(psf, ax, 0)[[0, -1]].ravel() for ax in range(psf.ndim)])
    psf = np.maximum(psf - float(np.median(edge)), 0.0)
    if psf.sum() <= 0:
        raise ValueError("the beads average to nothing above background")
    return psf / psf.sum(), len(crops)


__all__ = ["IMMERSION_INDEX", "bead_psf", "confocal_psf", "edge_sigma", "gaussian_psf", "lorentzian_psf", "otf",
           "psf_extent", "twophoton_psf", "widefield_psf"]
