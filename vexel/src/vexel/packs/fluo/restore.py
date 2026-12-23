"""Denoising and deconvolution of fluorescence images, before segmentation.

A z-stack is restored in 3D (each channel with its own PSF) and projected afterwards; a 2D image
is restored in 2D with the PSF's focal plane. The PSF is either theoretical, from the optics in
the file's metadata (``io.read_optics``: numerical aperture, immersion, widefield or confocal,
pinhole) and each channel's emission wavelength, or measured: a PSF file (TIFF, 2D or
``(Z, Y, X)``), for instance one made from a bead image with :func:`psf_from_beads`.

Segmentation uses the restored image; intensities are measured on the corrected, unrestored
image unless ``Settings.measure_deconvolved`` (deconvolution moves light between pixels and
denoising changes per-pixel values, so per-cell sums stay comparable only without them).

Algorithms: ``vexel.ops.prep.decon`` (Richardson-Lucy, optionally with total-variation
regularisation, or Wiener/Tikhonov in one step), ``vexel.ops.prep.noise.denoise``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from vexel.ops.prep import decon as _decon
from vexel.ops.prep import noise as _noise
from vexel.ops.prep import psf as _psf
from vexel.packs.fluo.io import FluoImage, read_optics, wavelength_of

DECON_METHODS = ("none", "rl", "wiener")
DENOISE_METHODS = ("none", "gaussian", "median", "nlm")
PSF_SOURCES = ("theoretical", "file")
RL_PAD = (1.0, 0.5, 0.5)  # stacks are mirrored a kernel outward in z, half a kernel in y and x (decon.richardson_lucy)
NO_PIXEL = "理论 PSF 需要像素大小：请在图像信息里填写像素大小，或改用 PSF 文件"
NO_Z_STEP = "理论 PSF 需要 z 间距：这个 z-stack 没有记录层间距，请改用 PSF 文件"


def needed(s: Any) -> bool:
    """Whether ``s`` (analysis ``Settings``) asks for any restoration."""
    return getattr(s, "decon", "none") != "none" or getattr(s, "denoise", "none") != "none"


def optics(img: FluoImage, s: Any) -> dict[str, Any]:
    """The optics used for a theoretical PSF: the file's (``read_optics``) with the settings'
    overrides (``na``, ``immersion``, ``modality`` when set)."""
    o = read_optics(img)
    if getattr(s, "immersion", None):
        o["immersion"] = s.immersion
        o["refractive_index"] = _psf.IMMERSION_INDEX.get(s.immersion, o["refractive_index"])
        o["known"] = [k for k in o["known"] if k not in ("immersion", "refractive_index")]
    if getattr(s, "na", None):
        o["na"] = float(s.na)
        o["known"] = [k for k in o["known"] if k != "na"]
    o["na"] = min(o["na"], 0.98 * o["refractive_index"])
    if getattr(s, "modality", None) in ("widefield", "confocal"):
        o["modality"] = s.modality
    return o


def wavelengths(img: FluoImage, channel: int) -> tuple[float, float]:
    """(excitation, emission) in nm for ``channel``: the metadata, a laser line in its name, or
    a green dye (488 / 520 nm)."""
    ex = img.excitation[channel] if channel < len(img.excitation) else None
    em = img.emission[channel] if channel < len(img.emission) else None
    ex, em = wavelength_of(img.names[channel], ex, em)
    if em is None:
        em = (ex + 30.0) if ex else 520.0
    if ex is None:
        ex = em - 30.0
    return float(ex), float(em)


def load_psf(path: str | Path) -> np.ndarray:
    """A PSF from a TIFF (or ``.npy``) file: 2D ``(Y, X)`` or 3D ``(Z, Y, X)``, background-free
    (negative values set to 0), cropped to odd sizes around its brightest voxel and normalised
    to sum 1."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PSF 文件不存在：{path}")
    if path.suffix.lower() == ".npy":
        a = np.load(path)
    else:
        import tifffile

        a = tifffile.imread(path)
    a = np.squeeze(np.asarray(a, np.float64))
    if a.ndim not in (2, 3) or a.size < 9:
        raise ValueError(f"PSF 文件应为二维或三维单通道图像，这个是 {a.shape}")
    peak = np.unravel_index(int(np.argmax(a)), a.shape)
    half = [min(p, n - 1 - p) for p, n in zip(peak, a.shape)]
    a = a[tuple(slice(p - h, p + h + 1) for p, h in zip(peak, half))]
    a = np.maximum(a, 0)  # taken as background-free (a bead image goes through psf_from_beads)
    if a.sum() <= 0:
        raise ValueError("PSF 文件里没有高于背景的信号")
    return a / a.sum()


def save_psf(psf: np.ndarray, path: str | Path, *, pixel_um: float | None = None, z_step_um: float | None = None) -> Path:
    """Save a PSF as a float32 TIFF (ImageJ calibration when known)."""
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(psf, np.float32)
    kw: dict[str, Any] = {}
    if pixel_um:
        kw["resolution"] = (1.0 / pixel_um, 1.0 / pixel_um)
        kw["metadata"] = {"unit": "um", "axes": "ZYX" if a.ndim == 3 else "YX", **({"spacing": z_step_um} if z_step_um else {})}
        kw["imagej"] = True
    tifffile.imwrite(path, a, **kw)
    return path


def psf_from_beads(img: FluoImage, channel: int = 0, *, half_um: tuple[float, float] = (2.0, 1.0)) -> tuple[np.ndarray, int]:
    """A measured PSF from a bead image (its z-stack when there is one, else the 2D channel):
    ``bead_psf`` with a crop of ``half_um`` = (axial, lateral) half-sizes in µm (11 voxels
    when the image has no scale). Returns ``(psf, beads used)``."""
    data = np.asarray(img.stack[channel] if img.stack is not None else img.channels[channel], np.float32)
    lat = max(3, int(math.ceil(half_um[1] / img.pixel_size))) if img.pixel_size else 5
    ax = max(2, int(math.ceil(half_um[0] / img.z_step))) if img.z_step else 5
    half = (ax, lat, lat) if data.ndim == 3 else (lat, lat)
    half = tuple(min(h, (n - 1) // 4) for h, n in zip(half, data.shape))
    return _psf.bead_psf(data, half, saturation=img.saturation)


def channel_psf(img: FluoImage, channel: int, s: Any, ndim: int, shape: tuple[int, ...]) -> tuple[np.ndarray, str]:
    """The PSF to deconvolve ``channel`` with (``ndim`` axes, fitting a stack of ``shape``) and
    a line saying where it came from."""
    if getattr(s, "psf_source", "theoretical") == "file":
        if not getattr(s, "psf_path", None):
            raise ValueError("选择了 PSF 文件，但还没有指定文件")
        k = load_psf(s.psf_path)
        if k.ndim == 3 and ndim == 2:
            k = k[k.shape[0] // 2]
            k = k / k.sum()
        elif k.ndim == 2 and ndim == 3:
            raise ValueError("PSF 文件是二维的，z-stack 需要三维 PSF")
        limit = [n if n % 2 else n - 1 for n in shape]  # at most the stack's size
        cut = [max(0, (m - lim) // 2) for m, lim in zip(k.shape, limit)]
        k = k[tuple(slice(c, m - c) for c, m in zip(cut, k.shape))]
        return k / k.sum(), f"PSF file {Path(s.psf_path).name} {k.shape}"
    if not img.pixel_size:
        raise ValueError(NO_PIXEL)
    if ndim == 3 and not img.z_step:
        raise ValueError(NO_Z_STEP)
    o = optics(img, s)
    ex, em = wavelengths(img, channel)
    dz = float(img.z_step or img.pixel_size)
    limit = (shape[0], shape[1], shape[2]) if ndim == 3 else (1, shape[0], shape[1])
    confocal = o["modality"] == "confocal"
    rz, rxy = _psf.psf_extent(o["na"], o["refractive_index"], em, img.pixel_size, dz, max_shape=limit, confocal=confocal)
    if ndim == 2:
        rz = 0
    size = (2 * rz + 1, 2 * rxy + 1, 2 * rxy + 1)
    if confocal:
        k = _psf.confocal_psf(o["na"], ex, em, img.pixel_size, dz, n=o["refractive_index"], pinhole_au=o["pinhole_au"], shape=size)
    else:
        k = _psf.widefield_psf(o["na"], em, img.pixel_size, dz, n=o["refractive_index"], shape=size)
    if ndim == 2:
        k = k[0] / k[0].sum()
    how = "confocal" if confocal else "widefield"
    return k, f"theoretical {how} PSF NA {o['na']:.2f} n {o['refractive_index']:.3f} λ {em:.0f} nm {k.shape}"


def _denoise(a: np.ndarray, method: str, strength: float) -> np.ndarray:
    if method == "none":
        return a
    if method not in DENOISE_METHODS:
        raise ValueError(f"denoise must be one of {DENOISE_METHODS}, not {method!r}")
    if a.ndim == 3:  # plane by plane: the axial sampling is coarser than the lateral
        return np.stack([_denoise(p, method, strength) for p in a]).astype(np.float32)
    return np.asarray(_noise.denoise(a, method=method, strength=strength), np.float32)


def _deconvolve(a: np.ndarray, k: np.ndarray, method: str, iterations: int, tv: float,
                spacing: tuple[float, ...] | None = None) -> np.ndarray:  # fmt: skip
    a = np.maximum(np.asarray(a, np.float32), 0)
    if method == "rl":
        return _decon.richardson_lucy(a, k, iterations, edges="reflect", tv=tv, pad=RL_PAD if a.ndim == 3 else 1.0, spacing=spacing)
    # Wiener: the regularisation from the noise relative to the signal's range (as the SEM option)
    lo, hi = float(np.percentile(a, 0.1)), float(np.percentile(a, 99.9))
    rel = float(_noise.noise_sigma(a, axis=-1)) / max(hi - lo, 1e-6)
    bal = float(np.clip(10.0 * rel * rel, 1e-3, 1.0))  # at least 1e-3: below it noise is amplified several times
    return np.maximum(_decon.wiener(a, k, bal, reg="laplacian", edges="reflect"), 0)


def restore(data: np.ndarray, img: FluoImage, s: Any, log: list[str] | None = None) -> np.ndarray:
    """Denoise and deconvolve every channel of ``data`` (``(C, Y, X)`` or ``(C, Z, Y, X)``, offset
    already subtracted). Returns float32 of the same shape; appends what it did to ``log``."""
    out = np.empty(np.shape(data), np.float32)
    method = getattr(s, "decon", "none")
    if method not in DECON_METHODS:
        raise ValueError(f"decon must be one of {DECON_METHODS}, not {method!r}")
    den = getattr(s, "denoise", "none")
    strength = float(getattr(s, "denoise_strength", 1.0))
    iters = int(getattr(s, "decon_iterations", 30))
    tv = float(getattr(s, "decon_tv", 0.0))
    lines: list[str] = []
    z_sp = (float(img.z_step) / float(img.pixel_size), 1.0, 1.0) if (out.ndim == 4 and img.z_step and img.pixel_size) else None
    for c in range(out.shape[0]):
        a = _denoise(np.asarray(data[c], np.float32), den, strength)
        if method != "none":
            k, where = channel_psf(img, c, s, a.ndim, a.shape)
            a = _deconvolve(a, k, method, iters, tv, spacing=z_sp)
            lines.append(f"{img.names[c]}: {where}")
        out[c] = a
    if log is not None:
        if den != "none":
            log.append(f"denoise {den} (strength {strength:g})")
        if method != "none":
            what = f"Richardson-Lucy {iters} iterations" + (f", TV {tv:g}" if tv > 0 else "") if method == "rl" else "Wiener"
            log.append(f"deconvolution {'3D' if out.ndim == 4 else '2D'}: {what}; " + "; ".join(lines))
    return out


__all__ = ["DECON_METHODS", "DENOISE_METHODS", "NO_PIXEL", "NO_Z_STEP", "PSF_SOURCES", "channel_psf", "load_psf", "needed",
           "optics", "psf_from_beads", "restore", "save_psf", "wavelengths"]
