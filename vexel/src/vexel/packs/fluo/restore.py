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
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from vexel.ops.prep import decon as _decon
from vexel.ops.prep import noise as _noise
from vexel.ops.prep import psf as _psf
from vexel.packs.fluo.io import FluoImage, read_optics, wavelength_of

DECON_METHODS = ("none", "rl", "wiener", "sparse")
DENOISE_METHODS = ("none", "gaussian", "median", "nlm")
PSF_SOURCES = ("theoretical", "file")
RL_PAD = (1.0, 0.5, 0.5)  # stacks are mirrored a kernel outward in z, half a kernel in y and x (decon.richardson_lucy)
NO_PIXEL = "理论 PSF 需要像素大小：请在 ② 预处理 上方的“像素”里填写，或改用 PSF 文件"
NO_Z_STEP = "理论 PSF 需要 z 间距：请在 ② 预处理 上方的“z 间距”里填写，或改用 PSF 文件"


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
    if getattr(s, "modality", None) in ("widefield", "confocal", "multiphoton"):
        o["modality"] = s.modality
    return o


# (pattern, excitation, emission) in nm, peak values; checked in order, first match wins
DYE_WAVELENGTHS: tuple[tuple[str, float, float], ...] = (
    (r"alexa\s*(fluor)?\s*-?\s*405|af405", 401, 421),
    (r"alexa\s*(fluor)?\s*-?\s*488|af488", 490, 525),
    (r"alexa\s*(fluor)?\s*-?\s*5(46|55)|af5(46|55)", 555, 568),
    (r"alexa\s*(fluor)?\s*-?\s*568|af568", 578, 603),
    (r"alexa\s*(fluor)?\s*-?\s*594|af594", 590, 617),
    (r"alexa\s*(fluor)?\s*-?\s*633|af633", 632, 647),
    (r"alexa\s*(fluor)?\s*-?\s*647|af647", 650, 668),
    (r"alexa\s*(fluor)?\s*-?\s*750|af750", 749, 775),
    (r"dapi", 358, 461),
    (r"hoechst", 350, 461),
    (r"draq\s*5", 647, 681),
    (r"\bbfp\b|ebfp", 381, 445),
    (r"\bcfp\b|ecfp|cerulean", 433, 475),
    (r"\byfp\b|eyfp|venus|citrine", 514, 527),
    (r"gfp|egfp|emerald", 488, 507),
    (r"fitc|fluorescein|calcein|cfse", 495, 519),
    (r"tdtomato", 554, 581),
    (r"mcherry", 587, 610),
    (r"mscarlet", 569, 594),
    (r"\brfp\b|tagrfp|dsred", 555, 584),
    (r"texas\s*red", 589, 615),
    (r"propidium|\bpi\b|ethd|ethidium", 535, 617),
    (r"tritc|rhodamine", 557, 576),
    (r"cy\s*3\.5", 581, 596),
    (r"cy\s*3", 550, 570),
    (r"cy\s*5\.5", 675, 694),
    (r"cy\s*5|\bapc\b", 649, 670),
    (r"cy\s*7", 750, 773),
)


def dye_wavelengths(name: str) -> tuple[float, float] | None:
    """(excitation, emission) peaks of the dye a channel's name mentions ("DAPI", "Alexa Fluor 568",
    "mCherry", "Cy5"), or None."""
    low = name.lower()
    for pattern, ex, em in DYE_WAVELENGTHS:
        if re.search(pattern, low):
            return float(ex), float(em)
    return None


def wavelengths(img: FluoImage, channel: int) -> tuple[float, float]:
    """(excitation, emission) in nm for ``channel``: the metadata, else the dye its name mentions,
    else a laser line in its name (emission taken 30 nm above), else a green dye (488 / 520 nm)."""
    ex = img.excitation[channel] if channel < len(img.excitation) else None
    em = img.emission[channel] if channel < len(img.emission) else None
    dye = dye_wavelengths(img.names[channel])
    if dye is not None:
        ex = ex if ex else dye[0]
        em = em if em else dye[1]
    ex, em = wavelength_of(img.names[channel], ex, em)
    if em is None:
        em = (ex + 30.0) if ex else 520.0
    if ex is None:
        ex = em - 30.0
    return float(ex), float(em)


def _read_psf_file(path: Path) -> np.ndarray:
    """A PSF file's data with the channels first: ``(C, [Z,] Y, X)`` (C = 1 without channels)."""
    if path.suffix.lower() == ".npy":
        a = np.squeeze(np.load(path))
        return a if a.ndim == 4 else a[None]
    import tifffile

    with tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        axes = series.axes
        a = np.asarray(series.asarray())
    if "C" in axes and a.shape[axes.index("C")] > 1:
        a = np.moveaxis(a, axes.index("C"), 0)
        return np.squeeze(a, axis=tuple(i for i in range(1, a.ndim) if a.shape[i] == 1)) if a.ndim > 3 else a
    return np.squeeze(a)[None]


def psf_channels(path: str | Path) -> int:
    """How many channels a PSF file holds (one PSF per channel, as a multi-channel bead image gives)."""
    return int(_read_psf_file(Path(path)).shape[0])


def load_psf(path: str | Path, channel: int = 0) -> np.ndarray:
    """A PSF from a TIFF (or ``.npy``) file: 2D ``(Y, X)`` or 3D ``(Z, Y, X)``, background-free
    (negative values set to 0), cropped to odd sizes around its brightest voxel and normalised
    to sum 1. A file with several channels holds one PSF per channel: ``channel`` picks it."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PSF 文件不存在：{path}")
    stack = _read_psf_file(path)
    if not 0 <= channel < stack.shape[0]:
        raise ValueError(f"PSF 文件有 {stack.shape[0]} 个通道，没有第 {channel + 1} 个")
    a = np.asarray(stack[channel], np.float64)
    if a.ndim not in (2, 3) or a.size < 9:
        raise ValueError(f"PSF 文件应为二维或三维单通道图像，这个是 {a.shape}")
    peak = np.unravel_index(int(np.argmax(a)), a.shape)
    half = [min(p, n - 1 - p) for p, n in zip(peak, a.shape)]
    a = a[tuple(slice(p - h, p + h + 1) for p, h in zip(peak, half))]
    a = np.maximum(a, 0)  # taken as background-free (a bead image goes through psf_from_beads)
    if a.sum() <= 0:
        raise ValueError("PSF 文件里没有高于背景的信号")
    return a / a.sum()


_UNIT_UM = {"um": 1.0, "µm": 1.0, "micron": 1.0, "microns": 1.0, "micrometer": 1.0, "\\u00b5m": 1.0, "nm": 1e-3, "mm": 1e3}


def psf_calibration(path: str | Path) -> tuple[float | None, float | None]:
    """``(pixel size, z step)`` in µm recorded in a PSF TIFF (ImageJ or OME calibration, as
    :func:`save_psf` writes it); None for what is not recorded (and for ``.npy`` files)."""
    path = Path(path)
    if path.suffix.lower() not in (".tif", ".tiff"):
        return None, None
    import tifffile

    try:
        with tifffile.TiffFile(path) as tf:
            if tf.is_ome and tf.ome_metadata:
                import xml.etree.ElementTree as ET

                for el in ET.fromstring(tf.ome_metadata).iter():
                    if el.tag.rsplit("}", 1)[-1] == "Pixels":
                        def size(axis: str) -> float | None:
                            v = el.attrib.get(f"PhysicalSize{axis}")
                            scale = _UNIT_UM.get(el.attrib.get(f"PhysicalSize{axis}Unit", "µm").lower())
                            return float(v) * scale if v and scale else None

                        return size("X"), size("Z")
            ij = tf.imagej_metadata or {}
            scale = _UNIT_UM.get(str(ij.get("unit", "")).lower())
            if scale is None:  # plain TIFF resolution is in inches or centimetres: not a voxel size
                return None, None
            px = None
            tag = tf.pages[0].tags.get("XResolution")
            if tag is not None:
                num, den = tag.value
                px = den / num * scale if num else None
            z = ij.get("spacing")
            return px, (float(z) * scale if z else None)
    except Exception:  # noqa: BLE001 - an unreadable calibration is an unknown one
        return None, None


def _resample_matrix(n: int, f: float, r: int, m: int) -> np.ndarray:
    """Weights ``(2r + 1, n)`` taking ``n`` samples (centre ``n // 2``) to ``2r + 1`` samples ``1/f``
    as far apart around the same centre, each the mean of ``m`` linear-interpolation points
    spread over its width (0 outside the input)."""
    sub = (np.arange(m) + 0.5) / m - 0.5
    pos = n // 2 + (np.arange(-r, r + 1)[:, None] + sub[None, :]) / f  # (out, m)
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    w = np.zeros((2 * r + 1, n))
    rows = np.repeat(np.arange(2 * r + 1), m)
    for idx, wt in ((lo, 1 - frac), (lo + 1, frac)):
        ok = (idx >= 0) & (idx < n)
        np.add.at(w, (rows[ok.ravel()], idx.ravel()[ok.ravel()]), wt.ravel()[ok.ravel()] / m)
    return w


def fit_psf(psf: np.ndarray, psf_pixel: float | None, psf_z: float | None, pixel: float | None,
            z_step: float | None, *, max_half: Sequence[int] | None = None) -> tuple[np.ndarray, str]:  # fmt: skip
    """``psf`` resampled from its voxel size to the image's (linear interpolation, odd sizes,
    sum 1) when both are known and differ by more than 5 %; with a line saying what was done.
    ``max_half``: the largest half-size per axis worth making (the stack's), so a PSF enlarged
    onto finer voxels is not computed beyond it."""
    if not psf_pixel or not pixel:
        return psf, "voxel size not recorded: taken as the image's"
    factors = [psf_pixel / pixel] * 2
    note = ""
    if psf.ndim == 3:
        if psf_z and z_step:
            factors.insert(0, psf_z / z_step)
        else:
            factors.insert(0, 1.0)
            note = "; z step not known: planes taken as the image's"
    if all(abs(f - 1) <= 0.05 for f in factors):
        return psf, "voxel size matches the image" + note
    # around the PSF's centre (index n // 2), which stays the centre voxel; each camera pixel
    # averages the PSF over its area (sub-samples across y and x), planes are point samples.
    # One axis at a time: the weights are separable, so memory stays at the PSF's own size.
    out = np.asarray(psf, np.float64)
    for ax, (n, f) in enumerate(zip(psf.shape, factors)):
        r = int((n // 2) * f)
        if max_half is not None:
            r = min(r, int(max_half[ax]))
        if r < 1 and ax >= psf.ndim - 2:
            raise ValueError("PSF 文件的体素比图像大太多，重采样后没有信号")
        m = 1 if ax < psf.ndim - 2 else 2 * int(math.ceil(1 / f)) + 1
        out = np.moveaxis(np.tensordot(_resample_matrix(n, f, r, m), out, axes=(1, ax)), 0, ax)
    out = np.maximum(out, 0)
    if out.sum() <= 0:
        raise ValueError("PSF 文件的体素比图像大太多，重采样后没有信号")
    z_text = f", z {psf_z:g} → {z_step:g} µm" if psf.ndim == 3 and psf_z and z_step else ""
    return out / out.sum(), f"resampled from {psf_pixel:g} to {pixel:g} µm pixels{z_text}{note}"


def save_psf(psf: np.ndarray | list[np.ndarray], path: str | Path, *, pixel_um: float | None = None,
             z_step_um: float | None = None) -> Path:  # fmt: skip
    """Save a PSF as a float32 ImageJ TIFF (with its calibration when known); a list saves one
    PSF per channel (same sizes), in the channels' order."""
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    many = isinstance(psf, (list, tuple))
    a = np.stack([np.asarray(k, np.float32) for k in psf]) if many else np.asarray(psf, np.float32)
    ndim = a.ndim - 1 if many else a.ndim
    if many:  # ImageJ hyperstacks order channels after z
        a = np.moveaxis(a, 0, 1) if ndim == 3 else a
        axes = "ZCYX" if ndim == 3 else "CYX"
    else:
        axes = "ZYX" if ndim == 3 else "YX"
    meta: dict[str, Any] = {"axes": axes}
    kw: dict[str, Any] = {"imagej": True, "metadata": meta}
    if pixel_um:
        kw["resolution"] = (1.0 / pixel_um, 1.0 / pixel_um)
        meta["unit"] = "um"
        if z_step_um:
            meta["spacing"] = z_step_um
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


def psf_from_beads_all(img: FluoImage, *, half_um: tuple[float, float] = (2.0, 1.0)) -> tuple[list[np.ndarray], list[int]]:
    """One measured PSF per channel of a multi-colour bead image (``psf_from_beads`` on each);
    raises ``ValueError`` naming the channel where no bead qualifies."""
    psfs, counts = [], []
    for c in range(img.n_channels):
        try:
            k, n = psf_from_beads(img, c, half_um=half_um)
        except ValueError as e:
            raise ValueError(f"{img.names[c]}: {e}") from e
        psfs.append(k)
        counts.append(n)
    return psfs, counts


def channel_psf(img: FluoImage, channel: int, s: Any, ndim: int, shape: tuple[int, ...]) -> tuple[np.ndarray, str]:
    """The PSF to deconvolve ``channel`` with (``ndim`` axes, fitting a stack of ``shape``) and
    a line saying where it came from."""
    if getattr(s, "psf_source", "theoretical") == "file":
        if not getattr(s, "psf_path", None):
            raise ValueError("选择了 PSF 文件，但还没有指定文件")
        n_psf = psf_channels(s.psf_path)
        if n_psf not in (1, img.n_channels):
            raise ValueError(f"PSF 文件有 {n_psf} 个通道，图像有 {img.n_channels} 个：请用单通道 PSF，或每个通道一个 PSF 的文件")
        k = load_psf(s.psf_path, channel if n_psf > 1 else 0)
        if k.ndim == 3 and ndim == 2:
            k = k[k.shape[0] // 2]
            k = k / k.sum()
        elif k.ndim == 2 and ndim == 3:
            raise ValueError("PSF 文件是二维的，z-stack 需要三维 PSF")
        limit = [n if n % 2 else n - 1 for n in shape]  # at most the stack's size
        k, fitted = fit_psf(k, *psf_calibration(s.psf_path), img.pixel_size, img.z_step if ndim == 3 else None,
                            max_half=[v // 2 for v in limit])  # fmt: skip
        cut = [max(0, (m - lim) // 2) for m, lim in zip(k.shape, limit)]
        k = k[tuple(slice(c, m - c) for c, m in zip(cut, k.shape))]
        which = f" channel {channel + 1}" if n_psf > 1 else ""
        return k / k.sum(), f"PSF file {Path(s.psf_path).name}{which} {k.shape} ({fitted})"
    if not img.pixel_size:
        raise ValueError(NO_PIXEL)
    if ndim == 3 and not img.z_step:
        raise ValueError(NO_Z_STEP)
    o = optics(img, s)
    ex, em = wavelengths(img, channel)
    dz = float(img.z_step or img.pixel_size)
    limit = (shape[0], shape[1], shape[2]) if ndim == 3 else (1, shape[0], shape[1])
    how = o["modality"]
    n = o["refractive_index"]
    if how == "multiphoton":  # a one-photon excitation peak in the metadata: the laser is near twice it
        laser = ex if ex >= 680 else 2 * ex
        rz, rxy = _psf.psf_extent(o["na"], n, laser / 1.4, img.pixel_size, dz, max_shape=limit, confocal=True)
    else:
        rz, rxy = _psf.psf_extent(o["na"], n, em, img.pixel_size, dz, max_shape=limit, confocal=how == "confocal")
    if ndim == 2:
        rz = 0
    size = (2 * rz + 1, 2 * rxy + 1, 2 * rxy + 1)
    if how == "confocal":
        k = _psf.confocal_psf(o["na"], ex, em, img.pixel_size, dz, n=n, pinhole_au=o["pinhole_au"], shape=size)
    elif how == "multiphoton":
        k = _psf.twophoton_psf(o["na"], laser, img.pixel_size, dz, n=n, shape=size)
    else:
        k = _psf.widefield_psf(o["na"], em, img.pixel_size, dz, n=n, shape=size)
    if ndim == 2:
        k = k[0] / k[0].sum()
    lam = f"laser {laser:.0f} nm" if how == "multiphoton" else f"λ {em:.0f} nm"
    return k, f"theoretical {how} PSF NA {o['na']:.2f} n {n:.3f} {lam} {k.shape}"


def _denoise(a: np.ndarray, method: str, strength: float) -> np.ndarray:
    if method == "none":
        return a
    if method not in DENOISE_METHODS:
        raise ValueError(f"denoise must be one of {DENOISE_METHODS}, not {method!r}")
    if a.ndim == 3:  # plane by plane: the axial sampling is coarser than the lateral
        return np.stack([_denoise(p, method, strength) for p in a]).astype(np.float32)
    return np.asarray(_noise.denoise(a, method=method, strength=strength), np.float32)


def _deconvolve(a: np.ndarray, k: np.ndarray, method: str, iterations: int, tv: float,
                spacing: tuple[float, ...] | None = None, s: Any = None) -> np.ndarray:  # fmt: skip
    a = np.maximum(np.asarray(a, np.float32), 0)
    if method == "sparse":
        from vexel.ops.prep import sparse as _sparse

        g = _sparse.sparse_hessian(a, fidelity=float(getattr(s, "decon_fidelity", 0.0)), sparsity=float(getattr(s, "decon_sparsity", 0.02)),
                                   iterations=int(getattr(s, "decon_sparse_iterations", 50)),
                                   z_continuity=float(getattr(s, "decon_z_continuity", 1.0)))  # fmt: skip
        return _decon.richardson_lucy(g, k, iterations, edges="reflect", tv=tv, pad=RL_PAD if a.ndim == 3 else 1.0, spacing=spacing)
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
            a = _deconvolve(a, k, method, iters, tv, spacing=z_sp, s=s)
            lines.append(f"{img.names[c]}: {where}")
        out[c] = a
    if log is not None:
        if den != "none":
            log.append(f"denoise {den} (strength {strength:g})")
        if method != "none":
            what = f"Richardson-Lucy {iters} iterations" + (f", TV {tv:g}" if tv > 0 else "") if method in ("rl", "sparse") else "Wiener"
            if method == "sparse":
                fid = float(getattr(s, "decon_fidelity", 0.0))
                what = (f"sparse-Hessian (fidelity {fid:g}" if fid else "sparse-Hessian (fidelity from the noise") + \
                    f", sparsity {float(getattr(s, 'decon_sparsity', 0.02)):g}, {int(getattr(s, 'decon_sparse_iterations', 50))} iterations" + \
                    (f", z continuity {float(getattr(s, 'decon_z_continuity', 1.0)):g}" if out.ndim == 4 else "") + "), then " + what
            log.append(f"deconvolution {'3D' if out.ndim == 4 else '2D'}: {what}; " + "; ".join(lines))
    return out


__all__ = ["DECON_METHODS", "DENOISE_METHODS", "NO_PIXEL", "NO_Z_STEP", "DYE_WAVELENGTHS", "PSF_SOURCES", "channel_psf", "dye_wavelengths", "fit_psf", "load_psf", "psf_calibration", "psf_channels", "psf_from_beads_all", "needed",
           "optics", "psf_from_beads", "restore", "save_psf", "wavelengths"]
