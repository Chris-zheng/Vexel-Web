"""SEM image processing (plan §2.3): corrections for charging and scanning artefacts,
noise and contrast, the saturated-area mask, and multi-frame averaging.

A processing chain is a list of steps (``Step``: an operation and its settings), kept in
the image's measurement record, so the processed image can always be rebuilt from the
original file and the record. Steps come in two roles:

- **correct** (line levelling, Fourier destriping, background levelling, scan-line
  alignment, denoising): their result is the image that measurements and analysis use.
- **display** (contrast, sharpening): only change what is shown and exported as a
  picture. Grey-level measurements (magic wand, profiles) never see them.

Display steps always run after the corrections, whatever their place in the list.

Only the micrograph is processed; the data bar under it is left as it was. Pixels keep
their places (scan-line alignment moves grey levels within a row by a fraction of a
pixel), so measurements drawn before processing stay where they are.

**Saturated areas** (severe charging, clipped detector) are marked, never "repaired":
the information there is lost. The mask comes from the original image, and the magic
wand and line profiles leave masked pixels out (``measure.compute``).

Charging is best avoided at acquisition (lower voltage, shorter dwell, interlaced scans,
coating); this module only reduces what is left.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from vexel.ops.prep import background as _bg
from vexel.ops.prep import noise as _noise
from vexel.ops.prep import psf as _psf

# -- the chain ---------------------------------------------------------------------------------


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class Saturation(BaseModel):
    """How saturated pixels are found. ``high``/``low``: the grey level at or beyond which a
    pixel is saturated; None finds it (the dtype's limit, or a plateau at the image's max)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    high: float | None = None
    low: float | None = None
    dark: bool = False  # also mark pixels clipped at the bottom
    dilate: int = 1  # widen the mask by this many pixels: the edge of a clipped area is unreliable too


class Processing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[Step] = Field(default_factory=list)
    saturation: Saturation = Field(default_factory=Saturation)

    def active(self) -> list[Step]:
        return [s for s in self.steps if s.enabled]


@dataclass
class Param:
    name: str
    label: str
    kind: str  # choice | float | int | bool | model
    default: Any
    choices: tuple[tuple[str, str], ...] = ()  # (value, label)
    lo: float = 0.0
    hi: float = 1e9
    step: float = 1.0
    help: str = ""
    head: str = ""  # kind "model": the output the model must have ("particles"); "" (the default) = no model
    hidden: bool = False  # not shown in forms or reports (e.g. an implementation version)
    new: Any = None  # written into newly made steps; a recorded step without the setting keeps ``default``

    def model_choices(self) -> list[tuple[str, str]]:
        """Kind "model": no model first, then the imported models with the right output."""
        from vexel.runtime.model_store import supported, with_head

        out = [("", "阈值（不用模型）")]
        if supported() is None:
            out += [(c.ref, f"模型 {c.id}（{c.version}）") for c in with_head(self.head)]
        return out


@dataclass
class Op:
    name: str
    label: str
    role: str  # correct | display | prep (only in a measurement's own preprocessing, before it segments)
    func: Callable[..., np.ndarray]
    params: list[Param]
    help: str = ""
    caution: str = ""  # shown when the step is added

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def fresh(self) -> dict[str, Any]:
        """Settings a newly made step records (``Param.new``): e.g. the current implementation,
        while steps recorded without it keep the old one."""
        return {p.name: p.new for p in self.params if p.new is not None}

    def resolve(self, params: dict[str, Any]) -> dict[str, Any]:
        out = self.defaults()
        for p in self.params:
            if p.name not in params:
                continue
            v = params[p.name]
            if p.kind == "choice":
                if v not in [c[0] for c in p.choices]:
                    raise ValueError(f"{self.name}: {p.name} must be one of {[c[0] for c in p.choices]}")
            elif p.kind == "model":
                v = str(v or "")  # checked when it runs: a record made with a model opens without it
            elif p.kind == "bool":
                v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            elif p.kind == "int":
                v = int(v)
            else:
                v = float(v)
            if p.kind in ("int", "float") and not (p.lo <= v <= p.hi):
                raise ValueError(f"{self.name}: {p.name} must be between {p.lo:g} and {p.hi:g}")
            out[p.name] = v
        unknown = set(params) - {p.name for p in self.params}
        if unknown:
            raise ValueError(f"{self.name}: unknown setting {sorted(unknown)}")
        return out


# -- helpers -------------------------------------------------------------------------------------


# shared implementations (``vexel.ops.prep``), under the names the SEM code has always used
_range = _noise.robust_range
_reduce = _bg.reduce_blocks
_expand = _bg.expand_blocks
_blur_large = _bg.blur_large


# -- corrections ---------------------------------------------------------------------------------


def line_level(a: np.ndarray, *, direction: str = "rows", statistic: str = "median", keep: float = 0.0,
               mask: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Make each scan line's level (median or mean) agree with its neighbours: removes
    bands along the scan direction. ``keep`` > 0 keeps level changes that span more than
    about ``keep`` lines (a slow gradient, wide real features)."""
    from scipy import ndimage as ndi

    t = direction == "columns"
    x = a.T if t else a
    m = None if mask is None else (mask.T if t else mask)
    if m is not None and m.any():
        xm = np.where(m, np.nan, x)
        stat = np.nanmedian(xm, 1) if statistic == "median" else np.nanmean(xm, 1)
        stat = np.where(np.isnan(stat), np.nanmedian(stat) if np.isfinite(stat).any() else 0.0, stat)
    else:
        stat = np.median(x, 1) if statistic == "median" else x.mean(1)
    base = ndi.gaussian_filter1d(stat, keep, mode="nearest") if keep > 0 else np.full_like(stat, np.median(stat))
    out = x - (stat - base)[:, None]
    return out.T if t else out


def destripe(a: np.ndarray, *, direction: str = "horizontal", width: float = 3.0, keep: float = 0.0, strength: float = 1.0,
             mask: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Fourier destriping: stripes along one direction put their energy on one axis of the
    spectrum (horizontal stripes: the vertical axis, near zero horizontal frequency).
    That axis is damped by a Gaussian ``width`` frequency bins wide (wider: stripes whose
    strength changes more along the line). With ``keep`` > 0, bands wider than about
    ``keep`` pixels (slow brightness changes) are kept.

    Removes real structure that runs exactly along the stripes as well (horizontal lines
    of a line/space pattern under horizontal destriping)."""
    t = direction == "vertical"
    x = a.T if t else a
    r, c = x.shape
    # The filter is a product of a factor along the stripes (g, over horizontal frequency) and one
    # across them (h, over vertical frequency), so it is applied as two 1-D passes over the mirrored
    # image, a block of rows (then of columns) at a time: the same result as one 2-D FFT of the
    # padded image (to rounding), with about 1/8 of the memory (50 MP: under 1 GB instead of 8 GB).
    # out = x - strength * crop(H(G(pad(x)))); G acts on rows, H on columns, both are linear.
    pr, pc = r + 2 * (r // 2), c + 2 * (c // 2)
    kx = np.fft.rfftfreq(pc) * pc  # in frequency bins
    g = np.exp(-(kx**2) / (2 * max(width, 1e-3) ** 2))
    fy = np.fft.rfftfreq(pr)  # h is even in fy: a real filter on real columns
    h = 1 - np.exp(-((fy * keep) ** 2) / 2) if keep > 0 else (fy != 0).astype(float)
    y = np.empty((r, c), np.float64)
    step = max(1, (64 << 20) // (16 * pc))  # rows per block: ~64 MB of spectrum
    for i in range(0, r, step):  # along the stripes: only the centre columns are needed afterwards
        rows = np.pad(np.asarray(x[i : i + step], np.float64), ((0, 0), (c // 2, c // 2)), mode="symmetric")
        y[i : i + step] = np.fft.irfft(np.fft.rfft(rows, axis=1) * g, n=pc, axis=1)[:, c // 2 : c // 2 + c]
    step = max(1, (64 << 20) // (16 * pr))
    for j in range(0, c, step):  # across the stripes, on the mirrored columns
        cols = np.pad(y[:, j : j + step], ((r // 2, r // 2), (0, 0)), mode="symmetric")
        y[:, j : j + step] = np.fft.irfft(np.fft.rfft(cols, axis=0) * h[:, None], n=pr, axis=0)[r // 2 : r // 2 + r]
    y *= -strength
    y += x
    out = y
    return out.T if t else out


_poly_background = _bg.polynomial_surface
_rolling_ball = _bg.rolling_ball_scaled


def background(a: np.ndarray, *, method: str = "polynomial", size: float = 0.0, order: int = 2, mode: str = "subtract",
               mask: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Estimate the large-scale brightness (one side bright, a bright centre) and remove it.

    - ``polynomial``: a smooth surface of the given ``order``, fitted to the bulk of the
      image (outliers left out).
    - ``gaussian``: a blur ``size`` pixels wide (default: 1/8 of the image).
    - ``rolling_ball``: the surface a ball of radius ``size`` reaches from below; keeps
      bright features smaller than the ball.

    ``subtract`` keeps the mean level; ``divide`` suits brightness that scales the signal
    (uneven detector collection)."""
    weights = None if mask is None or not mask.any() else ~mask
    size = size or max(a.shape) / 8
    if method == "polynomial":
        bg = _poly_background(a, order, weights)
    elif method == "gaussian":
        bg = _blur_large(a, size, weights)
    else:
        bg = _rolling_ball(a, size)
    mean = float(bg.mean())
    if mode == "divide":
        floor = max(abs(mean) * 1e-3, 1e-12)
        return a / np.maximum(bg, floor) * mean
    return a - bg + mean


def align_rows(a: np.ndarray, *, max_shift: float = 5.0, neighbours: int = 2, mask: np.ndarray | None = None) -> np.ndarray:
    """Undo horizontal jumps of single scan lines (charging, vibration): each line is
    cross-correlated with the mean of its ``neighbours`` above and below and moved by the
    sub-pixel offset found. Features that slant across many lines are kept: their offset
    against the neighbours' mean is zero."""
    shifts = row_shifts(a, max_shift=max_shift, neighbours=neighbours)
    return shift_rows(a, shifts)


def row_shifts(a: np.ndarray, *, max_shift: float = 5.0, neighbours: int = 2, iterations: int = 12, min_corr: float = 0.6) -> np.ndarray:
    """Per-line horizontal offsets (pixels; positive: the line sits to the right)."""
    from scipy import ndimage as ndi

    rows, cols = a.shape
    k = max(1, int(neighbours))
    m = int(math.ceil(max_shift)) + 1
    n = 1 << int(math.ceil(math.log2(cols + 2 * m)))
    total = np.zeros(rows)
    base = ndi.gaussian_filter1d(np.asarray(a, np.float64), 0.8, axis=1)
    for _ in range(iterations):
        cur = shift_rows(base, total, order=1) if total.any() else base
        g = np.diff(cur, axis=1)
        g -= g.mean(1, keepdims=True)
        # the mean of the kk lines above and kk below (kk shrinks at the top and bottom, so the
        # window stays symmetric: a slanted feature then has no offset against it)
        cs = np.cumsum(np.vstack([np.zeros((1, g.shape[1])), g]), 0)
        r = np.arange(rows)
        kk = np.minimum(k, np.minimum(r, rows - 1 - r))
        ref = (cs[r + kk + 1] - cs[r - kk] - g) / np.maximum(2 * kk, 1)[:, None]
        ref[kk == 0] = 0.0  # first and last line: no estimate
        cc = np.fft.irfft(np.fft.rfft(g, n) * np.conj(np.fft.rfft(ref, n)), n)
        lags = np.concatenate([cc[:, n - m :], cc[:, : m + 1]], 1)  # lags -m..m
        norm = np.sqrt((g**2).sum(1) * (ref**2).sum(1)) + 1e-12
        i = np.clip(np.argmax(lags[:, 1:-1], 1) + 1, 1, 2 * m - 1)
        y0, y1, y2 = (lags[np.arange(rows), i + d] for d in (-1, 0, 1))
        den = y0 - 2 * y1 + y2
        sub = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0)
        d = (i - m) + np.clip(sub, -0.5, 0.5)
        d = np.where((y1 / norm > min_corr) & (np.abs(d) <= max_shift), d, 0.0)  # weak correlation (flat lines): leave alone
        step = 0.5 * d  # half a step: alternate-line (interlace) offsets converge instead of swapping
        total += step
        if np.abs(step).max() < 0.01:
            break
    total -= np.median(total)
    return np.clip(total, -max_shift, max_shift)


def shift_rows(a: np.ndarray, shifts: np.ndarray, order: int = 3) -> np.ndarray:
    """Move each line left by its shift (undo an offset of ``shifts`` pixels)."""
    from scipy import ndimage as ndi

    rows, cols = a.shape
    rr, cc = np.meshgrid(np.arange(rows, dtype=float), np.arange(cols, dtype=float), indexing="ij")
    return ndi.map_coordinates(np.asarray(a, np.float64), [rr, cc + shifts[:, None]], order=order, mode="nearest")


def noise_sigma(a: np.ndarray) -> float:
    """Standard deviation of the pixel noise (wavelet-free MAD estimate on pixel differences)."""
    return _noise.noise_sigma(np.asarray(a, np.float64), axis=1)


def denoise(a: np.ndarray, *, method: str = "nlm", strength: float = 1.0, mask: np.ndarray | None = None) -> np.ndarray:
    """Reduce pixel noise (``vexel.ops.prep.noise.denoise``).

    - ``nlm`` (non-local means): averages similar patches; keeps edges best. Filtering
      strength ``strength`` × the estimated noise level.
    - ``median``: a (2·strength+1)-pixel median; removes isolated spikes.
    - ``bilateral``: smooths within similar grey levels.
    - ``gaussian``: a blur of ``strength`` pixels; also blurs edges (widths grow)."""
    return _noise.denoise(a, method=method, strength=strength)


def local_contrast(a: np.ndarray, *, window: float = 24.0, clip: float = 2.5, blend: float = 0.9, mask: np.ndarray | None = None) -> np.ndarray:
    """Local contrast normalisation: each pixel as its z-score in a ``window``-pixel box (the
    box's standard deviation floored at a quarter of the image's, so flat areas are not blown
    up into noise), clipped at ``clip`` and mapped back to the image's grey range; ``blend``
    mixes it with the original. Evens out uneven brightness and weak contrast before
    segmenting; the grey levels are no longer the detector's."""
    from scipy import ndimage as ndi

    a = np.asarray(a, IMAGE_DTYPE)
    lo, hi = _range(a)
    span = max(hi - lo, 1e-12)
    x = (a - lo) / span
    k = 2 * max(4, int(window) // 2) + 1
    m = ndi.uniform_filter(x, k, mode="reflect")
    v = np.maximum(ndi.uniform_filter(x * x, k, mode="reflect") - m * m, 0)
    floor = max(float(np.std(x[:: max(1, x.shape[0] // 512)])) * 0.24, 1e-6)
    z = np.clip((x - m) / np.maximum(np.sqrt(v), floor), -clip, clip)
    y = 0.5 + z / clip * 0.455
    return ((1 - blend) * x + blend * y) * span + lo


def assess_low_contrast(a: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Deterministic contrast & shot-noise telemetry on an 8-bit/16-bit/float micrograph.

    Returns ``dynamic_range`` (normalized to a 0..255 reference scale when the image is 0..1 or
    16-bit), ``global_std``, ``noise_sigma`` (2-D Laplacian MAD), ``contrast_to_noise``,
    ``is_low_contrast`` and ``adaptive_gain`` in 0.32..1.0."""
    arr = np.asarray(a, IMAGE_DTYPE)
    if arr.size == 0:
        return {
            "p05": 0.0, "p50": 127.5, "p95": 255.0, "dynamic_range": 255.0,
            "global_std": 64.0, "noise_sigma": 2.0, "contrast_to_noise": 127.5,
            "is_low_contrast": False, "adaptive_gain": 0.35, "scale_factor": 1.0,
        }
    sel = arr[~mask] if mask is not None and mask.any() and (~mask).sum() > 16 else arr.ravel()
    step = max(1, sel.size // 65536)
    samp = sel[::step].astype(np.float64)
    amax, amin = float(samp.max()), float(samp.min())
    # Map dynamic range metrics onto a 0..255 reference scale for 0..1 floats and 16-bit images
    # the detector's range from the values: 0-1 floats, 8-bit, 12-bit or 16-bit counts (a 12-bit
    # image is not 16-bit just because it is brighter than 255)
    if amax <= 1.05 and amin >= -0.05:
        scale_factor = 255.0
    elif amax <= 256.0:
        scale_factor = 1.0
    elif amax <= 4096.0:
        scale_factor = 255.0 / 4095.0
    else:
        scale_factor = 255.0 / 65535.0
    s255 = samp * scale_factor
    p05, p50, p95 = (float(v) for v in np.percentile(s255, (5, 50, 95)))
    dr = max(0.0, p95 - p05)
    gstd = float(np.std(s255))

    # Robust 2-D Laplacian MAD shot-noise estimate
    noise_sigma = 2.0
    if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 3:
        sy = max(1, arr.shape[0] // 160)
        sx = max(1, arr.shape[1] // 160)
        sub = arr[::sy, ::sx].astype(np.float64) * scale_factor
        if sub.shape[0] >= 3 and sub.shape[1] >= 3:
            lap = np.abs(4.0 * sub[1:-1, 1:-1] - sub[1:-1, :-2] - sub[1:-1, 2:] - sub[:-2, 1:-1] - sub[2:, 1:-1]) * 0.25
            noise_sigma = max(0.5, float(np.median(lap)) * 1.4826 / 1.118)

    cnr = dr / max(noise_sigma, 1.0)
    is_low = bool(dr < 92.0 or gstd < 26.0 or cnr < 9.5)
    dr_def = min(1.0, max(0.0, (155.0 - dr) / 110.0))
    std_def = min(1.0, max(0.0, (48.0 - gstd) / 34.0))
    gain = round(0.32 + 0.68 * max(dr_def, std_def * 0.9), 3)
    return {
        "p05": p05, "p50": p50, "p95": p95, "dynamic_range": dr,
        "global_std": gstd, "noise_sigma": noise_sigma, "contrast_to_noise": cnr,
        "is_low_contrast": is_low, "adaptive_gain": gain, "scale_factor": scale_factor,
    }


def multiscale_fusion(
    a: np.ndarray,
    *,
    base_scale: float = 16.0,
    detail_weight: float = 0.45,
    noise_suppression: float = 0.55,
    fusion_strength: float = 0.78,
    auto_adapt: bool = True,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-scale adaptive feature fusion preprocessing: combines fine, mid and coarse local
    contrast and Difference-of-Box bandpass cues with MAD noise-floor gating and dynamic-range
    auto-adaptation. Lifts weak boundaries in low-contrast / unevenly-lit micrographs without
    amplifying flat background noise; preprocessing only (changes grey levels)."""
    from scipy import ndimage as ndi

    arr = np.asarray(a, IMAGE_DTYPE)
    if arr.size == 0 or arr.ndim != 2:
        return arr.copy()

    # work on the region's own grey range (0.5-99.5 percentiles -> 0-255): inside a chain the values
    # are no longer the detector's (background levelling leaves negatives and values past 255), so
    # guessing a bit depth from them would put the image on the wrong scale
    vals = arr[~mask] if mask is not None and mask.any() and (~mask).sum() > 16 else arr
    p_lo, p_hi = (float(v) for v in np.percentile(vals[:: max(1, vals.shape[0] // 512)] if vals.ndim == 2 else vals[:: max(1, vals.size // 262144)], (0.5, 99.5)))
    span = max(p_hi - p_lo, 1e-12)
    norm = (arr - p_lo) / span * 255.0
    stats = assess_low_contrast(np.clip(norm, 0, 255), mask=mask)
    # how much to enhance: from the contrast to noise (scale-free), not from the grey range used
    cnr = float(stats["contrast_to_noise"])
    stats["adaptive_gain"] = round(0.32 + 0.68 * float(np.clip((40.0 - cnr) / 32.0, 0.0, 1.0)), 3)
    sf = 1.0
    # Work on a 0..255 scale for identical numerical behaviour across 8-bit, 16-bit and float images
    raw255 = norm.astype(np.float32)
    bscale = int(round(max(6.0, min(48.0, float(base_scale)))))
    dw = float(np.clip(detail_weight, 0.0, 1.0))
    ns = float(np.clip(noise_suppression, 0.1, 1.0))
    fs = float(np.clip(fusion_strength, 0.1, 1.0))
    eff_blend = float(np.clip(fs * (0.38 + 0.62 * stats["adaptive_gain"]), 0.12, 1.0)) if auto_adapt else fs

    r1 = max(2, int(round(bscale * 0.35)))
    r2 = max(r1 + 2, bscale)
    r3 = min(96, max(r2 + 6, int(round(bscale * 2.25))))

    # Mild 3x3 binomial pre-smooth suppresses single-pixel shot-noise spikes while preserving edges
    k3 = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float32) / 16.0
    v0 = ndi.convolve(raw255, k3, mode="nearest")
    v0_sq = v0 * v0

    def _box(radius: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sz = 2 * radius + 1
        mu = ndi.uniform_filter(v0, size=sz, mode="nearest")
        var = np.maximum(ndi.uniform_filter(v0_sq, size=sz, mode="nearest") - mu * mu, 0.0)
        return mu, var, np.sqrt(var)

    mu1, var1, sig1 = _box(r1)
    mu2, var2, sig2 = _box(r2)
    mu3, var3, sig3 = _box(r3)

    n_sig = float(stats["noise_sigma"])
    g_std = float(stats["global_std"])
    f1 = max(3.5, n_sig * (1.2 + 2.6 * ns), g_std * 0.11)
    f2 = max(4.0, n_sig * (1.0 + 2.2 * ns), g_std * 0.14)
    f3 = max(4.5, n_sig * (0.9 + 1.8 * ns), g_std * 0.16)

    d1 = np.maximum(sig1, f1)
    d2 = np.maximum(sig2, f2)
    d3 = np.maximum(sig3, f3)

    z1 = np.tanh((v0 - mu1) / (1.25 * d1))
    z2 = np.tanh((v0 - mu2) / (1.25 * d2))
    z3 = np.tanh((v0 - mu3) / (1.25 * d3))

    act1 = var1 / (var1 + f1 * f1)
    act2 = var2 / (var2 + f2 * f2)
    act3 = var3 / (var3 + f3 * f3)

    w1 = (0.16 + 0.54 * dw) * (0.22 + 0.78 * act1)
    w2 = 0.44 * (0.35 + 0.65 * act2)
    w3 = (0.58 - 0.30 * dw) * (0.45 + 0.55 * act3)
    fused_local = (w1 * z1 + w2 * z2 + w3 * z3) / np.maximum(w1 + w2 + w3, 1e-6)

    dob_fine = (v0 - mu1) / d1
    dob_mid = (mu1 - mu2) / d2
    detail_cue = np.tanh(0.75 * (dob_fine + 0.55 * dob_mid)) * act1

    global_span = max(24.0, float(stats["p95"] - stats["p05"]))
    global_anchor = np.tanh(((v0 - float(stats["p50"])) / (0.65 * global_span)) * 0.9)
    combined = np.clip(0.84 * fused_local + 0.08 * global_anchor + 0.20 * dw * detail_cue, -1.0, 1.0)

    spread = (112.0 + 16.0 * float(stats["adaptive_gain"])) if auto_adapt else 120.0
    enhanced = 127.5 + combined * spread
    peak_act = np.maximum(np.maximum(act1, act2), act3)
    px_blend = eff_blend * (0.55 + 0.45 * peak_act)
    blended255 = raw255 * (1.0 - px_blend) + enhanced * px_blend  # tails past the percentiles kept, not clipped
    out = (blended255 / 255.0 * span + p_lo).astype(IMAGE_DTYPE)
    if mask is not None and mask.any():
        out = np.where(mask, arr, out)
    return out


psf_sigma = _psf.edge_sigma  # the beam's Gaussian blur from the sharpest edges (shared implementation)


LORENTZ_PER_SIGMA = 2.355 / 1.533  # Lorentzian half-width with the same FWHM as a Gaussian of sigma 1 (2-D Cauchy profile)
WIENER_NOISE_GAIN = 10.0  # automatic Wiener balance = this x (relative noise)^2: with the default damping, as sharp as 15 Richardson-Lucy iterations


def deconvolve(a: np.ndarray, *, method: str = "rl", psf: str = "gaussian", sigma: float = 0.0, iterations: int = 15,
               balance: float = 0.0, damping: float = 0.5, impl: int = 1, mask: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Deconvolution with a model of the beam spot: undoes part of the blur of a finite
    electron-beam spot, so touching objects separate and edges sharpen before segmenting.

    - ``method``: ``rl`` (Richardson-Lucy, ``iterations`` times: the best result) or ``wiener``
      (one Laplacian-regularised Wiener/Tikhonov pass, a few milliseconds: for production lines);
      ``balance`` is Wiener's regularisation, 0 sets it from the image's noise.
    - ``psf``: ``gaussian`` or ``lorentzian`` (a longer tail, closer to a beam with a halo).
    - ``sigma``: the spot's width in pixels (for the Lorentzian: the Gaussian width with the same
      FWHM); 0 estimates it from the image's sharpest edges (``psf_sigma``). A production-line
      recipe fixes it, so every image gets the same correction.

    Noise is amplified: ``damping`` blends the result back toward the input where the change is
    within the noise and, for Richardson-Lucy, first pre-smooths by that many noise-scale pixels.

    ``impl`` is the Richardson-Lucy implementation a step was made with, kept so a record is
    rebuilt exactly: 1 (records made before 2026-12-23, and any step without the setting):
    scikit-image's, zero outside the image; 2 (steps made since): the FFT Richardson-Lucy in
    ``vexel.ops.prep.decon`` with mirrored edges, several times faster. The two agree away from
    the borders; within a few PSF widths of them 2 has no bright rim. Wiener and the Lorentzian
    profile only exist in the shared implementation."""
    from scipy import ndimage as ndi

    if method not in ("rl", "wiener") or psf not in ("gaussian", "lorentzian"):
        raise ValueError(f"deconvolve: method must be rl or wiener and psf gaussian or lorentzian, not {method!r}, {psf!r}")
    arr = np.asarray(a, np.float32)
    s = float(sigma) if sigma > 0 else psf_sigma(arr, mask)
    lo, hi = np.percentile(arr, (0.1, 99.9))
    span = max(float(hi - lo), 1e-6)
    x = np.clip((arr - lo) / span, 0, 1) * 0.98 + 0.01  # strictly positive for the multiplicative update
    noise = _noise.noise_sigma(arr, axis=1) / span  # pixel noise relative to the grey range
    if damping > 0 and method == "rl":  # Wiener's regularisation already limits the noise: no pre-smoothing
        x = ndi.gaussian_filter(x, 0.6 * damping)
    if method == "rl" and psf == "gaussian" and int(impl) < 2:
        from skimage.restoration import richardson_lucy

        r = int(math.ceil(3 * s))
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        kernel = np.exp(-(xx**2 + yy**2) / (2 * s * s))
        kernel /= kernel.sum()
        out = richardson_lucy(x.astype(np.float64), kernel, num_iter=int(iterations), clip=False).astype(np.float32)
    else:
        from vexel.ops.prep import decon

        kernel = _psf.gaussian_psf(s) if psf == "gaussian" else _psf.lorentzian_psf(LORENTZ_PER_SIGMA * s)
        if method == "wiener":
            bal = float(balance) if balance > 0 else float(np.clip(WIENER_NOISE_GAIN * noise * noise, 1e-3, 1.0))
            out = decon.wiener(x, kernel, bal, reg="laplacian", edges="reflect")
        else:
            out = decon.richardson_lucy(x, kernel, int(iterations), edges="reflect", init=0.5, dtype=np.float32)
    if damping > 0:  # within the noise: keep the input (no ringing on flat areas)
        change = ndi.gaussian_filter(np.abs(out - x), 1.0)  # a structure's sharpening is coherent, noise's is not
        k = max((2.0 + 2.0 * damping) * noise, 1e-6)  # changes below k are noise being amplified: kept out
        w = np.clip((change - k) / k, 0, 1)
        out = x + (out - x) * w
    res = ((out - 0.01) / 0.98 * span + lo).astype(np.float32)
    if mask is not None and mask.any():
        res = np.where(mask, arr, res)
    return res


# -- display -------------------------------------------------------------------------------------


def contrast(a: np.ndarray, *, low: float = 0.5, high: float = 99.5, gamma: float = 1.0, clahe: bool = False, clip: float = 0.01,
             mask: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Grey levels to 0..1: the ``low``..``high`` percentiles stretched to black..white, then
    gamma, then (optionally) local histogram equalisation (CLAHE)."""
    sel = a if mask is None or not mask.any() or mask.all() else a[~mask]
    lo, hi = np.percentile(sel, (low, high))
    y = np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1)
    if gamma != 1.0:
        y = y**gamma
    if clahe:
        from skimage.exposure import equalize_adapthist

        y = equalize_adapthist(y, clip_limit=clip)
    return y


def sharpen(a: np.ndarray, *, radius: float = 2.0, amount: float = 0.8, mask: np.ndarray | None = None) -> np.ndarray:
    """Unsharp mask (for viewing only: it creates overshoot at edges)."""
    from scipy import ndimage as ndi

    return a + amount * (a - ndi.gaussian_filter(a, radius, mode="reflect"))


OPS: dict[str, Op] = {
    o.name: o
    for o in [
        Op("line_level", "逐行校平", "correct", line_level, [
            Param("direction", "方向", "choice", "rows", (("rows", "逐行（水平条纹）"), ("columns", "逐列（垂直条纹）"))),
            Param("statistic", "依据", "choice", "median", (("median", "中位数"), ("mean", "平均值"))),
            Param("keep", "保留宽于（行）", "float", 0.0, lo=0, hi=10000, step=5,
                  help="0：去掉所有行间亮度差；大于 0：保留跨越约这么多行的缓慢变化"),
        ], help="让每条扫描线的亮度与相邻扫描线一致，去掉沿扫描方向的明暗条纹",
           caution="会把与扫描方向平行的真实结构（例如水平线条）一起压平；“保留宽于”为 0 时也压平上下方向的缓慢亮度变化"),
        Op("destripe", "傅里叶去条纹", "correct", destripe, [
            Param("direction", "条纹方向", "choice", "horizontal", (("horizontal", "水平"), ("vertical", "垂直"))),
            Param("width", "频带宽度", "float", 3.0, lo=0.5, hi=50, step=0.5, help="在频谱上压低的带宽（频率格数）：条纹沿行的强弱变化越大，需要越宽；太宽会损伤真实结构"),
            Param("keep", "保留宽于（像素）", "float", 0.0, lo=0, hi=100000, step=10, help="0：各种宽度的条纹都去掉；大于 0：比这更宽的明暗带保留"),
            Param("strength", "强度", "float", 1.0, lo=0, hi=1, step=0.1),
        ], help="条纹集中在一个方向时，在频谱中压低该方向的成分",
           caution="与条纹同方向的真实结构也会被削弱"),
        Op("background", "背景校平", "correct", background, [
            Param("method", "方法", "choice", "polynomial", (("polynomial", "多项式曲面"), ("gaussian", "高斯"), ("rolling_ball", "滚球"))),
            Param("size", "尺度（像素）", "float", 0.0, lo=0, hi=100000, step=10, help="高斯宽度或滚球半径；0：图宽的 1/8"),
            Param("order", "多项式阶数", "int", 2, lo=1, hi=6),
            Param("mode", "方式", "choice", "subtract", (("subtract", "扣除"), ("divide", "相除"))),
        ], help="估计大范围的亮度不均（一侧亮、中央亮）并扣除"),
        Op("align_rows", "行错位校正", "correct", align_rows, [
            Param("max_shift", "最大错位（像素）", "float", 5.0, lo=0.5, hi=100, step=0.5),
            Param("neighbours", "参考行数（每侧）", "int", 2, lo=1, hi=20),
        ], help="把水平错开的扫描线对齐（与上下相邻行互相关，亚像素）"),
        Op("denoise", "去噪", "correct", denoise, [
            Param("method", "方法", "choice", "nlm", (("nlm", "非局部均值"), ("median", "中值"), ("bilateral", "双边"), ("gaussian", "高斯"))),
            Param("strength", "强度", "float", 1.0, lo=0.1, hi=10, step=0.1),
        ], help="降低像素噪声；高斯会把边缘抹宽，测线宽前慎用"),
        Op("local_contrast", "局部对比度归一化", "prep", local_contrast, [
            Param("window", "窗口（像素）", "float", 24.0, lo=8, hi=512, step=4, help="约为要分开的结构大小的 1–2 倍"),
            Param("clip", "限幅（标准差）", "float", 2.5, lo=1.1, hi=6, step=0.1),
            Param("blend", "混合", "float", 0.9, lo=0.05, hi=1, step=0.05, help="1：完全用归一化后的图；越小越接近原图"),
        ], help="按局部均值与标准差归一化：亮度不均、对比度弱的图在分割前拉平；只用于分割前的预处理，改变灰度值"),
        Op("multiscale_fusion", "多尺度特征融合增强", "prep", multiscale_fusion, [
            Param("base_scale", "基准尺度（像素）", "float", 16.0, lo=6, hi=48, step=2, help="自动衍生细/中/粗三个空间尺度；约为典型目标半径的 1–1.5 倍"),
            Param("detail_weight", "细尺度权重", "float", 0.45, lo=0.0, hi=1.0, step=0.05, help="越高越强调细微边缘与纹理，越低越强调中粗尺度主体反差"),
            Param("noise_suppression", "噪声门控", "float", 0.55, lo=0.1, hi=1.0, step=0.05, help="基于拉普拉斯 MAD 抑制平坦背景噪声放大"),
            Param("fusion_strength", "融合强度", "float", 0.78, lo=0.1, hi=1.0, step=0.05, help="多尺度融合结果与原图的混合比例"),
            Param("auto_adapt", "低对比度自适应", "bool", True, help="根据图像动态范围与信噪比自动调节增强力度"),
        ], help="融合细/中/粗三尺度局部对比度与带通结构特征，并门控平坦噪声；用于低对比度或光照不均样本的分割前预处理"),
        Op("deconvolve", "反卷积（去束斑模糊）", "prep", deconvolve, [
            Param("method", "方法", "choice", "rl", (("rl", "Richardson–Lucy（迭代，效果好）"), ("wiener", "Wiener（一次计算，适合产线）"))),
            Param("psf", "束斑形状", "choice", "gaussian", (("gaussian", "高斯"), ("lorentzian", "洛伦兹（拖尾长）"))),
            Param("sigma", "束斑模糊 σ（像素）", "float", 0.0, lo=0, hi=10, step=0.1, help="电子束斑造成的模糊宽度（洛伦兹时为半高宽相同的高斯宽度）；0：按图中最锐利的边缘自动估计；产线配方应固定此值"),
            Param("iterations", "迭代次数", "int", 15, lo=1, hi=100, help="越多越锐，也越放大噪声；只用于 Richardson–Lucy"),
            Param("balance", "Wiener 正则", "float", 0.0, lo=0, hi=1, step=0.005, help="0：按图的噪声自动设定；越大越平滑、越不锐；只用于 Wiener"),
            Param("damping", "噪声抑制", "float", 0.5, lo=0, hi=2, step=0.1, help="先轻度平滑并把噪声范围内的变化退回原图，防止振铃和噪点放大；0：不抑制"),
            Param("impl", "实现版本", "int", 1, lo=1, hi=2, hidden=True, new=2,
                  help="1：scikit-image（2026-12-23 以前的记录）；2：FFT、边缘镜像（新建的步骤）"),
        ], help="反卷积：按束斑模型（高斯或洛伦兹）去掉一部分模糊，让紧贴的颗粒分开、边缘变锐；Richardson–Lucy 效果好，Wiener 一次算完、适合产线；用于分割前，改变灰度值",
           caution="会放大噪声；噪声大的图先去噪"),
        Op("contrast", "对比度", "display", contrast, [
            Param("low", "黑点（百分位）", "float", 0.5, lo=0, hi=50, step=0.5),
            Param("high", "白点（百分位）", "float", 99.5, lo=50, hi=100, step=0.5),
            Param("gamma", "伽马", "float", 1.0, lo=0.1, hi=5, step=0.1),
            Param("clahe", "局部直方图均衡（CLAHE）", "bool", False),
            Param("clip", "CLAHE 限幅", "float", 0.01, lo=0.001, hi=1, step=0.005),
        ], help="只改变显示和导出的图，不影响测量"),
        Op("sharpen", "锐化", "display", sharpen, [
            Param("radius", "半径（像素）", "float", 2.0, lo=0.3, hi=50, step=0.5),
            Param("amount", "量", "float", 0.8, lo=0, hi=5, step=0.1),
        ], help="反锐化掩模，只用于显示；会在边缘产生过冲"),
    ]
}  # fmt: skip


def step(op: str, **params: Any) -> Step:
    """A validated step (unknown operations and settings are refused)."""
    if op not in OPS:
        raise ValueError(f"unknown processing step {op!r}; one of {', '.join(OPS)}")
    params = {**OPS[op].fresh(), **params}  # a new step records the current implementation
    OPS[op].resolve(params)
    return Step(op=op, params=params)


def parse_step(text: str) -> Step:
    """``op`` or ``op:key=value,key=value`` (the command-line form)."""
    op, _, rest = text.partition(":")
    params: dict[str, Any] = {}
    for part in filter(None, (s.strip() for s in rest.split(","))):
        key, eq, value = part.partition("=")
        if not eq:
            raise ValueError(f"expected key=value, got {part!r}")
        params[key.strip()] = value.strip()
    s = step(op.strip(), **params)
    s.params = {k: v for k, v in OPS[s.op].resolve(s.params).items() if k in s.params}  # typed values
    return s


# -- saturation ----------------------------------------------------------------------------------


def saturation_mask(image: np.ndarray, sat: Saturation | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Pixels at the detector's limit (and ``dilate`` pixels around them)."""
    from scipy import ndimage as ndi

    sat = sat or Saturation()
    a = np.asarray(image)
    n = a.size
    plateau = max(16, int(1e-4 * n))

    def level(top: bool, given: float | None) -> float | None:
        if given is not None:
            return given
        ext = float(a.max() if top else a.min())
        if np.issubdtype(a.dtype, np.integer):
            limit = np.iinfo(a.dtype).max if top else np.iinfo(a.dtype).min
            if ext == limit:
                return ext
        return ext if int(np.count_nonzero(a == ext)) >= plateau else None  # a plateau at the extreme: clipped

    hi = level(True, sat.high)
    lo = level(False, sat.low) if sat.dark else None
    mask = np.zeros(a.shape, bool)
    if hi is not None:
        mask |= a >= hi
    if lo is not None:
        mask |= a <= lo
    raw = int(mask.sum())
    if sat.dilate and raw:
        mask = ndi.binary_dilation(mask, iterations=int(sat.dilate))
    _, regions = ndi.label(mask)
    return mask, {"high": hi, "low": lo, "pixels": raw, "fraction": raw / n, "marked": int(mask.sum()), "regions": int(regions)}


# -- running a chain -----------------------------------------------------------------------------


IMAGE_DTYPE = np.float32  # whole images in processing and measurement: 16-bit data is exact in it; half the memory of float64


def edt(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance of each ``True`` pixel to the nearest ``False`` one, single precision.
    OpenCV's exact transform when installed (the SEM extra): no image-size index arrays, several
    times faster; otherwise SciPy's (the same distances to 1e-6)."""
    m = np.asarray(mask, bool)
    try:
        import cv2

        if m.ndim == 2 and min(m.shape) > 0 and not m.all():  # no background at all: SciPy's (degenerate) answer, as before
            return cv2.distanceTransform(m.view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    except ImportError:
        pass
    from scipy import ndimage as ndi

    return ndi.distance_transform_edt(m).astype(np.float32)


@dataclass
class Result:
    analysis: np.ndarray  # IMAGE_DTYPE (float32), full image (data bar untouched): what measurements use
    display: np.ndarray  # uint8, full image: what is shown and exported as a picture
    original: np.ndarray  # uint8, full image, no processing: for the before/after view
    mask: np.ndarray | None  # saturated pixels (full image), or None
    saturation: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    # the corrections plus the whole-image segmentation preprocessing (role "prep": multi-scale
    # fusion, local contrast, deconvolution): what automatic segmentation works on. Manual
    # grey-level tools (profiles, magic wand) keep ``analysis``. None: the same as ``analysis``.
    segment: np.ndarray | None = None

    @property
    def seg(self) -> np.ndarray:
        """The image automatic segmentation works on (``segment``, else ``analysis``)."""
        return self.analysis if self.segment is None else self.segment


def _to_u8(a: np.ndarray, rng: tuple[float, float] | None = None) -> np.ndarray:
    lo, hi = rng or _range(a)
    out = np.asarray(a, np.float32) - np.float32(lo)  # one single-precision copy, then in place
    out *= np.float32(255 / max(hi - lo, 1e-12))
    out += np.float32(0.5)
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def _key(steps: list[Step]) -> str:
    return json.dumps([s.model_dump() for s in steps], sort_keys=True)


class Processor:
    """Runs a chain on one image, caching each prefix of the chain: changing the last step
    (often the display contrast) does not rerun the slow ones before it. Safe to call from
    two threads (one waits for the other)."""

    def __init__(self, image: np.ndarray, crop_rows: int | None = None) -> None:
        self.image = np.asarray(image)
        self.crop_rows = crop_rows if crop_rows and 0 < crop_rows < self.image.shape[0] else None
        self._cache: dict[str, np.ndarray] = {}
        self._mask: tuple[str, np.ndarray, dict[str, Any]] | None = None
        self._lock = threading.Lock()

    @property
    def micro(self) -> np.ndarray:
        return self.image[: self.crop_rows] if self.crop_rows else self.image

    def mask(self, sat: Saturation) -> tuple[np.ndarray | None, dict[str, Any]]:
        if not sat.enabled:
            return None, {}
        key = sat.model_dump_json()
        if self._mask is None or self._mask[0] != key:
            m, info = saturation_mask(self.micro, sat)
            self._mask = (key, m, info)
        return self._mask[1], self._mask[2]

    def _run(self, steps: list[Step], mask: np.ndarray | None) -> np.ndarray:
        if not steps:
            return np.asarray(self.micro, IMAGE_DTYPE)
        key = _key(steps) + (f"|m{int(mask.sum())}" if mask is not None else "")
        if key not in self._cache:
            prev = self._run(steps[:-1], mask)
            s = steps[-1]
            op = OPS[s.op]
            self._cache[key] = np.asarray(op.func(prev, mask=mask, **op.resolve(s.params)), IMAGE_DTYPE)
            if len(self._cache) > 12:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def run(self, proc: Processing | None = None) -> Result:
        with self._lock:
            return self._run_chain(proc or Processing())

    def _run_chain(self, proc: Processing) -> Result:
        active = proc.active()
        for s in active:
            if s.op not in OPS:
                raise ValueError(f"unknown processing step {s.op!r}")
        corrections = [s for s in active if OPS[s.op].role == "correct"]
        preps = [s for s in active if OPS[s.op].role == "prep"]
        shows = [s for s in active if OPS[s.op].role == "display"]
        mask, sat = self.mask(proc.saturation)
        corrected = self._run(corrections, mask)
        # segmentation preprocessing runs after every correction, whatever its place in the list;
        # the picture shows it too (what you see is what segmentation sees), then the display steps
        prepped = self._run(corrections + preps, mask) if preps else corrected
        shown = self._run(corrections + preps + shows, mask) if shows else prepped
        stretched = any(s.op == "contrast" for s in shows)
        notes = [f"{OPS[s.op].label}：{OPS[s.op].caution}" for s in corrections if OPS[s.op].caution]
        bar = self.image[self.crop_rows :] if self.crop_rows else None
        full = np.asarray(self.image, IMAGE_DTYPE)
        analysis = full.copy()
        analysis[: corrected.shape[0]] = corrected
        orig_rng = _range(self.micro)
        disp = np.clip(shown, 0, 1) * 255 + 0.5 if stretched else None
        d_micro = disp.astype(np.uint8) if disp is not None else _to_u8(shown, _range(shown) if corrections or preps or shows else orig_rng)
        o_micro = _to_u8(self.micro, orig_rng)
        if bar is not None:
            b = _to_u8(bar, (float(bar.min()), float(max(bar.max(), bar.min() + 1e-12))))
            display, original = np.vstack([d_micro, b]), np.vstack([o_micro, b])
        else:
            display, original = d_micro, o_micro
        full_mask = None
        if mask is not None:
            full_mask = np.zeros(self.image.shape, bool)
            full_mask[: mask.shape[0]] = mask
            if sat.get("pixels"):
                notes.insert(0, f"饱和区：{sat['pixels']} 个像素（{sat['fraction']:.2%}），已标记；魔棒和线剖面不使用这些像素")
        segment = None
        if preps:
            segment = full.copy()
            segment[: prepped.shape[0]] = prepped
        return Result(analysis=analysis, display=display, original=original, mask=full_mask, saturation=sat, notes=notes, segment=segment)


def apply(image: np.ndarray, proc: Processing | None = None, crop_rows: int | None = None) -> Result:
    return Processor(image, crop_rows).run(proc)


def describe(proc: Processing) -> list[str]:
    """One line per active step, as written in reports."""
    out = []
    for s in proc.active():
        op = OPS.get(s.op)
        if op is None:
            out.append(s.op)
            continue
        vals = op.resolve(s.params)
        parts = []
        for p in op.params:
            if p.hidden:
                continue
            v = vals[p.name]
            if p.kind == "choice":
                v = dict(p.choices).get(v, v)
            elif p.kind == "bool":
                v = "是" if v else "否"
            parts.append(f"{p.label} {v:g}" if isinstance(v, float) else f"{p.label} {v}")
        role = {"display": "仅显示", "prep": "分割前处理"}.get(op.role, "校正")
        out.append(f"{op.label}（{role}）：" + "，".join(parts))
    if proc.saturation.enabled:
        out.append("饱和区标记：开" + (f"，阈值 {proc.saturation.high:g}" if proc.saturation.high is not None else "（自动）"))
    return out


# -- multi-frame averaging -----------------------------------------------------------------------


def average_frames(frames: list[np.ndarray], *, align: bool = True, upsample: int = 100) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Mean of several frames of the same place, each moved onto the first (sub-pixel
    phase correlation, then again against the first pass's mean). Returns the mean and
    each frame's (dy, dx) correction."""
    from scipy import ndimage as ndi
    from skimage.registration import phase_cross_correlation

    if len(frames) < 2:
        raise ValueError("averaging needs at least two frames")
    arrs = [np.asarray(f, np.float64) for f in frames]
    if any(a.shape != arrs[0].shape for a in arrs):
        raise ValueError("the frames differ in size")
    if not align:
        return np.mean(arrs, 0), [(0.0, 0.0)] * len(arrs)
    ref = arrs[0]
    for _ in range(2):
        shifts = [tuple(float(v) for v in phase_cross_correlation(ref, a, upsample_factor=upsample, normalization=None)[0]) for a in arrs]
        moved = [ndi.shift(a, s, order=3, mode="nearest") for a, s in zip(arrs, shifts)]
        ref = np.mean(moved, 0)
    return ref, shifts  # type: ignore[return-value]


def write_derived(path: str | Path, image: np.ndarray, cal: Any, provenance: dict[str, Any]) -> Path:
    """Write a processed or averaged image (float32 TIFF) and record its calibration (taken
    over from the source image) under the new file's SHA-256, so Vexel opens it calibrated."""
    import tifffile

    from vexel.packs.sem import calibrate as C

    path = Path(path)
    desc = {"vexel": {**provenance, "pixel_size": getattr(cal, "pixel_size", None)}}
    tifffile.imwrite(path, np.asarray(image, np.float32), description=json.dumps(desc), metadata=None)
    if cal is not None and cal.ok:
        new = C.Calibration.from_dict(cal.to_dict())
        new.file, new.sha256, new.image_shape = path.name, C.file_sha256(path), tuple(image.shape)
        new.texts = []
        new.warnings = [*cal.warnings, f"标定沿用 {provenance.get('source', '源图')}（{provenance.get('operation', '处理')}后的图）"]
        if not new.crop_rows or new.crop_rows >= image.shape[0]:
            new.crop_rows, new.crop_source = None, "none"
        C.save(new)
    return path


def average_files(paths: list[str | Path], out: str | Path, *, align: bool = True, use_ocr: bool = True) -> dict[str, Any]:
    """Average image files of the same place: the micrographs are aligned and averaged, the
    first file's data bar is kept under the result, and the first file's calibration is
    recorded for the new file."""
    from vexel.packs.sem import calibrate as C

    paths = [Path(p) for p in paths]
    cal = C.for_file(paths[0], use_ocr=use_ocr)
    imgs = [C.load_image(p) for p in paths]
    if any(i.shape != imgs[0].shape for i in imgs):
        raise ValueError("the frames differ in size")
    crop = cal.crop_rows if cal.crop_rows and cal.crop_rows < imgs[0].shape[0] else None
    micro = [i[:crop] if crop else i for i in imgs]
    mean, shifts = average_frames(micro, align=align)
    full = np.vstack([mean, np.asarray(imgs[0][crop:], np.float64)]) if crop else mean
    sigma_one = noise_sigma(np.asarray(micro[0], np.float64))
    sigma_mean = noise_sigma(mean)
    prov = {"operation": "多帧平均", "source": paths[0].name, "frames": [p.name for p in paths],
            "sha256": [C.file_sha256(p) for p in paths], "shifts": [list(s) for s in shifts]}  # fmt: skip
    write_derived(out, full, cal, prov)
    return {"output": str(out), "frames": len(paths), "shifts": shifts, "noise_single": sigma_one, "noise_mean": sigma_mean,
            "calibration": cal.describe() if cal.ok else None}  # fmt: skip


__all__ = [
    "OPS", "Op", "Param", "Processing", "Processor", "Result", "Saturation", "Step", "align_rows", "apply", "assess_low_contrast",
    "average_files", "average_frames", "background", "contrast", "denoise", "describe", "destripe", "line_level", "local_contrast",
    "multiscale_fusion", "noise_sigma", "parse_step", "row_shifts", "saturation_mask", "sharpen", "shift_rows", "step", "write_derived",
]  # fmt: skip
