"""Corrections before measuring fluorescence, in this order:

1. camera offset (or a dark image) is subtracted;
2. flat field: uneven illumination is divided out (a measured flat image, or one estimated
   from a set of images of the same channel);
3. bleed-through: part of one dye's light reaching another channel is removed, from
   coefficients measured on single-stained controls (or typed in); with as many channels as
   dyes this is linear unmixing;
4. channel registration: the shift between channels (chromatic offset) is measured by phase
   correlation against a reference channel and undone;
5. background: what is left between cells (rolling ball, top-hat or a smooth surface) is
   subtracted.

Segmentation and measurement always use the corrected channels. ``saturation`` reports per
channel how many pixels sit at the camera's maximum; saturated cells are flagged by
``measure``.

The flat-field estimate from several images is a simple retrospective one (the median
background over the images, cells removed, smoothed), not BaSiC's low-rank decomposition; for quantitative work a
measured flat (a uniform fluorescent slide) is better and is used when given.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage as ndi

# -- 1. camera offset --------------------------------------------------------------------------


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


# -- 2. flat field -------------------------------------------------------------------------------


def estimate_flatfield(images: list[np.ndarray], *, smooth: float = 0.05) -> np.ndarray:
    """A flat field (mean 1) from several images of one channel taken with the same optics.

    In each image the cells are removed first (pixels more than 4 noise levels above the
    image's background, grown by 3 pixels), the rest is divided by its median; the per-pixel
    median of what remains over the images, filled in where every image had a cell and smoothed
    with a Gaussian of ``smooth`` times the image size, is the flat. Needs at least 3 images;
    10 or more is better (cells must sit at different places in different images)."""
    if len(images) < 3:
        raise ValueError("a flat field needs at least 3 images of the same channel")
    layers = []
    for im in images:
        a = np.asarray(im, np.float32)
        d = np.diff(a, axis=1)
        noise = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2)
        lo = float(np.percentile(a, 30))
        fg = ndi.binary_dilation(a > lo + 4 * max(noise, 1e-6) + 0.5 * lo, iterations=3)
        bg = a[~fg]
        if bg.size < 0.05 * a.size:
            continue  # almost all foreground: no background to learn from
        layers.append(np.where(fg, np.nan, a / max(float(np.median(bg)), 1e-6)))
    if len(layers) < 3:
        raise ValueError("too few images with enough background for a flat field")
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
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


# -- 3. bleed-through and unmixing ---------------------------------------------------------------


def bleedthrough_from_control(control: np.ndarray, dye_channel: int, *, background: np.ndarray | None = None,
                              min_signal: float | None = None) -> np.ndarray:  # fmt: skip
    """The coefficients of one dye, from an image of a sample stained with that dye only:
    ``k[i]`` = signal in channel ``i`` per unit of signal in ``dye_channel`` (``k[dye_channel]`` = 1).

    ``control`` is ``(C, Y, X)`` after offset and background subtraction (or pass ``background``
    per channel). Only pixels where the dye is clearly present (above ``min_signal``, default
    the 90th percentile of its channel) are used; the slope is fitted through the origin."""
    c = np.asarray(control, np.float32)
    if background is not None:
        c = c - np.asarray(background, np.float32).reshape(-1, 1, 1)
    d = c[dye_channel]
    thr = float(np.percentile(d, 90)) if min_signal is None else float(min_signal)
    m = d > thr
    if m.sum() < 50:
        raise ValueError("too few pixels with the dye in the control image")
    x = d[m].astype(np.float64)
    k = np.array([float(np.dot(c[i][m], x) / np.dot(x, x)) for i in range(c.shape[0])])
    k[dye_channel] = 1.0
    return np.clip(k, 0.0, None)


def mixing_matrix(coefficients: dict[int, np.ndarray] | list[np.ndarray], n_channels: int) -> np.ndarray:
    """The mixing matrix ``M`` (channels x dyes; observed = M @ true) from per-dye coefficients
    ``{dye_channel: k}``. A channel without a dye of its own keeps its identity column."""
    items = dict(coefficients) if isinstance(coefficients, dict) else {int(np.argmax(k)): k for k in coefficients}
    m = np.eye(n_channels, dtype=np.float64)
    for j, k in items.items():
        m[:, j] = np.asarray(k, np.float64)[:n_channels]
        m[j, j] = 1.0
    return m


@dataclass
class ControlFit:
    """What one single-stain control gave: the dye's channel, its coefficient in every channel
    (``coefficients[dye]`` = 1), how many pixels were used and, for each channel the dye reaches
    (coefficient ≥ 2 %), how consistent the coefficient is: fitted separately on the moderately
    bright and the brightest dye pixels, the relative difference of the two (0 = the same; above
    about 0.25 the control is probably not clean: another dye, autofluorescence, saturation).
    None for the other channels."""

    dye: int
    coefficients: list[float]
    pixels: int
    spread: list[float | None]

    def to_dict(self) -> dict[str, Any]:
        return {"dye": self.dye, "coefficients": [round(v, 5) for v in self.coefficients], "pixels": self.pixels,
                "spread": [None if v is None else round(v, 4) for v in self.spread]}  # fmt: skip

    def worst_spread(self) -> float | None:
        vals = [v for v in self.spread if v is not None]
        return max(vals) if vals else None


def mixing_from_controls(controls: dict[int, np.ndarray], n_channels: int | None = None, *,
                         offset: float | list[float] | None = None, background_radius: float = 40.0
                         ) -> tuple[np.ndarray, list[ControlFit]]:  # fmt: skip
    """The mixing matrix from single-stain controls ``{dye channel: image (C, Y, X)}``: each image
    shows cells stained with that dye only, taken with the same settings as the samples.

    Per control: the camera offset is taken off (estimated per channel when ``offset`` is None),
    then the background (rolling ball, ``background_radius`` pixels), then the bleed-through is
    fitted (``bleedthrough_from_control``). Channels without a control keep their identity
    column. Raises ``ValueError`` with a plain message when a control does not fit."""
    if not controls:
        raise ValueError("no single-stain control given")
    n = int(n_channels or next(iter(controls.values())).shape[0])
    ks: dict[int, np.ndarray] = {}
    fits: list[ControlFit] = []
    for dye, raw in sorted(controls.items()):
        c = np.asarray(raw, np.float32)
        if c.ndim != 3 or c.shape[0] != n:
            raise ValueError(f"the control for channel {dye + 1} has {c.shape[0] if c.ndim == 3 else 1} channels, the image has {n}")
        if not 0 <= dye < n:
            raise ValueError(f"channel {dye + 1} does not exist")
        off = [estimate_offset(ch) for ch in c] if offset is None else offset
        c = subtract_background(subtract_offset(c, np.asarray(off, np.float32) if np.ndim(off) else float(off)), background_radius)
        k = bleedthrough_from_control(c, dye)
        d = c[dye]
        m = d > float(np.percentile(d, 90))
        hi = d > float(np.percentile(d, 97))
        mid = m & ~hi
        spread: list[float | None] = []
        for i in range(n):
            if i == dye or k[i] < 0.02 or mid.sum() < 20 or hi.sum() < 20:
                spread.append(None)
                continue
            k_mid = float(np.dot(c[i][mid], d[mid]) / np.dot(d[mid], d[mid]))
            k_hi = float(np.dot(c[i][hi], d[hi]) / np.dot(d[hi], d[hi]))
            spread.append(abs(k_hi - k_mid) / max(float(k[i]), 1e-9))
        ks[dye] = k
        fits.append(ControlFit(dye, [float(v) for v in k], int(m.sum()), spread))
    return mixing_matrix(ks, n), fits


def unmix(channels: np.ndarray, mixing: np.ndarray, *, clip: bool = True) -> np.ndarray:
    """Remove bleed-through: solve ``observed = M @ true`` for every pixel (least squares when
    there are more channels than dyes)."""
    c = np.asarray(channels, np.float32)
    m = np.asarray(mixing, np.float64)
    if m.shape[0] != c.shape[0]:
        raise ValueError(f"mixing matrix has {m.shape[0]} rows for {c.shape[0]} channels")
    inv = np.linalg.pinv(m)
    flat = c.reshape(c.shape[0], -1).astype(np.float64)
    out = (inv @ flat).reshape((m.shape[1],) + c.shape[1:]).astype(np.float32)
    return np.maximum(out, 0.0) if clip else out


# -- 4. registration -----------------------------------------------------------------------------


@dataclass
class Shift:
    channel: int
    dy: float
    dx: float
    error: float  # phase-correlation error (0 good, 1 none)
    applied: bool


def register_channels(channels: np.ndarray, reference: int = 0, *, max_shift: float = 10.0,
                      channels_to_move: list[int] | None = None) -> tuple[np.ndarray, list[Shift]]:  # fmt: skip
    """Measure each channel's shift against ``reference`` (phase correlation, 1/10 pixel) and undo
    it. A shift larger than ``max_shift`` pixels, or with no clear correlation, is not applied
    (channels showing different structures do not correlate; use beads to measure the offset
    and pass it to :func:`apply_shifts`)."""
    from skimage.registration import phase_cross_correlation

    c = np.asarray(channels, np.float32)
    out = c.copy()
    shifts: list[Shift] = []
    ref = c[reference]
    for i in channels_to_move if channels_to_move is not None else range(c.shape[0]):
        if i == reference:
            continue
        (dy, dx), err, _ = phase_cross_correlation(ref, c[i], upsample_factor=10, normalization=None)
        ok = abs(dy) <= max_shift and abs(dx) <= max_shift and err < 0.9
        if ok:
            out[i] = ndi.shift(c[i], (dy, dx), order=1, mode="nearest")
        shifts.append(Shift(i, float(dy), float(dx), float(err), bool(ok)))
    return out, shifts


def apply_shifts(channels: np.ndarray, shifts: dict[int, tuple[float, float]]) -> np.ndarray:
    """Move channels by known ``{channel: (dy, dx)}`` (e.g. measured on multicolour beads)."""
    out = np.asarray(channels, np.float32).copy()
    for i, (dy, dx) in shifts.items():
        out[i] = ndi.shift(out[i], (dy, dx), order=1, mode="nearest")
    return out


# -- 5. background -------------------------------------------------------------------------------


def background(channel: np.ndarray, radius: float = 50.0, method: str = "rolling_ball") -> np.ndarray:
    """The background under the cells, ``radius`` in pixels (larger than the largest cell):

    - ``rolling_ball``: the surface a ball of that radius rolled under the image touches;
    - ``tophat``: grey opening with a disk (removes everything smaller than the disk);
    - ``gaussian``: a heavily smoothed image of the darker pixels (smooth gradients only).

    Large radii are computed on a reduced image and enlarged again (speed)."""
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
    cells (``outside``): a normalised Gaussian average of width ``sigma``. Unlike the rolling ball
    it follows the middle of the background noise, not its lower edge, so the background left
    after subtracting it averages 0 with symmetric noise (what intensity and colocalisation
    measurements need)."""
    a = np.asarray(channel, np.float32)
    m = np.asarray(outside, np.float32)
    if m.sum() < 50:
        return np.full(a.shape, float(np.percentile(a, 5)), np.float32)
    num = ndi.gaussian_filter(a * m, sigma)
    den = ndi.gaussian_filter(m, sigma)
    far = den < 1e-3  # far from any background pixel: the overall background level
    out = np.where(far, float(np.median(a[m > 0])), num / np.maximum(den, 1e-3))
    return out.astype(np.float32)


def subtract_background(channels: np.ndarray, radius: float = 50.0, method: str = "rolling_ball",
                        which: list[int] | None = None) -> np.ndarray:  # fmt: skip
    c = np.asarray(channels, np.float32).copy()
    for i in which if which is not None else range(c.shape[0]):
        c[i] = c[i] - background(c[i], radius, method)
    return c


# -- QC ------------------------------------------------------------------------------------------


@dataclass
class ChannelQC:
    channel: int
    saturated_fraction: float  # of all pixels
    noise: float  # robust pixel noise sigma
    signal: float  # 99th percentile minus median
    snr: float

    @property
    def saturated(self) -> bool:
        return self.saturated_fraction > 1e-3


def channel_qc(channels: np.ndarray, saturation: float | None) -> list[ChannelQC]:
    """Per channel: pixels/voxels at the camera maximum, noise, signal and their ratio.
    Supports both 2-D ``(C, Y, X)`` and 3-D ``(C, Z, Y, X)`` channel arrays."""
    out = []
    for i, ch in enumerate(np.asarray(channels, np.float32)):
        sat = float(np.mean(ch >= saturation)) if saturation else 0.0
        d = np.diff(ch, axis=-1).ravel()
        if d.size > 4_000_000:
            d = d[:: d.size // 4_000_000 + 1]
        noise = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2) if d.size else 0.0
        flat = ch.ravel()
        if flat.size > 4_000_000:
            flat = flat[:: flat.size // 4_000_000 + 1]
        sig = float(np.percentile(flat, 99) - np.median(flat)) if flat.size else 0.0
        out.append(ChannelQC(i, sat, noise, sig, sig / max(noise, 1e-6)))
    return out


# -- the chain -----------------------------------------------------------------------------------


@dataclass
class Prep:
    """The corrections applied to an image, in the fixed order of the module docstring.
    Every field is optional; an empty Prep changes nothing."""

    offset: float | list[float] | None = None  # None: none; "auto" is spelled offset_auto
    offset_auto: bool = False
    flat: dict[int, np.ndarray] = field(default_factory=dict)  # channel -> flat image
    mixing: np.ndarray | None = None  # bleed-through mixing matrix (channels x channels)
    register_to: int | None = None  # reference channel for registration
    shifts: dict[int, tuple[float, float]] = field(default_factory=dict)  # known shifts (override measuring)
    background_radius: float | None = None
    background_method: str = "rolling_ball"
    log: list[str] = field(default_factory=list)  # filled by apply(): what was done

    def apply(self, channels: np.ndarray, *, measurement: bool = False) -> np.ndarray:
        """The corrected channels. ``measurement=True`` gives the version intensities and
        colocalisation are measured on: no values clipped at 0 and no rolling-ball background
        (``measure`` subtracts the background level between cells instead), so the noise of the
        background stays symmetric, which Costes' thresholds and CTCF need. The default gives
        the version segmentation and display use."""
        c = np.asarray(channels, np.float32)
        clip = not measurement
        self.log = []
        if self.offset_auto:
            offs = [estimate_offset(ch) for ch in c]
            c = subtract_offset(c, np.array(offs), clip=clip)
            self.log.append("offset " + ", ".join(f"{o:.0f}" for o in offs))
        elif self.offset is not None:
            c = subtract_offset(c, np.asarray(self.offset, np.float32), clip=clip)
            self.log.append(f"offset {self.offset}")
        if self.flat:
            c = c.copy()
            for i, f in self.flat.items():
                c[i] = apply_flatfield(c[i], f, clip=clip)
            self.log.append(f"flat field: channels {sorted(self.flat)}")
        if self.mixing is not None:
            c = unmix(c, self.mixing, clip=clip)
            self.log.append("bleed-through removed (linear unmixing)")
        if self.shifts:
            c = apply_shifts(c, self.shifts)
            self.log.append("channel shifts " + ", ".join(f"{i}: {dy:+.1f},{dx:+.1f}" for i, (dy, dx) in self.shifts.items()))
        elif self.register_to is not None:
            c, sh = register_channels(c, self.register_to)
            self.log.append("registration " + ", ".join(f"{s.channel}: {s.dy:+.1f},{s.dx:+.1f}{'' if s.applied else ' (not applied)'}" for s in sh))
        if self.background_radius and not measurement:
            c = subtract_background(c, self.background_radius, self.background_method)
            self.log.append(f"background {self.background_method} r={self.background_radius:g}")
        return c

    def to_dict(self) -> dict[str, Any]:
        return {"offset": self.offset, "offset_auto": self.offset_auto, "flat_channels": sorted(self.flat),
                "mixing": None if self.mixing is None else np.asarray(self.mixing).round(5).tolist(),
                "register_to": self.register_to, "shifts": {str(k): list(v) for k, v in self.shifts.items()},
                "background_radius": self.background_radius, "background_method": self.background_method}  # fmt: skip


__all__ = [
    "ChannelQC", "ControlFit", "Prep", "Shift", "apply_flatfield", "apply_shifts", "background", "background_surface", "bleedthrough_from_control", "channel_qc",
    "estimate_flatfield", "estimate_offset", "mixing_from_controls", "mixing_matrix", "register_channels", "subtract_background", "subtract_offset", "unmix",
]  # fmt: skip
