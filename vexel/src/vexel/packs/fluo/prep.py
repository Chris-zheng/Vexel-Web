"""Corrections before measuring fluorescence, in this order:

1. camera offset (or a dark image) is subtracted;
2. flat field: uneven illumination is divided out (a measured flat image, or one estimated
   from a set of images of the same channel);
2b. denoising and deconvolution (``Prep.apply``'s ``restore``, see ``fluo.restore``): on the
   whole z-stack before it is projected; for segmentation only unless asked otherwise;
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

from vexel.ops.prep.background import background_surface, background_under
from vexel.ops.prep.flatfield import apply_flatfield, estimate_flatfield, estimate_offset, subtract_offset
from vexel.ops.prep.noise import noise_sigma

# 1. camera offset and 2. flat field: ``subtract_offset``, ``estimate_offset``, ``estimate_flatfield``
# and ``apply_flatfield`` are the shared ones (``vexel.ops.prep.flatfield``), imported above.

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


background = background_under  # rolling ball / top-hat / Gaussian, shared (``vexel.ops.prep.background``)
# ``background_surface`` (the level interpolated through the pixels between cells) is shared too.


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
        noise = noise_sigma(ch, axis=-1, max_samples=4_000_000)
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

    def _offsets(self, channels: np.ndarray, work: np.ndarray) -> np.ndarray | None:
        """The offsets to subtract from ``work`` (``channels`` or a ``(C, Z, Y, X)`` stack), logged.
        Automatic offsets of a stack come from its planes (every eighth or so, as ``run_3d``)."""
        if self.offset_auto:
            if work.ndim == 4:
                step = max(1, work.shape[1] // 8)
                offs = np.array([estimate_offset(ch[::step]) for ch in work])
                self.log.append("offset (from the z-stack) " + ", ".join(f"{o:.0f}" for o in offs))
            else:
                offs = np.array([estimate_offset(ch) for ch in channels])
                self.log.append("offset " + ", ".join(f"{o:.0f}" for o in offs))
        elif self.offset is not None:
            offs = np.asarray(self.offset, np.float32)
            self.log.append(f"offset {self.offset}")
        else:
            return None
        if offs.ndim == 1 and work.ndim == 4:
            offs = offs.reshape(-1, 1, 1, 1)
        return offs

    def apply(self, channels: np.ndarray, *, measurement: bool = False, stack: np.ndarray | None = None,
              restore: Any = None, project: Any = None) -> np.ndarray:  # fmt: skip
        """The corrected channels. ``measurement=True`` gives the version intensities and
        colocalisation are measured on: no values clipped at 0 and no rolling-ball background
        (``measure`` subtracts the background level between cells instead), so the noise of the
        background stays symmetric, which Costes' thresholds and CTCF need. The default gives
        the version segmentation and display use.

        ``restore(data, log)``: denoising / deconvolution, applied after the offset and the flat
        field and before everything else; with a ``stack`` ``(C, Z, Y, X)`` it runs on the whole
        stack (offset and flat applied plane by plane; the automatic offset is then estimated from
        the stack's planes, since a maximum projection's darkest pixels lie above the camera
        offset) and ``project(stack)`` makes the ``(C, Y, X)`` the later steps use."""
        c = np.asarray(channels, np.float32)
        clip = not measurement
        self.log = []
        work = c if restore is None or stack is None else np.asarray(stack, np.float32)
        offs = self._offsets(c, work)
        if offs is not None:
            work = subtract_offset(work, offs, clip=clip)
        if self.flat:
            work = work.copy()
            for i, f in self.flat.items():
                work[i] = apply_flatfield(work[i], f, clip=clip)
            self.log.append(f"flat field: channels {sorted(self.flat)}")
        if restore is not None:
            work = restore(work, self.log)
            if work.ndim == 4:
                work = np.ascontiguousarray(project(work), dtype=np.float32)
        c = work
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

    def apply_both(self, channels: np.ndarray, *, stack: np.ndarray | None = None, restore: Any = None,
                   project: Any = None, restore_measurement: bool = False) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Return ``(seg_channels, meas_channels)`` while running ``restore`` at most once.

        When ``restore`` is present and ``restore_measurement`` is True, offset and flat-field are
        applied unclipped, ``restore`` and ``project`` run once, and the pipeline then branches
        into the segmentation version (clipped + background subtracted) and the linear measurement
        version (unclipped, no rolling-ball background)."""
        if restore is None or not restore_measurement:
            seg_c = self.apply(channels, measurement=False, stack=stack, restore=restore, project=project)
            seg_log = list(self.log)
            meas_c = self.apply(channels, measurement=True)
            self.log = seg_log
            return seg_c, meas_c

        c = np.asarray(channels, np.float32)
        self.log = []
        work = c if stack is None else np.asarray(stack, np.float32)
        offs = self._offsets(c, work)
        if offs is not None:
            work = subtract_offset(work, offs, clip=False)
        if self.flat:
            work = work.copy()
            for i, f in self.flat.items():
                work[i] = apply_flatfield(work[i], f, clip=False)
            self.log.append(f"flat field: channels {sorted(self.flat)}")
        work = restore(work, self.log)
        if work.ndim == 4:
            work = np.ascontiguousarray(project(work), dtype=np.float32)
        seg_c = np.maximum(work, 0.0)
        meas_c = work.copy()
        if self.mixing is not None:
            seg_c = unmix(seg_c, self.mixing, clip=True)
            meas_c = unmix(meas_c, self.mixing, clip=False)
            self.log.append("bleed-through removed (linear unmixing)")
        if self.shifts:
            seg_c = apply_shifts(seg_c, self.shifts)
            meas_c = apply_shifts(meas_c, self.shifts)
            self.log.append("channel shifts " + ", ".join(f"{i}: {dy:+.1f},{dx:+.1f}" for i, (dy, dx) in self.shifts.items()))
        elif self.register_to is not None:
            seg_c, sh = register_channels(seg_c, self.register_to)
            applied_shifts = {s.channel: (s.dy, s.dx) for s in sh if s.applied}
            if applied_shifts:
                meas_c = apply_shifts(meas_c, applied_shifts)
            self.log.append("registration " + ", ".join(f"{s.channel}: {s.dy:+.1f},{s.dx:+.1f}{'' if s.applied else ' (not applied)'}" for s in sh))
        if self.background_radius:
            seg_c = subtract_background(seg_c, self.background_radius, self.background_method)
            self.log.append(f"background {self.background_method} r={self.background_radius:g}")
        return seg_c, meas_c

    def to_dict(self) -> dict[str, Any]:
        return {"offset": self.offset, "offset_auto": self.offset_auto, "flat_channels": sorted(self.flat),
                "mixing": None if self.mixing is None else np.asarray(self.mixing).round(5).tolist(),
                "register_to": self.register_to, "shifts": {str(k): list(v) for k, v in self.shifts.items()},
                "background_radius": self.background_radius, "background_method": self.background_method}  # fmt: skip


__all__ = [
    "ChannelQC", "ControlFit", "Prep", "Shift", "apply_flatfield", "apply_shifts", "background", "background_surface", "bleedthrough_from_control", "channel_qc",
    "estimate_flatfield", "estimate_offset", "mixing_from_controls", "mixing_matrix", "register_channels", "subtract_background", "subtract_offset", "unmix",
]  # fmt: skip
