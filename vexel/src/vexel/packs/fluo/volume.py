"""Looking at a fluorescence z-stack: orthogonal views and projections turned about the vertical
axis (as Fiji's 3D Project), on the CPU, so it also works without a graphics card.

``prepare`` shrinks the stack to at most ``max_side`` a side and makes it isotropic (the z step
stretched to the pixel size); ``rotated_projection`` then gives the maximum (or mean) along the
line of sight for any angle, in a frame that stays the same size while turning; a stereo pair is
two angles a few degrees apart. All of it is for looking; a 3D analysis's objects can be coloured
in (``labels_on_grid``, ``paint_labels``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Volume:
    data: np.ndarray  # (C, Z, Y, X) float32, isotropic voxels
    scale: float  # original pixels per voxel (x, y)
    z_ratio: float  # z step / pixel size of the original (1.0 when unknown)
    z_known: bool


def z_ratio(pixel_size: float | None, z_step: float | None) -> tuple[float, bool]:
    """How many pixels one z step is (1 and False when either is unknown)."""
    if pixel_size and z_step and pixel_size > 0 and z_step > 0:
        return float(z_step / pixel_size), True
    return 1.0, False


def prepare(stack: np.ndarray, pixel_size: float | None = None, z_step: float | None = None, max_side: int = 192) -> Volume:
    """The stack, binned in x and y and resampled in z so that voxels are cubes, at most
    ``max_side`` voxels a side (memory and speed: C × max_side³ float32)."""
    from scipy import ndimage as ndi

    st = np.asarray(stack)
    c, nz, ny, nx = st.shape
    ratio, known = z_ratio(pixel_size, z_step)
    depth = nz * ratio  # in original pixels
    k = max(1.0, max(ny, nx, depth) / max_side)
    out_xy = (max(1, int(round(ny / k))), max(1, int(round(nx / k))))
    out_z = max(1, int(round(depth / k)))
    vol = np.empty((c, out_z, *out_xy), np.float32)
    b = int(k) if k >= 2 else 1  # whole pixels averaged into one (no aliasing), a few planes at a time
    by, bx = max(1, ny // b), max(1, nx // b)
    step = max(1, (64 * 1024**2) // max(1, ny * nx * st.dtype.itemsize))
    for i in range(c):
        v = np.empty((nz, by, bx), np.float32)
        for z0 in range(0, nz, step):
            part = st[i, z0 : z0 + step]
            if b > 1:
                part = part[:, : by * b, : bx * b].reshape(part.shape[0], by, b, bx, b).mean(axis=(2, 4), dtype=np.float32)
            v[z0 : z0 + step] = part
        if (by, bx) != out_xy:  # then fit x and y (and z below) on the small array
            v = ndi.zoom(v, (1, out_xy[0] / by, out_xy[1] / bx), order=1)
        vol[i] = ndi.zoom(v, (out_z / nz, 1, 1), order=1) if out_z != nz else v
    return Volume(vol, k, ratio, known)


def orthogonal(stack: np.ndarray, z: int, y: int, x: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(xy, xz, yz)`` per channel: the plane at ``z`` (C, Y, X), the slice through row ``y``
    (C, Z, X) and through column ``x``, laid on its side (C, Y, Z)."""
    st = np.asarray(stack)
    z, y, x = (int(np.clip(v, 0, n - 1)) for v, n in zip((z, y, x), st.shape[1:]))
    xy = st[:, z].astype(np.float32)
    xz = st[:, :, y, :].astype(np.float32)
    yz = np.transpose(st[:, :, :, x], (0, 2, 1)).astype(np.float32)
    return xy, xz, yz


def mosaic(xy: np.ndarray, xz: np.ndarray, yz: np.ndarray, ratio: float = 1.0, gap: int = 4) -> tuple[np.ndarray, int, int]:
    """The three views in one picture, as in Fiji's Orthogonal Views: XY top left, XZ under it,
    YZ to its right; z stretched by ``ratio`` (pixels per z step). Returns the (C, H, W) picture
    and the XZ and YZ thickness in picture pixels. The gaps are NaN (drawn black)."""
    from scipy import ndimage as ndi

    c, ny, nx = xy.shape
    nz = xz.shape[1]
    t = max(1, int(round(nz * ratio)))
    xz_s = ndi.zoom(xz, (1, t / nz, 1), order=0) if t != nz else xz
    yz_s = ndi.zoom(yz, (1, 1, t / nz), order=0) if t != nz else yz
    out = np.full((c, ny + gap + t, nx + gap + t), np.nan, np.float32)
    out[:, :ny, :nx] = xy
    out[:, ny + gap :, :nx] = xz_s
    out[:, :ny, nx + gap :] = yz_s
    return out, t, t


def rotated_projection(vol: Volume | np.ndarray, angle: float, how: str = "max") -> np.ndarray:
    """``(C, Y, W)``: the volume turned by ``angle`` degrees about the vertical (y) axis and
    projected along the line of sight (maximum or mean). ``W`` is the same for every angle (the
    diagonal of the x-z square), so the picture does not jump while turning; empty columns are 0."""
    data = vol.data if isinstance(vol, Volume) else np.asarray(vol, np.float32)
    c, nz, ny, nx = data.shape
    a = math.radians(angle)
    zz, xx = np.mgrid[:nz, :nx].astype(np.float64)
    u = (xx - (nx - 1) / 2) * math.cos(a) + (zz - (nz - 1) / 2) * math.sin(a)
    half = int(math.ceil(0.5 * math.hypot(nx, nz)))
    bins = np.clip(np.round(u).astype(np.int64) + half, 0, 2 * half).ravel()
    order = np.argsort(bins, kind="stable")
    sb = bins[order]
    starts = np.flatnonzero(np.r_[True, sb[1:] != sb[:-1]])
    flat = np.transpose(data, (0, 2, 1, 3)).reshape(c, ny, nz * nx)[..., order]
    out = np.zeros((c, ny, 2 * half + 1), np.float32)
    if how == "mean":
        counts = np.diff(np.r_[starts, sb.size])
        out[..., sb[starts]] = np.add.reduceat(flat, starts, axis=2) / counts
    else:
        out[..., sb[starts]] = np.maximum.reduceat(flat, starts, axis=2)
    return out


def stereo_projections(vol: Volume, angle: float, separation: float = 6.0, how: str = "max") -> tuple[np.ndarray, np.ndarray]:
    """Left and right eye: the projection ``separation`` degrees apart, centred on ``angle``."""
    return rotated_projection(vol, angle - separation / 2, how), rotated_projection(vol, angle + separation / 2, how)


def anaglyph(left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
    """Red-cyan picture from two RGB (or grey) views: red from the left, green and blue from the
    right. The channel colours are lost (grey first): the glasses need the red and cyan."""

    def grey(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, np.float32)
        return a if a.ndim == 2 else a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)

    lt, rt = grey(left_rgb), grey(right_rgb)
    top = max(float(lt.max()), float(rt.max()), 1e-6)  # bright enough to see through the filters
    lt, rt = (np.clip(x / top * 255, 0, 255).astype(np.uint8) for x in (lt, rt))
    return np.stack([lt, rt, rt], -1)


def labels_on_grid(labels: np.ndarray, vol: Volume) -> np.ndarray:
    """Labels ``(Z, Y, X)`` of the original stack on the voxels of ``vol`` (nearest voxel), for
    colouring the objects in the turned projection."""
    lab = np.asarray(labels)
    out_z, out_y, out_x = vol.data.shape[1:]
    idx = [np.clip(((np.arange(n_out) + 0.5) * n_in / n_out).astype(int), 0, n_in - 1)
           for n_out, n_in in zip((out_z, out_y, out_x), lab.shape)]  # fmt: skip
    return lab[np.ix_(*idx)].astype(np.float32)


def paint_labels(rgb: np.ndarray, ids: np.ndarray, palette: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """``rgb`` (H, W, 3) uint8 with each object of ``ids`` (H, W; 0 none) tinted in its palette
    colour and outlined."""
    k = np.asarray(ids).astype(np.int64)
    on = k > 0
    if not on.any():
        return rgb
    col = np.asarray(palette, np.float32)[(k - 1) % len(palette)]
    out = rgb.astype(np.float32)
    edge = on & ((k != np.roll(k, 1, 0)) | (k != np.roll(k, -1, 0)) | (k != np.roll(k, 1, 1)) | (k != np.roll(k, -1, 1)))
    a = np.where(edge, 0.9, np.where(on, alpha, 0.0))[..., None]
    return np.clip(out * (1 - a) + col * a, 0, 255).astype(np.uint8)


__all__ = ["Volume", "anaglyph", "labels_on_grid", "paint_labels", "mosaic", "orthogonal", "prepare", "rotated_projection", "stereo_projections", "z_ratio"]
