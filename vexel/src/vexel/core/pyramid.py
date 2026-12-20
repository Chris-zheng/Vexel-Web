"""Multi-resolution OME-NGFF (OME-Zarr) pyramid builder for >100 MP 2D & large 3D images (M1.2)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import zarr


def _downsample_2x(arr: da.Array, axes: str) -> da.Array:
    """2x block-mean downsampling along Y and X (preserving C/T/Z axes and float/uint precision)."""
    factors = {i: (2 if ax in ("Y", "X") and arr.shape[i] >= 2 else 1) for i, ax in enumerate(axes)}
    slices = tuple(slice(0, (arr.shape[i] // factors[i]) * factors[i]) for i in range(arr.ndim))
    trimmed = arr[slices]
    coarsened = da.coarsen(np.mean, trimmed, factors, trim_excess=True)
    if np.issubdtype(arr.dtype, np.integer):
        return da.round(coarsened).astype(arr.dtype)
    return coarsened.astype(arr.dtype)


def build_pyramid(
    data: np.ndarray | da.Array,
    out_path: str | Path,
    *,
    axes: str = "YX",
    levels: int | None = None,
    min_side: int = 256,
    chunk_size: int = 512,
    spacing: dict[str, float] | None = None,
    space_unit: str = "px",
    channel_names: list[str] | None = None,
) -> Path:
    """Write an OME-NGFF v0.4 multi-resolution ``.ome.zarr`` pyramid with chunked lazy storage."""
    out = Path(out_path)
    ax = axes.upper()
    if len(ax) != data.ndim:
        raise ValueError(f"axes {ax!r} does not match array ndim {data.ndim}")
    if isinstance(data, da.Array):
        base = data
    else:
        chunks = tuple(min(int(s), chunk_size) if a in ("Y", "X") else 1 for s, a in zip(data.shape, ax))
        base = da.from_array(np.asarray(data), chunks=chunks)

    y_idx, x_idx = ax.index("Y"), ax.index("X")
    if levels is None:
        max_side = max(base.shape[y_idx], base.shape[x_idx])
        levels = max(1, int(math.floor(math.log2(max(max_side / min_side, 1.0)))) + 1)

    root = zarr.open_group(str(out), mode="w")
    sp = spacing or {}
    datasets_meta: list[dict[str, Any]] = []
    cur = base
    for lvl in range(levels):
        chunks = tuple(min(int(s), chunk_size) if a in ("Y", "X") else 1 for s, a in zip(cur.shape, ax))
        cur_rechunked = cur.rechunk(chunks)
        arr_store = root.create_array(
            name=str(lvl),
            shape=cur_rechunked.shape,
            chunks=chunks,
            dtype=cur_rechunked.dtype,
            overwrite=True,
        )
        da.store(cur_rechunked, arr_store, lock=False)
        scale_vec = []
        factor_xy = float(2**lvl)
        for a in ax:
            s0 = float(sp.get(a.lower(), 1.0))
            scale_vec.append(s0 * factor_xy if a in ("Y", "X") else s0)
        datasets_meta.append(
            {
                "path": str(lvl),
                "coordinateTransformations": [{"type": "scale", "scale": scale_vec}],
            }
        )
        if lvl + 1 < levels and min(cur.shape[y_idx], cur.shape[x_idx]) >= 2:
            cur = _downsample_2x(cur, ax)
        else:
            break

    axes_meta = []
    for a in ax:
        if a in ("X", "Y", "Z"):
            entry: dict[str, Any] = {"name": a.lower(), "type": "space"}
            if space_unit and space_unit != "px":
                entry["unit"] = space_unit
            axes_meta.append(entry)
        elif a == "C":
            axes_meta.append({"name": "c", "type": "channel"})
        elif a == "T":
            axes_meta.append({"name": "t", "type": "time"})

    root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": out.stem,
            "axes": axes_meta,
            "datasets": datasets_meta,
        }
    ]
    if channel_names:
        root.attrs["omero"] = {"channels": [{"label": n} for n in channel_names]}
    return out
