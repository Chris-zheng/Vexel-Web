"""TIFF / OME-TIFF / Pyramidal OME-TIFF / ImageJ TIFF reader (lazy, multi-series aware)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import tifffile
import zarr

from vexel.core.volume import SpatialVolume
from vexel.readers.base import Reader, normalize_unit, register_reader

# tifffile axis letters -> TCZYX. S (samples, e.g. RGB) is treated as channels;
# I/Q (unspecified sequence) as time.
_AXIS_MAP = {"T": "T", "C": "C", "Z": "Z", "Y": "Y", "X": "X", "S": "C", "I": "T", "Q": "T"}

_UNIT_TO_METRES: dict[str, float] = {
    "pm": 1e-12,
    "nm": 1e-9,
    "µm": 1e-6,
    "um": 1e-6,
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
}


def _convert_unit(value: float, src_unit: str | None, dst_unit: str) -> float:
    """Convert ``value`` from ``src_unit`` into ``dst_unit`` when both are metric length units."""
    s = normalize_unit(src_unit)
    d = normalize_unit(dst_unit)
    if not s or not d or s == d:
        return value
    fs = _UNIT_TO_METRES.get(s)
    fd = _UNIT_TO_METRES.get(d)
    if fs and fd:
        return value * (fs / fd)
    return value


def _ome_calibration(xml: str, series: int = 0) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return out
    pixels_list = [el for el in root.iter() if el.tag.endswith("}Pixels") or el.tag == "Pixels"]
    if not pixels_list:
        return out
    pixels = pixels_list[min(series, len(pixels_list) - 1)]
    a = pixels.attrib
    base_unit = normalize_unit(a.get("PhysicalSizeXUnit") or a.get("PhysicalSizeYUnit") or a.get("PhysicalSizeZUnit") or "µm")
    for ax in "XYZ":
        key = f"PhysicalSize{ax}"
        if key in a:
            raw_v = float(a[key])
            ax_unit = a.get(f"{key}Unit", base_unit)
            out[ax.lower()] = _convert_unit(raw_v, ax_unit, base_unit)
    if any(k in out for k in ("x", "y", "z")):
        out["space_unit"] = base_unit
    if "TimeIncrement" in a:
        out["t"] = float(a["TimeIncrement"])
        out["time_unit"] = normalize_unit(a.get("TimeIncrementUnit", "s"))
    names = [el.attrib.get("Name", "") for el in pixels if el.tag.endswith("}Channel") or el.tag == "Channel"]
    if names and any(names):
        out["channel_names"] = names
    return out


def _imagej_calibration(tif: tifffile.TiffFile) -> dict[str, Any]:
    out: dict[str, Any] = {}
    meta = tif.imagej_metadata or {}
    unit = normalize_unit(meta.get("unit"))
    page = tif.pages[0]
    for ax, tag in (("x", "XResolution"), ("y", "YResolution")):
        t = page.tags.get(tag)
        if t is not None and unit:
            num, den = t.value
            if num:
                out[ax] = den / num
    if "x" in out:
        out["space_unit"] = unit
    if "spacing" in meta:
        out["z"] = float(meta["spacing"])
    if meta.get("finterval"):
        out["t"] = float(meta["finterval"])
        out["time_unit"] = "s"
    return out


def list_series(path: str | Path) -> list[dict[str, Any]]:
    """Enumerate all image series (FOVs / positions) and pyramid levels in a TIFF / OME-TIFF."""
    p = Path(path)
    out: list[dict[str, Any]] = []
    with tifffile.TiffFile(p) as tif:
        for idx, ser in enumerate(tif.series):
            out.append(
                {
                    "index": idx,
                    "name": getattr(ser, "name", "") or f"Series {idx}",
                    "shape": tuple(int(s) for s in ser.shape),
                    "axes": str(ser.axes),
                    "dtype": str(ser.dtype),
                    "levels": len(getattr(ser, "levels", [ser])),
                }
            )
    return out


def _page_reader(tif: tifffile.TiffFile, series: int, level: int | None, shape: tuple[int, ...], raw_axes: str) -> Any:
    """``(t, z slice) -> CZYX ndarray`` reading only the pages of that time point (and planes)
    with tifffile, which decodes them in parallel straight into one array; None when the
    series' pages do not map onto its leading axes (then the generic lazy path reads it)."""
    ser = tif.series[series]
    pages = ser.levels[level].pages if level is not None else ser.pages
    n_pages = len(pages)
    k = next((i for i in range(len(shape) + 1) if int(np.prod(shape[:i], dtype=np.int64)) == n_pages), None)
    if k is None or not set(raw_axes[k:]) <= {"Y", "X", "S"} or not {"Y", "X"} <= set(raw_axes[k:]):
        return None
    lead_axes = "".join(_AXIS_MAP[a] for a in raw_axes[:k])
    page_axes = "".join(_AXIS_MAP[a] for a in raw_axes[k:])
    lead_shape, page_shape = tuple(shape[:k]), tuple(shape[k:])
    index = np.arange(n_pages).reshape(lead_shape) if k else np.arange(1).reshape(())

    def read(t: int, z: slice) -> np.ndarray:
        sel = tuple(slice(t, t + 1) if a == "T" else z if a == "Z" else slice(None) for a in lead_axes)
        keys = index[sel]
        sub = keys.shape
        keys = [int(i) for i in keys.ravel()]
        if not keys:
            raise ValueError("no pages selected")
        arr = tif.asarray(key=keys, series=series, level=level).reshape(sub + page_shape)
        axes = lead_axes + page_axes
        for ax in "TCZ":  # missing axes: length 1, then T and Z selected as the lazy path does
            if ax not in axes:
                arr = arr[np.newaxis]
                axes = ax + axes
                if ax == "T" and t != 0:
                    raise IndexError(t)
                if ax == "Z":
                    arr = arr[z]  # the new length-1 Z is axis 0: sliced as data[t, :, z] would be
        arr = np.transpose(arr, [axes.index(a) for a in "TCZYX"])[0]
        return np.ascontiguousarray(arr)

    return read


class TiffReader(Reader):
    name = "tiff"

    def can_read(self, path: Path) -> bool:
        return path.is_file() and path.suffix.lower() in {".tif", ".tiff"}

    def open(self, path: Path, *, series: int = 0, level: int = 0) -> SpatialVolume:
        tif = tifffile.TiffFile(path)  # kept open for the fast per-time-point read; close() releases it
        try:
            n_series = len(tif.series)
            if not 0 <= series < n_series:
                raise IndexError(f"{path}: series {series} out of range (file has {n_series} series)")
            ser = tif.series[series]
            n_levels = len(getattr(ser, "levels", [ser]))
            lvl = min(max(0, int(level)), n_levels - 1)
            raw_axes = ser.levels[lvl].axes if n_levels > 1 else ser.axes
            raw_shape = tuple(int(s) for s in (ser.levels[lvl].shape if n_levels > 1 else ser.shape))
            if tif.is_ome and tif.ome_metadata:
                calib = _ome_calibration(tif.ome_metadata, series=series)
            elif tif.is_imagej:
                calib = _imagej_calibration(tif)
            else:
                calib = {}
            axes = "".join(_AXIS_MAP.get(a, "?") for a in raw_axes)
            if "?" in axes or len(set(axes)) != len(axes):
                raise ValueError(f"{path}: cannot map TIFF axes {raw_axes!r} onto TCZYX")
            try:
                fast = _page_reader(tif, series, lvl if n_levels > 1 else None, raw_shape, raw_axes)
            except Exception:  # noqa: BLE001 - an unusual layout: the lazy path reads it
                fast = None
        except BaseException:
            tif.close()
            raise
        store = tifffile.imread(path, aszarr=True, series=series, level=lvl if n_levels > 1 else None, chunkmode="page")
        opened = zarr.open(store, mode="r")
        if isinstance(opened, zarr.Group):
            key = str(lvl) if str(lvl) in opened else sorted(opened.array_keys())[0]
            data = da.from_zarr(opened[key])
        else:
            data = da.from_zarr(opened)
        vol = SpatialVolume.from_array(
            data,
            axes,
            spacing={k: calib[k] for k in "tzyx" if k in calib},
            space_unit=calib.get("space_unit") or "px",
            time_unit=calib.get("time_unit") or "frame",
            channel_names=calib.get("channel_names"),
            source=str(path),
            metadata={
                "reader": self.name,
                "tiff_axes": raw_axes,
                "series": series,
                "n_series": n_series,
                "level": lvl,
                "pyramid_levels": n_levels,
            },
        )
        vol._closers.append(store.close)  # the zarr store keeps the TIFF open
        vol._closers.append(tif.close)
        vol._fast_read = fast
        return vol


register_reader(TiffReader())
