"""OME-Zarr (OME-NGFF v0.4 / Zarr v3) multi-resolution pyramid reader (M1.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dask.array as da
import zarr

from vexel.core.volume import SpatialVolume
from vexel.readers.base import Reader, normalize_unit, register_reader


def _multiscale_meta(group: zarr.Group) -> dict[str, Any]:
    attrs = dict(group.attrs)
    if "multiscales" in attrs and attrs["multiscales"]:
        return dict(attrs["multiscales"][0])
    ome = attrs.get("ome")
    if isinstance(ome, dict) and ome.get("multiscales"):
        return dict(ome["multiscales"][0])
    return {}


class OmeZarrReader(Reader):
    name = "ome_zarr"

    def can_read(self, path: Path) -> bool:
        if not path.is_dir():
            return False
        if path.name.endswith(".zarr") or path.name.endswith(".ome.zarr"):
            return True
        return (path / ".zgroup").is_file() or (path / "zarr.json").is_file()

    def open(self, path: Path, *, level: int = 0) -> SpatialVolume:
        grp = zarr.open_group(str(path), mode="r")
        ms = _multiscale_meta(grp)
        datasets = ms.get("datasets") or []
        if datasets:
            lvl = min(max(0, int(level)), len(datasets) - 1)
            ds = datasets[lvl]
            arr_path = str(ds["path"])
            arr = grp[arr_path]
            n_levels = len(datasets)
        else:
            keys = sorted(grp.array_keys())
            if not keys:
                raise ValueError(f"{path}: OME-Zarr group contains no arrays")
            lvl = min(max(0, int(level)), len(keys) - 1)
            arr = grp[keys[lvl]]
            ds = {}
            n_levels = len(keys)

        axes_meta = ms.get("axes") or []
        if axes_meta and len(axes_meta) == arr.ndim:
            axes = "".join(str(a.get("name", "")).upper() for a in axes_meta)
            space_units = [normalize_unit(a.get("unit")) for a in axes_meta if a.get("type") == "space" and a.get("unit")]
            space_unit = space_units[0] if space_units else "px"
        else:
            default = "TCZYX"[-arr.ndim :]
            axes = default
            space_unit = "px"

        spacing: dict[str, float] = {}
        for tr in ds.get("coordinateTransformations", []):
            if tr.get("type") == "scale" and len(tr.get("scale", [])) == len(axes):
                for ax, val in zip(axes, tr["scale"]):
                    if ax.lower() in "tzyx":
                        spacing[ax.lower()] = float(val)

        omero = grp.attrs.get("omero") or (grp.attrs.get("ome", {}).get("omero") if isinstance(grp.attrs.get("ome"), dict) else None)
        ch_names = None
        if isinstance(omero, dict) and isinstance(omero.get("channels"), list):
            names = [str(c.get("label", "")) for c in omero["channels"]]
            if any(names):
                ch_names = names

        data = da.from_zarr(arr)
        return SpatialVolume.from_array(
            data,
            axes,
            spacing=spacing,
            space_unit=space_unit,
            channel_names=ch_names,
            source=str(path),
            metadata={
                "reader": self.name,
                "level": lvl,
                "pyramid_levels": n_levels,
                "axes": axes,
            },
        )


register_reader(OmeZarrReader())
