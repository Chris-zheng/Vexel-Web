"""Bidirectional scientific ecosystem interoperability (P2 M2.3):

1. ImageJ / Fiji binary ``.roi`` inside ``.zip`` (standard ImageJ 1.x ``Iout`` POLYGON format)
2. QuPath-compatible GeoJSON ``FeatureCollection`` (``Polygon`` geometries in ``[x, y]`` order)
3. OME-Zarr NGFF v0.4 ``labels/<name>`` group with ``image-label`` metadata (napari / OMERO)
"""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from skimage.draw import polygon as fill_polygon
from skimage.measure import find_contours

_IJ_MAGIC = b"Iout"
_IJ_VERSION = 227
_IJ_TYPE_POLYGON = 0
_IJ_HEADER_SIZE = 64


def _instance_contour_xy(mask: np.ndarray) -> np.ndarray | None:
    """Extract the longest closed contour in ImageJ/GeoJSON pixel-corner ``(x, y)`` coordinates.

    Pixel ``(r, c)`` spans ``[c, c+1) x [r, r+1)`` so ``find_contours(..., 0.5)`` edge points
    (which sit at half-integers ``c - 0.5``) shift by ``+0.5`` to exact pixel-corner coordinates.
    """
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    contours = find_contours(padded, 0.5)
    if not contours:
        return None
    best = max(contours, key=len)
    # Subtract padding (1, 1) and shift half-pixel contour edges to pixel-corner coordinates (+0.5)
    ys = best[:, 0] - 0.5
    xs = best[:, 1] - 0.5
    return np.column_stack([xs, ys])


def _encode_imagej_polygon_roi(xy: np.ndarray) -> bytes:
    """Encode an ``(N, 2)`` ``(x, y)`` polygon into an ImageJ 1.x binary ``.roi`` byte buffer."""
    pts = np.round(np.asarray(xy, dtype=np.float64)).astype(np.int32)
    # Drop duplicate closing vertex if present
    if len(pts) > 1 and np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError("Polygon ROI needs at least 3 vertices")
    xs, ys = pts[:, 0], pts[:, 1]
    left, right = int(xs.min()), int(xs.max())
    top, bottom = int(ys.min()), int(ys.max())
    n = len(pts)
    rel_x = (xs - left).astype(">i2")
    rel_y = (ys - top).astype(">i2")

    header = bytearray(_IJ_HEADER_SIZE)
    header[0:4] = _IJ_MAGIC
    struct.pack_into(">h", header, 4, _IJ_VERSION)
    header[6] = _IJ_TYPE_POLYGON
    struct.pack_into(">hhhhH", header, 8, top, left, bottom, right, n)
    return bytes(header) + rel_x.tobytes() + rel_y.tobytes()


def _decode_imagej_polygon_roi(data: bytes) -> np.ndarray:
    """Decode an ImageJ 1.x binary polygon/traced ``.roi`` buffer into ``(N, 2)`` ``(x, y)`` coords."""
    if len(data) < _IJ_HEADER_SIZE or data[0:4] != _IJ_MAGIC:
        raise ValueError("Invalid ImageJ ROI header (missing 'Iout' magic)")
    roi_type = data[6]
    top, left, bottom, right, n = struct.unpack_from(">hhhhH", data, 8)
    if roi_type == 1:  # RECT
        return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float64)
    if n < 3:
        raise ValueError(f"Unsupported or empty ImageJ ROI (type={roi_type}, n={n})")
    expected_end = _IJ_HEADER_SIZE + 4 * n
    if len(data) < expected_end:
        raise ValueError("Truncated ImageJ ROI coordinate payload")
    rel_x = np.frombuffer(data, dtype=">i2", count=n, offset=_IJ_HEADER_SIZE)
    rel_y = np.frombuffer(data, dtype=">i2", count=n, offset=_IJ_HEADER_SIZE + 2 * n)
    xs = rel_x.astype(np.float64) + float(left)
    ys = rel_y.astype(np.float64) + float(top)
    return np.column_stack([xs, ys])


def labels_to_imagej_zip(labels: np.ndarray, zip_path: str | Path) -> Path:
    """Export a 2D integer instance label image to an ImageJ/Fiji ROI Manager ``.zip`` archive."""
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError(f"labels_to_imagej_zip expects 2D labels, got shape {lab.shape}")
    out = Path(zip_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = [int(i) for i in np.unique(lab) if int(i) > 0]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for lid in ids:
            xy = _instance_contour_xy(lab == lid)
            if xy is None or len(xy) < 3:
                continue
            zf.writestr(f"obj_{lid:05d}.roi", _encode_imagej_polygon_roi(xy))
    return out


def imagej_zip_to_labels(zip_path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    """Import an ImageJ/Fiji ``.zip`` ROI archive into a 2D ``int32`` instance label array."""
    h, w = int(shape[0]), int(shape[1])
    out = np.zeros((h, w), dtype=np.int32)
    with zipfile.ZipFile(Path(zip_path), "r") as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".roi"))
        for idx, name in enumerate(names, start=1):
            xy = _decode_imagej_polygon_roi(zf.read(name))
            rr, cc = fill_polygon(xy[:, 1] - 0.5, xy[:, 0] - 0.5, shape=(h, w))
            out[rr, cc] = idx
    return out


def labels_to_geojson(
    labels: np.ndarray,
    out_path: str | Path,
    *,
    properties_by_id: dict[int, dict[str, Any]] | None = None,
    classification_name: str = "Cell",
) -> Path:
    """Export a 2D instance label image to QuPath-compatible GeoJSON ``FeatureCollection``."""
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError(f"labels_to_geojson expects 2D labels, got shape {lab.shape}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    features: list[dict[str, Any]] = []
    props_map = properties_by_id or {}
    for lid in [int(i) for i in np.unique(lab) if int(i) > 0]:
        xy = _instance_contour_xy(lab == lid)
        if xy is None or len(xy) < 3:
            continue
        ring = [[round(float(x), 3), round(float(y), 3)] for x, y in xy]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        props = {
            "objectType": "detection",
            "id": lid,
            "classification": {"name": classification_name},
            "measurements": dict(props_map.get(lid, {})),
        }
        features.append(
            {
                "type": "Feature",
                "id": str(lid),
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": props,
            }
        )
    doc = {"type": "FeatureCollection", "features": features}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def geojson_to_labels(geojson_path: str | Path, shape: tuple[int, int]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Import QuPath/GeoJSON polygon detections into a 2D ``int32`` label image + properties list."""
    doc = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
    h, w = int(shape[0]), int(shape[1])
    out = np.zeros((h, w), dtype=np.int32)
    meta: list[dict[str, Any]] = []
    for idx, feat in enumerate(doc.get("features", []), start=1):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Polygon":
            continue
        coords = geom.get("coordinates") or []
        if not coords or len(coords[0]) < 3:
            continue
        ring = np.asarray(coords[0], dtype=np.float64)
        rr, cc = fill_polygon(ring[:, 1] - 0.5, ring[:, 0] - 0.5, shape=(h, w))
        lid = int((feat.get("properties") or {}).get("id", idx))
        if lid <= 0:
            lid = idx
        out[rr, cc] = lid
        meta.append({"id": lid, **(feat.get("properties") or {})})
    return out, meta


def write_ome_zarr_labels(
    zarr_path: str | Path,
    labels: np.ndarray,
    *,
    name: str = "segmentation",
    axes: str | None = None,
    source_image: str = "../../",
) -> Path:
    """Write 2D or 3D integer labels into an OME-Zarr group under ``labels/<name>`` (NGFF v0.4)."""
    lab = np.asarray(labels)
    if lab.ndim not in (2, 3):
        raise ValueError(f"write_ome_zarr_labels supports 2D/3D labels, got shape {lab.shape}")
    ax = (axes or ("ZYX" if lab.ndim == 3 else "YX")).upper()
    if len(ax) != lab.ndim:
        raise ValueError(f"axes {ax!r} does not match labels ndim {lab.ndim}")

    root = zarr.open_group(str(zarr_path), mode="a")
    labels_grp = root.require_group("labels")
    existing = list(labels_grp.attrs.get("labels", []))
    if name not in existing:
        existing.append(name)
    labels_grp.attrs["labels"] = existing

    seg_grp = labels_grp.require_group(name)
    chunks = tuple(min(int(s), 512) for s in lab.shape)
    arr = seg_grp.create_array(name="0", shape=lab.shape, chunks=chunks, dtype=lab.dtype, overwrite=True)
    arr[:] = lab

    axes_meta = [{"name": a.lower(), "type": "space"} for a in ax]
    seg_grp.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": name,
            "axes": axes_meta,
            "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0] * lab.ndim}]}],
        }
    ]
    seg_grp.attrs["image-label"] = {
        "version": "0.4",
        "source": {"image": source_image},
    }
    return Path(zarr_path)


def read_ome_zarr_labels(zarr_path: str | Path, name: str = "segmentation") -> tuple[np.ndarray, dict[str, Any]]:
    """Read an OME-Zarr NGFF v0.4 ``labels/<name>`` array and its ``image-label`` metadata."""
    root = zarr.open_group(str(zarr_path), mode="r")
    seg_grp = root["labels"][name]
    ms = (seg_grp.attrs.get("multiscales") or [{}])[0]
    ds_path = str((ms.get("datasets") or [{"path": "0"}])[0]["path"])
    data = np.asarray(seg_grp[ds_path])
    meta = dict(seg_grp.attrs.get("image-label", {}))
    return data, meta


__all__ = [
    "geojson_to_labels",
    "imagej_zip_to_labels",
    "labels_to_geojson",
    "labels_to_imagej_zip",
    "read_ome_zarr_labels",
    "write_ome_zarr_labels",
]
