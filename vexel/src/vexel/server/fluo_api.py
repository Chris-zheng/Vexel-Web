"""Fluorescence microscopy HTTP endpoints for the unified Vexel server (`/api/v1/fluo/*`).

Exposes model availability (commercial-safe priority: InstanSeg -> StarDist -> CellSAM ->
classical) and 2-D multichannel segmentation to the Web workbench and desktop bridge.
"""

from __future__ import annotations

import base64
import binascii
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from vexel import __version__

MAX_BYTES = 96 * 1024 * 1024


class FluoSegmentRequest(BaseModel):
    file: str | None = None
    filename: str = "fluo.ome.tif"
    # Optional raw multichannel float32 little-endian tensor of shape (C, H, W)
    channels: str | None = None
    num_channels: int | None = None
    width: int | None = None
    height: int | None = None
    nuclear: int | None = 0
    cytoplasm: int | None = None
    method: str = "auto"
    diameter: float | None = None
    expand: float = 8.0
    pixel_size: float | None = None
    unit: str = "µm"


def _decode(text: str) -> bytes:
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError("invalid base64 payload") from e
    if len(raw) > MAX_BYTES:
        raise ValueError(f"payload exceeds {MAX_BYTES // 2**20} MB limit")
    return raw


def _labels_to_outlines(labels: np.ndarray, max_objects: int = 1000) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from skimage.measure import find_contours, regionprops

    objects: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    for prop in regionprops(labels)[:max_objects]:
        r0, c0, r1, c1 = prop.bbox
        cy, cx = float(prop.centroid[0]), float(prop.centroid[1])
        area = float(prop.area)
        eq_d = float(2.0 * np.sqrt(area / np.pi))
        objects.append(
            {
                "id": int(prop.label),
                "x": round(cx, 2),
                "y": round(cy, 2),
                "area_px": round(area, 2),
                "diameter_px": round(eq_d, 2),
            }
        )
        patch = np.pad(labels[r0:r1, c0:c1] == prop.label, 1)
        contours = find_contours(patch.astype(np.float32), 0.5)
        if contours:
            c = max(contours, key=len)
            step = max(1, len(c) // 48)
            pts = [[round(float(p[1] - 1 + c0), 2), round(float(p[0] - 1 + r0), 2)] for p in c[::step]]
            shapes.append({"kind": "polygon", "points": pts, "color": "#06b6d4", "anchor": [round(cx, 2), round(cy, 2)], "label": ""})
    return objects, shapes


def list_fluo_models() -> dict[str, Any]:
    from vexel.packs.fluo import models as fmodels

    items = []
    for mid in ("instanseg", "stardist", "cellsam"):
        info = fmodels.MODELS.get(mid)
        if info is None:
            continue
        ok, why = fmodels.available(mid)
        items.append(
            {
                "id": mid,
                "name": info.name,
                "available": bool(ok),
                "reason": why,
                "commercial_safe": mid != "cellsam",
            }
        )
    return {
        "engine": "vexel-python",
        "version": __version__,
        "auto_priority": ["instanseg", "stardist", "cellsam", "classical"],
        "models": items,
    }


def run_fluo_segment(req: FluoSegmentRequest) -> dict[str, Any]:
    from vexel.packs.fluo.io import read as read_fluo
    from vexel.packs.fluo.segment import segment as seg_fluo

    pixel_size = req.pixel_size
    if req.file:
        raw = _decode(req.file)
        suffix = Path(req.filename).suffix.lower() or ".tif"
        if suffix not in (".tif", ".tiff", ".png", ".czi", ".nd2", ".lif"):
            suffix = ".tif"
        with tempfile.TemporaryDirectory(prefix="vexel-fluo-") as d:
            p = Path(d) / f"image{suffix}"
            p.write_bytes(raw)
            fi = read_fluo(p)
        arr = np.asarray(fi.channels, dtype=np.float32)
        if pixel_size is None:
            pixel_size = fi.pixel_size
    elif req.channels and req.num_channels and req.width and req.height:
        raw = _decode(req.channels)
        c, h, w = int(req.num_channels), int(req.height), int(req.width)
        if c <= 0 or h <= 0 or w <= 0 or c > 16:
            raise ValueError("invalid channel dimensions")
        expected = 4 * c * h * w
        if len(raw) != expected:
            raise ValueError(f"expected {expected} bytes for ({c}, {h}, {w}) float32 channels, got {len(raw)}")
        arr = np.frombuffer(raw, dtype="<f4").reshape(c, h, w).copy()
    else:
        raise ValueError("provide either 'file' or ('channels', 'num_channels', 'width', 'height')")

    res = seg_fluo(
        arr,
        nuclear=req.nuclear,
        cytoplasm=req.cytoplasm,
        method=req.method,
        pixel_size=pixel_size,
        diameter=req.diameter,
        expand=req.expand,
    )
    primary = res.cells if res.cells is not None else res.nuclei
    objects, shapes = _labels_to_outlines(primary) if primary is not None else ([], [])
    n_cells = int(res.cells.max()) if res.cells is not None else 0
    n_nuclei = int(res.nuclei.max()) if res.nuclei is not None else 0
    return {
        "engine": "vexel-python",
        "version": __version__,
        "method_used": res.method,
        "note": res.note,
        "shape": {"channels": int(arr.shape[0]), "height": int(arr.shape[1]), "width": int(arr.shape[2])},
        "summary": [
            {"key": "cell_count", "label": "细胞数 / Cells", "value": n_cells, "unit": "", "kind": "count"},
            {"key": "nuclei_count", "label": "细胞核数 / Nuclei", "value": n_nuclei, "unit": "", "kind": "count"},
        ],
        "objects": objects,
        "shapes": shapes,
    }


def register(app: Any) -> None:
    from fastapi import HTTPException

    @app.get("/api/v1/fluo/models")
    def fluo_models() -> dict[str, Any]:
        return list_fluo_models()

    @app.post("/api/v1/fluo/segment")
    def fluo_segment(req: FluoSegmentRequest) -> dict[str, Any]:
        try:
            return run_fluo_segment(req)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}") from e


__all__ = ["FluoSegmentRequest", "list_fluo_models", "register", "run_fluo_segment"]
