"""Phase 2 Deep Learning HTTP API for Vexel (``vexel serve``).

Exposes real PyTorch / ONNX Runtime endpoints to the unified Web/Desktop workbench:
- ``GET  /api/v1/dl/capabilities``: Hardware probe (CUDA/MPS/CPU, GPU name/VRAM), PyTorch &
  ONNX Runtime providers, installed instance models, and SAM 2.1 prompt model readiness.
- ``POST /api/v1/dl/sam/predict``: Real SAM 2.1 ONNX interactive click-to-outline with cached
  image embeddings (returns simplified polygon contours + predicted IoU + latency).
- ``POST /api/v1/dl/train/roi``: Launch an async (or synchronous) Multi-ROI few-shot U-Net
  fine-tuning job with allowlisted declarative parameters and single-job concurrency guard.
- ``GET  /api/v1/dl/train/jobs`` & ``GET /api/v1/dl/train/jobs/{job_id}``: Live epoch telemetry.
- ``POST /api/v1/dl/train/jobs/{job_id}/cancel``: Cooperative cancellation of a running job.
- ``GET  /api/v1/dl/train/jobs/{job_id}/onnx``: Stream the verified ``model.onnx`` binary
  (with ``X-Vexel-Sha256`` header) so the browser can also cache & run it 100% offline.
- ``POST /api/v1/dl/infer/instances``: Tiled ONNX instance inference (``foreground``,
  ``boundary``, ``centre`` -> watershed) returning polygons, object table, and timing breakdown.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from vexel import __version__
from vexel.server.sem_api import _load_request_image
from vexel.train.job import ARCHS
from vexel.train.roi_finetune import (
    ALLOWED_DEVICES,
    ALLOWED_LORA_RANKS,
    SAFE_ID_RE,
    EpochTelemetry,
    RoiSample,
    RoiTrainConfig,
    finetune_from_rois,
    rasterize_polygons_to_instances,
)

MAX_STORED_JOBS = 32
MAX_ROIS_PER_JOB = 24
MAX_POLYGONS_PER_ROI = 2000
SAFE_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


class RoiAnnotationPayload(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=32, le=4096)
    height: int = Field(ge=32, le=4096)
    polygons: list[list[list[float]]] = Field(default_factory=list, max_length=MAX_POLYGONS_PER_ROI)
    note: str = Field(default="", max_length=160)


class RoiTrainRequest(BaseModel):
    # Image input (same contract as /api/v1/sem/measure)
    pixels: str | None = None
    width: int | None = None
    height: int | None = None
    file: str | None = None
    filename: str = "image.tif"
    crop_rows: int | None = None
    rois: list[RoiAnnotationPayload] = Field(min_length=1, max_length=MAX_ROIS_PER_JOB)
    # Declarative allowlisted training settings
    model_id: str = Field(default="vexel-roi-custom", max_length=64)
    version: str = Field(default="1.0.0", max_length=32)
    task: str = Field(default="sem_particles")
    arch: str = Field(default="unet_xs")
    epochs: int = Field(default=24, ge=1, le=120)
    patch_size: int = Field(default=192, ge=64, le=512)
    batch_size: int = Field(default=8, ge=1, le=32)
    lr: float = Field(default=2e-3, ge=1e-5, le=5e-2)
    crops_per_roi: int = Field(default=16, ge=2, le=64)
    freeze_encoder: bool = False
    lora_rank: int = Field(default=0)
    patience: int = Field(default=8, ge=0, le=50)
    max_seconds: float = Field(default=300.0, ge=5.0, le=600.0)
    min_area: int = Field(default=12, ge=4, le=5000)
    device: str = Field(default="auto")
    base_model_ref: str | None = Field(default=None, max_length=96)
    register_model: bool = True
    sync: bool = False


class SamPredictRequest(BaseModel):
    pixels: str | None = None
    width: int | None = None
    height: int | None = None
    file: str | None = None
    filename: str = "image.tif"
    points: list[list[float]] = Field(min_length=1, max_length=32)
    labels: list[int] = Field(min_length=1, max_length=32)
    view: list[float] | None = None  # [x0, y0, x1, y1] visible viewport
    threshold: float = Field(default=0.0, ge=-10.0, le=10.0)
    model_ref: str | None = Field(default=None, max_length=96)


class InstanceInferRequest(BaseModel):
    pixels: str | None = None
    width: int | None = None
    height: int | None = None
    file: str | None = None
    filename: str = "image.tif"
    model_ref: str = Field(min_length=3, max_length=96)
    head: int = Field(default=0, ge=0, le=4)
    fg_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    seed_threshold: float = Field(default=0.55, ge=0.05, le=0.95)
    min_area: int = Field(default=12, ge=4, le=10000)
    tile_size: int = Field(default=512, ge=128, le=1024)
    overlap: int = Field(default=48, ge=16, le=256)
    region: list[float] | None = None  # [x0, y0, x1, y1]
    crop_rows: int | None = None
    pixel_size: float | None = None
    unit: str = "nm"


@dataclass
class _TrainJobState:
    job_id: str
    status: str  # "queued" | "running" | "completed" | "failed" | "cancelled"
    created_at: float
    out_dir: Path
    config: dict[str, Any]
    progress: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    onnx_path: Path | None = None
    onnx_sha256: str | None = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "config": self.config,
            "progress": self.progress,
            "history": self.history[-60:],
            "result": self.result,
            "onnx_ready": bool(self.onnx_path and self.onnx_path.is_file()),
            "onnx_sha256": self.onnx_sha256,
            "onnx_download_url": f"/api/v1/dl/train/jobs/{self.job_id}/onnx" if self.onnx_path else None,
            "error": self.error,
        }


def _extract_contours_from_mask(mask: np.ndarray, *, offset: tuple[int, int] = (0, 0), max_points: int = 128) -> list[list[list[float]]]:
    """Extract clean exterior polygon loops ``[[[x, y], ...]]`` from a boolean mask."""
    from skimage.measure import approximate_polygon, find_contours

    ox, oy = offset
    raw = find_contours(mask.astype(np.float32), 0.5)
    polygons: list[list[list[float]]] = []
    for c in raw:
        if len(c) < 4:
            continue
        simp = approximate_polygon(c, tolerance=0.8) if len(c) > 24 else c
        if len(simp) > max_points:
            step = max(1, len(simp) // max_points)
            simp = simp[::step]
        if len(simp) < 3:
            continue
        polygons.append([[round(float(pt[1] + ox), 2), round(float(pt[0] + oy), 2)] for pt in simp])
    return polygons


def _labels_to_objects_and_shapes(
    labels: np.ndarray,
    *,
    offset: tuple[int, int] = (0, 0),
    pixel_size: float | None = None,
    unit: str = "px",
    max_objects: int = 1500,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert an ``int32`` instance label map into Web-compatible objects & polygon shapes."""
    from scipy import ndimage as ndi
    from skimage.measure import approximate_polygon, find_contours

    ox, oy = offset
    objects: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    px_scale = float(pixel_size) if (pixel_size and pixel_size > 0) else 1.0
    use_unit = unit if (pixel_size and pixel_size > 0) else "px"

    for obj_id, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        if len(objects) >= max_objects:
            break
        sub = labels[sl] == obj_id
        area_px = int(sub.sum())
        if area_px <= 0:
            continue
        cy, cx = ndi.center_of_mass(sub)
        gx = float(cx + sl[1].start + ox)
        gy = float(cy + sl[0].start + oy)
        eq_d_px = 2.0 * math.sqrt(area_px / math.pi)

        # Pad by 1 px so contours touching the bbox edge close cleanly
        padded = np.pad(sub.astype(np.float32), 1, mode="constant", constant_values=0.0)
        contours = find_contours(padded, 0.5)
        poly_pts: list[list[float]] = []
        perim_px = 0.0
        if contours:
            best_c = max(contours, key=len)
            diffs = np.diff(best_c, axis=0)
            perim_px = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
            simp = approximate_polygon(best_c, tolerance=0.75) if len(best_c) > 20 else best_c
            poly_pts = [
                [round(float(pt[1] - 1.0 + sl[1].start + ox), 2), round(float(pt[0] - 1.0 + sl[0].start + oy), 2)]
                for pt in simp
            ]

        circ = min(1.0, (4.0 * math.pi * area_px) / max(perim_px * perim_px, 1e-6)) if perim_px > 0 else 0.0
        objects.append(
            {
                "id": obj_id,
                "x_px": round(gx, 2),
                "y_px": round(gy, 2),
                "area_px": area_px,
                "area": round(area_px * (px_scale**2), 4),
                "diameter": round(eq_d_px * px_scale, 4),
                "circularity": round(circ, 4),
                "unit": use_unit,
            }
        )
        if len(poly_pts) >= 3:
            shapes.append(
                {
                    "kind": "polygon",
                    "points": poly_pts,
                    "color": "#06B6D4",
                    "anchor": [round(gx, 1), round(gy, 1)],
                    "label": f"#{obj_id}",
                    "object_id": obj_id,
                }
            )
    return objects, shapes


class DlRuntimeManager:
    """Thread-safe coordinator for Phase 2 training jobs, SAM 2.1 cache, and ONNX models."""

    def __init__(self, jobs_root: Path | None = None) -> None:
        self.jobs_root = (jobs_root or Path(tempfile.mkdtemp(prefix="vexel-dl-jobs-"))).resolve()
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, _TrainJobState] = {}
        self._job_order: list[str] = []
        self._active_job_id: str | None = None
        self._sam_lock = threading.Lock()
        self._sam_cache: tuple[str | None, Any] | None = None
        self._onnx_lock = threading.Lock()
        self._onnx_cache: dict[str, Any] = {}

    def capabilities(self) -> dict[str, Any]:
        from vexel.runtime import model_store
        from vexel.train.benchmark import probe_environment

        env = probe_environment("auto")
        inst_models = [
            {
                "ref": card.ref,
                "id": card.id,
                "version": card.version,
                "heads": card.output.get("heads") or ["objects"],
                "sha256": card.sha256,
                "description": card.description,
                "has_checkpoint": (folder / "best.pt").is_file(),
            }
            for card, folder in model_store.installed()
        ]
        prompt_list = [
            {"ref": card.ref, "version": card.version, "description": card.description}
            for card, _folder in model_store.prompt_models()
        ]
        with self._lock:
            active_id = self._active_job_id
        return {
            "engine": "vexel-python",
            "version": __version__,
            "phase": 2,
            "environment": env,
            "can_train_roi": bool(env.get("torch_available")),
            "can_infer_onnx": bool(env.get("onnxruntime_available")),
            "can_prompt_sam": bool(env.get("onnxruntime_available") and len(prompt_list) > 0),
            "active_train_job_id": active_id,
            "installed_models": inst_models,
            "prompt_models": prompt_list,
            "allowlist": {
                "archs": list(ARCHS.keys()),
                "lora_ranks": list(ALLOWED_LORA_RANKS),
                "devices": list(ALLOWED_DEVICES),
                "epochs_range": [1, 120],
                "patch_sizes": [64, 96, 128, 160, 192, 256, 320, 384, 512],
                "max_rois": MAX_ROIS_PER_JOB,
            },
        }

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict() for jid in reversed(self._job_order) if jid in self._jobs]

    def get_job(self, job_id: str) -> _TrainJobState | None:
        if not SAFE_JOB_ID_RE.match(job_id):
            return None
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> _TrainJobState | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        job.cancel_event.set()
        return job

    def resolve_job_onnx(self, job_id: str) -> tuple[Path, str] | None:
        job = self.get_job(job_id)
        if job is None or job.onnx_path is None:
            return None
        resolved = job.onnx_path.resolve()
        if not resolved.is_relative_to(self.jobs_root) or not resolved.is_file():
            return None
        return resolved, job.onnx_sha256 or ""

    def submit_roi_train(self, req: RoiTrainRequest) -> _TrainJobState:
        cfg = RoiTrainConfig(
            model_id=req.model_id,
            version=req.version,
            task=req.task,
            arch=req.arch,
            epochs=req.epochs,
            patch_size=req.patch_size,
            batch_size=req.batch_size,
            lr=req.lr,
            crops_per_roi=req.crops_per_roi,
            freeze_encoder=req.freeze_encoder,
            lora_rank=req.lora_rank,
            patience=req.patience,
            max_seconds=req.max_seconds,
            min_area=req.min_area,
            device=req.device,
            base_model_ref=req.base_model_ref,
            register_model=req.register_model,
        )
        cfg.validate()

        image, _cal = _load_request_image(
            file_b64=req.file,
            filename=req.filename,
            pixels_b64=req.pixels,
            width=req.width,
            height=req.height,
            want_calibration=False,
        )
        if req.crop_rows and 0 < req.crop_rows < image.shape[0]:
            image = image[: req.crop_rows, :]

        h_img, w_img = image.shape[:2]
        lo, hi = np.percentile(image.astype(np.float32), (0.5, 99.5))
        pct = (float(lo), float(hi))

        roi_samples: list[RoiSample] = []
        for r in req.rois:
            x0 = max(0, min(w_img - 1, int(r.x)))
            y0 = max(0, min(h_img - 1, int(r.y)))
            x1 = max(x0 + 1, min(w_img, int(r.x + r.width)))
            y1 = max(y0 + 1, min(h_img, int(r.y + r.height)))
            if (x1 - x0) < 32 or (y1 - y0) < 32:
                continue
            patch_img = np.asarray(image[y0:y1, x0:x1], dtype=np.float32)
            polys = [[(float(pt[0]), float(pt[1])) for pt in poly if len(pt) >= 2] for poly in r.polygons]
            labels = rasterize_polygons_to_instances(patch_img.shape, polys, offset=(x0, y0))
            if int(labels.max()) == 0:
                continue
            roi_samples.append(RoiSample(roi_id=r.id, box=(x0, y0, x1, y1), image=patch_img, labels=labels, note=r.note))

        if not roi_samples:
            raise ValueError("No valid training ROI contains annotated particle polygons inside the image bounds.")

        job_id = f"roi_{uuid.uuid4().hex[:12]}"
        out_dir = (self.jobs_root / job_id).resolve()
        if not out_dir.is_relative_to(self.jobs_root):
            raise ValueError("Invalid job output directory")

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.status in ("queued", "running"):
                    raise RuntimeError(f"Another training job ({self._active_job_id}) is currently running.")
            state = _TrainJobState(
                job_id=job_id,
                status="queued",
                created_at=time.time(),
                out_dir=out_dir,
                config={
                    "model_id": cfg.model_id,
                    "version": cfg.version,
                    "arch": cfg.arch,
                    "epochs": cfg.epochs,
                    "patch_size": cfg.patch_size,
                    "freeze_encoder": cfg.freeze_encoder,
                    "lora_rank": cfg.lora_rank,
                    "roi_count": len(roi_samples),
                    "total_instances": sum(int(s.labels.max()) for s in roi_samples),
                },
            )
            self._jobs[job_id] = state
            self._job_order.append(job_id)
            self._active_job_id = job_id
            # Evict oldest finished jobs beyond MAX_STORED_JOBS
            while len(self._job_order) > MAX_STORED_JOBS:
                old_id = self._job_order.pop(0)
                old = self._jobs.pop(old_id, None)
                if old is not None and old.out_dir.exists():
                    shutil.rmtree(old.out_dir, ignore_errors=True)

        def _worker() -> None:
            state.status = "running"

            def _on_epoch(telem: EpochTelemetry) -> None:
                d = telem.to_dict()
                state.progress = d
                state.history.append(d)

            try:
                res = finetune_from_rois(
                    roi_samples,
                    cfg,
                    out_dir,
                    full_image_percentiles=pct,
                    on_epoch=_on_epoch,
                    cancel_event=state.cancel_event,
                )
                state.result = res.to_summary_dict()
                state.onnx_path = res.onnx_path
                state.onnx_sha256 = res.onnx_sha256
                state.status = "cancelled" if res.stopped == "cancelled" else "completed"
                # Clear ONNX session cache for this ref so next inference picks up updated weights
                with self._onnx_lock:
                    self._onnx_cache.pop(res.model_ref, None)
            except Exception as exc:
                state.error = f"{type(exc).__name__}: {exc}"
                state.status = "failed"
            finally:
                with self._lock:
                    if self._active_job_id == job_id:
                        self._active_job_id = None

        if req.sync:
            _worker()
        else:
            thread = threading.Thread(target=_worker, name=f"vexel-train-{job_id}", daemon=True)
            thread.start()
        return state

    def predict_sam(self, req: SamPredictRequest) -> dict[str, Any]:
        from vexel.runtime.prompt import load as load_sam
        from vexel.runtime.prompt import square_crop

        if len(req.points) != len(req.labels):
            raise ValueError("points and labels must have the same length")
        if any(lbl not in (0, 1) for lbl in req.labels):
            raise ValueError("labels must contain only 0 (negative) or 1 (positive)")

        image, _cal = _load_request_image(
            file_b64=req.file,
            filename=req.filename,
            pixels_b64=req.pixels,
            width=req.width,
            height=req.height,
            want_calibration=False,
        )
        h, w = image.shape[:2]
        pts = [(float(p[0]), float(p[1])) for p in req.points if len(p) >= 2]
        if len(pts) != len(req.labels):
            raise ValueError("Each point must have [x, y] coordinates")

        with self._sam_lock:
            if self._sam_cache is None or self._sam_cache[0] != req.model_ref:
                sam = load_sam(req.model_ref)
                if sam is None:
                    raise LookupError(
                        "SAM 2.1 ONNX model is not installed on this Python host. "
                        "Export with `python -m vexel.train.sam_export` and import via `vexel models import`."
                    )
                self._sam_cache = (req.model_ref, sam)
            sam = self._sam_cache[1]

            view = tuple(float(v) for v in req.view[:4]) if (req.view and len(req.view) >= 4) else (0.0, 0.0, float(w), float(h))
            crop = square_crop(view, (h, w), pts[-1])
            t0 = time.perf_counter()
            res = sam.predict(image, pts, list(req.labels), crop=crop)
            t1 = time.perf_counter()
            mask = res.mask((h, w), threshold=req.threshold)
            polygons = _extract_contours_from_mask(mask)

        return {
            "engine": "vexel-python",
            "model_ref": sam.ref,
            "crop": list(crop),
            "predicted_iou": round(float(res.iou[res.best]), 4),
            "area_px": int(mask.sum()),
            "polygons": polygons,
            "latency_ms": round((t1 - t0) * 1000.0, 1),
        }

    def infer_instances(self, req: InstanceInferRequest) -> dict[str, Any]:
        from vexel.runtime import model_store
        from vexel.runtime.instances import OnnxInstanceModel, to_instances

        if "@" not in req.model_ref:
            raise ValueError("model_ref must use '<id>@<version>' format")
        mid, ver = req.model_ref.split("@", 1)
        if not SAFE_ID_RE.match(mid) or not SAFE_ID_RE.match(ver):
            raise ValueError(f"Invalid model_ref {req.model_ref!r}")

        installed_map = {card.ref: (card, folder) for card, folder in model_store.installed()}
        if req.model_ref not in installed_map:
            raise LookupError(f"Installed ONNX model {req.model_ref!r} not found.")
        card, folder = installed_map[req.model_ref]
        weights = (folder / (card.file or "model.onnx")).resolve()
        if not weights.is_relative_to(folder.resolve()) or not weights.is_file():
            raise LookupError(f"Model weight file missing for {req.model_ref!r}")

        image, _cal = _load_request_image(
            file_b64=req.file,
            filename=req.filename,
            pixels_b64=req.pixels,
            width=req.width,
            height=req.height,
            want_calibration=False,
        )
        if req.crop_rows and 0 < req.crop_rows < image.shape[0]:
            image = image[: req.crop_rows, :]

        h, w = image.shape[:2]
        offset = (0, 0)
        work = image
        if req.region and len(req.region) >= 4:
            x0 = max(0, min(w - 1, int(round(req.region[0]))))
            y0 = max(0, min(h - 1, int(round(req.region[1]))))
            x1 = max(x0 + 1, min(w, int(round(req.region[2]))))
            y1 = max(y0 + 1, min(h, int(round(req.region[3]))))
            work = image[y0:y1, x0:x1]
            offset = (x0, y0)

        with self._onnx_lock:
            cache_key = f"{card.ref}:{req.tile_size}:{req.overlap}"
            model = self._onnx_cache.get(cache_key)
            if model is None:
                model = OnnxInstanceModel(str(weights), tile=req.tile_size, overlap=req.overlap)
                self._onnx_cache[cache_key] = model

        t0 = time.perf_counter()
        maps = model.maps(work)
        t1 = time.perf_counter()
        head_start = 3 * req.head
        if head_start + 3 > maps.shape[0]:
            raise ValueError(f"Requested head {req.head} out of range for model with {maps.shape[0] // 3} head(s)")
        labels = to_instances(
            maps[head_start : head_start + 3],
            fg_threshold=req.fg_threshold,
            seed_threshold=req.seed_threshold,
            min_area=req.min_area,
        )
        t2 = time.perf_counter()

        objects, shapes = _labels_to_objects_and_shapes(
            labels,
            offset=offset,
            pixel_size=req.pixel_size,
            unit=req.unit,
        )
        diameters = [o["diameter"] for o in objects if o.get("diameter")]
        mean_d = round(float(np.mean(diameters)), 3) if diameters else 0.0
        std_d = round(float(np.std(diameters)), 3) if diameters else 0.0
        use_unit = req.unit if (req.pixel_size and req.pixel_size > 0) else "px"
        digest = hashlib.sha256(np.ascontiguousarray(image, dtype=np.float32).tobytes()).hexdigest()

        return {
            "engine": "vexel-python",
            "version": __version__,
            "model_ref": card.ref,
            "sha256": card.sha256,
            "image": {"width": w, "height": h, "sha256": digest},
            "unit": use_unit,
            "summary": [
                {"key": "count", "label": "实例计数 / Count", "value": len(objects), "unit": "", "kind": "count"},
                {"key": "mean_diameter", "label": "平均等效直径 / Mean D", "value": mean_d, "unit": use_unit, "kind": "length"},
                {"key": "std_diameter", "label": "直径标准差 / SD", "value": std_d, "unit": use_unit, "kind": "length"},
            ],
            "objects": objects,
            "shapes": shapes,
            "timing": {
                "inference_ms": round((t1 - t0) * 1000.0, 1),
                "postprocess_ms": round((t2 - t1) * 1000.0, 1),
                "total_ms": round((t2 - t0) * 1000.0, 1),
            },
        }


def register(app: Any, manager: DlRuntimeManager | None = None) -> DlRuntimeManager:
    """Attach Phase 2 Deep Learning HTTP endpoints to a FastAPI application."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    mgr = manager or DlRuntimeManager()

    @app.get("/api/v1/dl/capabilities")
    def dl_capabilities() -> dict[str, Any]:
        return mgr.capabilities()

    @app.post("/api/v1/dl/sam/predict")
    def dl_sam_predict(req: SamPredictRequest) -> dict[str, Any]:
        try:
            return mgr.predict_sam(req)
        except LookupError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/v1/dl/train/roi")
    def dl_train_roi(req: RoiTrainRequest) -> dict[str, Any]:
        try:
            state = mgr.submit_roi_train(req)
            return state.to_dict()
        except RuntimeError as e:
            raise HTTPException(status_code=429, detail=str(e)) from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.get("/api/v1/dl/train/jobs")
    def dl_train_jobs() -> dict[str, Any]:
        return {"jobs": mgr.list_jobs()}

    @app.get("/api/v1/dl/train/jobs/{job_id}")
    def dl_train_job_status(job_id: str) -> dict[str, Any]:
        state = mgr.get_job(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Unknown training job {job_id!r}")
        return state.to_dict()

    @app.get("/api/v1/dl/train/jobs/{job_id}/events")
    async def dl_train_job_events(job_id: str) -> Any:
        import asyncio
        import json as _json

        from fastapi.responses import StreamingResponse

        if mgr.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail=f"Unknown training job {job_id!r}")

        async def _event_stream() -> Any:
            last_sig = ""
            for _ in range(3600):  # up to ~30 min at 0.5s check cadence
                st = mgr.get_job(job_id)
                if st is None:
                    break
                payload = st.to_dict()
                sig = f"{payload.get('status')}:{payload.get('epoch')}:{payload.get('progress')}:{len(payload.get('history') or [])}"
                if sig != last_sig:
                    last_sig = sig
                    yield f"event: progress\ndata: {_json.dumps(payload, ensure_ascii=False)}\n\n"
                if payload.get("status") in ("completed", "failed", "cancelled"):
                    yield f"event: done\ndata: {_json.dumps(payload, ensure_ascii=False)}\n\n"
                    break
                await asyncio.sleep(0.5)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/v1/dl/train/jobs/{job_id}/cancel")
    def dl_train_job_cancel(job_id: str) -> dict[str, Any]:
        state = mgr.cancel_job(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Unknown training job {job_id!r}")
        return state.to_dict()

    @app.get("/api/v1/dl/train/jobs/{job_id}/onnx")
    def dl_train_job_onnx(job_id: str) -> Any:
        resolved = mgr.resolve_job_onnx(job_id)
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"ONNX artifact not available for job {job_id!r}")
        onnx_path, sha = resolved
        return FileResponse(
            path=str(onnx_path),
            media_type="application/octet-stream",
            filename=f"{job_id}.onnx",
            headers={"X-Vexel-Sha256": sha},
        )

    @app.post("/api/v1/dl/infer/instances")
    def dl_infer_instances(req: InstanceInferRequest) -> dict[str, Any]:
        try:
            return mgr.infer_instances(req)
        except LookupError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    return mgr


__all__ = [
    "DlRuntimeManager",
    "InstanceInferRequest",
    "RoiAnnotationPayload",
    "RoiTrainRequest",
    "SamPredictRequest",
    "register",
]
