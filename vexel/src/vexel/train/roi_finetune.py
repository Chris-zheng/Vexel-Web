"""Phase 2 Multi-ROI Few-Shot U-Net Fine-Tuning & Model Upgrade Engine.

Turns 1..N representative annotated ROIs (where every target particle inside each ROI has
been refined via delete / SAM add / closed-loop brush fill) into a verified, SHA-256-signed
ONNX instance segmentation model (``foreground``, ``boundary``, ``centre`` 3-channel heads)
compatible identically with both:

1. Local / remote Python ``vexel.runtime.instances.OnnxInstanceModel`` (CUDA / CoreML / CPU);
2. In-browser offline ``onnxruntime-web`` tiled inference.

Design highlights:
- **Zero full-image waste**: normalizes whole-image percentiles once, then extracts compact
  ROI crops only.
- **Leak-free spatial hold-out**: matches ``vexel.packs.sem.annotate.split_samples`` (with
  >= 3 ROIs holds back the median-count ROI; with 1–2 ROIs holds back the right 25% strip)
  and evaluates true object-level F1 / precision / recall / mean IoU / diameter error.
- **Transfer + LoRA ready**: optionally warm-starts from any installed model's ``best.pt``
  checkpoint, freezes early encoder blocks, and attaches a bottleneck LoRA adapter.
- **Boundary-focused patch sampling**: 50% of training crops are centered on instance
  boundaries/crevices so touching particles split cleanly after watershed.
- **Any task** (docs/plan_dl_platform.md D3): the task's heads (droplets *and* cells) and input
  channels; the loop is ``vexel.train.loop.fit``, the same as ``vexel.train.run``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import resource
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from vexel.runtime.instances import score, targets, to_instances
from vexel.train.job import ARCHS
from vexel.train.run import class_output
from vexel.train.tasks import TASKS

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
ALLOWED_LORA_RANKS = (0, 4, 8, 16)
ALLOWED_DEVICES = ("auto", "cuda", "mps", "cpu")
MAX_ONNX_BYTES = 50 * 1024 * 1024
TEST_FRACTION = 0.25


@dataclass
class RoiSample:
    """One fully-annotated representative training ROI."""

    roi_id: str
    box: tuple[int, int, int, int]  # (x0, y0, x1, y1) in full-image coordinates
    image: np.ndarray  # (H, W) float32 grey, or (C, H, W) for a task with C channels (raw or already normalised)
    labels: np.ndarray  # (H, W) int32 instances of the task's first head, or (k, H, W): one plane per head; 0 = background
    note: str = ""
    annotated: tuple[bool, ...] | None = None  # which heads were outlined (default: every plane given)
    classes: np.ndarray | None = None  # (H, W) class map of the first head: -1 unknown, 0 background, k class k (vexel.packs.sem.annotate)

    def planes(self) -> np.ndarray:
        """Labels as (k_given, H, W)."""
        return self.labels[None] if self.labels.ndim == 2 else self.labels

    def head_mask(self, k: int) -> np.ndarray:
        given = self.planes().shape[0]
        ann = self.annotated if self.annotated is not None else tuple(i < given for i in range(k))
        return np.array([bool(ann[i]) if i < len(ann) else False for i in range(k)], np.float32)

    def instances(self) -> int:
        return int(sum(len(np.unique(p)) - 1 for p in self.planes()))


@dataclass(frozen=True)
class RoiTrainConfig:
    """Allowlisted declarative configuration for Phase 2 Multi-ROI few-shot training."""

    model_id: str = "vexel-roi-custom"
    version: str = "1.0.0"
    task: str = "sem_particles"
    arch: str = "unet_xs"
    epochs: int = 24
    patch_size: int | None = None  # crop size (default: the task's finetune_patch)
    batch_size: int = 8
    lr: float = 2e-3
    crops_per_roi: int = 16
    freeze_encoder: bool = False
    freeze_levels: int = 3
    lora_rank: int = 0
    invert_prob: float = 0.2
    patience: int = 8
    max_seconds: float = 300.0
    seed: int = 0
    device: str = "auto"
    min_area: int | None = None  # smallest object of the first head (default: the task's)
    base_model_ref: str | None = None
    register_model: bool = True
    classes: tuple[str, ...] = ()  # names of the first head's classes 1..; two or more: the model gets a class output
    amp: bool = True  # mixed precision where it helps (vexel.train.run.precision)

    def validate(self) -> None:
        if not SAFE_ID_RE.match(self.model_id):
            raise ValueError("model_id must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
        if not SAFE_ID_RE.match(self.version):
            raise ValueError("version must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {sorted(TASKS)}, got {self.task!r}")
        if self.arch not in ARCHS:
            raise ValueError(f"arch must be one of {sorted(ARCHS)}, got {self.arch!r}")
        if not (1 <= self.epochs <= 120):
            raise ValueError(f"epochs must be in [1, 120], got {self.epochs}")
        if self.patch_size is not None and (not (64 <= self.patch_size <= 512) or self.patch_size % 16 != 0):
            raise ValueError(f"patch_size must be a multiple of 16 in [64, 512], got {self.patch_size}")
        if not (1 <= self.batch_size <= 32):
            raise ValueError(f"batch_size must be in [1, 32], got {self.batch_size}")
        if not (1e-5 <= self.lr <= 5e-2):
            raise ValueError(f"lr must be in [1e-5, 5e-2], got {self.lr}")
        if not (2 <= self.crops_per_roi <= 64):
            raise ValueError(f"crops_per_roi must be in [2, 64], got {self.crops_per_roi}")
        if self.lora_rank not in ALLOWED_LORA_RANKS:
            raise ValueError(f"lora_rank must be one of {ALLOWED_LORA_RANKS}, got {self.lora_rank}")
        if not (5.0 <= self.max_seconds <= 600.0):
            raise ValueError(f"max_seconds must be in [5, 600], got {self.max_seconds}")
        if self.device not in ALLOWED_DEVICES:
            raise ValueError(f"device must be one of {ALLOWED_DEVICES}, got {self.device!r}")
        if len(self.classes) > 16 or len(set(self.classes)) != len(self.classes):
            raise ValueError("classes: at most 16 different names")


@dataclass
class EpochTelemetry:
    epoch: int
    total_epochs: int
    train_loss: float
    val_loss: float
    val_f1: float
    val_mean_iou: float
    elapsed_sec: float
    lr: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoiTrainResult:
    out_dir: Path
    onnx_path: Path
    card: dict[str, Any]
    model_ref: str
    device: str
    arch: str
    parameters_m: float
    trainable_parameters_m: float
    epochs_run: int
    best_epoch: int
    best_val_loss: float
    scores: dict[str, float]
    elapsed_sec: float
    peak_rss_mb: float
    peak_vram_mb: float
    onnx_bytes: int
    onnx_sha256: str
    stopped: str  # "done" | "patience" | "time_limit" | "cancelled"
    registered: bool
    split_notes: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_ref": self.model_ref,
            "device": self.device,
            "arch": self.arch,
            "parameters_m": round(self.parameters_m, 3),
            "trainable_parameters_m": round(self.trainable_parameters_m, 3),
            "epochs_run": self.epochs_run,
            "best_epoch": self.best_epoch,
            "best_val_loss": round(self.best_val_loss, 5),
            "scores": self.scores,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "peak_vram_mb": round(self.peak_vram_mb, 1),
            "onnx_bytes": self.onnx_bytes,
            "onnx_sha256": self.onnx_sha256,
            "stopped": self.stopped,
            "registered": self.registered,
            "split_notes": self.split_notes,
            "card": self.card,
            "history": self.history,
        }


def resolve_device(preferred: str = "auto") -> str:
    import torch

    if preferred == "cpu":
        return "cpu"
    if preferred == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if preferred == "mps":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    import sys

    return float(usage) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(usage) / 1024.0


def rasterize_polygons_to_instances(
    shape: tuple[int, int],
    polygons: list[list[tuple[float, float]]],
    *,
    offset: tuple[int, int] = (0, 0),
    erode_touching: bool = False,
) -> np.ndarray:
    """Rasterize a list of ``(x, y)`` polygon contours into a clean ``int32`` instance label map.

    Each polygon gets a distinct sequential ID ``1..K``; smaller polygons are painted last so
    small particles nested near larger ones are never accidentally overwritten.
    """
    from skimage.draw import polygon as draw_polygon

    h, w = int(shape[0]), int(shape[1])
    ox, oy = int(offset[0]), int(offset[1])
    labels = np.zeros((h, w), dtype=np.int32)
    if not polygons or h <= 0 or w <= 0:
        return labels

    # Sort descending by bounding-box area so smaller instances paint on top cleanly
    prepared: list[tuple[float, np.ndarray, np.ndarray]] = []
    for pts in polygons:
        if len(pts) < 3:
            continue
        arr = np.asarray(pts, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2:
            continue
        xs = arr[:, 0] - ox
        ys = arr[:, 1] - oy
        if xs.max() < 0 or ys.max() < 0 or xs.min() >= w or ys.min() >= h:
            continue
        bbox_area = float((xs.max() - xs.min() + 1.0) * (ys.max() - ys.min() + 1.0))
        prepared.append((bbox_area, ys, xs))

    prepared.sort(key=lambda item: item[0], reverse=True)
    next_id = 1
    for _area, ys, xs in prepared:
        rr, cc = draw_polygon(ys, xs, shape=(h, w))
        if rr.size < 4:
            continue
        if erode_touching and labels[rr, cc].any():
            # Keep a clean 1-px separation on already-occupied pixels
            free = labels[rr, cc] == 0
            if free.sum() < 4:
                continue
            labels[rr[free], cc[free]] = next_id
        else:
            labels[rr, cc] = next_id
        next_id += 1
    return labels


def split_roi_samples(rois: list[RoiSample]) -> tuple[list[RoiSample], list[RoiSample], list[str]]:
    """Leak-free spatial hold-out split matching ``vexel.packs.sem.annotate.split_samples``.
    Regions annotated in part (unknown pixels in their class map) always train: scored on, their
    unmarked particles would count as false detections."""

    def says_something(r: RoiSample) -> bool:  # an instance, or (a partial region) painted background
        return int(r.labels.max()) > 0 or (r.classes is not None and bool((r.classes == 0).any()))

    def partial(r: RoiSample) -> bool:
        return r.classes is not None and bool((r.classes < 0).any())

    valid = [r for r in rois if r.image.size > 0 and r.planes().shape[-2:] == r.image.shape[-2:] and says_something(r)]
    if not any(int(r.labels.max()) > 0 for r in valid):
        raise ValueError("No valid training ROIs with at least one annotated instance.")

    train_list: list[RoiSample] = [r for r in valid if partial(r)]
    val_list: list[RoiSample] = []
    notes: list[str] = [f"{len(train_list)} partly annotated region(s) train only."] if train_list else []
    full = [r for r in valid if not partial(r)]

    if len(full) >= 3:
        counts = [r.instances() for r in full]
        order = sorted(range(len(full)), key=lambda i: counts[i])
        held_idx = order[len(order) // 2]
        for i, r in enumerate(full):
            (val_list if i == held_idx else train_list).append(r)
        notes.append(f"Held back ROI {full[held_idx].roi_id} ({counts[held_idx]} instances) for unseen validation.")
    else:
        for r in full:
            w = r.labels.shape[-1]
            cut = int(round(w * (1.0 - TEST_FRACTION))) if w >= 96 else w
            x0, y0, x1, y1 = r.box
            left_lab = r.labels[..., :cut]
            right_lab = r.labels[..., cut:]
            if cut < w and int(left_lab.max()) > 0:
                # the strip is held back even when it holds no particle: it still tests false detections.
                # (Never the same pixels in both lists: validating on training data hides overfitting.)
                cm = r.classes
                train_list.append(RoiSample(f"{r.roi_id}_train", (x0, y0, x0 + cut, y1), r.image[..., :cut], left_lab, r.note, r.annotated,
                                            None if cm is None else cm[:, :cut]))  # fmt: skip
                val_list.append(RoiSample(f"{r.roi_id}_val", (x0 + cut, y0, x1, y1), r.image[..., cut:], right_lab, r.note, r.annotated,
                                          None if cm is None else cm[:, cut:]))  # fmt: skip
            else:
                train_list.append(r)
        if full:
            notes.append("Held back the right 25% spatial strip of each ROI (where >=96 px wide) for validation.")
    if not val_list:
        val_list = list(train_list)
        notes.append("No region wide enough to hold a strip back: validation reuses the training regions (scores are optimistic).")
    return train_list, val_list, notes


def _pad_roi_to_min_size(img: np.ndarray, lab: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetrically pad small ROIs to at least ``size x size`` while renumbering mirrored instances.
    ``img`` (H, W) or (C, H, W); ``lab`` (H, W) or (k, H, W), each plane renumbered on its own."""
    from scipy import ndimage as ndi

    h, w = img.shape[-2:]
    ph, pw = max(0, size - h), max(0, size - w)
    if ph == 0 and pw == 0:
        return img, lab
    lead = ((0, 0),) * (img.ndim - 2)
    img_p = np.pad(img, lead + ((0, ph), (0, pw)), mode="symmetric")
    if lab.ndim == 3:
        return img_p, np.stack([_pad_roi_to_min_size(img[..., :, :] if img.ndim == 2 else img[0], plane, size)[1] for plane in lab])
    big = np.pad(lab, ((0, ph), (0, pw)), mode="symmetric")
    copy = np.ones(big.shape, dtype=bool)
    copy[: lab.shape[0], : lab.shape[1]] = False
    big[copy & (big > 0)] += int(lab.max())
    out_lab = np.zeros_like(big, dtype=np.int32)
    n = 0
    for i, sl in enumerate(ndi.find_objects(big), start=1):
        if sl is None:
            continue
        pieces, k = ndi.label(big[sl] == i)
        m = pieces > 0
        out_lab[sl][m] = pieces[m] + n
        n += k
    return img_p, out_lab


def _sample_roi_crops(
    rois: list[RoiSample],
    patch_size: int,
    crops_per_roi: int,
    rng: np.random.Generator,
    *,
    boundary_focus_ratio: float = 0.5,
    heads: int = 1,
    extras: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(N, C, P, P)`` inputs, ``(N, 3 k, P, P)`` instance targets for the task's ``heads``
    (``extras``: then the two ``vexel.train.run.class_extras`` channels of the first head) and the
    ``(N, k)`` mask of annotated heads, with boundary focus (on any annotated head's outline)."""
    from vexel.train.run import class_extras

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    half = patch_size // 2

    for r in rois:
        mask = r.head_mask(heads)
        planes = r.planes()
        img, lab = _pad_roi_to_min_size(r.image, planes, patch_size)
        if img.ndim == 2:
            img = img[None]
        h, w = img.shape[-2:]
        tmap = np.concatenate([targets(lab[j]) if j < len(lab) and mask[j] else np.zeros((3, h, w), np.float32) for j in range(heads)])
        if extras:
            cm = None
            if r.classes is not None:
                ph, pw = h - r.classes.shape[0], w - r.classes.shape[1]
                cm = np.pad(r.classes, ((0, ph), (0, pw)), mode="symmetric") if ph or pw else r.classes
            tmap = np.concatenate([tmap, class_extras(cm, (h, w))])
        edge = np.zeros((h, w), bool)
        for j in range(heads):
            if mask[j]:
                edge |= tmap[3 * j + 1] > 0.5
        by, bx = np.nonzero(edge)
        has_boundary = len(by) > 0

        for idx in range(crops_per_roi):
            use_boundary = has_boundary and (idx < int(round(crops_per_roi * boundary_focus_ratio)))
            if use_boundary:
                pick = int(rng.integers(0, len(by)))
                cy, cx = int(by[pick]), int(bx[pick])
                jitter_y = int(rng.integers(-half // 2, half // 2 + 1))
                jitter_x = int(rng.integers(-half // 2, half // 2 + 1))
                y0 = max(0, min(h - patch_size, cy - half + jitter_y))
                x0 = max(0, min(w - patch_size, cx - half + jitter_x))
            else:
                y0 = int(rng.integers(0, h - patch_size + 1))
                x0 = int(rng.integers(0, w - patch_size + 1))
            xs.append(img[:, y0 : y0 + patch_size, x0 : x0 + patch_size].astype(np.float32))
            ys.append(tmap[:, y0 : y0 + patch_size, x0 : x0 + patch_size].astype(np.float32))
            ms.append(mask)

    return np.stack(xs), np.stack(ys), np.stack(ms)


def _augment_batch(x, y, invert_prob: float = 0.2):  # noqa: ANN001
    """Microscopy-safe D4 dihedral + contrast/gamma/noise augmentation (contrast per channel)."""
    import torch

    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if torch.rand(1).item() < 0.5:
        x, y = x.flip(3), y.flip(3)
    if invert_prob > 0 and torch.rand(1).item() < invert_prob:
        x = 1.0 - x
    b, c = x.shape[0], x.shape[1]
    gain = 1.0 + 0.25 * (torch.rand(b, c, 1, 1, device=x.device) - 0.5)
    shift = 0.12 * (torch.rand(b, c, 1, 1, device=x.device) - 0.5)
    noise = torch.randn_like(x) * 0.025
    return (x * gain + shift + noise).clamp(-0.5, 1.5), y


def _resolve_base_checkpoint(base_model_ref: str | None) -> Path | None:
    """Safely locate ``best.pt`` for an installed model reference under ``models_dir()``."""
    if not base_model_ref or "@" not in base_model_ref:
        return None
    model_id, version = base_model_ref.split("@", 1)
    if not SAFE_ID_RE.match(model_id) or not SAFE_ID_RE.match(version):
        raise ValueError(f"Invalid base_model_ref {base_model_ref!r}")
    from vexel.plugins import models_dir

    root = models_dir().resolve()
    ckpt = (root / model_id / version / "best.pt").resolve()
    if not ckpt.is_relative_to(root):
        raise ValueError("base_model_ref escaped models directory")
    return ckpt if ckpt.is_file() else None


def _predict_single_roi(model, img_norm: np.ndarray, dev: str) -> np.ndarray:  # noqa: ANN001
    """Predict ``(3 k, H, W)`` sigmoid maps on an arbitrary-sized ROI ((H, W) or (C, H, W)) with multiple-of-16 padding."""
    import torch

    img = img_norm[None] if img_norm.ndim == 2 else img_norm
    h, w = img.shape[-2:]
    ph, pw = -h % 16, -w % 16
    padded = np.pad(img, ((0, 0), (0, ph), (0, pw)), mode="reflect") if (ph or pw) else img
    t = torch.from_numpy(padded[None].astype(np.float32)).to(dev)
    with torch.no_grad():
        logits = model(t)
        maps = torch.sigmoid(logits)[0, :, :h, :w].float().cpu().numpy()
    return maps


def _export_roi_onnx(model, out_path: Path, channels: int = 1) -> tuple[Path, str, int]:  # noqa: ANN001
    """Export U-Net to verified ONNX ``(N, C, H, W) -> (N, 3 k, H, W)`` with opset 17 fallback."""
    import torch

    cpu_model = model.cpu().eval()
    dummy = torch.rand(1, channels, 128, 160)
    try:
        batch = torch.export.Dim("batch", min=1, max=64)
        h_dim = torch.export.Dim("h", min=1, max=512)
        w_dim = torch.export.Dim("w", min=1, max=512)
        torch.onnx.export(
            cpu_model,
            (dummy,),
            str(out_path),
            input_names=["image"],
            output_names=["maps"],
            dynamo=True,
            dynamic_shapes={"x": {0: batch, 2: 16 * h_dim, 3: 16 * w_dim}},
            external_data=False,
        )
    except Exception:
        # Fallback to legacy TorchScript exporter if onnxscript is unavailable on remote host
        torch.onnx.export(
            cpu_model,
            (dummy,),
            str(out_path),
            input_names=["image"],
            output_names=["maps"],
            dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "maps": {0: "batch", 2: "height", 3: "width"}},
            opset_version=17,
            dynamo=False,
        )

    raw_bytes = out_path.read_bytes()
    size_bytes = len(raw_bytes)
    if size_bytes > MAX_ONNX_BYTES:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"Exported ONNX ({size_bytes} bytes) exceeds 50 MB policy limit.")
    sha = hashlib.sha256(raw_bytes).hexdigest()

    # Cross-verify against onnxruntime if installed on this machine
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        t = torch.rand(1, channels, 128, 160)
        with torch.no_grad():
            ref = cpu_model(t).numpy()
        got = sess.run(None, {"image": t.numpy()})[0]
        if not np.allclose(ref, got, atol=1e-3):
            raise RuntimeError(f"ONNX export mismatch vs PyTorch: max abs diff {np.abs(ref - got).max():.2e}")
    except ImportError:
        pass

    return out_path, sha, size_bytes


def _write_roi_acceptance(out_dir: Path, samples: list[RoiSample], min_area: int | tuple[int, ...]) -> dict[str, Any]:
    """Write ``acceptance.npz`` from the ROI crops so imported models self-verify identically."""
    from vexel.runtime.instances import OnnxInstanceModel
    from vexel.runtime.model_store import ACCEPTANCE, CARD, TOLERANCE, WEIGHTS, sha256

    try:
        model = OnnxInstanceModel(str(out_dir / WEIGHTS), tile=512, overlap=64, device="cpu")
    except Exception:
        return {}

    areas = (min_area,) if isinstance(min_area, int) else tuple(min_area)
    images, maps_u8, counts = [], [], []
    chosen = samples[:3]
    for s in chosen:
        # Crop/pad to fixed 128x128 for fast deterministic acceptance checks
        img, _ = _pad_roi_to_min_size(s.image, s.labels, 128)
        patch = img[..., :128, :128].astype(np.float32)
        m = model.maps(patch)
        images.append(patch)
        maps_u8.append(np.rint(np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8))
        counts.append([int(to_instances(m[3 * k : 3 * k + 3], min_area=a).max()) for k, a in enumerate(areas)])

    np.savez_compressed(
        out_dir / ACCEPTANCE,
        images=np.stack(images),
        maps=np.stack(maps_u8),
        counts=np.array(counts, dtype=np.int32),
    )
    entry = {
        "file": ACCEPTANCE,
        "sha256": sha256(out_dir / ACCEPTANCE),
        "tolerance": TOLERANCE,
        "images": len(chosen),
        "counts": counts,
    }
    card_path = out_dir / CARD
    card_json = json.loads(card_path.read_text(encoding="utf-8"))
    card_json["acceptance"] = entry
    card_path.write_text(json.dumps(card_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry


def _normalise_rois(rois: list[RoiSample], already_normalised: bool, full_image_percentiles: tuple[float, float] | None) -> list[RoiSample]:
    """Whole-image 0.5/99.5 % levels (given, or over all regions), for each channel on its own."""
    if already_normalised:
        return list(rois)
    imgs = [r.image.astype(np.float32) for r in rois]
    multi = imgs[0].ndim == 3
    if full_image_percentiles is not None and not multi:
        levels = [full_image_percentiles]
    elif multi:
        levels = [tuple(np.percentile(np.concatenate([im[c].ravel() for im in imgs]), (0.5, 99.5))) for c in range(imgs[0].shape[0])]
    else:
        levels = [tuple(np.percentile(np.concatenate([im.ravel() for im in imgs]), (0.5, 99.5)))]
    out = []
    for r, im in zip(rois, imgs):
        chans = im if multi else im[None]
        n = np.stack([np.clip((ch - lo) / max(float(hi - lo), 1e-6), -0.5, 1.5) for ch, (lo, hi) in zip(chans, levels)]).astype(np.float32)
        out.append(RoiSample(r.roi_id, r.box, n if multi else n[0], r.labels.astype(np.int32), r.note, r.annotated, r.classes))
    return out


def _roi_scores(model, rois: list[RoiSample], dev: str, areas: tuple[int, ...], heads: tuple[str, ...]) -> dict[str, float]:  # noqa: ANN001
    """Object scores on whole regions, per annotated head; with several heads the keys carry the
    head's name and the unprefixed keys are the mean over heads."""
    keys = ("f1", "precision", "recall", "mean_iou", "merged", "split", "count_error", "diameter_error")
    per: dict[int, list[dict[str, float]]] = {k: [] for k in range(len(heads))}
    for r in rois:
        maps = _predict_single_roi(model, r.image, dev)
        mask, planes = r.head_mask(len(heads)), r.planes()
        for k in range(len(heads)):
            if mask[k] and k < len(planes):
                per[k].append(score(planes[k], to_instances(maps[3 * k : 3 * k + 3], min_area=areas[k])).as_dict())
    out: dict[str, float] = {}
    means = {k: {key: float(np.mean([row[key] for row in rows])) for key in keys} for k, rows in per.items() if rows}
    if not means:
        return out
    if len(heads) > 1:
        for k, m in means.items():
            out |= {f"{heads[k]}_{key}": round(v, 4) for key, v in m.items()}
    out |= {key: round(float(np.mean([m[key] for m in means.values()])), 4) for key in keys}
    return out


def class_accuracy(model, rois: list[RoiSample], dev: str, area: int, k_heads: int, n_cls: int) -> float | None:  # noqa: ANN001
    """Share of the outlined particles (of a known class) whose found particle (IoU >= 0.5) has
    the right class; None without classes."""
    from vexel.runtime.instances import instance_classes

    right = total = 0
    for r in rois:
        if r.classes is None or n_cls < 2:
            continue
        maps = _predict_single_roi(model, r.image, dev)
        truth = r.planes()[0]
        found = to_instances(maps[:3], min_area=area)
        got = instance_classes(found, maps[3 * k_heads : 3 * k_heads + n_cls])
        for t in np.unique(truth[truth > 0]):
            obj = truth == t
            c = np.bincount(r.classes[obj][r.classes[obj] > 0]).argmax() if (r.classes[obj] > 0).any() else 0
            if not c:
                continue
            total += 1
            f = np.bincount(found[obj]).argmax()
            if f and ((found == f) & obj).sum() / ((found == f) | obj).sum() >= 0.5 and got[f] == c:
                right += 1
    return right / total if total else None


def _load_base(model, ckpt_path: Path, dev: str) -> list[str]:  # noqa: ANN001
    """Copy every weight whose shape matches (a base model with other heads or channels still
    gives its encoder; with other classes, the leading outputs of the last layer:
    ``vexel.train.run.load_partial``); returns what was left at its initial value."""
    import torch

    from vexel.train.run import load_partial

    return load_partial(model, torch.load(ckpt_path, map_location=dev, weights_only=True))


def finetune_from_rois(
    rois: list[RoiSample],
    config: RoiTrainConfig,
    out_dir: str | Path,
    *,
    already_normalised: bool = False,
    full_image_percentiles: tuple[float, float] | None = None,
    on_epoch: Callable[[EpochTelemetry], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> RoiTrainResult:
    """Fine-tune a Vexel U-Net instance segmenter on 1..N annotated ROIs and export ONNX."""
    import torch

    from vexel.plugins import Dataset, ModelCard, models_dir
    from vexel.train.loop import FitConfig, Part, Pool, fit
    from vexel.train.unet import build, parameters_m, trainable_parameters_m

    config.validate()
    t0 = time.monotonic()
    dev = resolve_device(config.device)
    task = TASKS[config.task]
    k = len(task.heads)
    areas = ((config.min_area or task.min_area[0]),) + tuple(task.min_area[1:])
    patch = config.patch_size or task.finetune_patch
    norm_rois = _normalise_rois(rois, already_normalised, full_image_percentiles)
    for r in norm_rois:
        c = 1 if r.image.ndim == 2 else r.image.shape[0]
        if c != task.channels:
            raise ValueError(f"task {config.task} takes {task.channels} channel(s); region {r.roi_id} has {c}")

    train_rois, val_rois, split_notes = split_roi_samples(norm_rois)
    n_cls = len(config.classes) if len(config.classes) >= 2 else 0
    extras = n_cls > 0 or any(r.classes is not None for r in norm_rois)
    rng = np.random.default_rng(config.seed)
    xt, yt, mt = _sample_roi_crops(train_rois, patch, config.crops_per_roi, rng, boundary_focus_ratio=0.55, heads=k, extras=extras)
    xv, yv, mv = _sample_roi_crops(val_rois, patch, max(4, config.crops_per_roi // 2), rng, boundary_focus_ratio=0.35, heads=k, extras=extras)
    missing = [task.heads[j] for j in range(k) if not mt[:, j].any()]
    if missing:
        split_notes.append(f"No region outlines {', '.join(missing)}: that head is not trained here.")

    torch.manual_seed(config.seed)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Build the task's U-Net, optionally warm-start from a checkpoint safely (`weights_only=True`), then attach LoRA
    model = build(config.arch, out_channels=task.out_channels + n_cls, lora_rank=0, in_channels=task.channels).to(dev)
    ckpt_path = _resolve_base_checkpoint(config.base_model_ref)
    if ckpt_path is not None:
        fresh = _load_base(model, ckpt_path, dev)
        split_notes.append(f"Warm-started weights from {config.base_model_ref}."
                           + (f" Not taken from it (other heads or channels): {', '.join(fresh)}." if fresh else ""))  # fmt: skip
    if config.freeze_encoder:
        model.freeze_encoder(levels=config.freeze_levels)
    if config.lora_rank > 0:
        model.set_lora_adapter(config.lora_rank)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        for p in model.head.parameters():
            p.requires_grad = True
        trainable = [p for p in model.parameters() if p.requires_grad]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_pt = out / "best.pt"
    history: list[dict[str, Any]] = []
    last = {"f1": 0.0, "mean_iou": 0.0}
    best_seen = [math.inf]

    def epoch_done(e) -> dict[str, Any]:  # noqa: ANN001
        # held-out object-level metrics periodically, on the final epoch and on every new best
        if e.epoch == 1 or e.epoch % 4 == 0 or e.epoch == config.epochs or e.val_loss < best_seen[0]:
            sc = _roi_scores(model, val_rois, dev, areas, task.heads)
            last["f1"], last["mean_iou"] = sc.get("f1", 0.0), sc.get("mean_iou", 0.0)
            model.train()
        best_seen[0] = min(best_seen[0], e.val_loss)
        telem = EpochTelemetry(epoch=e.epoch, total_epochs=e.total_epochs, train_loss=round(e.train_loss, 5), val_loss=round(e.val_loss, 5),
                               val_f1=round(last["f1"], 4), val_mean_iou=round(last["mean_iou"], 4), elapsed_sec=e.elapsed_sec, lr=round(e.lr, 6))  # fmt: skip
        history.append(telem.to_dict())
        if on_epoch is not None:
            on_epoch(telem)
        return {}

    invert = config.invert_prob if task.invert > 0 else 0.0  # brightfield droplets never flip polarity
    cfg = FitConfig(epochs=config.epochs, batch=config.batch_size, lr=config.lr, pct_start=0.15, patience=config.patience,
                    max_seconds=config.max_seconds, amp=config.amp, clip=2.0, val_batch=config.batch_size, sort=False)  # fmt: skip
    f = fit(model, Pool([Part(xt, yt, mt)]), Pool([Part(xv, yv, mv)]), cfg, best_pt, dev=dev, augment=lambda x, y: _augment_batch(x, y, invert),
            rng=rng, t0=t0, on_epoch=epoch_done, cancel=cancel_event, params=trainable)  # fmt: skip
    best_loss = f.best_val_loss
    stopped = f.stopped

    # Final held-out object-level benchmark across validation ROIs
    final_scores = _roi_scores(model, val_rois, dev, areas, task.heads)
    acc = class_accuracy(model, val_rois, dev, areas[0], k, n_cls)
    if acc is not None:
        final_scores["class_accuracy"] = round(acc, 4)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if dev == "cuda" else 0.0
    )
    peak_rss = _peak_rss_mb()

    onnx_path, onnx_sha, onnx_bytes = _export_roi_onnx(model, out / "model.onnx", task.channels)
    elapsed = time.monotonic() - t0

    norm = "whole image to its 0.5/99.5 % levels (vexel.runtime.instances.normalise)" + (", each channel on its own" if task.channels > 1 else "")
    card_obj = ModelCard(
        id=config.model_id,
        version=config.version,
        task="segment.instances",
        framework="onnx",
        license="Local-User-Owned",
        training_data=(
            Dataset(
                name=f"Multi-ROI human-in-the-loop annotations ({len(norm_rois)} ROIs, {config.arch})",
                license="Local-User-Owned",
            ),
        ),
        file="model.onnx",
        sha256=onnx_sha,
        input={"channels": task.channels, "normalise": norm, "multiple_of": 16},
        output={
            "heads": list(task.heads),
            "maps": ["foreground", "boundary", "centre"],
            "activation": "sigmoid",
            "min_area_px": list(areas),
            "postprocess": "vexel.runtime.instances.to_instances",
        } | class_output(list(config.classes)),
        description=(
            f"Phase 2 ROI fine-tuned U-Net ({config.arch}, lora_rank={config.lora_rank}, "
            f"freeze_encoder={config.freeze_encoder}); held-out F1={final_scores.get('f1', 0):.3f}, "
            f"mIoU={final_scores.get('mean_iou', 0):.3f}"
        ),
    )
    card_dict = card_obj.to_json()
    card_dict["trained"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    card_dict["validation_objects"] = final_scores
    (out / "card.json").write_text(json.dumps(card_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write acceptance.npz so model_store verification works offline
    _write_roi_acceptance(out, val_rois + train_rois, areas)
    card_dict = json.loads((out / "card.json").read_text(encoding="utf-8"))

    metrics_payload = {
        "config": asdict(config),
        "device": dev,
        "precision": f.precision,
        "parameters_m": round(parameters_m(model), 3),
        "trainable_parameters_m": round(trainable_parameters_m(model), 3),
        "epochs_run": len(history),
        "best_epoch": f.best_epoch,
        "best_val_loss": round(best_loss, 5) if math.isfinite(best_loss) else None,
        "validation_objects": final_scores,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_mb": round(peak_rss, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "onnx_bytes": onnx_bytes,
        "onnx_sha256": onnx_sha,
        "stopped": stopped,
        "split_notes": split_notes,
        "history": history,
    }
    (out / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    registered = False
    if config.register_model:
        try:
            from vexel.runtime.model_store import register_installed, unregister

            root = models_dir().resolve()
            dest = (root / config.model_id / config.version).resolve()
            if not dest.is_relative_to(root):
                raise ValueError("Model install path escaped models_dir")
            if dest.exists():
                unregister(card_obj.ref)
                shutil.rmtree(dest)
            dest.mkdir(parents=True, exist_ok=True)
            for fname in ("model.onnx", "card.json", "metrics.json", "acceptance.npz", "best.pt"):
                src_f = out / fname
                if src_f.is_file():
                    shutil.copy2(src_f, dest / fname)
            register_installed()
            registered = True
        except Exception:
            registered = False

    return RoiTrainResult(
        out_dir=out,
        onnx_path=onnx_path,
        card=card_dict,
        model_ref=card_obj.ref,
        device=dev,
        arch=config.arch,
        parameters_m=parameters_m(model),
        trainable_parameters_m=trainable_parameters_m(model),
        epochs_run=len(history),
        best_epoch=f.best_epoch,
        best_val_loss=best_loss if math.isfinite(best_loss) else 0.0,
        scores=final_scores,
        elapsed_sec=elapsed,
        peak_rss_mb=peak_rss,
        peak_vram_mb=peak_vram_mb,
        onnx_bytes=onnx_bytes,
        onnx_sha256=onnx_sha,
        stopped=stopped,
        registered=registered,
        split_notes=split_notes,
        history=history,
    )


__all__ = [
    "ALLOWED_DEVICES",
    "ALLOWED_LORA_RANKS",
    "EpochTelemetry",
    "RoiSample",
    "RoiTrainConfig",
    "RoiTrainResult",
    "class_accuracy",
    "finetune_from_rois",
    "rasterize_polygons_to_instances",
    "resolve_device",
    "split_roi_samples",
]
