"""Remote Performance Benchmark Suite for Vexel Phase 2 Deep Learning Architecture.

Measures real end-to-end training & tiled ONNX inference performance on the host machine
(CUDA GPU, Apple MPS, or multi-core CPU):
1. Hardware & runtime capability probe (PyTorch device, GPU name/VRAM, ONNX providers);
2. Multi-ROI Few-Shot Fine-Tuning benchmark across architectures (``unet_xs``, ``unet_s``,
   ``unet_m``) and modes (full vs frozen-encoder + LoRA), recording elapsed time, peak
   RAM/VRAM, ONNX size, and true held-out object-level F1 / mIoU / merge / split errors;
3. Tiled ONNX inference + watershed throughput benchmark across image resolutions
   (e.g. 512x512, 1024x1024, 2048x2048);
4. Optional SAM 2.1 ONNX cold-encode vs cached-decode click latency (if SAM is installed).
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TrainBenchRow:
    arch: str
    mode: str
    device: str
    epochs: int
    patch_size: int
    parameters_m: float
    trainable_parameters_m: float
    elapsed_sec: float
    ms_per_epoch: float
    peak_rss_mb: float
    peak_vram_mb: float
    onnx_mb: float
    val_f1: float
    val_mean_iou: float
    val_merged: float
    val_split: float
    val_diameter_error: float


@dataclass
class InferBenchRow:
    arch: str
    image_size: int
    tile_size: int
    onnx_ms: float
    watershed_ms: float
    total_ms: float
    mpix_per_sec: float
    objects_found: int
    f1_vs_truth: float
    mean_iou_vs_truth: float


@dataclass
class BenchmarkReport:
    environment: dict[str, Any]
    training: list[TrainBenchRow] = field(default_factory=list)
    inference: list[InferBenchRow] = field(default_factory=list)
    sam_prompt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment": self.environment,
            "training": [asdict(r) for r in self.training],
            "inference": [asdict(r) for r in self.inference],
            "sam_prompt": self.sam_prompt,
        }


def probe_environment(preferred_device: str = "auto") -> dict[str, Any]:
    """Collect hardware, PyTorch, ONNX Runtime, and installed-model readiness telemetry."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "torch_available": False,
        "device": "cpu",
        "cuda_available": False,
        "mps_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "onnxruntime_available": False,
        "onnx_providers": [],
        "sam_installed": False,
    }
    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = bool(torch.backends.mps.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024.0**3), 2)
        from vexel.train.roi_finetune import resolve_device

        info["device"] = resolve_device(preferred_device)
    except ImportError:
        pass

    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        info["onnxruntime_available"] = True
        info["onnxruntime_version"] = ort.__version__
        info["onnx_providers"] = list(ort.get_available_providers())
    except ImportError:
        pass

    try:
        from vexel.runtime.model_store import prompt_models

        info["sam_installed"] = len(prompt_models()) > 0
    except Exception:
        pass

    return info


def _build_synthetic_rois(scene_size: int = 512, roi_size: int = 192, seed: int = 42):
    from vexel.synthetic.particles import sample
    from vexel.train.roi_finetune import RoiSample

    img, lab, _spec = sample(scene_size, seed=seed, layout="overlapping")
    coords = [
        (16, 16, 16 + roi_size, 16 + roi_size),
        (scene_size - roi_size - 16, 24, scene_size - 16, 24 + roi_size),
        (scene_size // 2 - roi_size // 2, scene_size - roi_size - 16, scene_size // 2 + roi_size // 2, scene_size - 16),
    ]
    rois = [
        RoiSample(
            roi_id=f"bench_roi_{idx + 1}",
            box=box,
            image=img[box[1] : box[3], box[0] : box[2]].copy(),
            labels=lab[box[1] : box[3], box[0] : box[2]].copy(),
        )
        for idx, box in enumerate(coords)
    ]
    lo, hi = np.percentile(img, (0.5, 99.5))
    return img, lab, rois, (float(lo), float(hi))


def run_benchmark(
    *,
    archs: tuple[str, ...] = ("unet_xs", "unet_s"),
    modes: tuple[str, ...] = ("scratch", "freeze_lora"),
    epochs: int = 16,
    patch_size: int = 160,
    infer_sizes: tuple[int, ...] = (512, 1024),
    device: str = "auto",
    seed: int = 42,
    out_json: str | Path | None = None,
) -> BenchmarkReport:
    """Execute the full Phase 2 training + tiled ONNX inference benchmark."""
    from vexel.runtime.instances import OnnxInstanceModel, score, to_instances
    from vexel.synthetic.particles import sample
    from vexel.train.roi_finetune import RoiTrainConfig, finetune_from_rois

    env = probe_environment(device)
    report = BenchmarkReport(environment=env)
    if not env["torch_available"]:
        raise RuntimeError("PyTorch is required for Phase 2 training benchmark (`uv sync --extra train --extra sem`).")

    _scene_img, _scene_lab, rois, pct = _build_synthetic_rois(scene_size=512, roi_size=192, seed=seed)

    with tempfile.TemporaryDirectory(prefix="vexel-phase2-bench-") as tmp:
        tmp_root = Path(tmp)
        exported_by_arch: dict[str, Path] = {}

        for arch in archs:
            for mode in modes:
                freeze = mode == "freeze_lora"
                lora_rank = 8 if mode == "freeze_lora" else 0
                cfg = RoiTrainConfig(
                    model_id=f"bench-{arch}-{mode}",
                    version="0.1",
                    arch=arch,
                    epochs=epochs,
                    patch_size=patch_size,
                    batch_size=8,
                    crops_per_roi=12,
                    freeze_encoder=freeze,
                    lora_rank=lora_rank,
                    patience=0,
                    seed=seed,
                    device=device,
                    register_model=False,
                )
                res = finetune_from_rois(
                    rois,
                    cfg,
                    tmp_root / f"{arch}_{mode}",
                    full_image_percentiles=pct,
                )
                report.training.append(
                    TrainBenchRow(
                        arch=arch,
                        mode=mode,
                        device=res.device,
                        epochs=res.epochs_run,
                        patch_size=patch_size,
                        parameters_m=round(res.parameters_m, 3),
                        trainable_parameters_m=round(res.trainable_parameters_m, 3),
                        elapsed_sec=round(res.elapsed_sec, 2),
                        ms_per_epoch=round((res.elapsed_sec * 1000.0) / max(1, res.epochs_run), 1),
                        peak_rss_mb=round(res.peak_rss_mb, 1),
                        peak_vram_mb=round(res.peak_vram_mb, 1),
                        onnx_mb=round(res.onnx_bytes / (1024.0 * 1024.0), 2),
                        val_f1=float(res.scores.get("f1", 0.0)),
                        val_mean_iou=float(res.scores.get("mean_iou", 0.0)),
                        val_merged=float(res.scores.get("merged", 0.0)),
                        val_split=float(res.scores.get("split", 0.0)),
                        val_diameter_error=float(res.scores.get("diameter_error", 0.0)),
                    )
                )
                if arch not in exported_by_arch:
                    exported_by_arch[arch] = res.onnx_path

        if env["onnxruntime_available"]:
            for arch, onnx_path in exported_by_arch.items():
                model = OnnxInstanceModel(str(onnx_path), tile=512, overlap=48, device=None if device != "cpu" else "cpu")
                for sz in infer_sizes:
                    test_img, test_truth, _ = sample(sz, seed=seed + 999 + sz, layout="overlapping")
                    t_inf0 = time.perf_counter()
                    maps = model.maps(test_img)
                    t_inf1 = time.perf_counter()
                    pred = to_instances(maps[:3], min_area=12)
                    t_ws1 = time.perf_counter()
                    sc = score(test_truth, pred)
                    onnx_ms = (t_inf1 - t_inf0) * 1000.0
                    ws_ms = (t_ws1 - t_inf1) * 1000.0
                    tot_ms = (t_ws1 - t_inf0) * 1000.0
                    mpix_s = (sz * sz / 1e6) / max(tot_ms / 1000.0, 1e-6)
                    report.inference.append(
                        InferBenchRow(
                            arch=arch,
                            image_size=sz,
                            tile_size=512,
                            onnx_ms=round(onnx_ms, 1),
                            watershed_ms=round(ws_ms, 1),
                            total_ms=round(tot_ms, 1),
                            mpix_per_sec=round(mpix_s, 2),
                            objects_found=int(pred.max()),
                            f1_vs_truth=round(sc.f1, 4),
                            mean_iou_vs_truth=round(sc.mean_iou, 4),
                        )
                    )

        # Optional SAM 2.1 ONNX latency check when installed
        if env["sam_installed"]:
            try:
                from vexel.runtime.prompt import load as load_sam

                sam = load_sam()
                if sam is not None:
                    img512, _, _ = sample(512, seed=seed + 7)
                    t0 = time.perf_counter()
                    r1 = sam.predict(img512, [(256.0, 256.0)], [1], crop=(0, 0, 512, 512))
                    t1 = time.perf_counter()
                    r2 = sam.predict(img512, [(256.0, 256.0), (260.0, 260.0)], [1, 1], crop=(0, 0, 512, 512))
                    t2 = time.perf_counter()
                    report.sam_prompt = {
                        "ref": sam.ref,
                        "cold_encode_and_decode_ms": round((t1 - t0) * 1000.0, 1),
                        "cached_click_decode_ms": round((t2 - t1) * 1000.0, 1),
                        "best_iou": round(float(r2.iou[r2.best]), 4),
                        "first_iou": round(float(r1.iou[r1.best]), 4),
                    }
            except Exception as exc:
                report.sam_prompt = {"error": str(exc)}

    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def format_benchmark_report(report: BenchmarkReport) -> str:
    env = report.environment
    lines = [
        "=== Vexel Phase 2 Deep Learning Benchmark ===",
        f"Host: {env.get('platform')} | Python {env.get('python')} | CPUs={env.get('cpu_count')}",
        f"PyTorch: {env.get('torch_version', 'N/A')} | Device={env.get('device')} | GPU={env.get('gpu_name') or 'None'} ({env.get('gpu_vram_gb') or 0} GB)",
        f"ONNXRuntime: {env.get('onnxruntime_version', 'N/A')} | Providers={env.get('onnx_providers')}",
        "",
        "[1] Multi-ROI Few-Shot Fine-Tuning",
        f"{'Arch':<9} {'Mode':<12} {'Dev':<5} {'Params':<8} {'Time(s)':<8} {'ms/ep':<8} {'VRAM(MB)':<9} {'ONNX(MB)':<9} {'Val F1':<8} {'Val mIoU':<8}",
    ]
    for r in report.training:
        lines.append(
            f"{r.arch:<9} {r.mode:<12} {r.device:<5} {r.trainable_parameters_m:.2f}/{r.parameters_m:.2f}M "
            f"{r.elapsed_sec:<8.2f} {r.ms_per_epoch:<8.1f} {r.peak_vram_mb:<9.1f} {r.onnx_mb:<9.2f} {r.val_f1:<8.3f} {r.val_mean_iou:<8.3f}"
        )
    if report.inference:
        lines += [
            "",
            "[2] Tiled ONNX Inference + Watershed",
            f"{'Arch':<9} {'Size':<10} {'ONNX(ms)':<10} {'WS(ms)':<9} {'Total(ms)':<10} {'MP/s':<8} {'Objs':<7} {'F1':<8} {'mIoU':<8}",
        ]
        for r in report.inference:
            lines.append(
                f"{r.arch:<9} {f'{r.image_size}x{r.image_size}':<10} {r.onnx_ms:<10.1f} {r.watershed_ms:<9.1f} "
                f"{r.total_ms:<10.1f} {r.mpix_per_sec:<8.2f} {r.objects_found:<7d} {r.f1_vs_truth:<8.3f} {r.mean_iou_vs_truth:<8.3f}"
            )
    if report.sam_prompt:
        lines += ["", f"[3] SAM 2.1 ONNX Prompt: {json.dumps(report.sam_prompt, ensure_ascii=False)}"]
    return "\n".join(lines)


__all__ = [
    "BenchmarkReport",
    "InferBenchRow",
    "TrainBenchRow",
    "format_benchmark_report",
    "probe_environment",
    "run_benchmark",
]
