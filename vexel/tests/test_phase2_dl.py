"""Phase 2 Deep Learning Architecture Tests (Multi-ROI U-Net Fine-Tuning, LoRA, ONNX & HTTP API).

Run on a remote or local workstation with PyTorch + ONNXRuntime + FastAPI installed:
    uv run --extra train --extra sem --extra web pytest tests/test_phase2_dl.py
"""

from __future__ import annotations

import base64
import threading
from pathlib import Path

import numpy as np
import pytest

from vexel.synthetic.particles import sample
from vexel.train.job import ARCHS
from vexel.train.roi_finetune import (
    RoiSample,
    RoiTrainConfig,
    rasterize_polygons_to_instances,
    split_roi_samples,
)


def _encode_f32(img: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(img, dtype="<f4").tobytes()).decode("ascii")


def test_unet_xs_and_lora_bottleneck_freeze():
    torch = pytest.importorskip("torch")
    from vexel.train.unet import build, parameters_m, trainable_parameters_m

    assert "unet_xs" in ARCHS
    m = build("unet_xs", out_channels=3, lora_rank=8)
    total_m = parameters_m(m)
    assert 0.5 < total_m < 2.0
    m.freeze_encoder(levels=3)
    train_m = trainable_parameters_m(m)
    assert 0 < train_m < total_m
    x = torch.randn(1, 1, 128, 160)
    y = m(x)
    assert y.shape == (1, 3, 128, 160)


def test_rasterize_polygons_and_spatial_split():
    polys = [
        [(20.0, 20.0), (50.0, 20.0), (50.0, 50.0), (20.0, 50.0)],
        [(70.0, 30.0), (95.0, 30.0), (95.0, 60.0), (70.0, 60.0)],
    ]
    lab = rasterize_polygons_to_instances((128, 128), polys, offset=(0, 0))
    assert lab.dtype == np.int32 and int(lab.max()) == 2
    img = np.zeros((128, 128), dtype=np.float32)
    r1 = RoiSample("roi_1", (0, 0, 128, 128), img, lab)
    r2 = RoiSample("roi_2", (0, 0, 128, 128), img, lab)
    r3 = RoiSample("roi_3", (0, 0, 128, 128), img, lab)
    tr, va, notes = split_roi_samples([r1, r2, r3])
    assert len(tr) == 2 and len(va) == 1 and notes

    # 1 ROI splits right 25% strip when both sides contain objects
    tr1, va1, _ = split_roi_samples([r1])
    assert len(tr1) == 1 and len(va1) == 1 and va1[0].image.shape[1] == 32


def test_roi_finetune_end_to_end_and_onnx_inference(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from vexel.runtime.instances import OnnxInstanceModel
    from vexel.train.roi_finetune import finetune_from_rois

    img, lab, _ = sample(256, seed=7, layout="overlapping")
    rois = [
        RoiSample("r1", (0, 0, 128, 128), img[:128, :128], lab[:128, :128]),
        RoiSample("r2", (128, 0, 256, 128), img[:128, 128:], lab[:128, 128:]),
        RoiSample("r3", (64, 128, 192, 256), img[128:, 64:192], lab[128:, 64:192]),
    ]
    seen_epochs = []
    cfg = RoiTrainConfig(
        model_id="test-phase2-roi",
        version="0.1",
        arch="unet_xs",
        epochs=2,
        patch_size=64,
        batch_size=4,
        crops_per_roi=4,
        freeze_encoder=True,
        lora_rank=4,
        patience=0,
        device="cpu",
        register_model=False,
    )
    res = finetune_from_rois(rois, cfg, tmp_path / "out", on_epoch=lambda e: seen_epochs.append(e.epoch))
    assert res.epochs_run == 2 and seen_epochs == [1, 2]
    assert res.onnx_path.is_file() and len(res.onnx_sha256) == 64
    assert (res.out_dir / "card.json").is_file() and (res.out_dir / "metrics.json").is_file()

    model = OnnxInstanceModel(str(res.onnx_path), tile=128, overlap=32, device="cpu")
    maps = model.maps(img)
    assert maps.shape == (3, 256, 256) and 0.0 <= float(maps.min()) and float(maps.max()) <= 1.0


def test_phase2_benchmark_smoke(tmp_path: Path):
    pytest.importorskip("torch")
    from vexel.train.benchmark import format_benchmark_report, run_benchmark

    json_out = tmp_path / "bench.json"
    rep = run_benchmark(
        archs=("unet_xs",),
        modes=("scratch",),
        epochs=1,
        patch_size=64,
        infer_sizes=(128,),
        device="cpu",
        out_json=json_out,
    )
    assert len(rep.training) == 1 and json_out.is_file()
    text = format_benchmark_report(rep)
    assert "unet_xs" in text


def test_dl_api_capabilities_auth_and_roi_train(tmp_path: Path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from vexel.server.api import create_app

    monkeypatch.setenv("VEXEL_API_TOKEN", "secret-bench-token-123")
    monkeypatch.setenv("VEXEL_MODELS_DIR", str(tmp_path / "models"))

    client = TestClient(create_app())
    # Health remains public; DL endpoints require Bearer token
    h = client.get("/api/v1/health")
    assert h.status_code == 200 and h.json()["auth_required"] is True
    assert client.get("/api/v1/dl/capabilities").status_code == 401

    headers = {"Authorization": "Bearer secret-bench-token-123"}
    caps = client.get("/api/v1/dl/capabilities", headers=headers)
    assert caps.status_code == 200 and caps.json()["phase"] == 2

    # Path traversal job IDs are cleanly rejected
    assert client.get("/api/v1/dl/train/jobs/../../etc/passwd", headers=headers).status_code == 404

    if caps.json()["can_train_roi"]:
        img, _, _ = sample(128, seed=1)
        payload = {
            "pixels": _encode_f32(img),
            "width": 128,
            "height": 128,
            "rois": [
                {
                    "id": "roi_a",
                    "x": 0,
                    "y": 0,
                    "width": 128,
                    "height": 128,
                    "polygons": [
                        [[20, 20], [45, 20], [45, 45], [20, 45]],
                        [[70, 60], [100, 60], [100, 95], [70, 95]],
                    ],
                }
            ],
            "model_id": "api-roi-test",
            "version": "0.1",
            "arch": "unet_xs",
            "epochs": 1,
            "patch_size": 64,
            "batch_size": 2,
            "crops_per_roi": 4,
            "device": "cpu",
            "register_model": True,
            "sync": True,
        }
        r = client.post("/api/v1/dl/train/roi", json=payload, headers=headers)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["status"] == "completed" and data["onnx_ready"] is True
        dl = client.get(data["onnx_download_url"], headers=headers)
        assert dl.status_code == 200 and len(dl.content) > 1000 and len(dl.headers["x-vexel-sha256"]) == 64

        if caps.json()["can_infer_onnx"]:
            inf = client.post(
                "/api/v1/dl/infer/instances",
                json={
                    "pixels": _encode_f32(img),
                    "width": 128,
                    "height": 128,
                    "model_ref": "api-roi-test@0.1",
                    "min_area": 8,
                },
                headers=headers,
            )
            assert inf.status_code == 200 and "timing" in inf.json()


def test_cancel_event_stops_training_cleanly(tmp_path: Path):
    pytest.importorskip("torch")
    from vexel.train.roi_finetune import finetune_from_rois

    img, lab, _ = sample(128, seed=2)
    roi = RoiSample("r1", (0, 0, 128, 128), img, lab)
    ev = threading.Event()
    ev.set()
    cfg = RoiTrainConfig(
        model_id="cancel-test",
        version="0.1",
        arch="unet_xs",
        epochs=5,
        patch_size=64,
        batch_size=2,
        crops_per_roi=2,
        device="cpu",
        register_model=False,
    )
    res = finetune_from_rois([roi], cfg, tmp_path / "cancel_out", cancel_event=ev)
    assert res.stopped == "cancelled" and res.epochs_run == 0
