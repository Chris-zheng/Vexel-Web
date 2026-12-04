"""Run a training job on this computer (Apple GPU, CUDA or CPU) - the same code the rented GPUs
run in step D. Writes into ``out/<job id>/``:

- ``model.onnx``: (N, 1, H, W) grey, normalised as ``vexel.runtime.instances.normalise`` ->
  (N, 3 k, H, W) logits of ``CHANNELS`` for each of the task's k heads (``vexel.train.tasks``);
  H and W multiples of 16;
- ``card.json``: the model card (task, input, output, training data and licences, SHA-256);
- ``metrics.json``: validation loss per epoch and object-level scores of the best epoch;
- ``acceptance.npz``: three test images and the results on them, checked again on import
  (``vexel.runtime.model_store``);
- ``job.json``: the job as run; ``best.pt``: the PyTorch weights (to continue training).
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from vexel.train.job import Job
from vexel.train.tasks import TASKS

MODEL_ID = TASKS["sem_particles"].model_id


def _one(args: tuple[str, int, int, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from vexel.runtime.instances import normalise, targets

    task, size, seed, se_fraction = args
    img, labs = TASKS[task].sample(size, seed, se_fraction=se_fraction)
    return (normalise(img).astype(np.float16), np.concatenate([targets(lab) for lab in labs]).astype(np.float16),
            np.stack(labs).astype(np.int32))  # fmt: skip


def synthetic_set(n: int, size: int, seed: int, workers: int = 0, task: str = "sem_particles", se_fraction: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n`` samples: inputs (n, 1, s, s), targets (n, 3 k, s, s), labels (n, k, s, s) for the task's
    k heads. Sample ``i`` uses seed ``seed * 1_000_003 + i``, so a job's data is the same on every
    backend."""
    import os

    if n == 0:  # fine-tuning on bundles alone
        k = len(TASKS[task].heads)
        return np.zeros((0, 1, size, size), np.float16), np.zeros((0, 3 * k, size, size), np.float16), np.zeros((0, k, size, size), np.int32)
    args = [(task, size, seed * 1_000_003 + i, se_fraction) for i in range(n)]
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    if n < 32 or workers == 1:
        out = [_one(a) for a in args]
    else:
        with ProcessPoolExecutor(workers) as pool:
            out = list(pool.map(_one, args, chunksize=16))
    x = np.stack([o[0] for o in out])[:, None]
    y = np.stack([o[1] for o in out])
    lab = np.stack([o[2] for o in out])
    return x, y, lab


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def loss_fn(logits, target, mask=None):  # noqa: ANN001 (torch tensors)
    """Summed over heads (three channels each). ``mask`` (N, heads), 1 where that head is
    annotated in that sample (a bundle sample may annotate droplets but not cells)."""
    total = 0
    for j, k in enumerate(range(0, logits.shape[1], 3)):
        per = _head_loss(logits[:, k : k + 3], target[:, k : k + 3])
        if mask is None:
            total = total + per.mean()
        else:
            m = mask[:, j]
            total = total + (per * m).sum() / m.sum().clamp(min=1)
    return total


def _head_loss(logits, target):  # noqa: ANN001 (torch tensors)
    """Per sample. Foreground: BCE + soft Dice; outline: BCE (outline pixels weighted 3x, they
    are few); centre: squared error on the objects (twice as much) and the background."""
    import torch
    import torch.nn.functional as F

    fg_t, bd_t, ct_t = target[:, 0], target[:, 1], target[:, 2]
    fg = logits[:, 0]
    l_fg = F.binary_cross_entropy_with_logits(fg, fg_t, reduction="none").mean((1, 2))
    p = torch.sigmoid(fg)
    dice = 1 - (2 * (p * fg_t).sum((1, 2)) + 1) / (p.sum((1, 2)) + fg_t.sum((1, 2)) + 1)
    l_bd = F.binary_cross_entropy_with_logits(logits[:, 1], bd_t, pos_weight=torch.tensor(3.0, device=logits.device), reduction="none").mean((1, 2))
    w = 1 + fg_t
    l_ct = (w * (torch.sigmoid(logits[:, 2]) - ct_t) ** 2).mean((1, 2)) * 4
    return l_fg + dice + l_bd + l_ct


def _augment(x, y, invert: float = 0.3):  # noqa: ANN001
    """Random flips and quarter turns (the same for input and targets), polarity (``invert`` of
    batches inverted: SEM particles are usually bright, but not always; 0 for brightfield
    droplets), random contrast."""
    import torch

    k = int(torch.randint(0, 4, (1,)))
    if k:
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if torch.rand(1) < 0.5:
        x, y = x.flip(3), y.flip(3)
    if torch.rand(1) < invert:
        x = 1 - x
    gain = 1 + 0.2 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5)
    shift = 0.1 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5)
    return x * gain + shift, y


@dataclass
class Result:
    out: Path
    epochs: int
    best_epoch: int
    val_loss: float
    scores: dict[str, float]
    minutes: float
    stopped: str  # "done" | "patience" | "time limit"


def predict_maps(model, x: np.ndarray, dev: str, batch: int = 16) -> np.ndarray:  # noqa: ANN001
    import torch

    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            t = torch.from_numpy(x[i : i + batch].astype(np.float32)).to(dev)
            outs.append(torch.sigmoid(model(t)).float().cpu().numpy())
    return np.concatenate(outs)


def object_scores(maps: np.ndarray, labels: np.ndarray, task: str = "sem_particles", mask: np.ndarray | None = None) -> dict[str, float]:
    """Mean object-level scores over images (``vexel.runtime.instances.score``); with several
    heads the keys are prefixed by the head's name."""
    from vexel.runtime.instances import score, to_instances

    t = TASKS[task]
    if labels.ndim == 3:
        labels = labels[:, None]
    keys = ("f1", "precision", "recall", "mean_iou", "count_error", "diameter_error")
    out: dict[str, float] = {}
    for k, head in enumerate(t.heads):
        use = range(len(maps)) if mask is None else np.nonzero(mask[:, k])[0]  # only images where the head is annotated
        rows = [score(labels[i][k], to_instances(maps[i][3 * k : 3 * k + 3], min_area=t.min_area[k])).as_dict() for i in use]
        if not rows:
            continue
        prefix = f"{head}_" if len(t.heads) > 1 else ""
        out |= {prefix + key: round(float(np.mean([r[key] for r in rows])), 4) for key in keys}
    return out


def bundle_sets(job: Job, size: int, log: Callable[[str], None]):  # noqa: ANN201
    """Training and validation crops from the job's bundles: (x, y, mask) and (x, y, mask,
    labels). Every fifth sample (at least one when there are two or more) is held out for
    validation, so the best epoch is chosen on real images too. Images are normalised whole,
    then cropped, as the desktop does before tiling."""
    from vexel.runtime.instances import normalise, targets
    from vexel.train.bundle import crops, read

    task = TASKS[job.task]
    rng = np.random.default_rng(job.train["seed"] + 1)
    parts: dict[bool, list] = {False: [], True: []}
    i = 0
    for b in job.bundles:
        if b.path.startswith("https://"):
            raise NotImplementedError("bundles by URL are fetched by the rented backends (step D); use a local path here")
        bun = read(b.path, b.sha256, job.task)
        log(f"bundle {Path(b.path).name}: {len(bun.samples)} samples ({bun.license})")
        for smp in bun.samples:
            held = len(bun.samples) >= 2 and i % 5 == 4
            i += 1
            smp.image = normalise(smp.image)
            area = smp.image.shape[0] * smp.image.shape[1]
            for img, labs in crops(type(bun)(bun.task, bun.heads, bun.license, bun.customer, [smp]), size, rng, max(1, min(16, round(2 * area / size**2)))):
                y = np.concatenate([targets(labs[h]) if h in labs else np.zeros((3, size, size), np.float32) for h in task.heads])
                m = np.array([h in labs for h in task.heads], np.float32)
                lab = np.stack([labs.get(h, np.zeros((size, size), np.int32)) for h in task.heads])
                parts[held].append((img.astype(np.float16)[None], y.astype(np.float16), m, lab))
    if not parts[False]:
        raise ValueError("bundles: no training samples")

    def stack(rows: list, n: int) -> tuple:
        if not rows:
            return (np.zeros((0, 1, size, size), np.float16), np.zeros((0, 3 * len(task.heads), size, size), np.float16),
                    np.zeros((0, len(task.heads)), np.float32), np.zeros((0, len(task.heads), size, size), np.int32))[:n]  # fmt: skip
        return tuple(np.stack([r[j] for r in rows]) for j in range(n))

    return stack(parts[False], 3), stack(parts[True], 4)


def run(job: Job, out_root: str | Path = "out", *, log: Callable[[str], None] = print, workers: int = 0) -> Result:
    import torch

    from vexel.train.unet import build, parameters_m

    t0 = time.monotonic()
    out = Path(out_root) / job.id
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.json").write_text(job.dumps() + "\n", encoding="utf-8")
    s = job.synthetic
    log(f"data: {s['n_train']} + {s['n_val']} synthetic samples of {s['size']} px …")
    task = TASKS[job.task]
    k = len(task.heads)
    se = float(s.get("se_fraction", 0.0))
    xt, yt, _ = synthetic_set(s["n_train"], s["size"], s["seed"], workers, job.task, se)
    xv, yv, lv = synthetic_set(s["n_val"], s["size"], s["seed"] + 7_919, workers, job.task, se)  # another seed range: no overlap
    mt, mv = np.ones((len(xt), k), np.float32), np.ones((len(xv), k), np.float32)
    if job.bundles:
        bt, bv = bundle_sets(job, s["size"], log)
        n_rep = max(1, min(20, round(max(len(xt), 1) / max(len(bt[0]), 1)))) if len(xt) else 1  # as many real crops as synthetic ones
        xt, yt, mt = (np.concatenate([a] + [b] * n_rep) for a, b in zip((xt, yt, mt), bt))
        xv, yv, mv = (np.concatenate([a, b]) for a, b in zip((xv, yv, mv), bv[:3]))
        lv = np.concatenate([lv, bv[3]]) if len(lv) else bv[3]
        log(f"bundles: {len(bt[0])} training crops (each used {n_rep}x per epoch), {len(bv[0])} validation crops")
    log(f"data ready in {time.monotonic() - t0:.0f} s")
    tr = job.train
    torch.manual_seed(tr["seed"])
    rng = np.random.default_rng(tr["seed"])
    dev = device()
    model = build(job.arch, task.out_channels).to(dev)
    if job.init:
        from vexel.train.bundle import sha256

        if sha256(job.init["path"]) != job.init["sha256"]:
            raise ValueError(f"model.init: {job.init['path']} does not match its sha256")
        model.load_state_dict(torch.load(job.init["path"], map_location=dev))
        log(f"starting from {job.init['path']}")
    log(f"network {job.arch}: {parameters_m(model):.2f} M parameters on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=1e-4)
    steps = tr["epochs"] * math.ceil(len(xt) / tr["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tr["lr"], total_steps=max(steps, 1), pct_start=0.1)
    history: list[dict[str, float]] = []
    best, best_epoch, stopped, since = math.inf, 0, "done", 0
    limit_s = job.limits["max_minutes"] * 60
    for epoch in range(1, tr["epochs"] + 1):
        model.train()
        order = rng.permutation(len(xt))
        total = 0.0
        for i in range(0, len(order), tr["batch"]):
            idx = np.sort(order[i : i + tr["batch"]])
            x = torch.from_numpy(xt[idx].astype(np.float32)).to(dev)
            y = torch.from_numpy(yt[idx].astype(np.float32)).to(dev)
            x, y = _augment(x, y, 0.3 if job.task == "sem_particles" else 0.0)
            loss = loss_fn(model(x), y, torch.from_numpy(mt[idx]).to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            vl = sum(float(loss_fn(model(torch.from_numpy(xv[i : i + 32].astype(np.float32)).to(dev)),
                                   torch.from_numpy(yv[i : i + 32].astype(np.float32)).to(dev),
                                   torch.from_numpy(mv[i : i + 32]).to(dev))) * len(xv[i : i + 32])
                     for i in range(0, len(xv), 32)) / max(len(xv), 1)  # fmt: skip
        history.append({"epoch": epoch, "train_loss": round(total / len(xt), 5), "val_loss": round(vl, 5),
                        "minutes": round((time.monotonic() - t0) / 60, 2)})  # fmt: skip
        log(f"epoch {epoch}/{tr['epochs']}: train {total / len(xt):.4f}, validation {vl:.4f} ({(time.monotonic() - t0) / 60:.1f} min)")
        if vl < best:
            best, best_epoch, since = vl, epoch, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            since += 1
        if tr["patience"] and since >= tr["patience"]:
            stopped = "patience"
            break
        if time.monotonic() - t0 > limit_s:
            stopped = "time limit"
            break
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    scores = object_scores(predict_maps(model, xv, dev), lv, job.task, mv) if len(xv) else {}
    log(f"best epoch {best_epoch}: validation objects {scores}")
    onnx_path = export_onnx(model.cpu().eval(), out / "model.onnx")
    minutes = (time.monotonic() - t0) / 60
    card = model_card(job, onnx_path, scores)
    (out / "card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    from vexel.runtime.model_store import write_acceptance

    write_acceptance(out, job.task)  # test images and the results here, checked again when the model is imported
    metrics = {"history": history, "best_epoch": best_epoch, "val_loss": best, "validation_objects": scores, "minutes": round(minutes, 2),
               "stopped": stopped, "device": dev, "parameters_m": round(parameters_m(model), 3)}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return Result(out, len(history), best_epoch, best, scores, minutes, stopped)


def export_onnx(model, path: Path) -> Path:  # noqa: ANN001
    """ONNX with free height and width (multiples of 16); checked against PyTorch on one input."""
    import torch

    x = torch.rand(1, 1, 128, 160)
    batch, h, w = torch.export.Dim("batch", min=1, max=64), torch.export.Dim("h", min=1, max=512), torch.export.Dim("w", min=1, max=512)
    torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["maps"], dynamo=True,
                      dynamic_shapes={"x": {0: batch, 2: 16 * h, 3: 16 * w}}, external_data=False)  # fmt: skip
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for shape in ((1, 1, 128, 160), (2, 1, 256, 96)):
        t = torch.rand(*shape)
        with torch.no_grad():
            ref = model(t).numpy()
        got = sess.run(None, {"image": t.numpy()})[0]
        if not np.allclose(ref, got, atol=1e-3):
            raise RuntimeError(f"ONNX export differs from PyTorch by {np.abs(ref - got).max():.2e} at {shape}")
    return path


def model_card(job: Job, onnx_path: Path, scores: dict[str, float]) -> dict[str, Any]:
    import hashlib

    from vexel.plugins import Dataset, ModelCard

    t = TASKS[job.task]
    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    what = {"sem_particles": "SEM particles", "droplet_cells": "brightfield droplets with cells"}[job.task]
    data = [Dataset(f"Vexel synthetic {what} (seed {job.synthetic['seed']}, {job.synthetic['n_train']} images of {job.synthetic['size']} px)",
                    "Vexel (own)")] + [Dataset(Path(b.path).name, b.license) for b in job.bundles]  # fmt: skip
    card = ModelCard(id=t.model_id, version=job.id, task="segment.instances", framework="onnx", license="Vexel (own; no third-party weights)",
                     training_data=tuple(data), file="model.onnx", sha256=sha,
                     input={"channels": 1, "normalise": "whole image to its 0.5/99.5 % levels (vexel.runtime.instances.normalise)",
                            "multiple_of": 16} | t.input,
                     output={"heads": list(t.heads), "maps": ["foreground", "boundary", "centre"], "activation": "sigmoid",
                             "min_area_px": list(t.min_area), "postprocess": "vexel.runtime.instances.to_instances"},
                     description=f"U-Net ({job.arch}): {t.title}; validation (synthetic): {scores}")  # fmt: skip
    out = card.to_json()
    out["trained"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return out


__all__ = ["MODEL_ID", "Result", "device", "export_onnx", "loss_fn", "model_card", "object_scores", "predict_maps", "run", "synthetic_set"]
