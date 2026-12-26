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
import time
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
    """``n`` samples in memory: inputs (n, C, s, s) for the task's C channels, targets (n, 3 k, s, s), labels (n, k, s, s) for the task's
    k heads. Sample ``i`` uses seed ``seed * 1_000_003 + i``, so a job's data is the same on every
    backend. Big sets go through ``vexel.train.store.generate`` with a cache folder instead."""
    from vexel.train.store import generate

    got = generate(n, size, seed, task=task, se_fraction=se_fraction, workers=workers)
    return got.x, got.y, got.labels


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def precision(dev: str, amp: bool = True):  # noqa: ANN201 (a torch dtype or None)
    """The autocast dtype for training on ``dev``: bfloat16 on an Apple GPU (measured +12 % on
    ``unet_s``, docs/plan_dl_platform.md 2.1) and on CUDA cards that have it, float16 on older
    CUDA cards (with loss scaling), none on the CPU (no gain there)."""
    import torch

    if not amp or dev == "cpu":
        return None
    if dev == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16


def class_extras(cmap: np.ndarray | None, shape: tuple[int, int] | None = None, weight: np.ndarray | None = None) -> np.ndarray:
    """The two target channels added after the 3 maps of each head when a training set has class
    maps (``vexel.train.bundle`` format 2) or weights, for the first head: "annotated" (how much
    the pixel counts in the loss: 1, 0 where the class map says nothing, ``weight`` where given,
    e.g. 0.5 on particles nobody reviewed) and the particle class index 0..C-1 (-1 on background
    and unknown pixels: no class loss). ``None``: all annotated, no class (synthetic images)."""
    if cmap is None:
        out = np.empty((2, *(shape if shape is not None else np.shape(weight))), np.float32)
        out[0], out[1] = 1.0, -1.0
    else:
        c = np.asarray(cmap)
        out = np.stack([(c >= 0).astype(np.float32), np.where(c >= 1, c - 1, -1).astype(np.float32)])
    if weight is not None:
        out[0] *= np.asarray(weight, np.float32)
    return out


def loss_fn(logits, target, mask=None):  # noqa: ANN001 (torch tensors)
    """Summed over heads (three channels each). ``mask`` (N, heads), 1 where that head is
    annotated in that sample (a bundle sample may annotate droplets but not cells).

    With class maps (``class_extras``: the target has 3 k + 2 channels) the first head's loss
    leaves out unannotated pixels, and the C class logits after the 3 k maps (``logits`` has
    3 k + C channels) are trained with cross-entropy on particle pixels of a known class."""
    import torch
    import torch.nn.functional as F

    k = target.shape[1] // 3
    extras = target.shape[1] - 3 * k == 2
    known = target[:, 3 * k] if extras else None
    total = 0
    for j in range(k):
        per = _head_loss(logits[:, 3 * j : 3 * j + 3], target[:, 3 * j : 3 * j + 3], known if j == 0 else None)
        if mask is None:
            total = total + per.mean()
        else:
            m = mask[:, j]
            total = total + (per * m).sum() / m.sum().clamp(min=1)
    n_cls = logits.shape[1] - 3 * k
    if extras and n_cls >= 2:
        idx = target[:, 3 * k + 1].round().long()
        if mask is not None:
            idx = torch.where(mask[:, :1, None].expand_as(idx) > 0, idx, torch.full_like(idx, -1))
        if bool((idx >= 0).any()):
            total = total + F.cross_entropy(logits[:, 3 * k : 3 * k + n_cls], idx.clamp(min=-1, max=n_cls - 1), ignore_index=-1)
        else:
            total = total + logits[:, 3 * k :].sum() * 0  # keeps the class weights in the graph
    return total


def _head_loss(logits, target, known=None):  # noqa: ANN001 (torch tensors)
    """Per sample. Foreground: BCE + soft Dice; outline: BCE (outline pixels weighted 3x, they
    are few); centre: squared error on the objects (twice as much) and the background.
    ``known`` (N, H, W): 1 where the pixel is annotated; the others count for nothing."""
    import torch
    import torch.nn.functional as F

    fg_t, bd_t, ct_t = target[:, 0], target[:, 1], target[:, 2]
    fg = logits[:, 0]
    if known is None:
        known = torch.ones_like(fg_t)
    area = known.sum((1, 2)).clamp(min=1)
    l_fg = (F.binary_cross_entropy_with_logits(fg, fg_t, reduction="none") * known).sum((1, 2)) / area
    p = torch.sigmoid(fg) * known
    dice = 1 - (2 * (p * fg_t).sum((1, 2)) + 1) / (p.sum((1, 2)) + (fg_t * known).sum((1, 2)) + 1)
    l_bd = (F.binary_cross_entropy_with_logits(logits[:, 1], bd_t, pos_weight=torch.tensor(3.0, device=logits.device), reduction="none")
            * known).sum((1, 2)) / area  # fmt: skip
    w = (1 + fg_t) * known
    l_ct = (w * (torch.sigmoid(logits[:, 2]) - ct_t) ** 2).sum((1, 2)) / area * 4
    return l_fg + dice + l_bd + l_ct


def _augment(x, y, invert: float = 0.3):  # noqa: ANN001
    """Random flips and quarter turns (the same for input and targets), polarity (``invert`` of
    batches inverted: SEM particles are usually bright, but not always; 0 for brightfield
    droplets; ``Task.invert``), random contrast for each channel."""
    import torch

    k = int(torch.randint(0, 4, (1,)))
    if k:
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if torch.rand(1) < 0.5:
        x, y = x.flip(3), y.flip(3)
    if torch.rand(1) < invert:
        x = 1 - x
    gain = 1 + 0.2 * (torch.rand(x.shape[0], x.shape[1], 1, 1, device=x.device) - 0.5)  # per channel
    shift = 0.1 * (torch.rand(x.shape[0], x.shape[1], 1, 1, device=x.device) - 0.5)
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


def predict_maps(model, x, dev: str, batch: int = 16) -> np.ndarray:  # noqa: ANN001
    import torch

    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            t = torch.from_numpy(np.asarray(x[i : i + batch], np.float32)).to(dev)
            outs.append(torch.sigmoid(model(t)).float().cpu().numpy())
    return np.concatenate(outs)


SCORE_KEYS = ("f1", "precision", "recall", "mean_iou", "count_error", "diameter_error")


def _score_rows(maps: np.ndarray, labels: np.ndarray, task: str, mask: np.ndarray | None) -> dict[int, list[dict[str, float]]]:
    from vexel.runtime.instances import score, to_instances

    t = TASKS[task]
    if labels.ndim == 3:
        labels = labels[:, None]
    rows: dict[int, list] = {k: [] for k in range(len(t.heads))}
    for k in range(len(t.heads)):
        use = range(len(maps)) if mask is None else np.nonzero(mask[:, k])[0]  # only images where the head is annotated
        rows[k] += [score(labels[i][k], to_instances(maps[i][3 * k : 3 * k + 3], min_area=t.min_area[k])).as_dict() for i in use]
    return rows


def _mean_scores(rows: dict[int, list[dict[str, float]]], task: str) -> dict[str, float]:
    t = TASKS[task]
    out: dict[str, float] = {}
    for k, head in enumerate(t.heads):
        if not rows[k]:
            continue
        prefix = f"{head}_" if len(t.heads) > 1 else ""
        out |= {prefix + key: round(float(np.mean([r[key] for r in rows[k]])), 4) for key in SCORE_KEYS}
    return out


def object_scores(maps: np.ndarray, labels: np.ndarray, task: str = "sem_particles", mask: np.ndarray | None = None) -> dict[str, float]:
    """Mean object-level scores over images (``vexel.runtime.instances.score``); with several
    heads the keys are prefixed by the head's name."""
    return _mean_scores(_score_rows(maps, labels, task, mask), task)


def bundle_classes(job: Job) -> tuple[list[str], bool]:
    """(names of the first head's classes, two or more of them: the model gets a class output;
    whether any sample has class maps or weights: the targets get ``class_extras``) of the job's bundles."""
    from vexel.train.bundle import read

    names: list[str] = []
    maps = False
    head = TASKS[job.task].heads[0]
    for b in job.bundles:
        if b.path.startswith("https://"):
            continue
        bun = read(b.path, b.sha256, job.task)
        got = list(bun.classes.get(head, []))
        if got and names and got != names:
            raise ValueError(f"bundles name different classes: {names} and {got}")
        names = names or got
        maps = maps or any(head in s.classes or head in s.weights for s in bun.samples)
    return (names if len(names) >= 2 else []), maps or len(names) >= 2


def bundle_sets(job: Job, size: int, log: Callable[[str], None], extras: bool = False):  # noqa: ANN201
    """Training and validation crops from the job's bundles: (x, y, mask) and (x, y, mask,
    labels). Every fifth sample (at least one when there are two or more) is held out for
    validation, so the best epoch is chosen on real images too. Images are normalised whole (a
    region by its image's levels, ``Sample.levels``), then cropped, as the desktop does before tiling. ``extras``: the targets end with the two
    ``class_extras`` channels of the first head."""
    from vexel.runtime.instances import image_levels, normalise, targets
    from vexel.train.bundle import crops, read

    task = TASKS[job.task]
    rng = np.random.default_rng(job.train["seed"] + 1)
    parts: dict[bool, list] = {False: [], True: []}
    i = 0
    width = 3 * len(task.heads) + (2 if extras else 0)
    for b in job.bundles:
        if b.path.startswith("https://"):
            raise NotImplementedError("bundles by URL are fetched by the rented backends (step D); use a local path here")
        bun = read(b.path, b.sha256, job.task)
        log(f"bundle {Path(b.path).name}: {len(bun.samples)} samples ({bun.license})")
        for smp in bun.samples:
            held = len(bun.samples) >= 2 and i % 5 == 4
            i += 1
            with image_levels(smp.levels):
                smp.image = normalise(smp.image)
            area = smp.image.shape[-2] * smp.image.shape[-1]
            one = type(bun)(bun.task, bun.heads, bun.license, bun.customer, [smp], bun.source, bun.classes)
            for img, labs, cms, wms in crops(one, size, rng, max(1, min(16, round(2 * area / size**2))), with_weights=True):
                y = np.concatenate([targets(labs[h]) if h in labs else np.zeros((3, size, size), np.float32) for h in task.heads])
                if extras:
                    y = np.concatenate([y, class_extras(cms.get(task.heads[0]), (size, size), wms.get(task.heads[0]))])
                m = np.array([h in labs for h in task.heads], np.float32)
                lab = np.stack([labs.get(h, np.zeros((size, size), np.int32)) for h in task.heads])
                parts[held].append((img.astype(np.float16) if img.ndim == 3 else img.astype(np.float16)[None], y.astype(np.float16), m, lab))
    if not parts[False]:
        raise ValueError("bundles: no training samples")

    def stack(rows: list, n: int) -> tuple:
        if not rows:
            return (np.zeros((0, task.channels, size, size), np.float16), np.zeros((0, width, size, size), np.float16),
                    np.zeros((0, len(task.heads)), np.float32), np.zeros((0, len(task.heads), size, size), np.int32))[:n]  # fmt: skip
        return tuple(np.stack([r[j] for r in rows]) for j in range(n))

    return stack(parts[False], 3), stack(parts[True], 4)


def load_partial(model, state: dict, log: Callable[[str], None] | None = None) -> list[str]:  # noqa: ANN001
    """Copy ``state`` into ``model`` where names match: whole tensors of the same shape, and the
    leading output channels of the last 1x1 layer when the number of outputs differs (a model
    with another class list keeps its 3 maps per head). Returns what kept its initial value, wholly
    or in part."""
    own = model.state_dict()
    use, part = {}, []
    for name, v in state.items():
        if name not in own:
            continue
        if own[name].shape == v.shape:
            use[name] = v
        elif name.startswith("head.") and own[name].shape[1:] == v.shape[1:]:
            t = own[name].clone()
            n = min(t.shape[0], v.shape[0])
            t[:n] = v[:n]
            use[name] = t
            part.append(name)
    model.load_state_dict(use, strict=False)
    if part and log is not None:
        log(f"output layer taken in part ({', '.join(part)}): other classes than the starting model")
    return sorted(k for k in own if k not in use or k in part)


def run(job: Job, out_root: str | Path = "out", *, log: Callable[[str], None] = print, workers: int = 0) -> Result:
    import shutil

    import torch

    from vexel.train.loop import FitConfig, Part, Pool, fit
    from vexel.train.store import generate_cached as generate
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
    cache = out / "data"
    tr_set = generate(s["n_train"], s["size"], s["seed"], task=job.task, se_fraction=se, workers=workers, labels=False,
                      cache_dir=cache / "train", log=log)  # fmt: skip
    va_set = generate(s["n_val"], s["size"], s["seed"] + 7_919, task=job.task, se_fraction=se, workers=workers,  # another seed range: no overlap
                      cache_dir=cache / "val", log=log)  # fmt: skip
    train = Pool([Part(tr_set.x, tr_set.y, np.ones((len(tr_set.x), k), np.float32))] if len(tr_set.x) else [])
    val = Pool([Part(va_set.x, va_set.y, np.ones((len(va_set.x), k), np.float32))] if len(va_set.x) else [])
    val_labels = [(va_set.x, va_set.labels, val.parts[0].mask)] if len(va_set.x) else []
    class_names, extras = bundle_classes(job) if job.bundles else ([], False)
    if class_names:
        log(f"classes: {', '.join(class_names)}")
    if job.bundles:
        bt, bv = bundle_sets(job, s["size"], log, extras)
        n_syn = len(tr_set.x)
        n_rep = max(1, min(20, round(n_syn / max(len(bt[0]), 1)))) if n_syn else 1  # as many real crops as synthetic ones
        train.parts.append(Part(*bt, repeat=n_rep))
        if len(bv[0]):
            val.parts.append(Part(*bv[:3]))
            val_labels.append((bv[0], bv[3], bv[2]))
        log(f"bundles: {len(bt[0])} training crops (each used {n_rep}x per epoch), {len(bv[0])} validation crops")
    log(f"data ready in {time.monotonic() - t0:.0f} s")
    tr = job.train
    torch.manual_seed(tr["seed"])
    rng = np.random.default_rng(tr["seed"])
    dev = device()
    model = build(job.arch, task.out_channels + len(class_names), in_channels=task.channels).to(dev)
    if job.init:
        from vexel.train.bundle import sha256

        if sha256(job.init["path"]) != job.init["sha256"]:
            raise ValueError(f"model.init: {job.init['path']} does not match its sha256")
        load_partial(model, torch.load(job.init["path"], map_location=dev, weights_only=True), log)
        log(f"starting from {job.init['path']}")
    amp_dtype = precision(dev, bool(tr.get("amp", 1)))
    log(f"network {job.arch}: {parameters_m(model):.2f} M parameters on {dev}"
        + (f", mixed precision ({str(amp_dtype).removeprefix('torch.')})" if amp_dtype is not None else ""))
    cfg = FitConfig(epochs=tr["epochs"], batch=tr["batch"], lr=tr["lr"], patience=tr["patience"], max_seconds=job.limits["max_minutes"] * 60,
                    amp=bool(tr.get("amp", 1)))  # fmt: skip

    def on_epoch(e) -> None:  # noqa: ANN001
        log(f"epoch {e.epoch}/{e.total_epochs}: train {e.train_loss:.4f}, validation {e.val_loss:.4f} ({e.elapsed_sec / 60:.1f} min)")

    f = fit(model, train, val, cfg, out / "best.pt", dev=dev, augment=lambda x, y: _augment(x, y, task.invert), rng=rng, t0=t0,
            on_epoch=on_epoch)  # fmt: skip
    scores: dict[str, float] = {}
    if val_labels:
        rows: dict[int, list] = {j: [] for j in range(k)}
        for x, lab, m in val_labels:
            for i in range(0, len(x), 16):
                part = _score_rows(predict_maps(model, x[i : i + 16], dev), np.asarray(lab[i : i + 16]), job.task, m[i : i + 16])
                for j in rows:
                    rows[j] += part[j]
        scores = _mean_scores(rows, job.task)
    log(f"best epoch {f.best_epoch}: validation objects {scores}" + ("; training data kept on the GPU" if f.data_on_device else ""))
    for arr in (tr_set.x, tr_set.y, va_set.x, va_set.y, va_set.labels):
        if hasattr(arr, "close"):
            arr.close()
    shutil.rmtree(cache, ignore_errors=True)  # the synthetic data can be made again from the job
    onnx_path = export_onnx(model.cpu().eval(), out / "model.onnx", task.channels)
    minutes = (time.monotonic() - t0) / 60
    card = model_card(job, onnx_path, scores, class_names)
    (out / "card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    from vexel.runtime.model_store import write_acceptance

    write_acceptance(out, job.task)  # test images and the results here, checked again when the model is imported
    stopped = {"time_limit": "time limit"}.get(f.stopped, f.stopped)
    metrics = {"history": f.history, "best_epoch": f.best_epoch, "val_loss": f.best_val_loss, "validation_objects": scores,
               "minutes": round(minutes, 2), "stopped": stopped, "device": dev, "precision": f.precision,
               "data_on_disk": tr_set.on_disk or va_set.on_disk, "parameters_m": round(parameters_m(model), 3)}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return Result(out, len(f.history), f.best_epoch, f.best_val_loss, scores, minutes, stopped)


def export_onnx(model, path: Path, channels: int = 1) -> Path:  # noqa: ANN001
    """ONNX with free height and width (multiples of 16) and ``channels`` input channels; checked
    against PyTorch on two inputs."""
    import torch

    x = torch.rand(1, channels, 128, 160)
    batch, h, w = torch.export.Dim("batch", min=1, max=64), torch.export.Dim("h", min=1, max=512), torch.export.Dim("w", min=1, max=512)
    torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["maps"], dynamo=True,
                      dynamic_shapes={"x": {0: batch, 2: 16 * h, 3: 16 * w}}, external_data=False,
                      verbose=False)  # fmt: skip  (verbose prints "✅", which a Windows console in cp1252 or GBK cannot encode)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for shape in ((1, channels, 128, 160), (2, channels, 256, 96)):
        t = torch.rand(*shape)
        with torch.no_grad():
            ref = model(t).numpy()
        got = sess.run(None, {"image": t.numpy()})[0]
        if not np.allclose(ref, got, atol=1e-3):
            raise RuntimeError(f"ONNX export differs from PyTorch by {np.abs(ref - got).max():.2e} at {shape}")
    return path


def class_output(classes: list[str] | None) -> dict[str, Any]:
    """The model card's class entries: names of the first head's classes, whose logits follow the
    3 maps of each head (``vexel.runtime.instances.instance_classes``)."""
    if not classes or len(classes) < 2:
        return {}
    return {"classes": list(classes), "class_maps": "after the 3 maps of each head: one logit per class (softmax over the classes) "
                                                    "for the first head's objects; each object takes the class with the largest mean logit"}


def model_card(job: Job, onnx_path: Path, scores: dict[str, float], classes: list[str] | None = None) -> dict[str, Any]:
    import hashlib

    from vexel.plugins import Dataset, ModelCard

    t = TASKS[job.task]
    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    what = t.data_name or t.title
    data = [Dataset(f"Vexel synthetic {what} (seed {job.synthetic['seed']}, {job.synthetic['n_train']} images of {job.synthetic['size']} px)",
                    "Vexel (own)")] + [Dataset(Path(b.path).name, b.license) for b in job.bundles]  # fmt: skip
    card = ModelCard(id=t.model_id, version=job.id, task="segment.instances", framework="onnx", license="Vexel (own; no third-party weights)",
                     training_data=tuple(data), file="model.onnx", sha256=sha,
                     input={"channels": t.channels, "normalise": "whole image to its 0.5/99.5 % levels (vexel.runtime.instances.normalise)"
                            + (", each channel on its own" if t.channels > 1 else ""),
                            "multiple_of": 16} | t.input,
                     output={"heads": list(t.heads), "maps": ["foreground", "boundary", "centre"], "activation": "sigmoid",
                             "min_area_px": list(t.min_area), "postprocess": "vexel.runtime.instances.to_instances"}
                            | class_output(classes),
                     description=f"U-Net ({job.arch}): {t.title}; validation (synthetic): {scores}")  # fmt: skip
    out = card.to_json()
    out["trained"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return out


__all__ = ["MODEL_ID", "Result", "bundle_classes", "class_extras", "class_output", "device", "load_partial", "export_onnx", "loss_fn", "model_card", "object_scores", "precision", "predict_maps",
           "run", "synthetic_set"]
