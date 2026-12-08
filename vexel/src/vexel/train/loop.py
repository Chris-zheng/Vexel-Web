"""The one training loop (docs/plan_dl_platform.md D3). ``run`` (synthetic images, bundles, the
rented GPUs) and ``roi_finetune`` (the regions a person outlined) both call ``fit``: device,
mixed precision, the one-cycle learning rate, the masked loss over any number of heads,
validation, the best checkpoint, early stopping, the time limit and cancelling are written once.

Training data is a ``Pool`` of parts (inputs, targets, head mask, repeats): numpy arrays in
memory or ``DiskArray`` files (``vexel.train.store``) read a batch at a time, so the memory a job
needs does not grow with its size.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


@dataclass
class Part:
    x: Any  # (n, C, s, s) float16: np.ndarray or vexel.train.store.DiskArray
    y: Any  # (n, 3 k, s, s) float16
    mask: np.ndarray  # (n, k) float32: 1 where that head is annotated
    repeat: int = 1  # used this many times per epoch (real crops next to many synthetic ones)

    def __len__(self) -> int:
        return len(self.x) * self.repeat


@dataclass
class Pool:
    parts: list[Part] = field(default_factory=list)

    def __len__(self) -> int:
        return sum(len(p) for p in self.parts)

    def batch(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rows ``idx`` (sorted: files are then read in order) as float32 inputs and targets. When
        some part has the two class channels (``vexel.train.run.class_extras``) and another not
        (synthetic images), the other's rows get "all known, no class"."""
        xs, ys, ms = [], [], []
        start = 0
        width = max((p.y.shape[1] for p in self.parts), default=0)
        for p in self.parts:
            n = len(p)
            sel = idx[(idx >= start) & (idx < start + n)] - start
            start += n
            if len(sel):
                sel = sel % len(p.x)
                xs.append(np.asarray(p.x[sel], np.float32))
                y = np.asarray(p.y[sel], np.float32)
                if y.shape[1] < width:
                    from vexel.train.run import class_extras

                    y = np.concatenate([y, np.broadcast_to(class_extras(None, y.shape[-2:]), (len(y), 2, *y.shape[-2:]))], axis=1)
                ys.append(y)
                ms.append(p.mask[sel])
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)

    def on_device(self, dev: str, max_bytes: int | None = None) -> DevicePool | None:
        """The same rows kept on ``dev`` (float16, as stored), so a batch is picked there instead of
        being gathered and copied for every step; None when a part is on disk, the parts differ in
        size, or the data needs more than ``max_bytes`` (default: half the free GPU memory).
        Measured on a Modal L4: 87 -> 66 ms a step (``unet_s``, batch 16; docs/plan_dl_platform.md 6.5)."""
        import torch

        if not self.parts or any(not isinstance(p.x, np.ndarray) or not isinstance(p.y, np.ndarray) for p in self.parts):
            return None
        if len({(p.x.shape[1:], p.y.shape[2:]) for p in self.parts}) != 1:
            return None
        width = max(p.y.shape[1] for p in self.parts)
        rows = sum(len(p.x) for p in self.parts)
        need = rows * (self.parts[0].x[0].size + width * self.parts[0].y[0, 0].size) * 2
        if max_bytes is None:
            max_bytes = int(torch.cuda.mem_get_info()[0] * 0.5) if dev == "cuda" else 0
        if need > max_bytes:
            return None
        xs, ys, ms, rowmap = [], [], [], []
        start = 0
        for p in self.parts:
            y = torch.from_numpy(np.ascontiguousarray(p.y)).to(dev)
            if y.shape[1] < width:
                from vexel.train.run import class_extras

                pad = torch.from_numpy(class_extras(None, tuple(y.shape[-2:]))).to(dev, torch.float16)
                y = torch.cat([y, pad.expand(len(y), -1, -1, -1)], 1)
            xs.append(torch.from_numpy(np.ascontiguousarray(p.x)).to(dev))
            ys.append(y)
            ms.append(torch.from_numpy(np.ascontiguousarray(p.mask, np.float32)).to(dev))
            rowmap.append(start + np.arange(len(p)) % len(p.x))
            start += len(p.x)
        return DevicePool(torch.cat(xs), torch.cat(ys), torch.cat(ms), torch.from_numpy(np.concatenate(rowmap)).to(dev))


@dataclass
class DevicePool:
    """A ``Pool`` held on the training device (``Pool.on_device``): ``batch`` returns float32 tensors there."""

    x: Any
    y: Any
    mask: Any
    rowmap: Any  # pool row (repeats counted) -> stored row

    def __len__(self) -> int:
        return len(self.rowmap)

    def batch(self, idx: np.ndarray) -> tuple:
        import torch

        r = self.rowmap[torch.from_numpy(np.asarray(idx, np.int64)).to(self.rowmap.device)]
        return self.x[r].float(), self.y[r].float(), self.mask[r]


@dataclass(frozen=True)
class FitConfig:
    epochs: int
    batch: int
    lr: float
    pct_start: float = 0.1  # share of steps warming the learning rate up
    weight_decay: float = 1e-4
    patience: int = 0  # stop after this many epochs without a better validation loss (0: never)
    max_seconds: float = math.inf  # counted from ``t0``
    amp: bool = True  # mixed precision where it helps (vexel.train.run.precision)
    clip: float | None = None  # gradient norm clipping
    val_batch: int = 32
    sort: bool = True  # rows of a batch in file order (faster reads from disk; region fine-tuning keeps its draw order)


@dataclass
class Epoch:
    epoch: int
    total_epochs: int
    train_loss: float
    val_loss: float
    elapsed_sec: float
    lr: float


@dataclass
class Fit:
    history: list[dict[str, Any]]
    best_epoch: int
    best_val_loss: float
    stopped: str  # "done" | "patience" | "time_limit" | "cancelled"
    device: str
    precision: str
    data_on_device: bool = False  # the training rows were kept on the GPU (``Pool.on_device``)


def fit(model, train: Pool, val: Pool, cfg: FitConfig, best_pt: Path, *, dev: str,  # noqa: ANN001, PLR0913
        augment: Callable, rng: np.random.Generator, t0: float | None = None,
        on_epoch: Callable[[Epoch], dict[str, Any] | None] | None = None, cancel: Any = None,
        params: Sequence | None = None) -> Fit:  # fmt: skip
    """Train ``model`` (already on ``dev``) and leave the best epoch's weights in it and in
    ``best_pt``. ``augment(x, y) -> (x, y)`` on the device; ``on_epoch`` may return extra
    numbers for the epoch's history row (object scores); ``cancel`` (a ``threading.Event``) is
    checked before every batch; ``params``: the trainable parameters (all by default)."""
    import torch

    from vexel.train.run import loss_fn, precision

    t0 = time.monotonic() if t0 is None else t0
    if not len(train):
        raise ValueError("no training samples")
    params = [p for p in (params if params is not None else model.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * math.ceil(len(train) / cfg.batch)
    steps = max(steps, 1)
    pct = cfg.pct_start if abs(cfg.pct_start * steps - 1) > 1e-9 else 2 / steps  # exactly one warm-up step divides by zero in PyTorch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=min(pct, 1.0))
    amp_dtype = precision(dev, cfg.amp)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype is torch.float16 else None
    history: list[dict[str, Any]] = []
    best, best_epoch, since, stopped = math.inf, 0, 0, "done"

    def tensors(x: np.ndarray, y: np.ndarray, m: np.ndarray) -> tuple:
        return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev), torch.from_numpy(np.ascontiguousarray(m, np.float32)).to(dev)

    resident = train.on_device(dev) if dev == "cuda" else None  # on Apple GPUs and the CPU memory is shared: nothing to gain
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        total = 0.0
        for i in range(0, len(order), cfg.batch):
            if cancel is not None and cancel.is_set():
                stopped = "cancelled"
                break
            idx = order[i : i + cfg.batch]
            idx = np.sort(idx) if cfg.sort else idx
            x, y, m = resident.batch(idx) if resident is not None else tensors(*train.batch(idx))
            x, y = augment(x, y)
            with torch.autocast(device_type=dev, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                logits = model(x)
            loss = loss_fn(logits.float(), y, m)  # the loss in float32
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                if cfg.clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, cfg.clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if cfg.clip:
                    torch.nn.utils.clip_grad_norm_(params, cfg.clip)
                opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        if stopped == "cancelled":
            break
        vl = val_loss(model, val, dev, cfg.val_batch)
        row = Epoch(epoch, cfg.epochs, total / len(train), vl, round(time.monotonic() - t0, 2), float(opt.param_groups[0]["lr"]))
        if vl < best:
            best, best_epoch, since = vl, epoch, 0
            torch.save(model.state_dict(), best_pt)
        else:
            since += 1
        extra = on_epoch(row) if on_epoch is not None else None
        history.append({"epoch": epoch, "train_loss": round(row.train_loss, 5), "val_loss": round(row.val_loss, 5),
                        "minutes": round(row.elapsed_sec / 60, 2)} | (extra or {}))  # fmt: skip
        if cfg.patience and since >= cfg.patience:
            stopped = "patience"
            break
        if time.monotonic() - t0 > cfg.max_seconds:
            stopped = "time_limit"
            break
    if best_pt.is_file():
        model.load_state_dict(torch.load(best_pt, map_location=dev, weights_only=True))
    model.eval()
    return Fit(history, best_epoch, best, stopped, dev, str(amp_dtype or torch.float32).removeprefix("torch."), resident is not None)


def val_loss(model, val: Pool, dev: str, batch: int = 32) -> float:  # noqa: ANN001
    import torch

    from vexel.train.run import loss_fn

    n = len(val)
    if not n:
        return 0.0
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, n, batch):
            x, y, m = val.batch(np.arange(i, min(i + batch, n)))
            out = model(torch.from_numpy(x).to(dev))
            total += float(loss_fn(out.float(), torch.from_numpy(y).to(dev), torch.from_numpy(np.ascontiguousarray(m, np.float32)).to(dev))) * len(x)
    return total / n


__all__ = ["DevicePool", "Epoch", "Fit", "FitConfig", "Part", "Pool", "fit", "val_loss"]
