"""This computer's measured training speed, so time estimates (and the advice between training
here and on a rented GPU) come from this computer, not from a constant.

``measure`` trains ``unet_s`` on random 256 x 256 inputs for about three seconds on the device a
job would use (Apple GPU, CUDA or CPU, with the same mixed precision), the way ``run`` does it
(each batch copied from memory and augmented), and returns megapixels per second. ``local_mpx_per_s`` keeps the result in ``~/.vexel/train/speed.json`` per device,
PyTorch version and network, so it is measured once.

Measured on an Apple M5 Pro (docs/plan_dl_platform.md 2.1): about 7.3 Mpx/s on its GPU
(112 images of 256 x 256 a second, float32), 0.44 Mpx/s on four CPU threads.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

REFERENCE_MPX_S = 7.3  # unet_s on an Apple M5 Pro GPU, float32: the unit of ``backends.GPUS[...]["speed"]``
SIZE, BATCH = 256, 16


def cache_path() -> Path:
    return Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "train" / "speed.json"


def _key(dev: str, arch: str, amp: bool, size: int = SIZE, batch: int = BATCH) -> str:
    import torch

    name = dev
    if dev == "cuda":
        name = torch.cuda.get_device_name(0)
    elif dev == "cpu":
        name = f"cpu{torch.get_num_threads()}"
    shape = "" if (size, batch) == (SIZE, BATCH) else f"|{batch}x{size}"
    return f"{name}|torch {torch.__version__}|{arch}|{'amp' if amp else 'fp32'}{shape}"


def measure(arch: str = "unet_s", dev: str | None = None, *, seconds: float = 3.0, amp: bool = True, size: int = SIZE,
            batch: int = BATCH) -> dict[str, Any]:  # fmt: skip
    """Train ``arch`` on random ``batch`` x ``size`` x ``size`` data for about ``seconds`` (after two
    warm-up steps). The shape matters on a CPU: 8 crops of 192 px ran 2.5x faster per pixel than 16 of 256."""
    import torch

    import numpy as np

    from vexel.train.run import _augment, device, loss_fn, precision
    from vexel.train.unet import build

    dev = dev or device()
    dtype = precision(dev, amp)
    torch.manual_seed(0)
    model = build(arch, 3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    xs = rng.random((batch, 1, size, size)).astype(np.float16)  # stored as ``run`` stores them
    ys = (rng.random((batch, 3, size, size)) > 0.5).astype(np.float16)
    sync = torch.mps.synchronize if dev == "mps" else (torch.cuda.synchronize if dev == "cuda" else (lambda: None))

    def step() -> None:
        x = torch.from_numpy(xs.astype(np.float32)).to(dev)
        y = torch.from_numpy(ys.astype(np.float32)).to(dev)
        x, y = _augment(x, y)
        with torch.autocast(device_type=dev, dtype=dtype or torch.float32, enabled=dtype is not None):
            out = model(x)
        loss = loss_fn(out.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(2):
        step()
    sync()
    t0, n = time.perf_counter(), 0
    while True:
        step()
        n += 1
        if n % 2 == 0:
            sync()
            if time.perf_counter() - t0 >= seconds:
                break
    dt = time.perf_counter() - t0
    images = n * batch / dt
    return {"device": dev, "arch": arch, "precision": str(dtype or torch.float32).removeprefix("torch."), "images_per_s": round(images, 1),
            "mpx_per_s": round(images * size * size / 1e6, 3), "shape": [batch, size], "measured": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip


def local_mpx_per_s(arch: str = "unet_s", *, amp: bool = True, measure_if_missing: bool = True, size: int = SIZE, batch: int = BATCH) -> float | None:
    """This computer's training speed for ``arch`` (cached); None when PyTorch is missing or it
    has not been measured and ``measure_if_missing`` is False."""
    try:
        from vexel.train.run import device
    except Exception:  # noqa: BLE001 - no PyTorch
        return None
    try:
        dev = device()
        key = _key(dev, arch, amp, size, batch)
    except Exception:  # noqa: BLE001
        return None
    path = cache_path()
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if key in cache:
        return float(cache[key]["mpx_per_s"])
    if not measure_if_missing:
        return None
    got = measure(arch, dev, amp=amp, size=size, batch=batch)
    cache[key] = got
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=1) + "\n", encoding="utf-8")
    return float(got["mpx_per_s"])


def local_device_label() -> str:
    try:
        from vexel.train.run import device

        dev = device()
    except Exception:  # noqa: BLE001
        return "no PyTorch"
    return {"mps": "Apple GPU", "cuda": "NVIDIA GPU", "cpu": "CPU only"}.get(dev, dev)


def default_arch() -> str:
    """The network to train from scratch here: ``unet_xs`` without a GPU (about half the work of
    ``unet_s``), else ``unet_s`` (docs/plan_dl_platform.md D4)."""
    try:
        from vexel.train.run import device

        return "unet_xs" if device() == "cpu" else "unet_s"
    except Exception:  # noqa: BLE001 - no PyTorch: training is not offered anyway
        return "unet_xs"


def arch_of_checkpoint(path: str | Path) -> str | None:
    """Which network (``job.ARCHS``) a ``best.pt`` belongs to, from its first layer's width;
    fine-tuning has to keep it."""
    import torch

    from vexel.train.job import ARCHS

    state = torch.load(path, map_location="cpu", weights_only=True)
    first = next((v for k, v in state.items() if k.endswith("weight") and v.ndim == 4), None)
    if first is None:
        return None
    return next((a for a, spec in ARCHS.items() if spec["width"] == first.shape[0]), None)


def finetune_minutes(n_regions: int, crops_per_region: int, epochs: int, patch: int, arch: str = "unet_s", *, amp: bool = True,
                     batch: int = 8, local: float | None = None) -> float:  # fmt: skip
    """Estimated minutes of region fine-tuning here (``vexel.train.roi_finetune``): training on
    the crops of the training regions (with three or more, one is held back), validation (about a
    third of a training pass on half as many crops), export and acceptance (about 6 s).
    ``local``: this computer's unet_s Mpx/s at this crop shape (measured once if missing)."""
    from vexel.train.job import ARCHS

    rate = local or local_mpx_per_s("unet_s", amp=amp, size=patch, batch=batch) or 0.44  # four CPU threads (docs/plan_dl_platform.md 2.1)
    width = ARCHS[arch]["width"] / ARCHS["unet_s"]["width"]
    train = (n_regions - 1 if n_regions >= 3 else 0.75 * n_regions) * crops_per_region
    val = (1 if n_regions >= 3 else n_regions) * max(4, crops_per_region // 2)
    mpx = epochs * (train + val / 3) * patch * patch / 1e6
    return round(mpx / rate * width**2 / 60 + 0.1, 1)


__all__ = ["REFERENCE_MPX_S", "arch_of_checkpoint", "cache_path", "default_arch", "finetune_minutes", "local_device_label",
           "local_mpx_per_s", "measure"]
