"""Where a training job runs: this computer, or a rented GPU (AutoDL in mainland China, Modal or
RunPod elsewhere). Until step D of the 0.8 plan the rented ones are **dry runs**: ``plan``
returns exactly what would be submitted (container, command, GPU, data transfer, estimated
time and cost, which secrets the server needs - by name, never their values) and nothing is
sent anywhere.

Every backend runs the same container (``deploy/train/Dockerfile``) and the same command,
``vexel train run job.json --out /out``, so a job gives the same model everywhere (step D checks
that: the same job on two backends, validation scores within 2 %).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any

from vexel.train.job import ARCHS, Job

IMAGE = "vexel-train:0.8"  # built from deploy/train/Dockerfile; pushed to each provider's registry in step D

# GPU per backend and its price in USD per hour, from the providers' price lists on 2026-12-04
# (docs/plan_0.9_cloud_gpu_and_fluorescence.md 1.3: AutoDL about 1.9-2.0 CNY/h, RunPod Secure Cloud
# about $0.69/h, Modal L4 $0.80/h). Prices change: check before ordering, override with
# VEXEL_GPU_PRICE_<BACKEND> (e.g. VEXEL_GPU_PRICE_AUTODL=0.28).
GPUS: dict[str, dict[str, Any]] = {
    "local": {"gpu": "this computer", "usd_per_hour": 0.0, "speed": 1.0},
    "autodl": {"gpu": "RTX 4090 24 GB", "usd_per_hour": 0.28, "speed": 6.0},
    "modal": {"gpu": "L4 24 GB", "usd_per_hour": 0.80, "speed": 2.0, "startup_min": 2.0},  # measured 2026-12-08 (below)
    "runpod": {"gpu": "RTX 4090 24 GB", "usd_per_hour": 0.69, "speed": 6.0},
}
# ``speed`` above: relative to unet_s on an Apple M5 Pro GPU (``speed.REFERENCE_MPX_S``, measured);
# the rented GPUs' are estimates, refined after the first real runs. Modal L4, measured 2026-12-07: a
# 3000-image, 30-epoch unet_s job trained in 9.97 min (9.9 Mpx/s with data generation, 1.35x the
# reference; about 4 min more to start the GPU and upload): no faster than an Apple M5 Pro. With the
# training rows kept on the GPU (2026-12-08, ``loop.Pool.on_device``) the same job with two classes
# trained in 7.0-7.7 min (about 2x the reference), 0.4-0.6 min more to start once the image was
# built: "startup_min" 2 leaves room for a cold start. This computer's own speed is
# measured once (``vexel.train.speed``); until then, or without PyTorch, this fallback is used.
LOCAL_MPX_PER_S = float(os.environ.get("VEXEL_TRAIN_LOCAL_MPX_S", "6.0"))
CLOUD_STARTUP_MIN = 4.0  # start the instance, pull the image, upload: estimate (2-5 min), measured in D5
SYNTH_PER_S = 60.0  # synthetic training images generated a second (several processes; SEM ~90, droplets ~40)
CLOUD_ADVICE_MINUTES = 15.0  # advise a rented GPU when this computer would take longer (docs/plan_dl_platform.md 5)
# mainland China: AutoDL (data stays in China). Elsewhere Modal (decided 2026-12-07): our jobs are minutes
# long and irregular, Modal bills per second with nothing when idle and never runs on third-party hosts;
# RunPod Secure Cloud stays an option for long jobs (cheaper per hour). docs/deploy_cloud_training.md
REGION_BACKEND = {"cn": "autodl", "intl": "modal"}
REGION_OPTIONS = {"cn": ["local", "autodl"], "intl": ["local", "modal", "runpod"]}  # what each region may use
SECRETS = {
    "local": [],
    "autodl": ["AUTODL_TOKEN"],
    "modal": ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"],
    "runpod": ["RUNPOD_API_KEY"],
}
# Fixed non-expandable data disk limits per backend (GB). AutoDL elastic containers have a fixed
# 50 GB data disk (docs/deploy_cloud_training.md 2.4); reserve 5 GB for checkpoints & outputs.
DISK_LIMIT_GB: dict[str, float | None] = {"local": None, "autodl": 50.0, "modal": None, "runpod": None}
DISK_RESERVE_GB = 5.0

# Modal bills GPU + CPU + RAM separately per second (2026-12 standard list rates):
# L4 GPU $0.80/h + CPU $0.0472/core·h ($0.0000131/core·s) + RAM $0.0080/GiB·h ($0.00000222/GiB·s).
# Defaults match deploy/train/modal_app.py (2 cores, 8192 MiB = 8 GiB; 8 cores gave no speed-up, plan_dl_platform.md 6.5).
MODAL_DEFAULT_CPU = 2.0
MODAL_DEFAULT_MEMORY_MB = 8192
MODAL_CPU_USD_PER_CORE_H = 0.0472
MODAL_MEM_USD_PER_GIB_H = 0.0080


class LimitExceeded(ValueError):
    pass


@dataclass
class Submission:
    backend: str
    dry_run: bool
    gpu: str
    image: str
    command: list[str]
    data: str
    est_minutes: float
    est_cost_usd: float
    secrets: list[str]
    steps: list[str] = field(default_factory=list)  # what the backend would do, in order
    notes: list[str] = field(default_factory=list)
    est_disk_gb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def modal_hourly_breakdown() -> dict[str, float]:
    """Return Modal hourly cost breakdown (GPU + CPU + RAM) matching deploy/train/modal_app.py."""
    try:
        cpu = max(0.25, float(os.environ.get("VEXEL_MODAL_CPU", str(MODAL_DEFAULT_CPU))))
    except ValueError:
        cpu = MODAL_DEFAULT_CPU
    try:
        mem_mb = max(256.0, float(os.environ.get("VEXEL_MODAL_MEMORY_MB", str(MODAL_DEFAULT_MEMORY_MB))))
    except ValueError:
        mem_mb = float(MODAL_DEFAULT_MEMORY_MB)
    mem_gib = mem_mb / 1024.0
    gpu_h = float(GPUS["modal"]["usd_per_hour"])
    cpu_h = cpu * MODAL_CPU_USD_PER_CORE_H
    mem_h = mem_gib * MODAL_MEM_USD_PER_GIB_H
    return {
        "cpu_cores": cpu,
        "memory_gib": round(mem_gib, 2),
        "gpu_usd_h": round(gpu_h, 4),
        "cpu_usd_h": round(cpu_h, 4),
        "memory_usd_h": round(mem_h, 4),
        "total_usd_h": round(gpu_h + cpu_h + mem_h, 4),
    }


def price(backend: str) -> float:
    env = os.environ.get(f"VEXEL_GPU_PRICE_{backend.upper()}")
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    if backend == "modal":
        return modal_hourly_breakdown()["total_usd_h"]
    return float(GPUS[backend]["usd_per_hour"])


def rate_mpx_per_s(backend: str, local: float | None = None) -> float:
    """Megapixels a second through unet_s: this computer's measured speed (``local``, or the cached
    measurement, or the fallback), or the rented GPU's estimate."""
    from vexel.train.speed import REFERENCE_MPX_S, local_mpx_per_s

    if backend == "local":
        return local or local_mpx_per_s(measure_if_missing=False) or LOCAL_MPX_PER_S
    return REFERENCE_MPX_S * float(GPUS[backend]["speed"])


def estimate_minutes(job: Job, backend: str, local: float | None = None) -> float:
    """Training time from pixels seen, plus making the synthetic data, plus (rented GPU) starting
    the machine. ``local``: this computer's measured Mpx/s (``vexel.train.speed``)."""
    s = job.synthetic
    mpx = s["n_train"] * s["size"] ** 2 * job.train["epochs"] / 1e6
    width = ARCHS[job.arch]["width"] / ARCHS["unet_s"]["width"]
    seconds = mpx / rate_mpx_per_s(backend, local) * width**2
    seconds += (s["n_train"] + s["n_val"]) * (s["size"] / 256) ** 2 / SYNTH_PER_S
    return round(seconds / 60 + (startup_minutes(backend) if backend != "local" else 0.5), 1)


def startup_minutes(backend: str) -> float:
    """Starting the rented machine and uploading, as measured for ``backend`` (else the estimate)."""
    return float(GPUS.get(backend, {}).get("startup_min", CLOUD_STARTUP_MIN))


def estimate_disk_gb(job: Job) -> float:
    """Estimated disk footprint (GB) for disk-backed synthetic chunks plus checkpoints/ONNX output."""
    from vexel.train.store import budget_bytes, row_bytes

    s = job.synthetic
    size = int(s["size"])
    train_bytes = int(s["n_train"]) * row_bytes(job.task, size, labels=False)
    val_bytes = int(s["n_val"]) * row_bytes(job.task, size, labels=True)
    budget = budget_bytes()
    on_disk = (train_bytes if train_bytes > budget else 0) + (val_bytes if val_bytes > budget else 0)
    return round(on_disk / 1e9 + 0.5, 2)


def plan(job: Job, backend: str | None = None) -> Submission:
    """What running ``job`` on ``backend`` means; raises ``LimitExceeded`` when the estimate is
    over the job's own time, cost, or backend disk limit (so nothing over the limit is ever started)."""
    backend = backend or job.backend
    if backend not in GPUS:
        raise ValueError(f"unknown backend {backend!r}")
    minutes = estimate_minutes(job, backend)
    disk_gb = estimate_disk_gb(job)
    disk_limit = DISK_LIMIT_GB.get(backend)
    if disk_limit is not None and disk_gb > (disk_limit - DISK_RESERVE_GB):
        usable = disk_limit - DISK_RESERVE_GB
        raise LimitExceeded(
            f"{backend}: synthetic cache needs ~{disk_gb:.1f} GB, over {backend}'s {disk_limit:g} GB fixed data disk "
            f"(usable {usable:g} GB): lower n_train or size"
        )
    # billed for the whole limit in the worst case: the job stops itself at max_minutes
    cost = round(price(backend) * min(minutes, job.limits["max_minutes"]) / 60, 2)
    worst = round(price(backend) * job.limits["max_minutes"] / 60, 2)
    if backend != "local" and worst > job.limits["max_cost_usd"]:
        raise LimitExceeded(f"{backend}: up to {job.limits['max_minutes']:g} min at ${price(backend):.2f}/h is ${worst:.2f}, "
                            f"over the job's limit of ${job.limits['max_cost_usd']:g}: lower max_minutes or raise max_cost_usd")  # fmt: skip
    command = ["vexel", "train", "run", "/job/job.json", "--out", "/out"]
    data = "synthetic, generated on the GPU machine from the job's seed (nothing uploaded)"
    if job.bundles:
        data = f"{len(job.bundles)} bundle(s) fetched by the container and checked against their SHA-256" + (
            "; includes the organisation's own images (allowed only with its consent)" if job.customer_data else "")  # fmt: skip
    common = [f"stop at {job.limits['max_minutes']:g} min (the job's limit) whatever happens"]
    steps = {
        "local": ["run in this process: `vexel train run job.json --out out/`"],
        "autodl": [
            "create an elastic deployment (type Container, GPU above) from the saved Vexel image; it starts `vexel train worker` on port 6006",
            "send job.json to the worker at the container's service_6006 URL, wait, then download /out (model.onnx, card.json, metrics.json)",
            "delete the deployment (billing stops; the container's disk is released at once)",
        ],
        "modal": [
            "spawn the deployed Modal function `vexel-train`/`train` (deploy/train/modal_app.py: GPU above, same install as the Dockerfile) with job.json",
            "the function returns /out as a tar.gz archive; the gateway stores it (Modal stops billing when the function returns)",
        ],
        "runpod": [
            "start a serverless job on the `vexel-train` endpoint (image above) with job.json as input",
            "poll until done; the handler uploads /out to the gateway",
        ],
    }[backend] + ([] if backend == "local" else common)
    notes = [] if backend == "local" else [
        "dry run: nothing was sent; real submission comes with step D (servers and accounts)",
        f"price ${price(backend):.2f}/h is {'from VEXEL_GPU_PRICE_' + backend.upper() if os.environ.get('VEXEL_GPU_PRICE_' + backend.upper()) else 'from the price list of 2026-12-04: check the provider, or set VEXEL_GPU_PRICE_' + backend.upper()}",
        "time is estimated from the GPU's expected speed and a few minutes to start it; refined after the first real run",
    ]  # fmt: skip
    if backend == "modal" and not os.environ.get("VEXEL_GPU_PRICE_MODAL"):
        bd = modal_hourly_breakdown()
        notes.append(
            f"Modal hourly rate ${bd['total_usd_h']:.2f}/h = GPU ${bd['gpu_usd_h']:.2f}/h "
            f"+ {bd['cpu_cores']:g} CPU ${bd['cpu_usd_h']:.2f}/h + {bd['memory_gib']:g} GiB RAM ${bd['memory_usd_h']:.2f}/h"
        )
    if disk_limit is not None:
        notes.append(f"estimated disk footprint ~{disk_gb:.1f} GB (fixed {disk_limit:g} GB container disk)")
    return Submission(backend=backend, dry_run=backend != "local", gpu=GPUS[backend]["gpu"], image=IMAGE if backend != "local" else "",
                      command=command, data=data, est_minutes=minutes, est_cost_usd=cost, secrets=SECRETS[backend], steps=steps,
                      notes=notes, est_disk_gb=disk_gb)  # fmt: skip


@dataclass
class Advice:
    """Where to train ``job``: here or on a rented GPU, and why."""

    backend: str  # "local" or a rented one
    reason: str
    local_minutes: float
    local_device: str
    options: list[Submission] = field(default_factory=list)  # every backend within the job's limits

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def advise(job: Job, region: str = "intl", *, local: float | None = None, threshold_min: float = CLOUD_ADVICE_MINUTES) -> Advice:
    """Train here unless this computer would take longer than ``threshold_min`` minutes; then the
    rented GPU of the ``region`` ("cn": AutoDL, the data stays in mainland China; "intl": Modal).
    Jobs with an organisation's own images are advised to stay here unless it has agreed."""
    from vexel.train.speed import local_device_label

    if region not in REGION_BACKEND:
        raise ValueError(f"region: one of {', '.join(REGION_BACKEND)}")
    options = []
    for name in REGION_OPTIONS[region]:
        try:
            options.append(plan(job, name) if name != "local" else _local_plan(job, local))
        except LimitExceeded:
            continue
    here = estimate_minutes(job, "local", local)
    dev = local_device_label()
    cloud = REGION_BACKEND[region]
    if here <= threshold_min:
        return Advice("local", f"about {here:.0f} min on this computer ({dev}): no need to rent a GPU", here, dev, options)
    if job.customer_data:
        return Advice("local", f"about {here:.0f} min here ({dev}), but the data includes the organisation's own images: "
                               "rent a GPU only with its consent", here, dev, options)  # fmt: skip
    rented = next((o for o in options if o.backend == cloud), None)
    if rented is None:
        return Advice("local", f"about {here:.0f} min here ({dev}); {cloud} is over the job's time or cost limit", here, dev, options)
    return Advice(cloud, f"about {here:.0f} min on this computer ({dev}) against about {rented.est_minutes:.0f} min "
                         f"(${rented.est_cost_usd:.2f}) on {cloud} ({rented.gpu})", here, dev, options)  # fmt: skip


def _local_plan(job: Job, local: float | None) -> Submission:
    sub = plan(job, "local")
    sub.est_minutes = estimate_minutes(job, "local", local)
    return sub


def submit(job: Job, backend: str | None = None) -> Submission:
    """Submit for real: only ``local`` (by the caller) until step D."""
    sub = plan(job, backend)
    if sub.backend != "local":
        raise NotImplementedError(f"{sub.backend}: real submission is not built yet (0.8 plan, step D); use the dry run")
    return sub


__all__ = ["DISK_LIMIT_GB", "GPUS", "IMAGE", "REGION_BACKEND", "REGION_OPTIONS", "Advice", "LimitExceeded", "Submission", "advise",
           "estimate_disk_gb", "estimate_minutes", "modal_hourly_breakdown", "plan", "price", "rate_mpx_per_s", "startup_minutes", "submit"]
