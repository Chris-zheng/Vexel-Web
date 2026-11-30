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

# GPU per backend and its price in USD per hour: PLACEHOLDERS until step D - check the
# providers' price lists and set VEXEL_GPU_PRICE_<BACKEND> (e.g. VEXEL_GPU_PRICE_AUTODL=0.35).
GPUS: dict[str, dict[str, Any]] = {
    "local": {"gpu": "this computer", "usd_per_hour": 0.0, "speed": 1.0},
    "autodl": {"gpu": "RTX 4090 24 GB", "usd_per_hour": 0.35, "speed": 6.0},
    "modal": {"gpu": "L4 24 GB", "usd_per_hour": 0.80, "speed": 3.0},
    "runpod": {"gpu": "RTX 4090 24 GB", "usd_per_hour": 0.70, "speed": 6.0},
}
# megapixels a second through unet_s on this computer's GPU (Apple M5 Pro: 6.8 measured in step B);
# ``speed`` above is relative to it (estimates, refined after the first real runs)
LOCAL_MPX_PER_S = float(os.environ.get("VEXEL_TRAIN_LOCAL_MPX_S", "6.0"))
SECRETS = {
    "local": [],
    "autodl": ["AUTODL_TOKEN"],
    "modal": ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"],
    "runpod": ["RUNPOD_API_KEY"],
}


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def price(backend: str) -> float:
    env = os.environ.get(f"VEXEL_GPU_PRICE_{backend.upper()}")
    try:
        return float(env) if env else float(GPUS[backend]["usd_per_hour"])
    except ValueError:
        return float(GPUS[backend]["usd_per_hour"])


def estimate_minutes(job: Job, backend: str) -> float:
    """Training time from pixels seen (data generation and export add a few minutes)."""
    s = job.synthetic
    mpx = s["n_train"] * s["size"] ** 2 * job.train["epochs"] / 1e6
    width = ARCHS[job.arch]["width"] / ARCHS["unet_s"]["width"]
    seconds = mpx / LOCAL_MPX_PER_S * width**2 / GPUS[backend]["speed"]
    return round(seconds / 60 + 3, 1)


def plan(job: Job, backend: str | None = None) -> Submission:
    """What running ``job`` on ``backend`` means; raises ``LimitExceeded`` when the estimate is
    over the job's own time or cost limit (so nothing over the limit is ever started)."""
    backend = backend or job.backend
    if backend not in GPUS:
        raise ValueError(f"unknown backend {backend!r}")
    minutes = estimate_minutes(job, backend)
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
            "create a container instance (GPU above) from the Vexel image in AutoDL's image registry",
            "copy job.json to /job, run the command, then copy /out (model.onnx, card.json, metrics.json) to the gateway",
            "release the instance (billing stops)",
        ],
        "modal": [
            "call the deployed Modal function `vexel-train` (GPU above, image built from the same Dockerfile) with job.json",
            "the function returns /out as a tar archive; the gateway stores it",
        ],
        "runpod": [
            "start a serverless job on the `vexel-train` endpoint (image above) with job.json as input",
            "poll until done; the handler uploads /out to the gateway",
        ],
    }[backend] + ([] if backend == "local" else common)
    notes = [] if backend == "local" else [
        "dry run: nothing was sent; real submission comes with step D (servers and accounts)",
        f"price ${price(backend):.2f}/h is {'from VEXEL_GPU_PRICE_' + backend.upper() if os.environ.get('VEXEL_GPU_PRICE_' + backend.upper()) else 'a placeholder: check the provider and set VEXEL_GPU_PRICE_' + backend.upper()}",
        "time is estimated from this computer's speed; it is refined after the first real run",
    ]  # fmt: skip
    return Submission(backend=backend, dry_run=backend != "local", gpu=GPUS[backend]["gpu"], image=IMAGE if backend != "local" else "",
                      command=command, data=data, est_minutes=minutes, est_cost_usd=cost, secrets=SECRETS[backend], steps=steps,
                      notes=notes)  # fmt: skip


def submit(job: Job, backend: str | None = None) -> Submission:
    """Submit for real: only ``local`` (by the caller) until step D."""
    sub = plan(job, backend)
    if sub.backend != "local":
        raise NotImplementedError(f"{sub.backend}: real submission is not built yet (0.8 plan, step D); use the dry run")
    return sub


__all__ = ["GPUS", "IMAGE", "LimitExceeded", "Submission", "estimate_minutes", "plan", "price", "submit"]
