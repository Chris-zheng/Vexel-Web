"""The training job: one declarative JSON format for every backend (this computer, AutoDL,
Modal, RunPod). A job names a task, a network from a fixed list, its data, a few allowlisted
training settings and hard limits; nothing else (no code, no shell commands, no URLs other than
data bundles with a checksum).

    {
      "format": "vexel-train-job/1",
      "id": "sem-particles-2026-11-29",
      "task": "sem_particles",
      "model": {"arch": "unet_s"},
      "data": {"synthetic": {"n_train": 2000, "n_val": 200, "size": 256, "seed": 0},
               "bundles": []},
      "train": {"epochs": 30, "batch": 16, "lr": 0.002, "seed": 0},
      "limits": {"max_minutes": 120, "max_cost_usd": 5.0},
      "backend": "local"
    }

Data bundles (exported annotations) carry a SHA-256 and a licence; customer data is only
allowed when the organisation has agreed (the gateway checks that, ``allow_customer_data``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMAT = "vexel-train-job/1"
from vexel.train.tasks import TASKS  # noqa: E402 - the one task registry (a module registers its own there)

ARCHS = {
    "unet_xs": {"width": 12, "params_m": 1.1},
    "unet_s": {"width": 16, "params_m": 2.0},
    "unet_m": {"width": 32, "params_m": 7.9},
}
BACKENDS = ("local", "autodl", "modal", "runpod")
TRAIN_RANGES: dict[str, tuple[float, float, type]] = {
    "epochs": (1, 500, int),
    "batch": (1, 128, int),
    "lr": (1e-5, 1e-1, float),
    "seed": (0, 2**31 - 1, int),
    "patience": (0, 100, int),  # stop when the validation loss has not improved for this many epochs (0: never)
    "amp": (0, 1, int),  # mixed precision on a GPU (bf16, or fp16 on CUDA without bf16): 1 on, 0 full float32
}
TRAIN_DEFAULTS = {"epochs": 30, "batch": 16, "lr": 2e-3, "seed": 0, "patience": 0, "amp": 1}
SYNTH_RANGES: dict[str, tuple[float, float, type]] = {
    "n_train": (0, 200_000, int),
    "n_val": (0, 20_000, int),
    "size": (64, 1024, int),
    "seed": (0, 2**31 - 1, int),
    "se_fraction": (0.0, 1.0, float),  # SEM particles: share of samples with the physical SE edge effect (absent: 0, as before)
}
LIMIT_RANGES = {"max_minutes": (1, 24 * 60, float), "max_cost_usd": (0, 500, float)}
ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


SE_FRACTION = 0.5  # new SEM particle jobs: half the synthetic samples with the SE edge effect


class JobError(ValueError):
    pass


@dataclass
class Bundle:
    path: str  # a local path or an https URL (the backend fetches it)
    sha256: str
    license: str
    customer: bool = False  # contains an organisation's own images


@dataclass
class Job:
    id: str
    task: str
    arch: str
    synthetic: dict[str, int]
    bundles: list[Bundle]
    train: dict[str, Any]
    limits: dict[str, float]
    backend: str = "local"
    extra: dict[str, Any] = field(default_factory=dict)
    init: dict[str, str] | None = None  # {"path", "sha256"}: start from these weights (fine-tuning), same arch and task

    def to_dict(self) -> dict[str, Any]:
        return {"format": FORMAT, "id": self.id, "task": self.task, "model": {"arch": self.arch} | ({"init": self.init} if self.init else {}),
                "data": {"synthetic": self.synthetic, "bundles": [b.__dict__ for b in self.bundles]},
                "train": self.train, "limits": self.limits, "backend": self.backend}  # fmt: skip

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @property
    def customer_data(self) -> bool:
        return any(b.customer for b in self.bundles)


def _ranged(src: dict[str, Any], ranges: dict[str, tuple[float, float, type]], where: str) -> dict[str, Any]:
    out = {}
    for k, v in src.items():
        if k not in ranges:
            raise JobError(f"{where}: unknown setting {k!r} (allowed: {', '.join(ranges)})")
        lo, hi, typ = ranges[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (typ is int and int(v) != v):
            raise JobError(f"{where}.{k}: needs a {'whole ' if typ is int else ''}number")
        if not lo <= v <= hi:
            raise JobError(f"{where}.{k}: {v} outside {lo:g}-{hi:g}")
        out[k] = typ(v)
    return out


def _keys(d: Any, allowed: set[str], where: str) -> dict[str, Any]:
    if not isinstance(d, dict):
        raise JobError(f"{where}: needs an object")
    extra = set(d) - allowed
    if extra:
        raise JobError(f"{where}: unknown field(s) {', '.join(sorted(extra))}")
    return d


def parse(obj: dict[str, Any] | str) -> Job:
    """A checked job from its JSON (text or parsed). Raises ``JobError`` with the reason."""
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError as e:
            raise JobError(f"not JSON: {e}") from e
    d = _keys(obj, {"format", "id", "task", "model", "data", "train", "limits", "backend"}, "job")
    if d.get("format") != FORMAT:
        raise JobError(f"format must be {FORMAT!r}")
    jid = str(d.get("id", ""))
    if not ID.match(jid):
        raise JobError("id: lower-case letters, digits, '.', '_' or '-', at most 64")
    task = d.get("task")
    if task not in TASKS:
        raise JobError(f"task: one of {', '.join(TASKS)}")
    mdl = _keys(d.get("model", {}), {"arch", "init"}, "model")
    arch = mdl.get("arch", "unet_s")
    if arch not in ARCHS:
        raise JobError(f"model.arch: one of {', '.join(ARCHS)}")
    init = None
    if mdl.get("init") is not None:
        init = _keys(mdl["init"], {"path", "sha256"}, "model.init")
        if not re.fullmatch(r"[0-9a-f]{64}", str(init.get("sha256", ""))) or not str(init.get("path", "")) or re.match(r"^[a-z]+://", str(init["path"])):
            raise JobError("model.init: a local weights file (best.pt of an earlier job) and its sha256")
        init = {"path": str(init["path"]), "sha256": str(init["sha256"])}
    data = _keys(d.get("data", {}), {"synthetic", "bundles"}, "data")
    synth = {"n_train": 2000, "n_val": 200, "size": 256, "seed": 0} | _ranged(_keys(data.get("synthetic", {}), set(SYNTH_RANGES), "data.synthetic"), SYNTH_RANGES, "data.synthetic")
    bundles = []
    for i, b in enumerate(data.get("bundles") or []):
        b = _keys(b, {"path", "sha256", "license", "customer"}, f"data.bundles[{i}]")
        if not re.fullmatch(r"[0-9a-f]{64}", str(b.get("sha256", ""))):
            raise JobError(f"data.bundles[{i}].sha256: 64 hex digits")
        path = str(b.get("path", ""))
        if not path or (re.match(r"^[a-z]+://", path) and not path.startswith("https://")):
            raise JobError(f"data.bundles[{i}].path: a file path or an https URL")
        if not str(b.get("license", "")).strip():
            raise JobError(f"data.bundles[{i}].license: required (training data must have a known licence)")
        bundles.append(Bundle(path, b["sha256"], str(b["license"]), bool(b.get("customer", False))))
    if synth["n_train"] == 0 and not bundles:
        raise JobError("data: no training data (synthetic n_train is 0 and no bundles)")
    train = TRAIN_DEFAULTS | _ranged(_keys(d.get("train", {}), set(TRAIN_RANGES), "train"), TRAIN_RANGES, "train")
    limits = {"max_minutes": 120.0, "max_cost_usd": 5.0} | _ranged(_keys(d.get("limits", {}), set(LIMIT_RANGES), "limits"), LIMIT_RANGES, "limits")
    backend = d.get("backend", "local")
    if backend not in BACKENDS:
        raise JobError(f"backend: one of {', '.join(BACKENDS)}")
    return Job(jid, task, arch, synth, bundles, train, limits, backend, init=init)


def load(path: str | Path) -> Job:
    return parse(Path(path).read_text(encoding="utf-8"))


def example(job_id: str = "sem-particles-local", task: str = "sem_particles", **train: Any) -> Job:
    """A small job that runs on a laptop GPU in minutes (checks the pipeline, not a release model)."""
    return parse({"format": FORMAT, "id": job_id, "task": task, "model": {"arch": "unet_s"},
                  "data": {"synthetic": {"n_train": 800, "n_val": 80, "size": 256, "seed": 0} | ({"se_fraction": SE_FRACTION} if task == "sem_particles" else {})},
                  "train": {"epochs": 8, "batch": 16, "lr": 2e-3, "seed": 0} | train,
                  "limits": {"max_minutes": 30, "max_cost_usd": 0}})  # fmt: skip


__all__ = ["ARCHS", "BACKENDS", "FORMAT", "TASKS", "Bundle", "Job", "JobError", "example", "load", "parse"]
