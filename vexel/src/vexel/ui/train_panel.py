"""Training a particle model from the particles a person corrected or drew, without leaving the
SEM window (0.8 plan, step B/C: the same job format and code as the rented GPUs).

``TrainJob`` runs in a worker thread: it packs this image's corrected or checked particle
measurements into a training bundle (``vexel.train.bundle``), trains on this computer
(``vexel.train.run``: Apple GPU, CUDA or CPU), starting from the particle model in use when its
weights checkpoint is available (fine-tuning; otherwise from scratch with synthetic images),
and imports the result as a new particle model (``model_store.import_model``: the same checks
as any import). Progress comes from the run's per-epoch log; cancelling stops at the next epoch.

The images stay on this computer. Training on a rented GPU needs the deployed service (0.8
plan step D) and, for another organisation's images, that organisation's consent.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from qtpy.QtCore import QObject, Signal

QUALITY = {  # name -> (synthetic training images, epochs when fine-tuning, epochs from scratch)
    "quick": (300, 8, 14),
    "standard": (800, 16, 24),
}


def train_home() -> Path:
    return Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "train"


def torch_missing() -> str | None:
    """Why training cannot run here (the training components are not installed), or None."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return "训练组件没有安装：在终端运行 uv sync --extra train --extra sem，或安装带训练组件的版本"
    return None


def base_checkpoint(model_ref: str | None) -> tuple[str, str] | None:
    """(path, sha256) of the weights checkpoint of an installed particle model, for fine-tuning."""
    if not model_ref or "@" not in model_ref:
        return None
    from vexel.runtime.model_store import models_dir, sha256

    mid, ver = model_ref.split("@", 1)
    for p in (models_dir() / mid / ver / "best.pt", train_home() / "out" / ver / "best.pt"):
        if p.exists():
            return str(p), sha256(p)
    return None


class Cancelled(Exception):
    pass


class TrainJob(QObject):
    progress = Signal(str)  # a log line
    epoch = Signal(int, int)  # epoch, of
    done = Signal(object)  # {"ref", "scores", "minutes", "fine_tuned", "samples", "out"}
    failed = Signal(str)

    def __init__(self, samples: list[Any], *, license: str, customer: bool, quality: str = "quick", base: tuple[str, str] | None = None,
                 job_id: str | None = None, test: list[Any] | None = None, classical: list[Any] | None = None) -> None:  # fmt: skip
        super().__init__()
        self.samples, self.license, self.customer = samples, license, customer
        self.test = test or []  # held-back samples (never trained on): the model and the classical method are scored on them
        self.classical = classical or []  # the classical method's labels on each test sample
        self.quality, self.base = quality, base
        self.job_id = job_id or time.strftime("sem-particles-ui-%Y%m%d-%H%M%S")
        self.cancelled = False

    def _log(self, line: str) -> None:
        if self.cancelled:
            raise Cancelled()
        self.progress.emit(line)
        m = re.match(r"epoch (\d+)/(\d+)", line)
        if m:
            self.epoch.emit(int(m.group(1)), int(m.group(2)))

    def run(self) -> None:
        try:
            self.done.emit(self._run())
        except Cancelled:
            self.failed.emit("已取消")
        except Exception as e:  # noqa: BLE001 - shown in the panel
            self.failed.emit(f"{type(e).__name__}: {e}")

    def _run(self) -> dict[str, Any]:
        from vexel.runtime.model_store import import_model
        from vexel.train.bundle import Bundle, write
        from vexel.train.job import parse
        from vexel.train.run import run

        home = train_home()
        (home / "bundles").mkdir(parents=True, exist_ok=True)
        bundle_path = home / "bundles" / f"{self.job_id}.zip"
        sha = write(bundle_path, Bundle("sem_particles", ["particles"], self.license, self.customer, self.samples, "SEM window"))
        n_syn, ep_ft, ep_scratch = QUALITY[self.quality]
        model: dict[str, Any] = {"arch": "unet_s"}
        if self.base:
            model["init"] = {"path": self.base[0], "sha256": self.base[1]}
        job = parse({"format": "vexel-train-job/1", "id": self.job_id, "task": "sem_particles", "model": model,
                     "data": {"synthetic": {"n_train": n_syn, "n_val": 40, "size": 256, "seed": 0},
                              "bundles": [{"path": str(bundle_path), "sha256": sha, "license": self.license, "customer": self.customer}]},
                     "train": {"epochs": ep_ft if self.base else ep_scratch, "batch": 16, "lr": 1e-3 if self.base else 2e-3, "seed": 0},
                     "limits": {"max_minutes": 60, "max_cost_usd": 0}, "backend": "local"})  # fmt: skip
        self.progress.emit(f"{len(self.samples)} 个修正过的测量，{'从当前模型继续训练' if self.base else '从头训练'}")
        r = run(job, home / "out", log=self._log)
        check = import_model(r.out, replace=True)
        res = {"ref": check.card.ref, "scores": r.scores, "minutes": r.minutes, "fine_tuned": bool(self.base), "samples": len(self.samples),
               "out": str(r.out), "test": None}  # fmt: skip
        if self.test:
            self.progress.emit("在留出的区域上比较新模型与经典方法…")
            res["test"] = score_on_test(check.card.ref, self.test, self.classical)
        res["enabled"] = res["test"] is None or res["test"]["model"]["f1"] >= res["test"]["classical"]["f1"]
        record(res)
        return res


def _pool(scores: list[tuple[dict[str, float], int]]) -> dict[str, float]:
    """Object-weighted mean of per-sample scores."""
    n = sum(w for _s, w in scores) or 1
    keys = ("precision", "recall", "f1", "mean_iou", "diameter_error")
    return {k: sum(s[k] * w for s, w in scores) / n for k in keys} | {"objects": n}


def score_on_test(ref: str, test: list[Any], classical: list[Any]) -> dict[str, Any]:
    """The new model and the classical method on the held-back samples (outlined truth)."""
    import numpy as np

    from vexel.packs.sem.annotate import evaluate
    from vexel.plugins import load_model

    model = load_model(ref)
    got_m, got_c = [], []
    for smp, cl in zip(test, classical):
        truth = smp.labels["particles"]
        n = max(1, int(len(np.unique(truth)) - 1))
        got_m.append((evaluate(model.instances(np.asarray(smp.image, np.float32), 0), truth), n))
        got_c.append((evaluate(cl, truth), n))
    return {"model": _pool(got_m), "classical": _pool(got_c), "samples": len(test)}


def history_path() -> Path:
    return train_home() / "models.json"


def history() -> list[dict[str, Any]]:
    """Every model trained here: ref, date, data, held-back scores, whether it was switched in."""
    import json

    try:
        return list(json.loads(history_path().read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return []


def record(res: dict[str, Any]) -> None:
    import json

    h = history()
    h.append({"ref": res["ref"], "date": time.strftime("%Y-%m-%d %H:%M"), "samples": res["samples"], "minutes": round(res["minutes"], 1),
              "fine_tuned": res["fine_tuned"], "test": res["test"], "enabled": res["enabled"]})  # fmt: skip
    history_path().parent.mkdir(parents=True, exist_ok=True)
    history_path().write_text(json.dumps(h, ensure_ascii=False, indent=1), encoding="utf-8")


def my_model() -> str | None:
    """The newest model trained here that was switched in and is still installed."""
    from vexel.runtime.model_store import supported, with_head

    if supported() is not None:
        return None
    installed = {c.ref for c in with_head("particles")}
    for e in reversed(history()):
        if e.get("enabled") and e["ref"] in installed:
            return e["ref"]
    return None


__all__ = ["QUALITY", "TrainJob", "base_checkpoint", "history", "my_model", "record", "score_on_test", "torch_missing", "train_home"]
