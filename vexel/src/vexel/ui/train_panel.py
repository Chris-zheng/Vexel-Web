"""Training a particle model from the particles a person corrected or drew, without leaving the
SEM window (0.8 plan, step B/C: the same job format and code as the rented GPUs).

``TrainJob`` runs in a worker thread: it packs this image's corrected or checked particle
measurements into a training bundle (``vexel.train.bundle``), trains on this computer
(``vexel.train.run``: Apple GPU, CUDA or CPU), starting from the particle model in use when its
weights checkpoint is available (fine-tuning; otherwise from scratch with synthetic images),
and imports the result as a new particle model (``model_store.import_model``: the same checks
as any import). Progress comes from the run's per-epoch log; cancelling stops at the next epoch.

With a fine-tunable model installed (its ``best.pt``) the fast route is ``train.roi_finetune``
(region crops only). Quality "cloud" sends the same synthetic-plus-regions job, bigger, to the
rented GPU set up on this computer (``vexel.train.remote`` / ``vexel.train.worker``); another
organisation's images go there only with that organisation's consent.
"""

from __future__ import annotations

import os
import re
import time

import numpy as np
from pathlib import Path
from typing import Any

from qtpy.QtCore import QObject, Signal

QUALITY = {  # name -> (synthetic training images, epochs when fine-tuning, epochs from scratch)
    "quick": (300, 8, 14),
    "standard": (800, 16, 24),
    "cloud": (3000, 30, 60),  # on the rented GPU (``vexel.train.remote``): many more synthetic images and epochs
}
# fine-tuning from a base checkpoint (``train.roi_finetune``: crops from the regions only, half of
# them on particle boundaries): name -> (epochs, crops per region, time limit in seconds). On a
# synthetic benchmark this matched or beat the synthetic-mix route in a fifth of the time
# (docs/progress_0.8_stepC.md, 2026-12-03); without a checkpoint the synthetic-mix route is used,
# because regions alone are too little to train from scratch.
FINETUNE = {"quick": (24, 16, 240.0), "standard": (60, 32, 600.0)}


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


def cloud_target() -> Any:
    """Where 在线 GPU trains: ``"modal"`` when this computer is logged in to Modal (the direct
    version), else the training server set up here (``vexel.train.remote``), else None."""
    from vexel.train import modal_client
    from vexel.train.remote import configured

    if modal_client.status() == "ready":
        return "modal"
    return configured()


def cloud_possible() -> bool:
    """在线 GPU can be offered: Modal is installed (logging in is one click) or a server is set up."""
    from vexel.train import modal_client
    from vexel.train.remote import configured

    return modal_client.installed() or configured() is not None


class Cancelled(Exception):
    pass


class TrainJob(QObject):
    progress = Signal(str)  # a log line
    epoch = Signal(int, int)  # epoch, of
    done = Signal(object)  # {"ref", "scores", "minutes", "fine_tuned", "samples", "out"}
    failed = Signal(str)

    def __init__(self, samples: list[Any], *, license: str, customer: bool, quality: str = "quick", base: tuple[str, str] | None = None,
                 job_id: str | None = None, test: list[Any] | None = None, classical: list[Any] | None = None,
                 base_ref: str | None = None, consent: bool = False) -> None:  # fmt: skip
        super().__init__()
        self.samples, self.license, self.customer = samples, license, customer
        self.test = test or []  # held-back samples (never trained on): the model and the classical method are scored on them
        self.classical = classical or []  # the classical method's labels on each test sample
        self.base_ref = base_ref  # the installed model whose best.pt the fast fine-tuning starts from
        self.consent = consent  # the organisation agreed to train on a rented GPU (customer images only)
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
        if self.quality == "cloud":
            return self._run_mixed(remote=True)
        if self.base_ref:
            from vexel.train.roi_finetune import _resolve_base_checkpoint

            if _resolve_base_checkpoint(self.base_ref) is None and self.base:
                # trained here but installed without its checkpoint: put the (checksummed) best.pt next to the model
                import shutil

                from vexel.runtime.model_store import models_dir, sha256

                mid, ver = self.base_ref.split("@", 1)
                dest = models_dir() / mid / ver
                if dest.is_dir() and sha256(self.base[0]) == self.base[1]:
                    shutil.copy2(self.base[0], dest / "best.pt")
            if _resolve_base_checkpoint(self.base_ref) is not None:  # the installed model keeps its checkpoint
                return self._run_finetune()
        return self._run_mixed()

    def _run_finetune(self) -> dict[str, Any]:
        """Fast fine-tuning of the installed base model on the training regions only."""
        import threading

        from vexel.train.roi_finetune import RoiSample, RoiTrainConfig, finetune_from_rois

        from vexel.train.roi_finetune import _resolve_base_checkpoint
        from vexel.train.speed import arch_of_checkpoint, finetune_minutes, local_device_label

        epochs, crops, limit = FINETUNE[self.quality]
        rois = [RoiSample(f"r{i}", (0, 0, smp.image.shape[1], smp.image.shape[0]), np.asarray(smp.image, np.float32),
                          np.asarray(smp.labels["particles"], np.int32), smp.note) for i, smp in enumerate(self.samples)]  # fmt: skip
        arch = arch_of_checkpoint(_resolve_base_checkpoint(self.base_ref)) or "unet_s"  # fine-tuning keeps the base model's network
        est = finetune_minutes(len(rois), crops, epochs, 192, arch)
        self.progress.emit(f"预计约 {max(est, 0.1):.1f} 分钟（{local_device_label()}，{arch}；最多 {limit / 60:.0f} 分钟）")
        cfg = RoiTrainConfig(model_id=self.base_ref.split("@")[0], version=self.job_id, arch=arch, epochs=epochs, patch_size=192,
                             crops_per_roi=crops, lr=1e-3, patience=8, max_seconds=limit, base_model_ref=self.base_ref, register_model=True)  # fmt: skip
        cancel = threading.Event()
        self._cancel_event = cancel

        def on_epoch(t: Any) -> None:
            if self.cancelled:
                cancel.set()
            self.progress.emit(f"epoch {t.epoch}/{t.total_epochs}: train {t.train_loss:.4f}, validation {t.val_loss:.4f}")
            self.epoch.emit(int(t.epoch), int(t.total_epochs))

        self.progress.emit(f"{len(rois)} 个训练区域，从 {self.base_ref} 继续训练")
        t0 = time.monotonic()
        r = finetune_from_rois(rois, cfg, train_home() / "out" / self.job_id, on_epoch=on_epoch, cancel_event=cancel)
        if r.stopped == "cancelled" or self.cancelled:
            raise Cancelled()
        res = {"ref": r.model_ref, "scores": r.scores, "minutes": (time.monotonic() - t0) / 60, "fine_tuned": True, "samples": len(self.samples),
               "out": str(r.out_dir), "test": None, "engine": "roi_finetune"}  # fmt: skip
        if self.test:
            self.progress.emit("在留出的区域上比较新模型与经典方法…")
            res["test"] = score_on_test(r.model_ref, self.test, self.classical)
        res["enabled"] = res["test"] is None or res["test"]["model"]["f1"] >= res["test"]["classical"]["f1"]
        record(res)
        return res

    def _run_mixed(self, remote: bool = False) -> dict[str, Any]:
        """From scratch (or a checkpoint without an installed model): synthetic images and the regions;
        ``remote``: the same job, bigger, on the rented GPU set up on this computer."""
        from vexel.runtime.model_store import import_model
        from vexel.train.bundle import Bundle, write
        from vexel.train.job import SE_FRACTION, parse
        from vexel.train.run import run

        home = train_home()
        (home / "bundles").mkdir(parents=True, exist_ok=True)
        bundle_path = home / "bundles" / f"{self.job_id}.zip"
        sha = write(bundle_path, Bundle("sem_particles", ["particles"], self.license, self.customer, self.samples, "SEM window"))
        from vexel.train.speed import arch_of_checkpoint, default_arch, local_device_label

        n_syn, ep_ft, ep_scratch = QUALITY[self.quality]
        # from a checkpoint: its network; from scratch: unet_xs on a computer without a GPU (docs/plan_dl_platform.md D4)
        arch = (arch_of_checkpoint(self.base[0]) if self.base else None) or (default_arch() if not remote else "unet_s")
        model: dict[str, Any] = {"arch": arch}
        if self.base:
            model["init"] = {"path": self.base[0], "sha256": self.base[1]}
        job = parse({"format": "vexel-train-job/1", "id": self.job_id, "task": "sem_particles", "model": model,
                     "data": {"synthetic": {"n_train": n_syn, "n_val": 40, "size": 256, "seed": 0, "se_fraction": SE_FRACTION},
                              "bundles": [{"path": str(bundle_path), "sha256": sha, "license": self.license, "customer": self.customer}]},
                     "train": {"epochs": ep_ft if self.base else ep_scratch, "batch": 16, "lr": 1e-3 if self.base else 2e-3, "seed": 0},
                     "limits": {"max_minutes": 120 if remote else 60, "max_cost_usd": 0}, "backend": "local"})  # fmt: skip
        self.progress.emit(f"{len(self.samples)} 个修正过的测量，{'从当前模型继续训练' if self.base else '从头训练'}")
        if not remote:
            from vexel.train.backends import estimate_minutes
            from vexel.train.speed import local_mpx_per_s

            est = estimate_minutes(job, "local", local_mpx_per_s(amp=True))
            self.progress.emit(f"预计约 {est:.1f} 分钟（{local_device_label()}，{arch}）"
                               + ("；这台电脑没有可用的 GPU，大一些的训练建议用云端" if local_device_label() == "CPU only" and est > 15 else ""))
        cost = None
        if remote:
            from vexel.train.remote import RemoteError, run_remote

            where = cloud_target()
            if where is None:
                raise RemoteError("没有设置云端训练：连接 Modal 账号，或设置训练服务器（VEXEL_TRAIN_WORKER_URL）")
            if where == "modal":
                from vexel.train.backends import GPUS, estimate_minutes, price
                from vexel.train.modal_client import run_modal

                est = estimate_minutes(job, "modal")
                self.progress.emit(f"预计约 {est:.0f} 分钟（Modal，{GPUS['modal']['gpu']}），约 {est / 60 * price('modal'):.2f} 美元")
                r = run_modal(job, home / "out", log=self._log, customer_consent=self.consent)
                cost = r["cost_usd"]
            else:
                r = run_remote(job, where, home / "out", log=self._log, customer_consent=self.consent)
            out, scores, minutes = r["out"], r["scores"], r["minutes"]
        else:
            r = run(job, home / "out", log=self._log)
            out, scores, minutes = r.out, r.scores, r.minutes
        check = import_model(out, replace=True)
        res = {"ref": check.card.ref, "scores": scores, "minutes": minutes, "fine_tuned": bool(self.base), "samples": len(self.samples),
               "out": str(out), "test": None, "engine": "cloud" if remote else "mixed"}  # fmt: skip
        if cost is not None:
            res["cost_usd"] = cost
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


def enable(ref: str) -> bool:
    """Switch a model trained here in as 我的模型 (the person kept it after seeing its result)."""
    import json

    h = history()
    hit = False
    for e in h:
        if e["ref"] == ref:
            e["enabled"] = True
            e["kept"] = True
            hit = True
    if hit:
        history_path().write_text(json.dumps(h, ensure_ascii=False, indent=1), encoding="utf-8")
    return hit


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


__all__ = ["QUALITY", "TrainJob", "base_checkpoint", "enable", "history", "my_model", "record", "score_on_test", "torch_missing", "train_home"]
