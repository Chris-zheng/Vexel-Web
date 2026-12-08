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

The same job serves the droplet window: ``TrainJob(task="droplet_cells", bundle=...)`` with the
frames corrected in the review window (``bundle.from_run``); droplets always take the
synthetic-plus-frames route (``Task.finetune == "mixed"``). ``ensure_cloud`` / ``run_tool``: the
Modal connect-and-deploy steps before 在线 GPU, shared by both windows.
"""

from __future__ import annotations

import os
import re
import time

import numpy as np
from collections.abc import Callable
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


def base_for(head: str, hint: str = "") -> tuple[str | None, tuple[str, str] | None]:
    """The installed model with output ``head`` to continue training from, and its checkpoint:
    one named in ``hint`` (e.g. the run's recipe) when it has a checkpoint, else the last one
    installed with a checkpoint; (None, None) when none has (training starts from scratch)."""
    from vexel.runtime.model_store import supported, with_head

    if supported() is not None:
        return None, None
    cards = list(with_head(head))
    for c in [c for c in cards if c.ref in hint] + cards[::-1]:
        b = base_checkpoint(c.ref)
        if b is not None:
            return c.ref, b
    return None, None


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


def mixed_job(job_id: str, quality: str, base: tuple[str, str] | None, remote: bool, bundle: dict[str, Any] | None = None,
              task: str = "sem_particles") -> Any:  # fmt: skip
    """The synthetic-plus-regions training job (``vexel.train.job.Job``) that 开始训练 runs here or
    on the rented GPU; ``bundle``: the regions' bundle entry (left out for an estimate)."""
    from vexel.train.job import SE_FRACTION, parse
    from vexel.train.speed import arch_of_checkpoint, default_arch

    n_syn, ep_ft, ep_scratch = QUALITY[quality]
    # from a checkpoint: its network; from scratch: unet_xs on a computer without a GPU (docs/plan_dl_platform.md D4)
    arch = (arch_of_checkpoint(base[0]) if base else None) or (default_arch() if not remote else "unet_s")
    model: dict[str, Any] = {"arch": arch}
    if base:
        model["init"] = {"path": base[0], "sha256": base[1]}
    synthetic: dict[str, Any] = {"n_train": n_syn, "n_val": 40, "size": 256, "seed": 0}
    if task == "sem_particles":
        synthetic["se_fraction"] = SE_FRACTION
    return parse({"format": "vexel-train-job/1", "id": job_id, "task": task, "model": model,
                  "data": {"synthetic": synthetic,
                           "bundles": [bundle] if bundle else []},
                  "train": {"epochs": ep_ft if base else ep_scratch, "batch": 16, "lr": 1e-3 if base else 2e-3, "seed": 0},
                  "limits": {"max_minutes": 120 if remote else 60, "max_cost_usd": 0}, "backend": "local"})  # fmt: skip


def estimate(quality: str, n_regions: int, base_ref: str | None, base: tuple[str, str] | None, task: str = "sem_particles") -> dict[str, Any]:
    """What 开始训练 will take, before it starts: ``where`` ("local", "modal" or "worker"),
    ``device``, ``minutes``, ``cost_usd`` (None when free or unknown), ``local_minutes`` (the same
    training on this computer, for the online choice) and ``advice`` (empty, or a short hint).
    Uses this computer's measured speed when it has one; never measures (that takes a while)."""
    from vexel.train.backends import CLOUD_ADVICE_MINUTES, GPUS, estimate_minutes, price
    from vexel.train.speed import local_device_label, local_mpx_per_s

    here = local_mpx_per_s(measure_if_missing=False)
    dev = local_device_label()
    if quality == "cloud":
        job = mixed_job("estimate", "cloud", base, remote=True, task=task)
        local_min = estimate_minutes(job, "local", here)
        where = cloud_target()
        if where == "modal":
            minutes = estimate_minutes(job, "modal")
            out = {"where": "modal", "device": f"Modal {GPUS['modal']['gpu']}", "minutes": minutes,
                   "cost_usd": round(minutes / 60 * price("modal"), 2), "local_minutes": local_min}
        else:
            out = {"where": "worker", "device": "训练服务器", "minutes": None, "cost_usd": None, "local_minutes": local_min}
        out["advice"] = ("这台电脑做同样的训练约 {:.0f} 分钟，不比在线慢：可以选本机".format(local_min)
                         if out["minutes"] is not None and local_min <= out["minutes"] else "")
        return out
    minutes = None
    if base_ref and task == "sem_particles":
        from vexel.train.roi_finetune import _resolve_base_checkpoint
        from vexel.train.speed import arch_of_checkpoint, finetune_minutes

        ckpt = _resolve_base_checkpoint(base_ref)
        if ckpt is not None:  # fast fine-tuning of the installed model (TrainJob._run_finetune)
            epochs, crops, limit = FINETUNE[quality]
            minutes = min(finetune_minutes(max(n_regions, 1), crops, epochs, 192, arch_of_checkpoint(ckpt) or "unet_s", local=here),
                          limit / 60)  # fmt: skip
    if minutes is None:
        minutes = estimate_minutes(mixed_job("estimate", quality, base, remote=False, task=task), "local", here)
    advice = "要训练较久：可以选在线 GPU" if minutes > CLOUD_ADVICE_MINUTES and cloud_possible() else ""
    return {"where": "local", "device": dev, "minutes": minutes, "cost_usd": None, "local_minutes": minutes, "advice": advice}


def describe(est: dict[str, Any]) -> str:
    """One line for the panel: where, about how long, about how much."""
    from vexel.train.backends import startup_minutes

    if est["where"] == "local":
        text = f"本机（{est['device']}）约 {max(est['minutes'], 0.1):.0f} 分钟，图像不离开本机"
    elif est["minutes"] is None:
        text = "在线（训练服务器）：时间与费用由服务器决定"
    else:
        text = f"在线 GPU（{est['device']}）做更大的训练，约 {est['minutes']:.0f} 分钟（含约 {startup_minutes(est['where']):.0f} 分钟启动），约 {est['cost_usd']:.2f} 美元"
    return text + (f"。{est['advice']}" if est.get("advice") else "")


class Cancelled(Exception):
    pass


class TrainJob(QObject):
    progress = Signal(str)  # a log line
    epoch = Signal(int, int)  # epoch, of
    done = Signal(object)  # {"ref", "scores", "minutes", "fine_tuned", "samples", "out"}
    failed = Signal(str)

    def __init__(self, samples: list[Any], *, license: str, customer: bool, quality: str = "quick", base: tuple[str, str] | None = None,
                 job_id: str | None = None, test: list[Any] | None = None, classical: list[Any] | None = None,
                 base_ref: str | None = None, consent: bool = False, task: str = "sem_particles", bundle: Any = None,
                 classes: list[str] | None = None) -> None:  # fmt: skip
        super().__init__()
        self.classes = list(classes or [])  # the particle classes (two or more: the model gets a class output)
        self.task = task  # "sem_particles" (the SEM window) or "droplet_cells" (the review window)
        self.bundle = bundle  # a ready ``vexel.train.bundle.Bundle`` (droplets: the corrected frames); SEM builds it from ``samples``
        self.samples, self.license, self.customer = samples, license, customer
        self.test = test or []  # held-back samples (never trained on): the model and the classical method are scored on them
        self.classical = classical or []  # the classical method's labels on each test sample
        self.base_ref = base_ref  # the installed model whose best.pt the fast fine-tuning starts from
        self.consent = consent  # the organisation agreed to train on a rented GPU (customer images only)
        self.quality, self.base = quality, base
        self.job_id = job_id or time.strftime(f"{task.replace('_', '-')}-ui-%Y%m%d-%H%M%S")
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
            why = f"{type(e).__name__}: {e}"
            if "not a vexel-train-bundle/1 bundle" in why:  # a worker deployed before bundle format 2
                why = "在线训练用的 Vexel 版本太旧，不认识带类别或部分标注的数据：请重新部署（deploy/train/modal_app.py）后再试。" + why
            self.failed.emit(why)

    def _run(self) -> dict[str, Any]:
        if self.quality == "cloud":
            return self._run_mixed(remote=True)
        if self.base_ref and self.task == "sem_particles":  # droplets: always synthetic plus frames (Task.finetune "mixed")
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
                          np.asarray(smp.labels["particles"], np.int32), smp.note, classes=smp.classes.get("particles"))
                for i, smp in enumerate(self.samples)]  # fmt: skip
        arch = arch_of_checkpoint(_resolve_base_checkpoint(self.base_ref)) or "unet_s"  # fine-tuning keeps the base model's network
        est = finetune_minutes(len(rois), crops, epochs, 192, arch)
        self.progress.emit(f"预计约 {max(est, 0.1):.1f} 分钟（{local_device_label()}，{arch}；最多 {limit / 60:.0f} 分钟）")
        cfg = RoiTrainConfig(model_id=self.base_ref.split("@")[0], version=self.job_id, arch=arch, epochs=epochs, patch_size=192,
                             crops_per_roi=crops, lr=1e-3, patience=8, max_seconds=limit, base_model_ref=self.base_ref, register_model=True,
                             classes=tuple(self.classes))  # fmt: skip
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
        from vexel.train.run import run

        home = train_home()
        (home / "bundles").mkdir(parents=True, exist_ok=True)
        bundle_path = home / "bundles" / f"{self.job_id}.zip"
        bundle = self.bundle or Bundle("sem_particles", ["particles"], self.license, self.customer, self.samples, "SEM window",
                                       {"particles": self.classes} if len(self.classes) >= 2 else {})  # fmt: skip
        sha = write(bundle_path, bundle)
        from vexel.train.speed import local_device_label

        job = mixed_job(self.job_id, self.quality, self.base, remote,
                        {"path": str(bundle_path), "sha256": sha, "license": self.license, "customer": self.customer}, task=self.task)
        arch = job.arch
        what = f"{len(bundle.samples)} 帧修正过的图像" if self.task != "sem_particles" else f"{len(self.samples)} 个修正过的测量"
        self.progress.emit(f"{what}，{'从当前模型继续训练' if self.base else '从头训练'}")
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
        res = {"ref": check.card.ref, "scores": scores, "minutes": minutes, "fine_tuned": bool(self.base), "samples": len(bundle.samples),
               "out": str(out), "test": None, "engine": "cloud" if remote else "mixed", "task": self.task}  # fmt: skip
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
    right = total = 0
    for smp, cl in zip(test, classical):
        truth = smp.labels["particles"]
        n = max(1, int(len(np.unique(truth)) - 1))
        img = np.asarray(smp.image, np.float32)
        found = model.instances(img, 0)
        got_m.append((evaluate(found, truth), n))
        got_c.append((evaluate(cl, truth), n))
        cm = smp.classes.get("particles") if getattr(smp, "classes", None) else None
        if cm is not None and getattr(model, "classes", None):
            r, t = _class_hits(truth, cm, found, model.instance_classes(img, found))
            right, total = right + r, total + t
    out = {"model": _pool(got_m), "classical": _pool(got_c), "samples": len(test)}
    if total:
        out["class_accuracy"] = right / total
    return out


def _class_hits(truth: Any, cmap: Any, found: Any, found_cls: Any) -> tuple[int, int]:
    """(outlined particles of a known class whose found particle (IoU >= 0.5) has that class,
    outlined particles of a known class)."""
    import numpy as np

    right = total = 0
    for t in np.unique(truth[truth > 0]):
        obj = truth == t
        cls = cmap[obj]
        if not (cls > 0).any():
            continue
        c = int(np.bincount(cls[cls > 0]).argmax())
        total += 1
        f = int(np.bincount(found[obj]).argmax())
        if f and ((found == f) & obj).sum() / ((found == f) | obj).sum() >= 0.5 and int(found_cls[f]) == c:
            right += 1
    return right, total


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
              "fine_tuned": res["fine_tuned"], "test": res["test"], "enabled": res["enabled"], "engine": res.get("engine"),
              "cost_usd": res.get("cost_usd"), "task": res.get("task", "sem_particles")})  # fmt: skip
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


def run_tool(parent: Any, title: str, cmd: list[str], text: str, timeout_s: int = 900) -> tuple[bool, str]:
    """Run a command (Modal login or deploy) with a busy dialog that can be cancelled; the window
    stays responsive. Returns (succeeded, the last lines of its output)."""
    from qtpy.QtCore import QEventLoop, QProcess, QTimer
    from qtpy.QtWidgets import QProgressDialog

    from vexel.i18n import tr

    proc = QProcess(parent)
    proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
    out: list[str] = []
    proc.readyReadStandardOutput.connect(lambda: out.append(bytes(proc.readAllStandardOutput()).decode("utf-8", "replace")))
    dlg = QProgressDialog(text, tr("取消"), 0, 0, parent)
    dlg.setWindowTitle(title)
    dlg.setMinimumDuration(0)
    loop = QEventLoop()
    proc.finished.connect(loop.quit)
    dlg.canceled.connect(proc.kill)
    QTimer.singleShot(timeout_s * 1000, proc.kill)
    proc.start(cmd[0], cmd[1:])
    if not proc.waitForStarted(10000):
        dlg.close()
        return False, tr("无法启动：") + " ".join(cmd)
    dlg.show()
    loop.exec()
    dlg.close()
    tail = "\n".join("".join(out).strip().splitlines()[-8:])
    ok = proc.exitStatus() == QProcess.ExitStatus.NormalExit and proc.exitCode() == 0
    return ok, tail


def ensure_cloud(parent: Any, run: Callable[..., tuple[bool, str]] | None = None, say: Callable[[str], None] | None = None,
                 status: Callable[[str], None] | None = None) -> bool:  # fmt: skip
    """Before 在线 GPU: Modal is installed, this computer is logged in (连接 Modal 账号 opens the
    browser) and vexel-train is deployed (部署, from the source folder); or a training server is set up.
    ``run``: runs a command with a busy dialog (default ``run_tool``); ``say`` / ``status``: short notes for the window."""
    from qtpy.QtWidgets import QApplication, QMessageBox

    from vexel.i18n import tr
    from vexel.train import modal_client as mc
    from vexel.train.remote import configured

    run = run or (lambda *a, **k: run_tool(parent, *a, **k))
    say = say or (lambda _m: None)
    status = status or (lambda _m: None)
    title = tr("在线 GPU")
    st = mc.status()
    if st == "missing":
        if configured() is not None:
            return True
        QMessageBox.information(parent, title, tr("要用 Modal 训练，请先安装 modal：在 vexel 文件夹运行 uv sync --extra cloud"))
        return False
    if st == "login":
        if configured() is not None and QMessageBox.question(parent, title, tr("用已设置的训练服务器？选“否”则连接 Modal 账号")) == QMessageBox.StandardButton.Yes:
            return True
        if QMessageBox.question(parent, title, tr("连接 Modal 账号：会打开浏览器，在 Modal 网页上批准这台电脑。令牌保存在这台电脑的 ~/.modal.toml，Vexel 不读取也不上传。继续？")) != QMessageBox.StandardButton.Yes:
            return False
        ok, tail = run(title, mc.login_command(), tr("请在浏览器里批准这台电脑…"), timeout_s=600)
        if not ok or mc.status() != "ready":
            QMessageBox.warning(parent, title, tr("没有连接成功：") + "\n" + tail)
            return False
        say(tr("已连接 Modal 账号"))
    status(tr("检查 Modal 上的训练程序…"))
    QApplication.processEvents()
    if mc.deployed():
        return True
    cmd = mc.deploy_command()
    if cmd is None:
        QMessageBox.warning(parent, title, tr("Modal 上还没有部署 Vexel 的训练程序（vexel-train），请联系管理员部署"))
        return False
    if QMessageBox.question(parent, title, tr("Modal 上还没有部署 Vexel 的训练程序。现在部署？第一次要构建镜像，约 5–10 分钟；只在发布新版本时需要再部署。")) != QMessageBox.StandardButton.Yes:
        return False
    ok, tail = run(title, cmd, tr("正在部署到 Modal（构建镜像，约 5–10 分钟）…"), timeout_s=1800)
    if not ok or not mc.deployed():
        QMessageBox.warning(parent, title, tr("部署没有完成：") + "\n" + tail)
        return False
    say(tr("已部署到 Modal"))
    return True


__all__ = ["QUALITY", "TrainJob", "base_checkpoint", "base_for", "describe", "enable", "ensure_cloud", "estimate", "history", "mixed_job", "my_model", "record",
           "run_tool", "score_on_test", "torch_missing", "train_home"]
