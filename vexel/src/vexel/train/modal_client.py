"""Training on Modal straight from the desktop, with this computer's own Modal login (the "direct"
version: for the team and testers; customers will go through the Vexel server, D5).

- ``status()``: whether the ``modal`` package is installed and this computer is logged in;
- ``login_command()`` / ``deploy_command()``: what the window runs for 连接 Modal 账号 and 部署;
- ``deployed()``: whether ``vexel-train`` (``deploy/train/modal_app.py``) is deployed;
- ``run_modal(job, out_root, ...)``: sends the job and its files (bundles, starting weights) to the
  deployed function, relays its log while it runs, cancels it when ``log`` raises, and unpacks the
  model folder into ``out_root/<job id>``.

The token stays where ``modal token new`` puts it (``~/.modal.toml``) or in ``MODAL_TOKEN_ID`` /
``MODAL_TOKEN_SECRET``; Vexel never reads or shows it. ``modal`` is imported only when used.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

APP, FUNCTION = "vexel-train", "train"
MAX_UPLOAD = 400 << 20  # the bundles and weights sent with one job (Modal takes large inputs; ours are a few MB)


class ModalError(RuntimeError):
    pass


def installed() -> bool:
    return "modal" in sys.modules or importlib.util.find_spec("modal") is not None


def logged_in() -> bool:
    """A Modal token is set up on this computer (environment or ``~/.modal.toml``); not checked online."""
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    p = Path(os.environ.get("MODAL_CONFIG_PATH") or Path.home() / ".modal.toml")
    try:
        return "token_id" in p.read_text(encoding="utf-8")
    except OSError:
        return False


def status() -> str:
    """``"missing"`` (no ``modal`` package), ``"login"`` (not logged in) or ``"ready"``."""
    if not installed():
        return "missing"
    return "ready" if logged_in() else "login"


def login_command() -> list[str]:
    """Opens the browser to approve this computer; the token goes to ``~/.modal.toml``."""
    return [sys.executable, "-m", "modal", "token", "new"]


def app_file() -> Path | None:
    """``deploy/train/modal_app.py`` when running from the source folder (deploying is a developer step)."""
    p = Path(__file__).resolve().parents[3] / "deploy" / "train" / "modal_app.py"
    return p if p.is_file() else None


def deploy_command() -> list[str] | None:
    f = app_file()
    return [sys.executable, "-m", "modal", "deploy", str(f)] if f else None


def _modal() -> Any:
    try:
        import modal
    except ImportError as e:
        raise ModalError("没有安装 modal（uv sync --extra cloud）/ the modal package is not installed") from e
    return modal


def _function(modal: Any) -> Any:
    try:
        f = modal.Function.from_name(APP, FUNCTION)
        f.hydrate()
    except Exception as e:  # noqa: BLE001 - NotFoundError, AuthError, network: one message each
        name = type(e).__name__
        if name == "NotFoundError":
            raise ModalError("Modal 上还没有部署 vexel-train（deploy/train/modal_app.py）/ vexel-train is not deployed") from e
        if name in ("AuthError", "PermissionError"):
            raise ModalError("Modal 登录无效，请重新连接账号 / the Modal login is not valid") from e
        raise ModalError(f"连不上 Modal / cannot reach Modal: {e}") from e
    return f


def deployed() -> bool:
    try:
        _function(_modal())
        return True
    except ModalError:
        return False


def job_files(job: Any) -> dict[str, bytes]:
    """The job's local files by SHA-256: its bundles and starting weights."""
    files: dict[str, bytes] = {}
    for b in job.bundles:
        if not str(b.path).startswith("https://"):
            files[b.sha256] = Path(b.path).read_bytes()
    if job.init:
        files[job.init["sha256"]] = Path(job.init["path"]).read_bytes()
    if sum(len(v) for v in files.values()) > MAX_UPLOAD:
        raise ModalError(f"训练数据超过 {MAX_UPLOAD >> 20} MB / the training data is too large to send")
    return files


def localise(job: dict[str, Any], files: dict[str, bytes], folder: str | Path) -> dict[str, Any]:
    """On the GPU machine: write the sent files into ``folder`` and point the job at them (by SHA-256)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    job = json.loads(json.dumps(job))

    def put(sha: str, suffix: str) -> str:
        if sha not in files:
            raise ModalError(f"文件没有随任务发送 / file {sha[:12]} was not sent with the job")
        p = folder / f"{sha}{suffix}"
        p.write_bytes(files[sha])
        return str(p)

    for b in job.get("data", {}).get("bundles") or []:
        if not str(b["path"]).startswith("https://"):
            b["path"] = put(b["sha256"], ".zip")
    init = job.get("model", {}).get("init")
    if init:
        init["path"] = put(init["sha256"], ".pt")
    job["backend"] = "local"
    return job


def unpack(data: bytes, dest: str | Path) -> Path:
    """The function's tar.gz (one folder ``out/``) into ``dest``, refusing paths that leave it."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = []
        for m in tar.getmembers():
            name = m.name.split("/", 1)[1] if m.name.startswith("out/") else ("" if m.name == "out" else m.name)
            if not name:
                continue
            if not (m.isfile() or m.isdir()) or not (dest / name).resolve().is_relative_to(dest.resolve()):
                raise ModalError(f"unsafe path in the model archive: {m.name}")
            m.name = name
            members.append(m)
        tar.extractall(dest, members=members, filter="data")
    return dest


def run_modal(job: Any, out_root: str | Path, *, log: Callable[[str], None] = print, customer_consent: bool = False, poll: float = 2.0,
              modal: Any = None) -> dict[str, Any]:  # fmt: skip
    """Run ``job`` (a ``vexel.train.job.Job``) on the deployed Modal function; returns ``out`` (the
    model folder), ``scores``, ``minutes``, ``stopped`` and ``cost_usd`` (estimated from the GPU's
    price and the time it ran). ``log`` may raise to cancel: the call is cancelled, billing stops."""
    from vexel.train.backends import price

    if job.customer_data and not customer_consent:
        raise ModalError("这些图像属于其他组织：要先有该组织同意才能上传到云端训练 / customer images need the organisation's consent")
    modal = modal or _modal()
    log("连接 Modal …")
    fn = _function(modal)
    files = job_files(job)
    if files:
        log(f"上传训练数据 {sum(len(v) for v in files.values()) / 2**20:.1f} MB …")
    rate = price("modal")
    t0 = time.monotonic()
    timeout_errors = tuple({TimeoutError, getattr(getattr(modal, "exception", None), "TimeoutError", TimeoutError)})
    with modal.Queue.ephemeral() as q:
        call = fn.spawn(json.dumps(job.to_dict()), files, q)

        def drain(block: bool) -> None:
            try:
                lines = q.get_many(500, block=block, timeout=poll if block else None) or []
            except Exception:  # noqa: BLE001 - queue.Empty and friends: nothing new
                lines = []
            for line in lines:
                log(str(line))

        failed: Exception | None = None
        try:
            log("已在 Modal 上开始（第一次要先启动 GPU，约 1 分钟）")
            tick = t0
            while True:
                drain(True)
                if time.monotonic() - tick >= 60:  # the running cost, once a minute
                    tick = time.monotonic()
                    spent = (tick - t0) / 60
                    log(f"已运行 {spent:.0f} 分钟，约 {spent / 60 * rate:.2f} 美元")
                try:
                    data = call.get(timeout=0)
                    break
                except timeout_errors:
                    continue
                except Exception as e:  # noqa: BLE001 - the job failed on Modal (its error, re-raised here)
                    failed = e
                    break
        except BaseException:  # cancelled from the window (``log`` raised), or closed: stop the GPU
            try:
                call.cancel(terminate_containers=True)  # the GPU stops now: billing stops
            except Exception:  # noqa: BLE001
                pass
            raise
        drain(False)
        if failed is not None:
            raise ModalError(f"Modal 上的任务没有完成：{failed}") from failed
    minutes = (time.monotonic() - t0) / 60
    cost = minutes / 60 * rate
    log(f"下载模型 …（用时 {minutes:.1f} 分钟，约 {cost:.2f} 美元）")
    out = unpack(data, Path(out_root) / job.id)
    try:
        m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        m = {}
    return {"out": out, "scores": m.get("validation_objects", {}), "minutes": m.get("minutes", minutes), "stopped": m.get("stopped", ""),
            "cost_usd": round(cost, 3)}  # fmt: skip


__all__ = ["ModalError", "deploy_command", "deployed", "localise", "login_command", "logged_in", "run_modal", "status", "unpack"]
