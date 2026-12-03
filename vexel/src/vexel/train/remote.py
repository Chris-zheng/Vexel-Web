"""Training on a rented GPU from the desktop: the client of ``vexel.train.worker``.

The worker's address and token come from ``VEXEL_TRAIN_WORKER_URL`` / ``VEXEL_TRAIN_WORKER_TOKEN``
or ``~/.vexel/train/worker.json`` (``{"url": "...", "token": "..."}``). The address must be
``https://`` unless it is this computer (an SSH tunnel: ``ssh -L 8790:localhost:8790 gpu-box``).

``run_remote`` uploads the job's bundles and starting checkpoint (by SHA-256), starts the job,
relays its log, downloads the model folder into ``out_root/<job id>`` and deletes everything on the
worker. Only the standard library is used, so the desktop needs nothing extra.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class RemoteError(RuntimeError):
    pass


@dataclass
class Worker:
    url: str
    token: str

    def __post_init__(self) -> None:
        u = urlparse(self.url)
        local = u.hostname in ("localhost", "127.0.0.1", "::1")
        if u.scheme != "https" and not (u.scheme == "http" and local):
            raise RemoteError("训练服务器地址必须是 https://（或经 SSH 隧道的 http://localhost）/ the worker URL must be https")
        self.url = self.url.rstrip("/")

    def _req(self, method: str, path: str, body: bytes | None = None, ctype: str = "application/json", timeout: float = 60) -> bytes:
        req = urllib.request.Request(self.url + path, data=body, method=method, headers={"Authorization": f"Bearer {self.token}", "Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read() or b"{}")
            except ValueError:
                msg = {}
            raise RemoteError(f"{e.code}: {msg.get('message') or msg.get('error') or e.reason}") from e
        except OSError as e:
            raise RemoteError(f"训练服务器连不上 / cannot reach the worker: {e}") from e

    def json(self, method: str, path: str, obj: Any = None, timeout: float = 60) -> dict[str, Any]:
        return json.loads(self._req(method, path, None if obj is None else json.dumps(obj).encode(), timeout=timeout) or b"{}")

    def health(self) -> dict[str, Any]:
        return self.json("GET", "/v1/health", timeout=10)

    def upload(self, path: str | Path, sha: str) -> None:
        self._req("PUT", f"/v1/files/{sha}", Path(path).read_bytes(), "application/octet-stream", timeout=1800)


def configured() -> Worker | None:
    """The worker set up on this computer, or None."""
    url, token = os.environ.get("VEXEL_TRAIN_WORKER_URL"), os.environ.get("VEXEL_TRAIN_WORKER_TOKEN")
    if not url:
        p = Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "train" / "worker.json"
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            url, token = d.get("url"), d.get("token")
        except (OSError, ValueError):
            return None
    if not url or not token:
        return None
    try:
        return Worker(str(url), str(token))
    except RemoteError:
        return None


def run_remote(job: Any, worker: Worker, out_root: str | Path, *, log: Callable[[str], None] = print, customer_consent: bool = False,
               poll: float = 2.0) -> dict[str, Any]:  # fmt: skip
    """Run ``job`` (a ``vexel.train.job.Job``) on the worker; returns the worker's result with
    ``out`` (the downloaded model folder). ``log`` may raise to cancel (the job is cancelled on
    the worker and its files deleted)."""
    if job.customer_data and not customer_consent:
        raise RemoteError("这些图像属于其他组织：要先有该组织同意才能上传到云端训练 / customer images need the organisation's consent")
    for b in job.bundles:
        log(f"上传训练数据 {Path(b.path).name} …")
        worker.upload(b.path, b.sha256)
    if job.init:
        log("上传起点模型 …")
        worker.upload(job.init["path"], job.init["sha256"])
    started = worker.json("POST", "/v1/jobs", {"job": job.to_dict(), "customer_consent": bool(customer_consent)})
    jid, since = started["id"], 0
    log(f"已在训练服务器上开始：{jid}")
    try:
        while True:
            st = worker.json("GET", f"/v1/jobs/{jid}?since={since}")
            for line in st.get("log", []):
                log(line)
            since = st.get("next", since)
            if st["status"] != "running":
                break
            time.sleep(poll)
    except BaseException:
        try:
            worker.json("POST", f"/v1/jobs/{jid}/cancel")
            for _ in range(60):
                if worker.json("GET", f"/v1/jobs/{jid}?since={since}")["status"] != "running":
                    break
                time.sleep(1)
            worker.json("DELETE", f"/v1/jobs/{jid}")
        except RemoteError:
            pass
        raise
    if st["status"] != "done":
        worker.json("DELETE", f"/v1/jobs/{jid}")
        raise RemoteError(f"训练服务器上的任务没有完成：{st.get('error') or st['status']}")
    log("下载模型 …")
    data = worker._req("GET", f"/v1/jobs/{jid}/model", timeout=1800)
    out = Path(out_root) / job.id
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            dest = (out / name).resolve()
            if not dest.is_relative_to(out.resolve()):
                raise RemoteError(f"unsafe path in the model archive: {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
    worker.json("DELETE", f"/v1/jobs/{jid}")
    return {"out": out, "scores": st.get("scores", {}), "minutes": st.get("minutes", 0.0), "stopped": st.get("stopped", "")}


__all__ = ["RemoteError", "Worker", "configured", "run_remote"]
