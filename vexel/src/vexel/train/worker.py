"""The training worker: a small HTTP service on a rented GPU machine (an AutoDL or RunPod
instance, or any server with an NVIDIA GPU) that runs Vexel training jobs for the desktop.

It runs the same code as training on this computer (``vexel.train.run``), so a job gives the
same model in both places; the GPU only makes bigger jobs (more synthetic images, more epochs,
``unet_m``) practical. Start it with ``vexel train worker`` (see ``deploy/train/README.md``).

Protocol (every request needs ``Authorization: Bearer $VEXEL_WORKER_TOKEN``):

- ``PUT  /v1/files/{sha256}``: upload a training bundle or a starting checkpoint; the worker keeps
  it only if the body's SHA-256 matches the name.
- ``POST /v1/jobs`` ``{"job": {...}, "customer_consent": bool}``: start a job whose bundle and
  ``model.init`` paths are uploaded files (by SHA-256). One job at a time (409 when busy).
- ``GET  /v1/jobs/{id}?since=N``: status (``running`` / ``done`` / ``failed`` / ``cancelled``),
  log lines from N, scores when done.
- ``POST /v1/jobs/{id}/cancel``: stop at the next epoch.
- ``GET  /v1/jobs/{id}/model``: the exported model folder as a zip (``model.onnx``,
  ``card.json``, ``metrics.json``, ``best.pt`` …).
- ``DELETE /v1/jobs/{id}``: delete the job's output and the files it used.

Data rules: a bundle with an organisation's own images (``customer``) is refused unless the
request says the organisation agreed (``customer_consent``) **and** this worker allows it
(``VEXEL_WORKER_ALLOW_CUSTOMER=1``). Bundles with customer images are deleted as soon as the job
ends, whatever the outcome. The job's own ``max_minutes`` stops it.
"""

# no `from __future__ import annotations`: FastAPI must see the real Request type in the handlers
import hashlib
import hmac
import io
import os
import re
import shutil
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

SHA = re.compile(r"^[0-9a-f]{64}$")
MAX_FILE = 4 * 1024**3  # one upload (bundles of many large images)


def worker_dir() -> Path:
    return Path(os.environ.get("VEXEL_WORKER_DIR", Path.home() / "vexel-worker"))


class _Cancelled(Exception):
    pass


class _State:
    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "files").mkdir(parents=True, exist_ok=True)
        (root / "out").mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()

    def busy(self) -> bool:
        return any(j["status"] == "running" for j in self.jobs.values())


def _resolve(job_dict: dict[str, Any], files: Path) -> tuple[dict[str, Any], list[Path]]:
    """The job with its bundle and init paths pointed at uploaded files; raises KeyError(sha) for a missing one."""
    d = dict(job_dict)
    used: list[Path] = []
    data = dict(d.get("data") or {})
    bundles = []
    for b in data.get("bundles") or []:
        p = files / str(b.get("sha256", ""))
        if not SHA.match(p.name) or not p.exists():
            raise KeyError(p.name)
        bundles.append(dict(b) | {"path": str(p)})
        used.append(p)
    data["bundles"] = bundles
    d["data"] = data
    model = dict(d.get("model") or {})
    if model.get("init"):
        p = files / str(model["init"].get("sha256", ""))
        if not SHA.match(p.name) or not p.exists():
            raise KeyError(p.name)
        model["init"] = dict(model["init"]) | {"path": str(p)}
        used.append(p)
    d["model"] = model
    d["backend"] = "local"  # it runs here
    return d, used


def _run_job(state: _State, jid: str, job: Any, used: list[Path], customer: bool) -> None:
    from vexel.train.run import run

    rec = state.jobs[jid]

    def log(line: str) -> None:
        rec["log"].append(line)
        if rec["cancel"]:
            raise _Cancelled()
        if time.monotonic() - rec["t0"] > job.limits["max_minutes"] * 60 + 120:
            raise TimeoutError(f"over the job's limit of {job.limits['max_minutes']:g} min")

    try:
        r = run(job, state.root / "out", log=log)
        rec.update(status="done", scores=r.scores, minutes=r.minutes, stopped=r.stopped, out=str(r.out))
    except _Cancelled:
        rec["status"] = "cancelled"
    except Exception as e:  # noqa: BLE001 - reported to the desktop
        rec.update(status="failed", error=f"{type(e).__name__}: {e}")
    finally:
        if customer:  # an organisation's images: never kept after the job
            for p in used:
                p.unlink(missing_ok=True)
        rec["ended"] = time.time()


def create_app(token: str | None = None, root: Path | None = None) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response

    token = token or os.environ.get("VEXEL_WORKER_TOKEN", "")
    if len(token) < 16:
        raise SystemExit("set VEXEL_WORKER_TOKEN (at least 16 characters) before starting the worker")
    state = _State(root or worker_dir())
    allow_customer = os.environ.get("VEXEL_WORKER_ALLOW_CUSTOMER") == "1"
    app = FastAPI(title="Vexel training worker", docs_url=None, redoc_url=None, openapi_url=None)

    def authorised(request: Request) -> bool:
        got = request.headers.get("authorization", "")
        return got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), token.encode())

    @app.middleware("http")
    async def auth(request: Request, call_next: Any) -> Any:
        if request.url.path != "/v1/health" and not authorised(request):
            return JSONResponse({"error": "unknown token"}, status_code=401)
        return await call_next(request)

    @app.get("/v1/health")
    def health() -> Any:
        try:
            import torch

            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ("Apple GPU" if torch.backends.mps.is_available() else "CPU")
        except ImportError:
            gpu = "no torch"
        return {"ok": True, "gpu": gpu, "busy": state.busy(), "customer_data": allow_customer}

    @app.put("/v1/files/{sha}")
    async def put_file(sha: str, request: Request) -> Any:
        if not SHA.match(sha):
            return JSONResponse({"error": "name must be the file's sha256"}, status_code=422)
        dest = state.root / "files" / sha
        if dest.exists():
            return {"sha256": sha, "stored": "already"}
        tmp = dest.with_suffix(".part")
        h, n = hashlib.sha256(), 0
        with tmp.open("wb") as f:
            async for chunk in request.stream():
                n += len(chunk)
                if n > MAX_FILE:
                    f.close()
                    tmp.unlink(missing_ok=True)
                    return JSONResponse({"error": "file too large"}, status_code=413)
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != sha:
            tmp.unlink(missing_ok=True)
            return JSONResponse({"error": "sha256 does not match the content"}, status_code=422)
        tmp.replace(dest)
        return {"sha256": sha, "stored": n}

    @app.post("/v1/jobs")
    async def submit(request: Request) -> Any:
        from vexel.train.job import JobError, parse

        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "body is not JSON"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("job"), dict):
            return JSONResponse({"error": "body must be {\"job\": {...}}"}, status_code=400)
        try:
            resolved, used = _resolve(body["job"], state.root / "files")
        except KeyError as e:
            return JSONResponse({"refused": "files", "message": f"upload {e.args[0]} first (PUT /v1/files/<sha256>)"}, status_code=422)
        try:
            job = parse(resolved)
        except JobError as e:
            return JSONResponse({"refused": "job", "message": str(e)}, status_code=422)
        if job.customer_data and not (body.get("customer_consent") is True and allow_customer):
            return JSONResponse({"refused": "customer_data", "message": "该组织没有同意，或这台训练服务器不接收客户图像 / "
                                                                        "no consent, or this worker does not take customer images"}, status_code=403)  # fmt: skip
        with state.lock:
            if state.busy():
                return JSONResponse({"refused": "busy", "message": "another job is running"}, status_code=409)
            jid = f"{job.id}-{int(time.time())}"
            state.jobs[jid] = {"id": jid, "job_id": job.id, "status": "running", "log": [], "cancel": False, "t0": time.monotonic(),
                               "started": time.time(), "used": [str(p) for p in used], "customer": job.customer_data}  # fmt: skip
        threading.Thread(target=_run_job, args=(state, jid, job, used, job.customer_data), daemon=True).start()
        return {"id": jid, "status": "running"}

    def _rec(jid: str) -> dict[str, Any] | None:
        return state.jobs.get(jid)

    @app.get("/v1/jobs/{jid}")
    def status(jid: str, since: int = 0) -> Any:
        rec = _rec(jid)
        if rec is None:
            return JSONResponse({"error": "no such job"}, status_code=404)
        keys = ("id", "job_id", "status", "scores", "minutes", "stopped", "error")
        return {k: rec[k] for k in keys if k in rec} | {"log": rec["log"][max(0, since):], "next": len(rec["log"])}

    @app.post("/v1/jobs/{jid}/cancel")
    def cancel(jid: str) -> Any:
        rec = _rec(jid)
        if rec is None:
            return JSONResponse({"error": "no such job"}, status_code=404)
        rec["cancel"] = True
        return {"id": jid, "status": rec["status"]}

    @app.get("/v1/jobs/{jid}/model")
    def model(jid: str) -> Any:
        rec = _rec(jid)
        if rec is None or rec["status"] != "done":
            return JSONResponse({"error": "no finished job with this id"}, status_code=404)
        buf = io.BytesIO()
        out = Path(rec["out"])
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(out).as_posix())
        return Response(buf.getvalue(), media_type="application/zip")

    @app.delete("/v1/jobs/{jid}")
    def delete(jid: str) -> Any:
        rec = _rec(jid)
        if rec is None:
            return JSONResponse({"error": "no such job"}, status_code=404)
        if rec["status"] == "running":
            return JSONResponse({"error": "cancel it first"}, status_code=409)
        if rec.get("out"):
            shutil.rmtree(rec["out"], ignore_errors=True)
        for p in rec["used"]:
            Path(p).unlink(missing_ok=True)
        del state.jobs[jid]
        return {"deleted": jid}

    return app


def serve(host: str = "0.0.0.0", port: int = 8790) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="info")


__all__ = ["create_app", "serve", "worker_dir"]
