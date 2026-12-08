"""Vexel training on Modal (overseas rented GPU; docs/deploy_cloud_training.md).

The same install as deploy/train/Dockerfile (Python 3.12, ``uv sync --locked --extra train --extra
sem``) and the same command (``vexel train run job.json --out <dir>``). Deploy once per release
from the repository folder ``vexel/``::

    uv run --with modal modal deploy deploy/train/modal_app.py

Optional, read at deploy time:

- ``VEXEL_MODAL_GPU``: the GPU type (default ``L4``; e.g. ``A10G``, ``L40S``, ``A100``);
- ``VEXEL_MODAL_CPU``: cores (default ``2``). Training waits on the GPU, not the CPU; the cores
  only matter when a synthetic set is made, and made sets are kept on the volume below
  (measured 2026-12-08, docs/plan_dl_platform.md 6.5: 8 cores gave no speed-up);
- ``VEXEL_MODAL_MEMORY_MB``: container RAM in MiB (default ``8192``, i.e. 8 GiB);
- ``VEXEL_MODAL_REGION``: where the GPU runs, e.g. ``eu`` or ``us`` (Modal charges 1.15x for a broad
  region, 1.75x for a narrow one such as ``eu-west``; unset: anywhere, no surcharge).

The gateway (or a test) calls it by name::

    import modal
    train = modal.Function.from_name("vexel-train", "train")
    call = train.spawn(job_json_text, files, queue)  # returns at once; files: {sha256: bytes}
    archive = call.get(timeout=...)            # tar.gz bytes of the output folder
    call.cancel()                              # stop it (billing stops)

Finished synthetic sets are kept on the Modal volume ``vexel-synth-cache`` (``VEXEL_SYNTH_CACHE``,
``vexel.train.store.generate_cached``): only synthetic images, never a customer's data; a few
sets of the current source are kept, older ones are deleted.

Billing runs only while ``train`` runs. The job's own ``limits.max_minutes`` stops training; the
function's ``timeout`` is the hard stop behind it.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

# the vexel/ folder (pyproject.toml, uv.lock, src/)
# (in the container this file is /root/modal_app.py and the image is already built: ROOT is unused)
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/app")
GPU = os.environ.get("VEXEL_MODAL_GPU", "L4")
CPU = float(os.environ.get("VEXEL_MODAL_CPU", "2"))
MEMORY_MB = int(os.environ.get("VEXEL_MODAL_MEMORY_MB", "8192"))
REGION = os.environ.get("VEXEL_MODAL_REGION") or None
HARD_STOP_S = 4 * 3600

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("uv==0.12.13")
    .add_local_file(ROOT / "pyproject.toml", "/app/pyproject.toml", copy=True)
    .add_local_file(ROOT / "uv.lock", "/app/uv.lock", copy=True)
    .add_local_file(ROOT / "README.md", "/app/README.md", copy=True)
    .add_local_dir(
        ROOT / "src", "/app/src", copy=True, ignore=["**/__pycache__", "**/*.pyc"]
    )
    # Modal's builder points uv at its own PyPI mirror (UV_INDEX_URL etc.); uv.lock records pypi.org,
    # so with the mirror uv calls the lock outdated. Install from the index the lock was made with.
    .run_commands(
        "cd /app && env -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_INDEX -u UV_EXTRA_INDEX_URL"
        " uv sync --locked --no-dev --extra train --extra sem --default-index https://pypi.org/simple"
    )
    # the function itself runs in Modal's Python: it needs only vexel.train.modal_client (standard library)
    .env({"PYTHONPATH": "/app/src"})
)

app = modal.App("vexel-train")
CACHE = "/synth-cache"
cache = modal.Volume.from_name("vexel-synth-cache", create_if_missing=True)


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MB, region=REGION, timeout=HARD_STOP_S, volumes={CACHE: cache})
def train(job_json: str, files: dict[str, bytes] | None = None, progress: modal.Queue | None = None) -> bytes:
    """Run one training job; return the output folder (model.onnx, card.json, metrics.json, best.pt,
    log.txt) as tar.gz bytes. ``files``: the job's bundles and starting weights by SHA-256 (sent by the
    desktop, deleted with the container); ``progress``: each log line is put there as it is printed."""
    import io
    import json
    import subprocess
    import tarfile
    import tempfile

    from vexel.train.modal_client import localise

    with tempfile.TemporaryDirectory() as d:
        job = localise(json.loads(job_json), files or {}, Path(d) / "files")
        job_path, out = Path(d) / "job.json", Path(d) / "out"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        lines: list[str] = []
        p = subprocess.Popen(["/app/.venv/bin/vexel", "train", "run", str(job_path), "--out", str(out)], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"} | ({"VEXEL_SYNTH_CACHE": CACHE} if Path(CACHE).is_dir() else {}))  # fmt: skip
        assert p.stdout is not None
        for line in p.stdout:
            line = line.rstrip()
            lines.append(line)
            if progress is not None and line:
                try:
                    progress.put(line)
                except Exception:  # noqa: BLE001 - the log is a convenience; training goes on
                    pass
        code = p.wait()
        try:
            cache.commit()  # a set made by this job is there for the next one
        except Exception:  # noqa: BLE001 - the cache is a convenience
            pass
        if code != 0:
            raise RuntimeError("vexel train run failed: " + " ".join(lines[-5:]))
        # the run writes its model into out/<job id>/
        folders = [f for f in out.iterdir() if f.is_dir()] if out.is_dir() else []
        model = folders[0] if len(folders) == 1 else out
        (model / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(model, arcname="out")
        return buf.getvalue()


@app.local_entrypoint()
def main(job: str = "", out: str = "modal-out.tar.gz") -> None:
    """Try it from this computer: ``uv run --with modal modal run deploy/train/modal_app.py --job job.json``."""
    Path(out).write_bytes(train.remote(Path(job).read_text(encoding="utf-8")))
    print(f"wrote {out}")
