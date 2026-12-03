"""The rented-GPU path: the training worker and the desktop client, end to end on this computer
(a real HTTP server on localhost running a tiny job), plus the data rules."""

from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")

from vexel.train import remote
from vexel.train.bundle import Bundle, Sample, write
from vexel.train.job import parse

TOKEN = "t" * 24


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture()
def worker(tmp_path, monkeypatch):
    from vexel.train.worker import create_app

    monkeypatch.setenv("VEXEL_WORKER_ALLOW_CUSTOMER", "1")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(TOKEN, tmp_path / "worker"), host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield remote.Worker(f"http://127.0.0.1:{port}", TOKEN), tmp_path / "worker"
    server.should_exit = True
    th.join(5)


def _bundle(tmp_path, customer: bool) -> tuple[str, str]:
    rng = np.random.default_rng(0)
    img = rng.normal(60, 5, (96, 96)).astype(np.float32)
    lab = np.zeros((96, 96), np.int32)
    yy, xx = np.mgrid[0:96, 0:96]
    for i, (cx, cy) in enumerate([(25, 25), (70, 30), (40, 70)], 1):
        m = np.hypot(xx - cx, yy - cy) < 9
        img[m] += 120
        lab[m] = i
    path = tmp_path / "b.zip"
    sha = write(path, Bundle("sem_particles", ["particles"], "test", customer, [Sample(img, {"particles": lab}, "t")], "test"))
    return str(path), sha


def _job(path: str, sha: str, customer: bool):
    return parse({"format": "vexel-train-job/1", "id": "remote-test", "task": "sem_particles", "model": {"arch": "unet_xs"},
                  "data": {"synthetic": {"n_train": 8, "n_val": 4, "size": 64, "seed": 0},
                           "bundles": [{"path": path, "sha256": sha, "license": "test", "customer": customer}]},
                  "train": {"epochs": 1, "batch": 4}, "limits": {"max_minutes": 5, "max_cost_usd": 0}})  # fmt: skip


def test_remote_training_end_to_end(worker, tmp_path):
    w, root = worker
    assert w.health()["ok"]
    path, sha = _bundle(tmp_path, customer=False)
    lines: list[str] = []
    r = remote.run_remote(_job(path, sha, False), w, tmp_path / "out", log=lines.append, poll=0.2)
    assert (r["out"] / "model.onnx").exists() and (r["out"] / "card.json").exists()
    assert any(line.startswith("epoch 1/1") for line in lines)
    assert not any((root / "out").iterdir()) and not (root / "files" / sha).exists()  # nothing left on the worker


def test_worker_refuses_bad_token_wrong_file_and_customer_images_without_consent(worker, tmp_path):
    w, root = worker
    with pytest.raises(remote.RemoteError, match="401"):
        remote.Worker(w.url, "wrong-token-wrong-token").json("GET", "/v1/jobs/x")
    with pytest.raises(remote.RemoteError, match="sha256"):
        w._req("PUT", "/v1/files/" + "0" * 64, b"not that", "application/octet-stream")
    path, sha = _bundle(tmp_path, customer=True)
    with pytest.raises(remote.RemoteError, match="consent"):  # the client refuses before uploading
        remote.run_remote(_job(path, sha, True), w, tmp_path / "out", log=lambda s: None)
    assert not (root / "files" / sha).exists()
    w.upload(path, sha)  # a client that skips the check: the worker refuses too
    with pytest.raises(remote.RemoteError, match="403"):
        w.json("POST", "/v1/jobs", {"job": _job(path, sha, True).to_dict(), "customer_consent": False})
    # with consent: trained, and the customer's images are deleted when the job ends
    r = remote.run_remote(_job(path, sha, True), w, tmp_path / "out2", log=lambda s: None, customer_consent=True, poll=0.2)
    assert (r["out"] / "model.onnx").exists() and not (root / "files" / sha).exists()


def test_worker_address_must_be_https_unless_local():
    with pytest.raises(remote.RemoteError):
        remote.Worker("http://gpu.example.com:8790", TOKEN)
    remote.Worker("https://gpu.example.com", TOKEN)
    remote.Worker("http://localhost:8790", TOKEN)
