"""Training on Modal from the desktop (the direct version), with a stand-in for the ``modal``
package: the real function body of ``deploy/train/modal_app.py`` runs here in a thread on a tiny
job, its log comes back through the queue, and the model folder is unpacked and imported."""

from __future__ import annotations

import importlib.util
import io
import json
import queue
import subprocess
import sys
import tarfile
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from vexel.train import modal_client as mc

ROOT = Path(__file__).resolve().parents[1]


class _Chain:
    def __getattr__(self, name):  # Image.debian_slim(...).apt_install(...)...: every step returns the image
        return lambda *a, **k: self


class _Queue:
    def __init__(self) -> None:
        self.q: queue.Queue = queue.Queue()

    def put(self, v) -> None:
        self.q.put(v)

    def get_many(self, n, block=True, timeout=None):
        out = []
        try:
            out.append(self.q.get(block=block, timeout=timeout))
            while len(out) < n:
                out.append(self.q.get_nowait())
        except queue.Empty:
            pass
        return out

    @classmethod
    def ephemeral(cls):
        import contextlib

        return contextlib.nullcontext(cls())


class _Call:
    def __init__(self, fn, args) -> None:
        self.result, self.error, self.cancelled = None, None, False
        self.done = threading.Event()

        def go() -> None:
            try:
                self.result = fn(*args)
            except Exception as e:  # noqa: BLE001
                self.error = e
            self.done.set()

        threading.Thread(target=go, daemon=True).start()

    def get(self, timeout=None):
        if not self.done.wait(timeout or 0):
            raise TimeoutError
        if self.error:
            raise self.error
        return self.result

    def cancel(self, terminate_containers: bool = False) -> None:
        self.cancelled = terminate_containers


def _fake_modal(deployed: dict) -> types.ModuleType:
    m = types.ModuleType("modal")
    m.Image = _Chain()
    m.Queue = _Queue
    m.is_local = lambda: True
    m.exception = types.SimpleNamespace(TimeoutError=TimeoutError)

    class App:
        def __init__(self, name) -> None:
            self.name = name

        def function(self, **kw):
            return lambda f: f

        def local_entrypoint(self):
            return lambda f: f

    class NotFoundError(Exception):
        pass

    class Function:
        def __init__(self, fn) -> None:
            self.fn, self.calls = fn, []

        @classmethod
        def from_name(cls, app, name):
            if (app, name) not in deployed:
                raise NotFoundError(name)
            return deployed[(app, name)]

        def hydrate(self):
            return self

        def spawn(self, *args):
            c = _Call(self.fn, args)
            self.calls.append(c)
            return c

    class Volume:
        @classmethod
        def from_name(cls, name, create_if_missing=False):
            return cls()

        def commit(self):
            pass

    m.App, m.Function, m.Volume = App, Function, Volume
    return m


@pytest.fixture()
def modal_here(monkeypatch):
    """The fake ``modal`` with the real ``train`` function of modal_app.py deployed; the function's
    ``/app/.venv/bin/vexel`` is this environment's ``vexel``."""
    deployed: dict = {}
    fake = _fake_modal(deployed)
    monkeypatch.setitem(sys.modules, "modal", fake)
    spec = importlib.util.spec_from_file_location("modal_app_under_test", ROOT / "deploy" / "train" / "modal_app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    real_popen = subprocess.Popen
    vexel_cli = str(Path(sys.executable).with_name("vexel"))

    def popen(cmd, *a, **k):
        if cmd and cmd[0] == "/app/.venv/bin/vexel":
            cmd = [vexel_cli, *cmd[1:]]
        return real_popen(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", popen)
    fn = fake.Function(app.train)
    deployed[(mc.APP, mc.FUNCTION)] = fn
    return fake, fn


def _bundle(tmp_path, customer: bool):
    from vexel.train.bundle import Bundle, Sample, write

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
    from vexel.train.job import parse

    return parse({"format": "vexel-train-job/1", "id": "modal-test", "task": "sem_particles", "model": {"arch": "unet_xs"},
                  "data": {"synthetic": {"n_train": 8, "n_val": 4, "size": 64, "seed": 0},
                           "bundles": [{"path": path, "sha256": sha, "license": "test", "customer": customer}]},
                  "train": {"epochs": 1, "batch": 4}, "limits": {"max_minutes": 5, "max_cost_usd": 0}})  # fmt: skip


def test_status_follows_the_package_and_the_login(tmp_path, monkeypatch):
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "modal.toml"))
    monkeypatch.setitem(sys.modules, "modal", types.ModuleType("modal"))
    assert mc.status() == "login"
    (tmp_path / "modal.toml").write_text('[default]\ntoken_id = "ak-x"\ntoken_secret = "as-x"\n')
    assert mc.status() == "ready"
    assert mc.login_command()[-3:] == ["modal", "token", "new"]
    assert mc.deploy_command()[-1].endswith("modal_app.py")


def test_localise_points_the_job_at_the_sent_files(tmp_path):
    job = {"data": {"bundles": [{"path": "/Users/x/b.zip", "sha256": "a" * 64}]}, "model": {"arch": "unet_s", "init": {"path": "/x/best.pt", "sha256": "b" * 64}},
           "backend": "modal"}  # fmt: skip
    out = mc.localise(job, {"a" * 64: b"zip", "b" * 64: b"pt"}, tmp_path)
    assert Path(out["data"]["bundles"][0]["path"]).read_bytes() == b"zip"
    assert Path(out["model"]["init"]["path"]).read_bytes() == b"pt"
    assert out["backend"] == "local" and job["data"]["bundles"][0]["path"] == "/Users/x/b.zip"
    with pytest.raises(mc.ModalError):
        mc.localise(job, {}, tmp_path)


def test_unpack_refuses_paths_outside_the_folder(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("out/../../evil.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(mc.ModalError):
        mc.unpack(buf.getvalue(), tmp_path / "m")
    assert not (tmp_path / "evil.txt").exists()


def test_not_deployed_is_one_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", _fake_modal({}))
    assert mc.deployed() is False
    with pytest.raises(mc.ModalError, match="没有部署"):
        mc._function(sys.modules["modal"])


def test_customer_images_need_consent(modal_here, tmp_path):
    path, sha = _bundle(tmp_path, customer=True)
    with pytest.raises(mc.ModalError, match="同意"):
        mc.run_modal(_job(path, sha, True), tmp_path / "out", log=lambda s: None)
    assert modal_here[1].calls == []  # nothing was sent


def test_training_on_modal_end_to_end(modal_here, tmp_path):
    pytest.importorskip("torch")
    from vexel.runtime.model_store import import_model

    path, sha = _bundle(tmp_path, customer=False)
    lines: list[str] = []
    r = mc.run_modal(_job(path, sha, False), tmp_path / "out", log=lines.append, poll=0.1)
    out = r["out"]
    assert out == tmp_path / "out" / "modal-test"
    for f in ("model.onnx", "card.json", "metrics.json", "log.txt"):
        assert (out / f).exists(), f
    assert any(line.startswith("epoch 1/1") for line in lines)  # the log came back while it ran
    assert r["cost_usd"] >= 0 and "f1" in json.dumps(r["scores"])
    assert import_model(out, replace=True).card.ref


def test_cancelling_stops_the_call(modal_here, tmp_path):
    path, sha = _bundle(tmp_path, customer=False)

    class Stop(Exception):
        pass

    def log(line: str) -> None:
        if line.startswith("已在 Modal 上开始"):
            raise Stop

    with pytest.raises(Stop):
        mc.run_modal(_job(path, sha, False), tmp_path / "out", log=log, poll=0.1)
    assert modal_here[1].calls[-1].cancelled


def _window(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication

    from vexel.ui.sem_window import SemWindow

    QApplication.instance() or QApplication([])
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_TRAIN_WORKER_URL", raising=False)
    return SemWindow()


def test_window_checks_login_and_deployment_before_online_training(tmp_path, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    w = _window(tmp_path, monkeypatch)
    asked: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: asked.append(a[2]))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: asked.append(a[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.Yes)
    ran: list[list[str]] = []
    state = {"status": "missing", "deployed": False}
    monkeypatch.setattr(mc, "status", lambda: state["status"])
    monkeypatch.setattr(mc, "deployed", lambda: state["deployed"])

    def run_tool(title, cmd, text, timeout_s=900):
        ran.append(cmd)
        if cmd == mc.login_command():
            state["status"] = "ready"
        else:
            state["deployed"] = True
        return True, ""

    monkeypatch.setattr(w, "_run_tool", run_tool)
    try:
        assert w.ensure_cloud() is False and "uv sync --extra cloud" in asked[-1]  # no package: says how to install it
        state["status"] = "login"
        assert w.ensure_cloud() is True  # connect (browser), then deploy, each after a yes
        assert ran == [mc.login_command(), mc.deploy_command()]
        ran.clear()
        assert w.ensure_cloud() is True and ran == []  # ready: nothing more to do
    finally:
        w.close()


def test_online_training_goes_to_modal_when_logged_in(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from vexel.ui import train_panel as tp

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(mc, "status", lambda: "ready")
    assert tp.cloud_target() == "modal"
    sent = {}

    def fake_run_modal(job, out_root, *, log, customer_consent):
        from vexel.train.run import run

        sent["job"] = job
        r = run(job, out_root, log=log)  # what the GPU would do, here
        return {"out": r.out, "scores": r.scores, "minutes": r.minutes, "stopped": "", "cost_usd": 0.01}

    monkeypatch.setattr(mc, "run_modal", fake_run_modal)
    monkeypatch.setattr(tp, "QUALITY", {**tp.QUALITY, "cloud": (8, 1, 1)})
    from vexel.train.bundle import Sample

    rng = np.random.default_rng(0)
    img = rng.normal(60, 5, (96, 96)).astype(np.float32)
    lab = np.zeros((96, 96), np.int32)
    yy, xx = np.mgrid[0:96, 0:96]
    for i, (cx, cy) in enumerate([(25, 25), (70, 30)], 1):
        m = np.hypot(xx - cx, yy - cy) < 9
        img[m] += 120
        lab[m] = i
    job = tp.TrainJob([Sample(img, {"particles": lab}, "t")], license="test", customer=False, quality="cloud")
    done: list = []
    job.done.connect(done.append)
    job.failed.connect(lambda why: pytest.fail(why))
    job.run()
    assert done and done[0]["engine"] == "cloud" and done[0]["cost_usd"] == 0.01
    assert sent["job"].bundles  # the regions went with the job


def test_training_estimate_before_start(monkeypatch):
    """The panel's line before 开始训练: here, free; online, with the GPU's time and price."""
    import vexel.ui.train_panel as tp

    here = tp.estimate("quick", 3, None, None)
    assert here["where"] == "local" and here["cost_usd"] is None and here["minutes"] > 0
    assert tp.describe(here).startswith("本机（")
    monkeypatch.setattr(tp, "cloud_target", lambda: "modal")
    online = tp.estimate("cloud", 3, None, None)
    assert online["where"] == "modal" and online["cost_usd"] > 0 and online["minutes"] > here["minutes"]
    assert "美元" in tp.describe(online) and "Modal" in tp.describe(online)
    monkeypatch.setattr(tp, "cloud_target", lambda: "https://worker.example")
    assert tp.estimate("cloud", 3, None, None)["where"] == "worker"


def test_droplet_online_training_sends_the_droplet_task(tmp_path, monkeypatch):
    """The review window's job: task droplet_cells, the corrected frames as its bundle, no SEM extras."""
    pytest.importorskip("torch")
    from vexel.train.bundle import Bundle, Sample
    from vexel.ui import train_panel as tp

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(mc, "status", lambda: "ready")
    sent = {}

    def fake_run_modal(job, out_root, *, log, customer_consent):
        from vexel.train.run import run

        sent["job"] = job
        r = run(job, out_root, log=log)
        return {"out": r.out, "scores": r.scores, "minutes": r.minutes, "stopped": "", "cost_usd": 0.02}

    monkeypatch.setattr(mc, "run_modal", fake_run_modal)
    monkeypatch.setattr(tp, "QUALITY", {**tp.QUALITY, "cloud": (8, 1, 1)})
    img = np.full((128, 128), 200, np.float32)
    drops = np.zeros((128, 128), np.int32)
    yy, xx = np.mgrid[0:128, 0:128]
    for i, (cx, cy) in enumerate([(40, 40), (90, 80)], 1):
        m = np.hypot(xx - cx, yy - cy) < 22
        img[m] = 120
        drops[m] = i
    bundle = Bundle("droplet_cells", ["droplets", "cells"], "test", False, [Sample(img, {"droplets": drops}, "frame 0")], "test")
    job = tp.TrainJob([], license="test", customer=False, quality="cloud", task="droplet_cells", bundle=bundle)
    done: list = []
    job.done.connect(done.append)
    job.failed.connect(lambda why: pytest.fail(why))
    job.run()
    assert done and done[0]["ref"].startswith("vexel-droplet-cells@") and done[0]["cost_usd"] == 0.02
    j = sent["job"]
    assert j.task == "droplet_cells" and j.bundles and "se_fraction" not in j.synthetic and j.id.startswith("droplet-cells-ui-")


def test_modal_app_requests_cpu_ram_and_price_includes_them(monkeypatch):
    """N1 + N6 + N7: modal_app declares explicit CPU/RAM and backends.price('modal') includes GPU+CPU+RAM."""
    from vexel.train import backends

    monkeypatch.delenv("VEXEL_GPU_PRICE_MODAL", raising=False)
    monkeypatch.delenv("VEXEL_MODAL_CPU", raising=False)
    monkeypatch.delenv("VEXEL_MODAL_MEMORY_MB", raising=False)

    captured: dict = {}
    fake = _fake_modal({})
    orig_app = fake.App

    class CapturingApp(orig_app):
        def function(self, **kw):
            captured.update(kw)
            return lambda f: f

    fake.App = CapturingApp
    monkeypatch.setitem(sys.modules, "modal", fake)
    spec = importlib.util.spec_from_file_location("modal_app_resources_test", ROOT / "deploy" / "train" / "modal_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # measured 2026-12-08: 8 cores gave no speed-up (the GPU is the limit); synthetic sets are cached on a volume
    assert captured.get("cpu") == 2
    assert captured.get("memory") == 8192
    assert list(captured.get("volumes", {})) == [mod.CACHE]

    bd = backends.modal_hourly_breakdown()
    assert bd["cpu_usd_h"] > 0 and bd["memory_usd_h"] > 0
    assert backends.price("modal") == pytest.approx(bd["total_usd_h"])
    assert backends.price("modal") > backends.GPUS["modal"]["usd_per_hour"]

    monkeypatch.setenv("VEXEL_GPU_PRICE_MODAL", "2.5")
    assert backends.price("modal") == pytest.approx(2.5)

