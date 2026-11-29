"""Step B of the 0.8 plan: synthetic particle data, training targets and instance scores, the
training job format, the backends' dry runs, training jobs through the gateway, and (with the
'train' extra) a tiny training run exported to ONNX and run tile by tile."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from vexel.runtime.instances import score, targets, to_instances
from vexel.synthetic.particles import LAYOUTS, sample


def test_samples_are_reproducible_and_labelled():
    a, la, sa = sample(128, seed=3, layout="overlapping")
    b, lb, _ = sample(128, seed=3, layout="overlapping")
    assert np.array_equal(a, b) and np.array_equal(la, lb) and sa.layout == "overlapping"
    assert a.dtype == np.float32 and la.dtype == np.int32 and a.shape == la.shape == (128, 128)
    ids = np.unique(la)
    assert ids[0] == 0 and np.array_equal(ids[1:], np.arange(1, la.max() + 1))  # numbered 1..n
    assert np.bincount(la.ravel())[1:].min() >= 12  # no slivers
    for i, layout in enumerate(LAYOUTS):
        _, lab, spec = sample((96, 160), seed=10 + i, layout=layout)
        assert lab.shape == (96, 160) and spec.layout == layout


def test_ideal_maps_give_back_the_truth():
    for seed in range(5):
        _, lab, _ = sample(192, seed=seed, layout=LAYOUTS[seed])
        t = targets(lab)
        assert t.shape == (3, 192, 192) and t.min() >= 0 and t.max() <= 1
        s = score(lab, to_instances(t))
        assert s.f1 > 0.98 and abs(s.count_error) < 0.03


def test_score_counts_merges_and_splits():
    lab = np.zeros((40, 80), np.int32)
    lab[10:30, 10:30] = 1
    lab[10:30, 30:50] = 2
    assert score(lab, lab).f1 == 1.0
    merged = np.where(lab > 0, 1, 0).astype(np.int32)
    s = score(lab, merged)
    assert s.merged == 1 and s.count_error == -0.5 and s.recall == 0.5
    split = lab.copy()
    split[10:20, 10:30] = 3
    assert score(lab, split).split == 1


def test_job_format_is_checked():
    from vexel.train.job import FORMAT, JobError, example, parse

    job = example()
    assert parse(job.dumps()).to_dict() == job.to_dict()
    base = json.loads(job.dumps())
    bad = [
        ({"format": "x"}, "format"),
        ({"id": "Has Spaces"}, "id"),
        ({"task": "anything"}, "task"),
        ({"model": {"arch": "resnet1000"}}, "arch"),
        ({"train": {"epochs": 0}}, "epochs"),
        ({"train": {"command": "rm -rf /"}}, "unknown field"),
        ({"shell": "x"}, "unknown field"),
        ({"data": {"synthetic": {"n_train": 0}}}, "no training data"),
        ({"data": {"bundles": [{"path": "a.zip", "sha256": "0" * 64, "license": ""}]}}, "license"),
        ({"data": {"bundles": [{"path": "http://x/a.zip", "sha256": "0" * 64, "license": "CC BY 4.0"}]}}, "https"),
        ({"limits": {"max_cost_usd": 1e6}}, "max_cost_usd"),
        ({"backend": "my-own-cluster"}, "backend"),
    ]
    for change, word in bad:
        with pytest.raises(JobError, match=word):
            parse({**base, **change, "format": change.get("format", FORMAT)})
    ok = parse({**base, "data": {"bundles": [{"path": "https://x/a.zip", "sha256": "a" * 64, "license": "CC BY 4.0", "customer": True}],
                                 "synthetic": {"n_train": 0}}})  # fmt: skip
    assert ok.customer_data


def test_backends_are_dry_runs_within_limits(monkeypatch):
    from vexel.train import backends
    from vexel.train.job import example

    job = example()
    job.limits = {"max_minutes": 60, "max_cost_usd": 5}
    local = backends.plan(job, "local")
    assert not local.dry_run and local.est_cost_usd == 0
    for name in ("autodl", "modal", "runpod"):
        sub = backends.plan(job, name)
        assert sub.dry_run and sub.est_minutes > 0 and sub.command[:3] == ["vexel", "train", "run"]
        assert "dry run" in sub.notes[0] and all(s.isupper() for s in sub.secrets)
        with pytest.raises(NotImplementedError):
            backends.submit(job, name)
    monkeypatch.setenv("VEXEL_GPU_PRICE_MODAL", "100")
    with pytest.raises(backends.LimitExceeded):
        backends.plan(job, "modal")  # 60 min at $100/h is over the job's $5


@pytest.fixture
def store(tmp_path):
    pytest.importorskip("fastapi")
    from vexel.gateway.store import Store

    s = Store(tmp_path / "gw.db")
    s.add_org("lab", region="cn")
    return s


def _job(**limits) -> dict:
    from vexel.train.job import example

    d = json.loads(example("gw-job").dumps())
    d["limits"] = {"max_minutes": 60, "max_cost_usd": 5} | limits
    return d


def test_gateway_training_jobs(store):
    from vexel.gateway import training

    token = store.redeem(store.new_invite("lab"), "pc")
    assert training.submit(store, "nope", {"job": _job()}).status == 401
    out = training.submit(store, token, {"job": _job(), "backend": "autodl"})
    assert out.status == 403 and out.body["refused"] == "training"  # off by default
    store.set_org("lab", allow_training=True, train_budget_usd=0.1)
    assert training.submit(store, token, {"job": {"format": "nope"}, "backend": "autodl"}).status == 422
    assert training.submit(store, token, {"job": _job()}).status == 422  # local: runs on the desktop
    out = training.submit(store, token, {"job": _job(), "backend": "autodl"})
    assert out.status == 429 and out.body["refused"] == "budget"  # worst case 60 min is over $0.10
    store.set_org("lab", train_budget_usd=20)
    customer = _job()
    customer["data"]["bundles"] = [{"path": "https://x/a.zip", "sha256": "b" * 64, "license": "customer", "customer": True}]
    out = training.submit(store, token, {"job": customer, "backend": "autodl"})
    assert out.status == 403 and out.body["refused"] == "customer_data"
    out = training.submit(store, token, {"job": _job(), "backend": "runpod"})
    assert out.status == 200 and out.body["status"] == "dry_run" and out.body["submission"]["dry_run"]
    tid = out.body["id"]
    got = training.status(store, token, tid)
    assert got.status == 200 and got.body["backend"] == "runpod"
    store.add_org("other")
    other = store.redeem(store.new_invite("other"), "pc")
    assert training.status(store, other, tid).status == 404  # another organisation's job
    assert store.org_month_train_cost(store.org("lab")) == 0  # dry runs cost nothing
    assert [j["id"] for j in store.train_jobs("lab")] == [tid]


def test_gateway_training_http(store, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from vexel.gateway.app import create_app

    store.set_org("lab", allow_training=True, train_budget_usd=20)
    token = store.redeem(store.new_invite("lab"), "pc")
    client = TestClient(create_app(store))
    h = {"Authorization": f"Bearer {token}"}
    r = client.post("/v1/train/jobs", json={"job": _job(), "backend": "modal"}, headers=h)
    assert r.status_code == 200 and r.json()["status"] == "dry_run"
    assert client.get(f"/v1/train/jobs/{r.json()['id']}", headers=h).json()["backend"] == "modal"
    assert client.get("/v1/train/jobs/tj_missing", headers=h).status_code == 404


def test_old_gateway_database_gets_the_training_columns(tmp_path):
    from vexel.gateway.store import Store

    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE orgs (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, region TEXT NOT NULL DEFAULT 'intl',"
               " monthly_budget_usd REAL NOT NULL DEFAULT 50.0, allow_images INTEGER NOT NULL DEFAULT 0, daily_requests INTEGER NOT NULL DEFAULT 30,"
               " daily_tokens INTEGER NOT NULL DEFAULT 50000, active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL)")  # fmt: skip
    db.execute("INSERT INTO orgs (name, created) VALUES ('old', 0)")
    db.commit()
    db.close()
    o = Store(path).org("old")
    assert o.allow_training is False and o.train_budget_usd == 0 and o.allow_customer_data is False


def test_tiny_training_run_exports_a_model_the_desktop_runs(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from vexel.runtime.instances import OnnxInstanceModel
    from vexel.train.job import FORMAT, parse
    from vexel.train.run import run

    job = parse({"format": FORMAT, "id": "tiny", "task": "sem_particles", "data": {"synthetic": {"n_train": 8, "n_val": 4, "size": 64}},
                 "train": {"epochs": 1, "batch": 4}})  # fmt: skip
    r = run(job, tmp_path, log=lambda s: None, workers=1)
    card = json.loads((r.out / "card.json").read_text())
    assert card["task"] == "segment.instances" and card["commercial_use"] is True and len(card["sha256"]) == 64
    assert json.loads((r.out / "metrics.json").read_text())["best_epoch"] == 1
    model = OnnxInstanceModel(str(r.out / "model.onnx"), tile=64, overlap=16, device="cpu")
    img, _, _ = sample((150, 210), seed=1)
    maps = model.maps(img)
    assert maps.shape == (3, 150, 210) and 0 <= maps.min() and maps.max() <= 1
    assert model.instances(img).shape == (150, 210)


def test_tiny_droplet_run_has_two_heads(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from vexel.runtime.instances import OnnxInstanceModel
    from vexel.synthetic.droplet_frames import sample as frame
    from vexel.train.job import example
    from vexel.train.run import run

    job = example("tiny-drops", task="droplet_cells", epochs=1, batch=4)
    job.synthetic = {"n_train": 8, "n_val": 4, "size": 64, "seed": 0}
    r = run(job, tmp_path, log=lambda s: None, workers=1)
    card = json.loads((r.out / "card.json").read_text())
    assert card["id"] == "vexel-droplet-cells" and card["output"]["heads"] == ["droplets", "cells"]
    assert {"droplets_f1", "cells_f1"} <= set(r.scores)
    model = OnnxInstanceModel(str(r.out / "model.onnx"), tile=64, overlap=16, device="cpu")
    img, _, _, _ = frame((100, 130), seed=1)
    maps = model.maps(img)
    assert maps.shape == (6, 100, 130)
    assert model.instances(img, 1, maps=maps).shape == (100, 130)


def test_droplet_frames_are_reproducible_and_counted():
    from vexel.synthetic.droplet_frames import CELL_STYLES, SCENES, counts
    from vexel.synthetic.droplet_frames import sample as frame

    a, da, ca, sa = frame(160, seed=5, scene="dense")
    b, db, cb, _ = frame(160, seed=5, scene="dense")
    assert np.array_equal(a, b) and np.array_equal(da, db) and np.array_equal(ca, cb) and sa.scene == "dense"
    assert a.dtype == np.float32 and da.dtype == ca.dtype == np.int32 and a.shape == da.shape == ca.shape == (160, 160)
    for lab in (da, ca):
        ids = np.unique(lab)
        assert np.array_equal(ids[1:], np.arange(1, lab.max() + 1))
    for i, scene in enumerate(SCENES):
        img, d, c, spec = frame((128, 192), seed=20 + i, scene=scene, cell_style=CELL_STYLES[i % 3])
        assert d.shape == (128, 192) and spec.scene == scene and spec.n_droplets == d.max() and spec.n_cells == c.max()
        assert 0 <= img.min() and img.max() <= 255
        n = counts(d, c)
        assert set(n) == set(range(1, d.max() + 1)) and sum(n.values()) <= c.max()  # loose cells in the oil are not counted
    d = np.zeros((20, 40), np.int32)
    d[2:18, 2:18], d[2:18, 22:38] = 1, 2
    c = np.zeros_like(d)
    c[5:8, 5:8], c[10:13, 10:13], c[0:2, 19:21] = 1, 2, 3
    assert counts(d, c) == {1: 2, 2: 0}


def test_droplet_targets_give_back_both_heads():
    from vexel.synthetic.droplet_frames import sample as frame
    from vexel.train.tasks import TASKS

    t = TASKS["droplet_cells"]
    assert t.heads == ("droplets", "cells") and t.out_channels == 6
    f1 = {"droplets": [], "cells": []}
    for seed in range(8):
        _, d, c, _ = frame(192, seed=seed)
        for head, lab, min_area in zip(t.heads, (d, c), t.min_area):
            if lab.max():
                f1[head].append(score(lab, to_instances(targets(lab), min_area=min_area)).f1)
    # a cell half hidden behind another can be a crescent that splits in two: the cells' ceiling is lower
    assert min(f1["droplets"]) > 0.97 and np.mean(f1["cells"]) > 0.95, f1
