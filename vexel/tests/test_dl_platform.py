"""The deep-learning platform shared by all modules (docs/plan_dl_platform.md): one task registry,
any number of input channels, mixed precision, this computer's measured speed and the advice
between training here and on a rented GPU."""

from __future__ import annotations

import numpy as np
import pytest


def _two_channel_sample(size: int, seed: int, **_):
    """Objects are where both channels are bright: channel 0 shows them plus decoys A, channel 1
    shows them plus other decoys B (a nucleus stain and a cell stain, roughly)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    lab = np.zeros((size, size), np.int32)
    img = rng.normal(0.1, 0.03, (2, size, size)).astype(np.float32)
    n = 0
    for kind in rng.integers(0, 3, 6):
        cx, cy, r = rng.integers(8, size - 8, 2).tolist() + [int(rng.integers(4, 7))]
        disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        if kind == 0:  # a real object: in both channels
            n += 1
            lab[disc & (lab == 0)] = n
            img[:, disc] += 0.8
        else:  # a decoy in one channel only
            img[kind - 1, disc] += 0.8
    return img, [lab]


@pytest.fixture
def two_channel_task():
    from vexel.train.tasks import TASKS, Task, register_task, unregister_task

    t = register_task(Task("test_two_channel", "vexel-test-two-channel", ("objects",), (6,), "objects bright in both channels",
                           channels=2, data_name="two-channel test discs"), _two_channel_sample)  # fmt: skip
    yield t
    unregister_task("test_two_channel")
    assert "test_two_channel" not in TASKS


def test_registry_is_the_one_list_of_tasks(two_channel_task):
    from vexel.train import job as J
    from vexel.train.tasks import TASKS, Task, register_task

    assert J.TASKS is TASKS and {"sem_particles", "droplet_cells", "test_two_channel"} <= set(TASKS)
    j = J.example("two", task="test_two_channel")
    assert j.task == "test_two_channel"
    with pytest.raises(ValueError, match="already registered"):
        register_task(two_channel_task, _two_channel_sample)
    with pytest.raises(ValueError, match="channels"):
        register_task(Task("too_many", "x", ("a",), (1,), "t", channels=40), _two_channel_sample)
    with pytest.raises(ValueError, match="min_area"):
        register_task(Task("no_area", "x", ("a", "b"), (1,), "t"), _two_channel_sample)


def test_normalise_scales_each_channel_on_its_own():
    from vexel.runtime.instances import normalise

    a = np.stack([np.linspace(0, 10, 10_000), np.linspace(0, 50_000, 10_000)]).reshape(2, 100, 100).astype(np.float32)
    n = normalise(a)
    assert n.shape == a.shape
    assert np.allclose(n[0], normalise(a[0])) and np.allclose(n[1], normalise(a[1]))
    assert abs(float(n[1].max()) - float(n[0].max())) < 1e-3  # unrelated units end up on the same scale


def test_bundle_with_two_channel_images(two_channel_task, tmp_path):
    from vexel.train.bundle import Bundle, BundleError, Sample, crops, read, write

    img, (lab,) = _two_channel_sample(48, 1)
    sha = write(tmp_path / "b.zip", Bundle("test_two_channel", ["objects"], "CC0", False, [Sample(img, {"objects": lab})]))
    b = read(tmp_path / "b.zip", sha, "test_two_channel")
    assert b.samples[0].image.shape == (2, 48, 48)
    got = crops(b, 64, np.random.default_rng(0), 2)  # smaller than the crop: mirrored
    assert got[0][0].shape == (2, 64, 64) and got[0][1]["objects"].shape == (64, 64)
    with pytest.raises(BundleError, match=r"\(2, H, W\)"):
        write(tmp_path / "c.zip", Bundle("test_two_channel", ["objects"], "CC0", False, [Sample(img[0], {"objects": lab})]))


def test_two_channel_model_trains_exports_imports_and_runs(two_channel_task, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    import json

    from vexel.runtime import model_store as store
    from vexel.runtime.instances import OnnxInstanceModel
    from vexel.train.job import example
    from vexel.train.run import run

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    job = example("two-ch", task="test_two_channel", epochs=1, batch=4)
    job.synthetic = {"n_train": 8, "n_val": 4, "size": 64, "seed": 0}
    out = run(job, tmp_path / "train", log=lambda s: None, workers=1).out
    card = json.loads((out / "card.json").read_text())
    assert card["input"]["channels"] == 2 and "each channel on its own" in card["input"]["normalise"]
    chk = store.import_model(out)
    assert chk.card.input["channels"] == 2
    net = OnnxInstanceModel(str(out / "model.onnx"), tile=64, overlap=8)
    assert net.channels == 2
    img, _ = _two_channel_sample(100, 5)  # larger than a tile: tiled with channels last, then back
    maps = net.maps(img)
    assert maps.shape == (3, 100, 100) and np.isfinite(maps).all()
    with pytest.raises(ValueError, match="2 channel"):
        net.maps(img[0])
    # a card that says one channel for a two-channel network is refused
    card["input"]["channels"] = 1
    (out / "card.json").write_text(json.dumps(card))
    with pytest.raises(store.ImportError_, match="输入通道"):
        store.check(out)


def test_job_mixed_precision_setting():
    from vexel.train.job import JobError, example, parse

    assert example().train["amp"] == 1
    assert example(amp=0).train["amp"] == 0
    d = example().to_dict()
    d["train"]["amp"] = 2
    with pytest.raises(JobError, match="amp"):
        parse(d)


def test_precision_by_device():
    torch = pytest.importorskip("torch")
    from vexel.train.run import precision

    assert precision("cpu") is None and precision("mps", False) is None
    assert precision("mps") is torch.bfloat16


def test_speed_is_measured_once_and_cached(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from vexel.train import speed

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path))
    calls = []

    def fake(arch, dev, amp=True, **shape):
        calls.append(dev)
        return {"mpx_per_s": 2.5, "device": dev}

    monkeypatch.setattr(speed, "measure", fake)
    assert speed.local_mpx_per_s(measure_if_missing=False) is None
    assert speed.local_mpx_per_s() == 2.5 and speed.local_mpx_per_s() == 2.5 and len(calls) == 1
    assert speed.cache_path().exists()


def test_advice_here_or_rented_gpu_by_region():
    from vexel.train import backends
    from vexel.train.job import Bundle, example

    small = example("small")  # 800 images x 8 epochs
    fast = backends.advise(small, "intl", local=7.3)  # an Apple M5 Pro GPU: a few minutes
    assert fast.backend == "local" and fast.local_minutes < 15
    big = example("big", epochs=60)
    big.synthetic["n_train"] = 3000
    big.limits = {"max_minutes": 120.0, "max_cost_usd": 5.0}
    slow = backends.advise(big, "cn", local=0.44)  # four CPU threads: hours
    assert slow.backend == "autodl" and slow.local_minutes > 60 and "autodl" in slow.reason
    assert {o.backend for o in slow.options} == {"local", "autodl"}  # mainland China: no foreign GPU
    intl = backends.advise(big, "intl", local=0.44)
    assert intl.backend == "modal" and "autodl" not in {o.backend for o in intl.options}
    assert "runpod" in {o.backend for o in intl.options}  # still offered, for long jobs
    rented = next(o for o in intl.options if o.backend == "modal")
    assert rented.est_minutes < slow.local_minutes / 10 and rented.est_minutes >= backends.CLOUD_STARTUP_MIN
    big.bundles = [Bundle("x.zip", "0" * 64, "own", customer=True)]
    assert backends.advise(big, "intl", local=0.44).backend == "local"  # the organisation's own images stay here
    with pytest.raises(ValueError, match="region"):
        backends.advise(small, "mars")


# --- D3: one training loop, region fine-tuning for any task, synthetic data with a memory ceiling ---


@pytest.mark.parametrize("pread", [True, False])
def test_synthetic_data_on_disk_is_the_same_as_in_memory(tmp_path, monkeypatch, pread):
    from vexel.train.store import DiskArray, generate

    if not pread:  # as on Windows
        monkeypatch.delattr("os.pread", raising=False)

    mem = generate(40, 64, 3, task="droplet_cells", workers=1)
    disk = generate(40, 64, 3, task="droplet_cells", workers=1, cache_dir=tmp_path, budget=0)
    assert disk.on_disk and not mem.on_disk and isinstance(disk.x, DiskArray)
    assert disk.x.shape == mem.x.shape == (40, 1, 64, 64) and disk.y.shape == (40, 6, 64, 64) and disk.labels.shape == (40, 2, 64, 64)
    idx = np.array([0, 7, 39])
    assert np.array_equal(disk.x[idx], mem.x[idx]) and np.array_equal(disk.y[idx], mem.y[idx]) and np.array_equal(disk.labels[idx], mem.labels[idx])
    assert np.array_equal(disk.x[5:8], mem.x[5:8])
    with pytest.raises(OSError, match="GB on disk"):
        generate(10**7, 256, 0, task="sem_particles", cache_dir=tmp_path / "huge", budget=0)


def test_job_trains_the_same_with_its_data_on_disk(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    import json

    from vexel.train import run as R
    from vexel.train.job import example

    monkeypatch.setattr(R, "device", lambda: "cpu")
    got = {}
    for budget in ("100", "0"):
        monkeypatch.setenv("VEXEL_TRAIN_MEMORY_GB", budget)
        job = example("disk", epochs=2, batch=8)
        job.synthetic = {"n_train": 40, "n_val": 12, "size": 64, "seed": 1}
        r = R.run(job, tmp_path / budget, log=lambda s: None, workers=1)
        m = json.loads((r.out / "metrics.json").read_text())
        got[budget] = (r.val_loss, r.scores, m["data_on_disk"])
        assert not (r.out / "data").exists()  # the synthetic data is removed after training
    assert got["100"][:2] == got["0"][:2] and got["0"][2] and not got["100"][2]


def _droplet_rois(n=2, size=96):
    from vexel.synthetic.droplet_frames import sample
    from vexel.train.roi_finetune import RoiSample

    out = []
    for i in range(n):
        img, drops, cells, _ = sample(size, seed=40 + i)
        out.append(RoiSample(f"r{i}", (0, 0, size, size), img, np.stack([drops, cells])))
    return out


def test_region_fine_tuning_of_a_two_head_task(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    import json

    from vexel.runtime import model_store as store
    from vexel.runtime.instances import OnnxInstanceModel
    from vexel.train.roi_finetune import RoiSample, RoiTrainConfig, finetune_from_rois
    from vexel.train.tasks import TASKS

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    assert TASKS["droplet_cells"].finetune == "mixed" and TASKS["droplet_cells"].finetune_patch == 256
    cfg = RoiTrainConfig(model_id="d3-two-heads", version="0.1", task="droplet_cells", arch="unet_xs", epochs=2, patch_size=64, batch_size=4,
                         crops_per_roi=4, device="cpu", register_model=False)  # fmt: skip
    r = finetune_from_rois(_droplet_rois(), cfg, tmp_path / "out")
    card = json.loads((r.out_dir / "card.json").read_text())
    assert card["output"]["heads"] == ["droplets", "cells"] and card["output"]["min_area_px"] == [40, 6]
    assert {"droplets_f1", "cells_f1", "f1"} <= set(r.scores) and r.stopped == "done" and r.epochs_run == 2
    assert OnnxInstanceModel(str(r.onnx_path), tile=64, overlap=8).maps(np.zeros((80, 80), np.float32)).shape == (6, 80, 80)
    store.check(r.out_dir)  # the acceptance images (two heads) pass the import check

    # only droplets outlined: the cells head is masked out of the loss and the scores
    drops_only = [RoiSample(s.roi_id, s.box, s.image, s.labels[:1], annotated=(True, False)) for s in _droplet_rois()]
    r2 = finetune_from_rois(drops_only, cfg, tmp_path / "out2")
    assert "droplets_f1" in r2.scores and "cells_f1" not in r2.scores
    assert any("cells" in n and "not trained" in n for n in r2.split_notes)

    # a region with the wrong number of channels is refused
    with pytest.raises(ValueError, match="channel"):
        finetune_from_rois([RoiSample("x", (0, 0, 96, 96), np.zeros((2, 96, 96), np.float32), np.ones((96, 96), np.int32))], cfg, tmp_path / "o3")


def test_fine_tuning_starts_from_a_base_with_other_heads(tmp_path, monkeypatch):
    """A one-head SEM checkpoint gives a two-head droplet model its encoder; the heads that do not
    match are left new and named."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from vexel.plugins import models_dir
    from vexel.train.roi_finetune import RoiTrainConfig, finetune_from_rois
    from vexel.train.unet import build

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    dest = models_dir() / "sem-base" / "1"
    dest.mkdir(parents=True)
    torch.save(build("unet_xs", 3).state_dict(), dest / "best.pt")
    cfg = RoiTrainConfig(model_id="d3-from-sem", version="0.1", task="droplet_cells", arch="unet_xs", epochs=1, patch_size=64, batch_size=4,
                         crops_per_roi=2, device="cpu", register_model=False, base_model_ref="sem-base@1")  # fmt: skip
    r = finetune_from_rois(_droplet_rois(), cfg, tmp_path / "out")
    note = next(n for n in r.split_notes if n.startswith("Warm-started"))
    assert "Not taken from it" in note and "head" in note


# --- D4: offline model packs ---


@pytest.fixture
def sem_tiny(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from vexel.train.job import example
    from vexel.train.run import run

    job = example("tiny-sem-pack", epochs=1, batch=4)
    job.synthetic = {"n_train": 8, "n_val": 4, "size": 64, "seed": 0}
    return run(job, tmp_path_factory.mktemp("train"), log=lambda s: None, workers=1).out


@pytest.fixture
def clean_registry():
    from vexel import plugins

    saved, loaded = dict(plugins._MODELS), dict(plugins._LOADED)
    yield
    plugins._MODELS.clear()
    plugins._MODELS.update(saved)
    plugins._LOADED.clear()
    plugins._LOADED.update(loaded)


def test_model_pack_installs_and_measures_on_an_offline_computer(sem_tiny, tmp_path, monkeypatch, clean_registry):
    import json
    import shutil
    import socket

    from vexel.runtime import model_pack as P
    from vexel.runtime import model_store as store

    # this computer: the model, and a non-commercial one that must stay out of the pack
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "here"))
    ref = store.import_model(sem_tiny).card.ref
    nc = tmp_path / "nc"
    shutil.copytree(sem_tiny, nc)
    card = json.loads((nc / "card.json").read_text())
    card |= {"id": "nc-model", "license": "non-commercial academic use only"}
    (nc / "card.json").write_text(json.dumps(card))
    nc_ref = store.import_model(nc).card.ref
    sha, entries = P.export_pack(tmp_path / "pack.zip")
    got = {e.ref: e for e in entries}
    assert got[ref].included and {"card.json", "model.onnx", "acceptance.npz", "best.pt"} <= set(got[ref].files)
    assert not got[nc_ref].included and "不允许" in got[nc_ref].reason
    assert [m["ref"] for m in P.describe(tmp_path / "pack.zip")["models"]] == [ref]
    with pytest.raises(P.PackError, match="没有这些模型"):
        P.export_pack(tmp_path / "x.zip", ["missing@1"])

    # the other computer: empty, offline policy, no network at all
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "there"))
    (tmp_path / "policy.json").write_text(json.dumps({"offline": True}))
    monkeypatch.setenv("VEXEL_POLICY", str(tmp_path / "policy.json"))

    def no_network(*a, **k):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    with pytest.raises(P.PackError, match="SHA-256"):
        P.install_pack(tmp_path / "pack.zip", sha256="0" * 64)
    res = P.install_pack(tmp_path / "pack.zip", sha256=sha)
    assert [(r.ref, r.status) for r in res] == [(ref, "installed")]
    assert P.install_pack(tmp_path / "pack.zip")[0].status == "already installed"
    assert (store.models_dir() / ref.replace("@", "/") / "best.pt").exists()  # can be fine-tuned there too

    from vexel.packs.sem.analysis import AnalysisSpec, run
    from vexel.packs.sem.measure import Scale
    from vexel.synthetic.particles import sample

    img, _, _ = sample(128, seed=3)
    a = run(AnalysisSpec(id=1, recipe="particles", params={"model": ref}), img.astype(np.float32), Scale(pixel_size=1e-8))
    assert a.error is None and any(ref in w for w in a.warnings)


def test_model_pack_rejects_a_changed_file(sem_tiny, tmp_path, monkeypatch, clean_registry):
    import zipfile

    from vexel.runtime import model_pack as P
    from vexel.runtime import model_store as store

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "here"))
    store.import_model(sem_tiny)
    P.export_pack(tmp_path / "pack.zip")
    with zipfile.ZipFile(tmp_path / "pack.zip") as zin, zipfile.ZipFile(tmp_path / "bad.zip", "w") as zout:
        for n in zin.namelist():
            data = zin.read(n)
            zout.writestr(n, data + b"x" if n.endswith("model.onnx") else data)
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "there"))
    (r,) = P.install_pack(tmp_path / "bad.zip")
    assert r.status == "failed" and "model.onnx" in r.detail
    with pytest.raises(P.PackError, match="zip"):
        (tmp_path / "junk.zip").write_bytes(b"not a zip")
        P.install_pack(tmp_path / "junk.zip")


def test_redistribution_rules():
    from vexel.plugins import Dataset, ModelCard
    from vexel.runtime.model_pack import redistributable

    def card(lic):
        return ModelCard(id="m", version="1", task="segment.instances", framework="onnx", license=lic, training_data=(Dataset("d", "own"),))

    assert redistributable(card("Vexel (own; no third-party weights)"))[0]
    assert redistributable(card("Local-User-Owned"))[0]
    assert redistributable(card("Apache-2.0 (Meta Segment Anything 2.1)"))[0]
    assert not redistributable(card("仅限非商业学术使用（DeepCell 条款）"))[0]
    assert not redistributable(card("CC BY-NC 4.0"))[0]
    assert not redistributable(card("proprietary"))[0]


def test_cpu_defaults_and_fine_tuning_estimate(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from vexel.train import run as R
    from vexel.train import speed
    from vexel.train.unet import build

    monkeypatch.setattr(R, "device", lambda: "cpu")
    assert speed.default_arch() == "unet_xs"
    monkeypatch.setattr(R, "device", lambda: "mps")
    assert speed.default_arch() == "unet_s"
    for arch in ("unet_xs", "unet_s", "unet_m"):
        torch.save(build(arch, 6).state_dict(), tmp_path / f"{arch}.pt")
        assert speed.arch_of_checkpoint(tmp_path / f"{arch}.pt") == arch
    # measured on 4 CPU threads (1.09 Mpx/s at 8 x 192 px): 3 regions, 32 crops, 60 epochs took 2.24 min
    assert 2.0 <= speed.finetune_minutes(3, 32, 60, 192, local=1.087) <= 2.9
    assert speed.finetune_minutes(3, 32, 60, 192, "unet_xs", local=1.087) < speed.finetune_minutes(3, 32, 60, 192, local=1.087)


def test_third_party_weights_record(tmp_path, monkeypatch):
    from vexel.runtime import weights as W

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    d = tmp_path / "w"
    (d / "sub").mkdir(parents=True)
    (d / "a.bin").write_bytes(b"abc")
    (d / "sub" / "b.bin").write_bytes(b"xyz")
    r = W.record("stardist", name="StarDist", version="2D_versatile_fluo", licence="BSD-3", commercial=True, weights=[d], package="numpy")
    assert [w["file"] for w in r["weights"]] == ["a.bin", "b.bin"] and r["package"]["version"]
    assert r["weights"][0]["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    calls = []
    import vexel.runtime.model_store as store

    monkeypatch.setattr(store, "sha256", lambda p: calls.append(p) or "x")
    W.record("stardist", name="StarDist", version="v", licence="BSD-3", commercial=True, weights=[d])
    assert calls == []  # unchanged files: checksums from the cache
    (d / "a.bin").write_bytes(b"changed")
    W.record("stardist", name="StarDist", version="v", licence="BSD-3", commercial=True, weights=[d])
    assert len(calls) == 1
    none = W.record("cellsam", name="CellSAM", version="?", licence="non-commercial", commercial=False, weights=[tmp_path / "missing"])
    assert none["weights"] == [] and "not found" in none["note"]


def test_fluorescence_run_records_the_model_weights(tmp_path, monkeypatch):
    """D4 / G6: a fluorescence run with a third-party model stores the model's licence, package and
    the SHA-256 of its weight files in the run summary (and so in the exported summary.json)."""
    import hashlib
    import json

    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo import io as fio
    from vexel.packs.fluo import models
    from vexel.synthetic.fluo import NAMES, cells_image

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    weights = tmp_path / "StarDist2D" / "2D_versatile_fluo"
    weights.mkdir(parents=True)
    (weights / "weights_best.h5").write_bytes(b"stardist weights")
    (weights / "config.json").write_text("{}")
    monkeypatch.setattr(models, "installed", lambda mid: mid == "stardist")
    monkeypatch.setattr(models, "_weights_cached", lambda mid: True)
    monkeypatch.setattr(models, "_weights_paths", lambda mid: [weights])
    img, truth = cells_image(256, 12, seed=1)

    def fake_run(mid, channels, **kw):
        return {"nuclei": truth.nuclei.copy()}

    f = fio.FluoImage(img.astype(np.float32), list(NAMES), ["#0000ff"] * len(NAMES), pixel_size=0.325)
    res = an.run(f, an.Settings(nuclear=0, cytoplasm=1, method="stardist"), adapt_to_image=False, run_model=fake_run)
    assert res.segmentation.used.startswith("stardist")
    (rec,) = res.summary["models"]
    assert rec["id"] == "stardist" and rec["license"].startswith("BSD-3") and rec["commercial_use"] is True
    assert rec["package"] == {"name": "stardist", "version": None}  # not installed here
    got = {w["file"]: w["sha256"] for w in rec["weights"]}
    assert got["weights_best.h5"] == hashlib.sha256(b"stardist weights").hexdigest() and len(got) == 2
    json.dumps(res.summary, default=float)  # goes into summary.json as it is
    cache = json.loads((tmp_path / "home" / "cache" / "sha256.json").read_text())
    assert len(cache) == 2  # computed once, then read from the cache
