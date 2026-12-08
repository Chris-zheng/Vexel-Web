"""Step C of the 0.8 plan: importing exported models (checks and acceptance run), the
model-backed operators and recipes, SEM particles measured from model labels, training bundles
and fine-tuning. The model tests train a tiny model (the 'train' extra)."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from vexel.train.job import example
    from vexel.train.run import run

    job = example("tiny-c", task="droplet_cells", epochs=1, batch=4)
    job.synthetic = {"n_train": 8, "n_val": 4, "size": 64, "seed": 0}
    return run(job, tmp_path_factory.mktemp("train"), log=lambda s: None, workers=1).out


@pytest.fixture
def home(tmp_path, monkeypatch):
    from vexel import plugins

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    saved, loaded = dict(plugins._MODELS), dict(plugins._LOADED)
    yield tmp_path / "home"
    plugins._MODELS.clear()
    plugins._MODELS.update(saved)
    plugins._LOADED.clear()
    plugins._LOADED.update(loaded)


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def test_import_checks_then_registers(tiny_model, home, tmp_path):
    from vexel.plugins import get_card, load_model
    from vexel.runtime import model_store as store

    card = json.loads((tiny_model / "card.json").read_text())
    assert card["acceptance"]["images"] == 3 and len(card["output"]["heads"]) == 2

    bad = _copy(tiny_model, tmp_path / "tampered")
    (bad / "model.onnx").write_bytes((bad / "model.onnx").read_bytes() + b"x")
    with pytest.raises(store.ImportError_, match="SHA-256"):
        store.import_model(bad)

    no_acc = _copy(tiny_model, tmp_path / "no-acceptance")
    (no_acc / "acceptance.npz").unlink()
    with pytest.raises(store.ImportError_, match="验收"):
        store.import_model(no_acc)

    wrong = _copy(tiny_model, tmp_path / "wrong-counts")
    with np.load(wrong / "acceptance.npz") as z:
        arrays = dict(z)
    arrays["counts"] = arrays["counts"] + 1
    np.savez_compressed(wrong / "acceptance.npz", **arrays)
    c = json.loads((wrong / "card.json").read_text())
    c["acceptance"]["sha256"] = store.sha256(wrong / "acceptance.npz")
    (wrong / "card.json").write_text(json.dumps(c))
    with pytest.raises(store.ImportError_, match="目标数"):
        store.import_model(wrong)

    assert not store.installed()
    r = store.import_model(tiny_model)
    ref = r.card.ref
    assert ref == f"vexel-droplet-cells@{card['version']}" and r.max_difference < 0.01
    assert get_card(ref).output["heads"] == ["droplets", "cells"]
    assert [c.ref for c in store.with_head("cells")] == [ref] and not store.with_head("particles")
    with pytest.raises(store.ImportError_, match="已经导入"):
        store.import_model(tiny_model)

    model = load_model(ref)
    from vexel.synthetic.droplet_frames import sample

    img, _, _, _ = sample((90, 140), seed=4)
    maps = model.predict(img)
    assert maps.shape == (6, 90, 140) and model.predict(img) is maps  # one network run per frame
    assert model.instances(img, 1).shape == (90, 140)

    store.remove(ref)
    assert not store.installed()
    with pytest.raises(KeyError):
        get_card(ref)


def test_import_from_zip_refuses_unsafe_paths(tiny_model, home, tmp_path):
    import zipfile

    from vexel.runtime import model_store as store

    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for name in ("card.json", "model.onnx", "acceptance.npz"):
            zf.write(tiny_model / name, f"tiny/{name}")
    assert store.import_model(z).card.id == "vexel-droplet-cells"
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../card.json", "{}")
    with pytest.raises(store.ImportError_, match="不安全"):
        store.import_model(evil)


def test_intel_mac_is_told_models_are_not_supported(monkeypatch):
    from vexel.runtime import model_store as store

    monkeypatch.setattr(store.sys, "platform", "darwin")
    monkeypatch.setattr(store.platform, "machine", lambda: "x86_64")
    assert "Intel" in store.supported()
    with pytest.raises(store.ImportError_, match="Intel"):
        store.check("anything")


def test_droplet_recipe_with_a_model(tiny_model, home, tmp_path):
    from vexel.engine import Recipe, run_recipe
    from vexel.packs.droplet.ops import use_model_in_recipe
    from vexel.readers import open_volume
    from vexel.runtime import model_store as store
    from vexel.synthetic.droplets import DropletSynthConfig, write_dataset

    ref = store.import_model(tiny_model).card.ref
    r = use_model_in_recipe(Recipe.load("droplet_encapsulation"), ref)
    ops = {s.id: s.op for s in r.steps}
    assert ops["seg"] == "segment.model_instances" and ops["inclusions"] == "droplet.model_inclusions"
    inc = next(s for s in r.steps if s.id == "inclusions")
    seg = next(s for s in r.steps if s.id == "seg")
    assert inc.inputs["image"] == seg.inputs["image"]  # the model sees the image it found the droplets in
    fluo = use_model_in_recipe(Recipe.load("droplet_encapsulation").with_overrides({"inclusions.polarity": "bright"}), ref)
    assert {s.id: s.op for s in fluo.steps}["inclusions"] == "droplet.inclusions"  # bright (fluorescent) cells stay classical
    video = write_dataset(tmp_path / "data", DropletSynthConfig(n_frames=12, cell_lambda=1.0, seed=3))
    run_recipe(r, open_volume(video), tmp_path / "run", hash_input=False, report=False)
    prov = json.loads((tmp_path / "run" / "provenance.json").read_text())
    models = [s["model"]["ref"] for s in prov["steps"] if "model" in s] if isinstance(prov["steps"], list) else \
        [v["model"]["ref"] for v in prov["steps"].values() if "model" in v]  # fmt: skip
    assert models == [ref, ref]  # both steps record the model card


def test_model_inclusions_counts_by_centre():
    from vexel.packs.droplet import ops as dops

    class Fake:
        heads = ["droplets", "cells"]
        card = None

        def instances(self, image, head, min_area=None):
            lab = np.zeros(image.shape, np.int32)
            lab[10:13, 10:13], lab[15:18, 20:23], lab[2:4, 50:52] = 1, 2, 3
            return lab

    drops = np.zeros((40, 60), np.int32)
    drops[5:30, 5:30] = 1
    drops[5:30, 35:58] = 2
    drops[0:3, 45:55] = 3  # cut by the border
    import vexel.plugins as plugins

    orig = plugins.load_model
    plugins.load_model = lambda ref: Fake()
    try:
        out = dops.model_inclusions(dops.ModelInclusionParams(model="x@1"), None, image=np.zeros((40, 60), np.float32), labels=drops)
    finally:
        plugins.load_model = orig
    t = out.outputs["table"].set_index("label")["n_inclusions"]
    assert t[1] == 2 and t[2] == 0 and np.isnan(t[3])


def test_sem_particles_from_model_labels_measure_the_same_way():
    from vexel.packs.sem.objects import particles
    from vexel.synthetic.particles import sample

    img, lab, _ = sample(256, seed=8, layout="agglomerate")
    res = particles(img, labels=lab)
    inside = set(np.unique(lab)) - set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    assert res["summary"]["particles"] == len(inside) and res["summary"]["at_border"] > 0
    assert res["summary"]["agglomerated"] > 0  # objects that touch in one blob are marked
    d = sorted(r["eq_diameter"] for r in res["particles"])
    truth = sorted(2 * np.sqrt((lab == i).sum() / np.pi) for i in inside)
    assert np.allclose(d, truth)


def test_sem_recipe_model_setting_is_optional():
    from vexel.packs.sem.analysis import RECIPES

    rec = RECIPES["particles"]
    assert rec.resolve({})["model"] == "" and rec.resolve({"model": "a@1"})["model"] == "a@1"


def test_bundle_round_trip_and_mirrored_crops(tmp_path):
    from vexel.train.bundle import Bundle, BundleError, Sample, crops, read, write

    lab = np.zeros((40, 60), np.int32)
    lab[5:15, 5:15], lab[20:30, 40:55] = 1, 2
    img = np.random.default_rng(0).random((40, 60)).astype(np.float32)
    b = Bundle("droplet_cells", ["droplets", "cells"], "CC BY 4.0", False, [Sample(img, {"droplets": lab}, "f0")])
    sha = write(tmp_path / "b.zip", b)
    back = read(tmp_path / "b.zip", sha, "droplet_cells")
    assert np.array_equal(back.samples[0].labels["droplets"], lab) and "cells" not in back.samples[0].labels
    with pytest.raises(BundleError, match="SHA-256"):
        read(tmp_path / "b.zip", "0" * 64)
    with pytest.raises(BundleError, match="trains"):
        read(tmp_path / "b.zip", task="sem_particles")
    with pytest.raises(BundleError, match="license"):
        write(tmp_path / "c.zip", Bundle("droplet_cells", [], " ", False, b.samples))
    (c_img, c_lab, c_cls), = crops(back, 128, np.random.default_rng(1), 1)
    assert c_cls == {}  # format 1: no class maps
    assert c_img.shape == (128, 128) and c_lab["droplets"].max() > 2  # mirrored droplets are objects too
    ids = np.unique(c_lab["droplets"])[1:]
    from scipy import ndimage as ndi

    assert all(ndi.label(c_lab["droplets"] == i)[1] == 1 for i in ids)  # every number is one piece


def test_fine_tuning_on_a_bundle(tiny_model, tmp_path):
    from vexel.synthetic.droplet_frames import sample
    from vexel.train.bundle import Bundle, Sample, sha256, write
    from vexel.train.job import FORMAT, parse
    from vexel.train.run import run

    samples = []
    for i in range(3):
        img, d, c, _ = sample((100, 120), seed=50 + i)
        samples.append(Sample(img, {"droplets": d} if i else {"droplets": d, "cells": c}))
    bsha = write(tmp_path / "b.zip", Bundle("droplet_cells", ["droplets", "cells"], "Vexel (own)", True, samples))
    best = tiny_model / "best.pt"
    job = parse({"format": FORMAT, "id": "ft", "task": "droplet_cells",
                 "model": {"arch": "unet_s", "init": {"path": str(best), "sha256": sha256(best)}},
                 "data": {"synthetic": {"n_train": 0, "n_val": 0, "size": 64},
                          "bundles": [{"path": str(tmp_path / "b.zip"), "sha256": bsha, "license": "Vexel (own)", "customer": True}]},
                 "train": {"epochs": 1, "batch": 4}})  # fmt: skip
    assert job.customer_data and job.init["path"] == str(best)
    r = run(job, tmp_path / "out", log=lambda s: None, workers=1)
    card = json.loads((r.out / "card.json").read_text())
    assert any(d["name"] == "b.zip" and d["license"] == "Vexel (own)" for d in card["training_data"])
    bad = json.loads(job.dumps())
    bad["model"]["init"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256"):
        run(parse(bad), tmp_path / "out2", log=lambda s: None, workers=1)
