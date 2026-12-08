"""Particle classes and painted background (标注与训练): corrections that carry a class, class maps
with unknown pixels, bundle format 2, the masked loss, a model with a class output, and results
counted by class."""

from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest

from vexel.packs.sem import annotate
from vexel.packs.sem.corrections import ParticleEdit, apply, apply_full
from vexel.packs.sem.measure import MeasurementSet


def _square(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_corrections_keep_classes_through_every_edit():
    lab = np.zeros((60, 80), np.int32)
    lab[5:15, 5:15] = 1
    lab[30:40, 10:50] = 2  # one long particle, to be split
    got = apply_full(lab, [
        {"kind": "add", "polygon": _square(60, 5, 75, 20), "cls": 3},
        {"kind": "classify", "at": (20, 35), "cls": 2},
        {"kind": "split", "line": [(30, 25), (30, 45)]},
        {"kind": "background", "polygon": _square(0, 45, 80, 60)},
    ])  # fmt: skip
    assert got.status == ["applied"] * 4
    by_pos = {name: int(got.labels[y, x]) for name, (x, y) in {"first": (10, 10), "added": (67, 12), "left": (15, 35), "right": (45, 35)}.items()}
    assert got.classes[by_pos["first"]] == 1  # found particles start as class 1
    assert got.classes[by_pos["added"]] == 3
    assert got.classes[by_pos["left"]] == got.classes[by_pos["right"]] == 2  # both pieces keep the class
    assert got.background[50, 40] and not got.background[10, 10]
    assert np.array_equal(apply(lab, [{"kind": "classify", "at": (10, 10), "cls": 2}])[0], apply_full(lab, []).labels)  # labels unchanged by classify
    # painting background over a particle clears it; adding over the background takes it back
    got = apply_full(lab, [{"kind": "background", "polygon": _square(0, 0, 20, 20)}, {"kind": "add", "polygon": _square(4, 4, 16, 16), "cls": 2}])
    assert got.classes[got.labels[10, 10]] == 2 and not got.background[10, 10] and got.background[1, 1]
    with pytest.raises(ValueError, match="cls"):
        ParticleEdit.model_validate({"kind": "classify", "at": (1, 1)})


def test_class_map_unknown_only_in_a_partial_region():
    lab = np.zeros((20, 20), np.int32)
    lab[2:6, 2:6] = 1
    bg = np.zeros((20, 20), bool)
    bg[10:, :] = True
    cls = np.array([0, 2])
    part = annotate.class_map(lab, cls, bg, complete=False)
    assert part[3, 3] == 2 and part[15, 5] == 0 and part[8, 15] == annotate.UNKNOWN
    full = annotate.class_map(lab, cls, bg, complete=True)
    assert full[8, 15] == 0


def _two_kinds(seed: int = 0, shape: tuple[int, int] = (220, 300)) -> tuple[np.ndarray, list[tuple[float, float, float, int]]]:
    """Bright discs: large ones (class 1) and small ones (class 2)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full(shape, 50.0)
    discs: list[tuple[float, float, float, int]] = []
    while len(discs) < 26:
        k = 1 + len(discs) % 2
        r = rng.uniform(10, 13) if k == 1 else rng.uniform(4, 5.5)
        cx, cy = rng.uniform(r + 3, w - r - 3), rng.uniform(r + 3, h - r - 3)
        if all(math.hypot(cx - x, cy - y) > r + q + 4 for x, y, q, _ in discs):
            discs.append((cx, cy, r, k))
            img[np.hypot(xx - cx, yy - cy) < r] = 190.0
    img += rng.normal(0, 5, shape)
    return img.astype(np.float32), discs


def _record_with_classes(img: np.ndarray, discs: list, *, partial: bool = False) -> MeasurementSet:
    ms = MeasurementSet(image={"file": "a.tif", "sha256": "0", "shape": list(img.shape)}, classes=["大颗粒", "小颗粒"])
    h, w = img.shape
    boxes = [[0, 0, w // 2, h // 2], [w // 2, 0, w, h // 2], [0, h // 2, w // 2, h], [w // 2, h // 2, w, h]]
    for b in boxes:
        spec = ms.add_analysis("particles", b, min_diameter=4.0)
        spec.purpose = "train"
        spec.classes = list(ms.classes)
        for cx, cy, r, k in discs:  # the found particles start as class 1: the small ones are reclassified
            if k == 2 and b[0] <= cx < b[2] and b[1] <= cy < b[3]:
                spec.edits.append({"kind": "classify", "at": (cx, cy), "cls": 2})
        spec.checked = not partial
    if partial:  # the last region: background painted in its top half only, the rest unknown
        spec = ms.analyses[-1]
        x0, y0, x1, _y1 = spec.region
        spec.edits.append({"kind": "background", "polygon": _square(x0, y0, x1, y0 + 6)})
    return ms


def test_samples_carry_class_maps_and_partial_regions_train_only():
    img, discs = _two_kinds()
    ms = _record_with_classes(img, discs)
    train, test, notes = annotate.split_samples(ms, img)
    assert len(train) == 3 and len(test) == 1
    for smp in train + test:
        cm = smp.classes["particles"]
        assert set(np.unique(cm)) <= {0, 1, 2} and (cm == 2).any() and (cm == 1).any()
        lab = smp.labels["particles"]
        assert ((cm > 0) == (lab > 0)).all()
    ms = _record_with_classes(img, discs, partial=True)
    ms.analyses[-1].edits = [e for e in ms.analyses[-1].edits if e["kind"] != "classify"] + ms.analyses[-1].edits[:1]
    train, test, notes = annotate.split_samples(ms, img)
    assert annotate.usable(ms.analyses[-1]) == "partial"
    partial = [s for s in train if "partial" in s.note]
    assert len(partial) == 1 and (partial[0].classes["particles"] == annotate.UNKNOWN).any()
    assert all("partial" not in s.note for s in test) and any("partial" in n for n in notes)


def test_results_counted_and_coloured_by_class():
    from vexel.packs.sem.analysis import run
    from vexel.packs.sem.classes import colour
    from vexel.packs.sem.measure import Scale

    img, discs = _two_kinds()
    ms = _record_with_classes(img, discs)
    an = run(ms.analyses[0], img, Scale())
    assert "category" in an.objects.columns and set(an.objects["category"]) == {"大颗粒", "小颗粒"}
    counts = {k: an.value(k) for k in ("category_1", "category_2")}
    assert counts["category_1"] + counts["category_2"] == an.value("particles") and counts["category_2"] > 0
    cols = {sh[2] for sh in an.shapes if sh[0] == "polygon"}
    assert colour(1) in cols and colour(2) in cols


def test_bundle_format_2_round_trip_and_crops(tmp_path):
    from vexel.train.bundle import FORMAT, FORMAT_CLASSES, Bundle, BundleError, Sample, crops, read, write

    img, discs = _two_kinds()
    train, _test, _ = annotate.split_samples(_record_with_classes(img, discs), img)
    b = Bundle("sem_particles", ["particles"], "own", False, train, "test", {"particles": ["大颗粒", "小颗粒"]})
    sha = write(tmp_path / "b.zip", b)
    back = read(tmp_path / "b.zip", sha, "sem_particles")
    assert json.loads(zipfile.ZipFile(tmp_path / "b.zip").read("bundle.json"))["format"] == FORMAT_CLASSES
    assert back.classes == {"particles": ["大颗粒", "小颗粒"]}
    assert np.array_equal(back.samples[0].classes["particles"], train[0].classes["particles"])
    one = Bundle(back.task, back.heads, back.license, back.customer, back.samples[:1], "", back.classes)
    (_c_img, c_lab, c_cls), = crops(one, 256, np.random.default_rng(0), 1)  # larger than the sample: mirrored
    assert c_cls["particles"].shape == c_lab["particles"].shape == (256, 256)
    assert ((c_cls["particles"] > 0) == (c_lab["particles"] > 0)).all()
    plain = Bundle("sem_particles", ["particles"], "own", False, [Sample(s.image, s.labels, s.note) for s in train])
    write(tmp_path / "p.zip", plain)
    assert json.loads(zipfile.ZipFile(tmp_path / "p.zip").read("bundle.json"))["format"] == FORMAT  # no classes: format 1, as before
    bad = Bundle("sem_particles", ["particles"], "own", False, [Sample(train[0].image, train[0].labels, "", {"particles": train[0].classes["particles"] + 5})],
                 "", {"particles": ["a", "b"]})  # fmt: skip
    with pytest.raises(BundleError, match="classes_particles"):
        write(tmp_path / "bad.zip", bad)


def test_loss_ignores_unknown_pixels_and_trains_the_classes():
    torch = pytest.importorskip("torch")
    from vexel.runtime.instances import targets
    from vexel.train.run import class_extras, loss_fn

    lab = np.zeros((32, 32), np.int32)
    lab[4:12, 4:12] = 1
    lab[20:28, 20:28] = 2
    cm = np.full((32, 32), -1, np.int16)
    cm[:16] = 0
    cm[lab == 1] = 1
    cm[lab == 2] = 2  # in the unknown half: its class still counts
    y = torch.from_numpy(np.concatenate([targets(lab), class_extras(cm)])[None]).float()
    logits = torch.zeros(1, 5, 32, 32, requires_grad=True)
    base = loss_fn(logits, y)
    other = logits.detach().clone()
    other[:, :3, 16:, :18] = 7.0  # only unknown pixels changed (left of the second particle)
    assert torch.allclose(loss_fn(other, y), base)
    base.backward()
    assert logits.grad[:, 3:].abs().sum() > 0  # the class logits learn
    assert np.array_equal(class_extras(None, (2, 2))[1], -np.ones((2, 2)))


def test_two_class_model_trains_exports_and_classifies(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from vexel.runtime.instances import OnnxInstanceModel, instance_classes
    from vexel.train.roi_finetune import RoiSample, RoiTrainConfig, finetune_from_rois

    rois = []
    for seed in range(3):
        img, discs = _two_kinds(seed, (160, 200))
        train, test, _ = annotate.split_samples(_record_with_classes(img, discs), img)
        for i, smp in enumerate(train + test):
            rois.append(RoiSample(f"s{seed}r{i}", (0, 0, smp.image.shape[1], smp.image.shape[0]), smp.image, smp.labels["particles"], smp.note,
                                  classes=smp.classes["particles"]))  # fmt: skip
    cfg = RoiTrainConfig(model_id="two-kinds", version="0.1", arch="unet_xs", epochs=14, patch_size=64, batch_size=8, crops_per_roi=8,
                         device="cpu", register_model=False, lr=4e-3, classes=("大颗粒", "小颗粒"), max_seconds=240)  # fmt: skip
    r = finetune_from_rois(rois, cfg, tmp_path / "out")
    assert r.card["output"]["classes"] == ["大颗粒", "小颗粒"]
    assert "class_accuracy" in r.scores
    net = OnnxInstanceModel(str(r.onnx_path), device="cpu")
    img, discs = _two_kinds(9, (160, 200))
    maps = net.maps(img)
    assert maps.shape[0] == 5  # 3 maps + 2 class logits
    from vexel.runtime.instances import to_instances

    found = to_instances(maps[:3], min_area=12)
    got = instance_classes(found, maps[3:5])
    right = total = 0
    for cx, cy, _r, k in discs:
        f = int(found[int(cy), int(cx)])
        if f:
            total += 1
            right += int(got[f] == k)
    assert total >= 15 and right / total >= 0.8, (right, total)


def test_mixed_training_with_a_class_bundle_imports_with_its_classes(tmp_path, monkeypatch):
    """The path of 本机 from scratch and of the online GPU (``vexel.train.run``): synthetic images
    (no classes) next to a format 2 bundle; the model gets the class output and imports with it."""
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from vexel.runtime.model_store import import_model
    from vexel.train.bundle import Bundle, write
    from vexel.train.job import FORMAT, parse
    from vexel.train.run import run

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    img, discs = _two_kinds()
    train, _test, _ = annotate.split_samples(_record_with_classes(img, discs), img)
    bsha = write(tmp_path / "b.zip", Bundle("sem_particles", ["particles"], "own", False, train, "t", {"particles": ["大颗粒", "小颗粒"]}))
    job = parse({"format": FORMAT, "id": "cls-mixed", "task": "sem_particles", "model": {"arch": "unet_xs"},
                 "data": {"synthetic": {"n_train": 8, "n_val": 4, "size": 64, "seed": 0},
                          "bundles": [{"path": str(tmp_path / "b.zip"), "sha256": bsha, "license": "own", "customer": False}]},
                 "train": {"epochs": 1, "batch": 4}})  # fmt: skip
    logs: list[str] = []
    r = run(job, tmp_path / "out", log=logs.append, workers=1)
    card = json.loads((r.out / "card.json").read_text())
    assert card["output"]["classes"] == ["大颗粒", "小颗粒"] and any("classes:" in line for line in logs)
    check = import_model(r.out, replace=True)
    from vexel.plugins import load_model

    model = load_model(check.card.ref)
    assert model.classes == ["大颗粒", "小颗粒"]
    lab = model.instances(img, 0)
    assert len(model.instance_classes(img, lab)) == int(lab.max()) + 1


def test_partial_regions_are_never_held_back_for_validation():
    from vexel.train.roi_finetune import RoiSample, split_roi_samples

    img = np.zeros((40, 120), np.float32)
    lab = np.zeros((40, 120), np.int32)
    lab[5:15, 5:15] = 1
    full = np.where(lab > 0, 1, 0).astype(np.int16)
    part = np.full((40, 120), -1, np.int16)
    part[lab > 0] = 1
    part[30:, :] = 0
    rois = [RoiSample(f"f{i}", (0, 0, 120, 40), img, lab, classes=full) for i in range(3)]
    rois += [RoiSample("p", (0, 0, 120, 40), img, lab, classes=part), RoiSample("bg", (0, 0, 120, 40), img, np.zeros_like(lab), classes=np.where(part == 1, 0, part).astype(np.int16))]
    train, val, notes = split_roi_samples(rois)
    assert {r.roi_id for r in val} <= {"f0", "f1", "f2"} and len(val) == 1
    assert {"p", "bg"} <= {r.roi_id for r in train} and any("partly" in n for n in notes)  # a background-only region trains too
