"""Q3-Q6 (docs/plan_next_phase.md 2.1b): the training set with a fixed test set by image, the
eval table, model lineage and rollback, where to label next, resampling, warping and flip
averaging."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest


def _item(rid: int, n: int = 4, complete: bool = True, size: int = 64, seed: int = 0, cls: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed + rid)
    lab = np.zeros((size, size), np.int32)
    for k in range(1, n + 1):
        y, x = 8 + (k - 1) // 3 * 18, 8 + (k - 1) % 3 * 18
        lab[y : y + 10, x : x + 10] = k
    img = (lab > 0).astype(np.float32) * 0.6 + rng.normal(0, 0.05, lab.shape).astype(np.float32)
    rev = np.ones(n + 1, bool)
    rev[0] = False
    rev[n] = False  # the last particle was found automatically and nobody looked at it
    return {"id": rid, "box": [0, 0, size, size], "image": img, "labels": lab, "classes": cls, "reviewed": rev, "complete": complete,
            "objects": n, "source": "test", "classical": {"feature": "bright"}}


def test_test_images_are_chosen_by_image_and_stay(tmp_path):
    from vexel.train.trainset import TrainSet

    ts = TrainSet.open(path=tmp_path / "set")
    splits = [ts.add(f"{i:064x}", f"img{i}.tif", [_item(1, seed=i), _item(2, seed=i)], license="own", customer=False, pixel_size=4e-9)["split"]
              for i in range(1, 7)]  # fmt: skip
    assert splits[0] == "train" and splits[1] == "test"  # the first trains; the second is the first test image
    assert splits.count("test") == 2 and splits[4] == "test"  # then about one in four
    tv = ts.test_version
    again = ts.add(f"{2:064x}", "img2.tif", [_item(1, seed=9)], license="own", customer=False)
    assert again["split"] == "test" and again["replaced"] == 2 and ts.test_version == tv + 1  # a test image stays one; its labels changed
    v = ts.version
    ts.add(f"{3:064x}", "img3.tif", [_item(1)], license="own", customer=True)
    assert ts.test_version == tv + 1 and ts.version == v + 1  # a training image does not touch the test set
    s = TrainSet.open(path=tmp_path / "set").summary()  # saved
    assert s["test_images"] == 2 and s["customer"] and s["regions"] == 10
    # partial regions never test: an image with only partial regions trains
    assert ts.add("f" * 64, "partial.tif", [_item(1, complete=False)], license="own", customer=False)["split"] == "train"
    assert ts.remove_image("img3.tif") == 1 and f"{3:064x}" not in ts.images


def test_samples_weights_ignore_and_classes(tmp_path):
    from vexel.train.trainset import TrainSet, training_data

    ts = TrainSet.open(path=tmp_path / "set")
    cm = np.zeros((64, 64), np.int16)
    a = _item(1, cls=cm)
    a["classes"][a["labels"] == 1] = 2  # the record's class 2 ("pore")
    ts.add("a" * 64, "a.tif", [a], license="own", customer=False, class_names=["颗粒", "孔"])
    b = _item(1, cls=np.where(_item(1)["labels"] > 0, 1, 0).astype(np.int16))
    ts.add("b" * 64, "b.tif", [b], license="own", customer=False, class_names=["孔"])  # another image names only "pore"
    assert ts.classes == ["颗粒", "孔"]
    train, test = ts.samples("train"), ts.samples("test")
    assert len(train) == 1 and len(test) == 1
    assert train[0].weights["particles"].min() == 0.5 and train[0].group == "a" * 64 and train[0].pixel_size is None
    assert test[0].ignore["particles"] == [4]
    assert set(np.unique(test[0].classes["particles"])) == {0, 2}  # "孔" is class 2 of the set
    assert train[0].classes["particles"][train[0].labels["particles"] == 1].max() == 2
    # with a fixed test set, a run trains on every training image whole and tests on the test images
    tr_, te_, cl_, notes = training_data(ts, "a" * 64, ["here"], ["here test"], ["here cl"])
    assert len(tr_) == 1 and len(te_) == 1 and len(cl_) == 1 and "fixed test set" in notes[0]
    # without one, this image is split within itself, the other training images train whole
    ts2 = TrainSet.open(path=tmp_path / "set2")
    ts2.add("c" * 64, "c.tif", [_item(1)], license="own", customer=False)
    tr_, te_, cl_, notes = training_data(ts2, "d" * 64, ["here"], ["here test"], ["here cl"])
    assert tr_[-1] == "here" and len(tr_) == 2 and te_ == ["here test"] and "no test image" in notes[0]


def test_eval_scores_and_table():
    from vexel.train.bundle import Sample
    from vexel.train.evaluate import score, table

    it = _item(1)
    smp = Sample(it["image"], {"particles": it["labels"]}, ignore={"particles": [4]})
    perfect = it["labels"]
    missing_one = np.where(it["labels"] == 1, 0, it["labels"])
    extra = perfect.copy()
    extra[50:60, 50:60] = 9
    rows = score({"perfect": lambda s, i: perfect, "missing": lambda s, i: missing_one, "extra": lambda s, i: extra}, [smp])
    assert rows["perfect"]["f1"] == 1.0 and rows["perfect"]["count_error"] == 0 and rows["perfect"]["objects"] == 3
    assert rows["missing"]["recall"] == pytest.approx(2 / 3) and rows["missing"]["count_error"] == pytest.approx(-1 / 3)
    assert rows["extra"]["precision"] == pytest.approx(3 / 4) and rows["extra"]["pixel_iou"] < 1
    text = table(rows)
    assert "perfect" in text and "F1" in text and "+33.3%" in text


def test_suggestions_go_where_the_methods_disagree():
    from vexel.train.suggest import suggest

    base = np.zeros((256, 256), np.int32)
    k = 0
    for y in range(8, 248, 24):
        for x in range(8, 248, 24):
            k += 1
            base[y : y + 12, x : x + 12] = k
    other = base.copy()
    other[128:, 128:] = 0  # the model finds nothing in the bottom right quarter
    got = suggest(base, other, k=2, size=96)
    assert got and got[0][0] >= 96 and got[0][1] >= 96 and got[0][4] > 0.5
    assert all(not (a[2] > b[0] and b[2] > a[0] and a[3] > b[1] and b[3] > a[1]) for a in got for b in got if a is not b)
    away = suggest(base, other, k=3, size=96, avoid=[(112, 112, 256, 256)])
    assert all(b[0] < 112 or b[1] < 112 for b in away)
    assert suggest(base, base.copy(), size=96) == []  # agreeing methods: nothing to suggest


def test_lineage_disable_and_rollback(tmp_path, monkeypatch):
    from vexel.runtime import model_store
    from vexel.ui import train_panel as tp

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path))
    monkeypatch.setattr(model_store, "supported", lambda: None)
    refs = ["vexel-sem-particles@a", "vexel-sem-particles@b"]
    monkeypatch.setattr(model_store, "with_head", lambda head: [SimpleNamespace(ref=r) for r in refs])
    for r in refs:
        tp.record({"ref": r, "samples": 3, "minutes": 1.0, "fine_tuned": True, "test": {"model": {"f1": 0.9, "objects": 40}}, "enabled": True,
                   "parent": None, "trainset": {"name": "default", "version": 2, "test_version": 1, "train_images": 2, "train_regions": 6,
                                                "test_images": 1, "test_regions": 3}})  # fmt: skip
    assert tp.my_model() is None and tp.status(refs[1]) == "自己训练的"  # nobody chose one: training alone switches nothing in
    assert tp.enable(refs[0]) and tp.enable(refs[1])
    assert tp.my_model() == refs[1] and tp.status(refs[1]) == "我的模型"
    assert tp.disable(refs[1]) == refs[0] and tp.status(refs[1]) == "已停用"  # back to the one before
    assert tp.enable(refs[1]) and tp.my_model() == refs[1]
    text = tp.lineage_text(refs[1])
    assert "训练集 default 第 2 版" in text and "F1 0.90" in text and "我的模型" in text


def test_update_card_keeps_the_model(tmp_path, monkeypatch):
    from vexel.runtime import model_store

    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "card.json").write_text(json.dumps({"id": "x", "version": "1", "input": {"channels": 1}}), encoding="utf-8")
    card = SimpleNamespace(ref="x@1")
    monkeypatch.setattr(model_store, "installed", lambda: [(card, folder)])
    monkeypatch.setattr(model_store, "prompt_models", lambda: [])
    assert model_store.update_card("x@1", lineage={"parent": "p@0"})
    assert model_store.update_card("x@1", lineage={"verdict": "better"})
    raw = model_store.card_raw("x@1")
    assert raw["lineage"] == {"parent": "p@0", "verdict": "better"} and raw["input"] == {"channels": 1}
    with pytest.raises(ValueError):
        model_store.update_card("x@1", input={"channels": 3})  # the model itself is never changed this way


class _Net:
    """A stand-in network: foreground where the image is bright, boundary nowhere, centre = fg;
    deliberately lopsided (a ramp), so flip averaging changes the maps."""

    def __init__(self) -> None:
        self.calls = []

    def maps(self, a: np.ndarray) -> np.ndarray:
        self.calls.append(a.shape)
        fg = (a > 0.5).astype(np.float32)
        ramp = np.linspace(0, 0.2, a.shape[-1], dtype=np.float32)[None, :]
        return np.stack([np.clip(fg * 0.9 + ramp, 0, 1), np.zeros_like(fg), fg])


def test_flip_averaging_and_resampling_at_inference():
    from vexel.runtime.model_store import OnnxInstances

    img = np.zeros((96, 128), np.float32)
    img[20:40, 20:40] = img[60:80, 70:100] = 1.0
    card = SimpleNamespace(output={"heads": ["particles"], "min_area_px": [12]}, input={"pixel_size": 8e-9})
    m = OnnxInstances(card)
    m._net = _Net()
    plain = m.predict(img, tta=False)
    avg = m.predict(img, tta=True)
    assert len(m._net.calls) == 5 and not np.allclose(plain[0], avg[0])  # 1 + 4 flips
    assert np.allclose(avg[0][:, :20], avg[0][:, -20:][:, ::-1], atol=1e-5)  # the ramp is averaged out: symmetric left to right
    lab = m.instances(img, 0, tta=False, pixel_size=4e-9)  # an image at 4 nm/px goes to the model at half size
    assert m._net.calls[-1] == (48, 64) and lab.shape == img.shape and len(np.unique(lab)) - 1 == 2
    same = m.instances(img, 0, tta=False, pixel_size=8.2e-9)  # within 5 %: not resampled
    assert m._net.calls[-1] == (96, 128) and same.shape == img.shape


def test_resample_warp_and_per_image_levels():
    torch = pytest.importorskip("torch")
    from vexel.train.roi_finetune import RoiSample, _normalise_rois, _warp, resample_rois

    it = _item(1)
    r = RoiSample("a", (0, 0, 64, 64), it["image"], it["labels"], weights=np.ones((64, 64), np.float32), pixel_size=2e-9, group="A")
    got, notes = resample_rois([r, RoiSample("b", (0, 0, 64, 64), it["image"], it["labels"])], 4e-9)
    assert got[0].image.shape == (32, 32) and got[0].labels.shape == (32, 32) and got[0].weights.shape == (32, 32)
    assert set(np.unique(got[0].labels)) == set(np.unique(it["labels"])) and got[1] is not None and len(notes) == 2
    bright = RoiSample("c", (0, 0, 64, 64), it["image"] * 10 + 100, it["labels"], group="B")
    n = _normalise_rois([r, bright], False, None)
    assert abs(float(np.percentile(n[0].image, 99.5)) - float(np.percentile(n[1].image, 99.5))) < 0.05  # each image its own levels
    torch.manual_seed(0)
    x = torch.rand(2, 1, 32, 32)
    y = torch.tensor(np.stack([it["labels"][:32, :32]] * 2)[:, None].astype(np.float32))
    xw, yw = _warp(x, y, scale_aug=0.2, elastic=3.0)
    assert xw.shape == x.shape and yw.shape == y.shape
    assert set(np.unique(yw.numpy())) <= set(np.unique(y.numpy()))  # labels are moved, never blended
