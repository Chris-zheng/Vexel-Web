"""SEM particle annotation (0.8 plan, after step C): corrections to an automatic particle
measurement, their export as training data, and click-to-outline with Segment Anything (here a
stand-in ONNX pair with SAM's inputs and outputs: Meta's weights are not in the repository)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vexel.packs.sem.corrections import ParticleEdit, apply


def _two_touching() -> np.ndarray:
    lab = np.zeros((60, 80), np.int32)
    yy, xx = np.mgrid[0:60, 0:80]
    lab[(yy - 30) ** 2 + (xx - 25) ** 2 < 12**2] = 1
    lab[(yy - 30) ** 2 + (xx - 47) ** 2 < 12**2] = 1  # found as one particle
    lab[(yy - 10) ** 2 + (xx - 70) ** 2 < 4**2] = 2  # dust
    return lab


def test_corrections_split_delete_merge_add_erase():
    lab = _two_touching()
    out, st = apply(lab, [{"kind": "split", "line": [(36, 10), (36, 50)]}])
    assert st == ["applied"] and out.max() == 3
    assert out[30, 25] != out[30, 47] and out[30, 25] and out[30, 47]
    assert (out > 0).sum() == (lab > 0).sum()  # the line's pixels went back to the pieces
    out, st = apply(out, [{"kind": "delete", "at": (70, 10)}, {"kind": "delete", "at": (2, 2)}])
    assert st == ["applied", "no particle at the point"] and out.max() == 2
    out, _ = apply(out, [{"kind": "merge", "points": [(25, 30), (47, 30)]}])
    assert out.max() == 1
    out, _ = apply(out, [{"kind": "add", "polygon": [(60, 40), (75, 40), (75, 55), (60, 55)]}])
    assert out.max() == 2 and out[47, 67] == 2
    out, _ = apply(out, [{"kind": "erase", "polygon": [(0, 0), (80, 0), (80, 30), (0, 30)]}])
    assert not out[:30].any()
    with pytest.raises(ValueError):
        ParticleEdit(kind="split", line=[(1, 1)])


def test_corrections_use_image_coordinates_in_a_region():
    lab = _two_touching()
    out, st = apply(lab, [{"kind": "delete", "at": (70 + 100, 10 + 50)}], offset=(100, 50))
    assert st == ["applied"] and out.max() == 1


def test_particle_measurement_applies_its_corrections():
    from vexel.packs.sem.analysis import RECIPES, AnalysisSpec
    from vexel.synthetic.particles import sample

    img, _, _ = sample(256, seed=8, layout="isolated")
    rec = RECIPES["particles"]
    p = rec.resolve({})
    base = rec.run(img, None, 0, 0, 1, 1, p, AnalysisSpec(id=1, recipe="particles"))
    n = dict((k, v) for k, _, v, _ in base.summary)["particles"]
    x, y = base.objects.iloc[0][["x", "y"]]
    from vexel.packs.sem.objects import particles

    by, bx = np.argwhere(particles(img)["labels"] == 0)[len(img) * 3]  # a background pixel
    fixed = rec.run(img, None, 0, 0, 1, 1, p, AnalysisSpec(id=1, recipe="particles", edits=[{"kind": "delete", "at": (x, y)},
                                                                                               {"kind": "delete", "at": (float(bx), float(by))}]))  # fmt: skip
    assert dict((k, v) for k, _, v, _ in fixed.summary)["particles"] == n - 1
    assert fixed.extra["edit_status"] == ["applied", "no particle at the point"] and "2 处人工修正" in fixed.warnings[0]


def test_corrected_measurements_become_a_training_bundle(tmp_path):
    from vexel.packs.sem.analysis import AnalysisSpec
    from vexel.packs.sem.annotate import annotated, particle_labels
    from vexel.synthetic.particles import sample
    from vexel.train.bundle import Bundle, Sample, read, write

    img, _, _ = sample(200, seed=3, layout="touching")

    class Record:
        analyses = [AnalysisSpec(id=1, recipe="particles"), AnalysisSpec(id=2, recipe="particles", region=[20, 30, 150, 170], checked=True),
                    AnalysisSpec(id=3, recipe="holes", edits=[{"kind": "delete", "at": (1, 1)}])]  # fmt: skip

    assert [a.id for a in annotated(Record)] == [2]
    labels, (x0, y0, x1, y1) = particle_labels(Record.analyses[1], img)
    assert labels.shape == (y1 - y0, x1 - x0) == (140, 130) and labels.max() > 3
    sha = write(tmp_path / "p.zip", Bundle("sem_particles", ["particles"], "own", False, [Sample(img[y0:y1, x0:x1], {"particles": labels})]))
    assert read(tmp_path / "p.zip", sha, "sem_particles").samples[0].labels["particles"].max() == labels.max()


def test_square_crop_follows_the_view_and_keeps_the_click_inside():
    from vexel.runtime.prompt import MIN_CROP, square_crop

    assert square_crop((100, 100, 300, 200), (1000, 1000), (200, 150)) == (100, 50, 300, 250)
    x0, y0, x1, y1 = square_crop((0, 0, 40, 40), (1000, 1000), (20, 20))
    assert x1 - x0 == MIN_CROP and (x0, y0) == (0, 0)  # never below the minimum, kept on the image
    x0, y0, x1, y1 = square_crop((0, 0, 400, 400), (1000, 1000), (395, 200))
    assert x0 + 100 <= 395 <= x1 - 100  # a click at the view's edge is moved inside the crop
    assert square_crop((0, 0, 5000, 3000), (500, 800), (10, 10))[2] - square_crop((0, 0, 5000, 3000), (500, 800), (10, 10))[0] == 800


def test_prompt_result_keeps_what_was_clicked():
    from vexel.runtime.prompt import PromptResult

    logits = np.full((3, 40, 40), -5.0, np.float32)
    logits[:, 5:15, 5:15] = 3.0
    logits[:, 25:35, 25:35] = 3.0  # a second blob nobody clicked
    logits[2, 5:15, 5:15] = 0.5
    r = PromptResult((10, 20, 50, 60), logits, np.array([0.2, 0.9, 0.1]), [(20.0, 30.0)], [1])
    m = r.mask((100, 100))
    assert r.best == 1 and m.sum() == 100 and m[30, 20] and not m[50, 40]
    assert r.mask((100, 100), threshold=1.0, index=2).sum() == 0 and r.mask((100, 100), threshold=0.0, index=2).sum() == 100


@pytest.fixture(scope="module")
def fake_sam(tmp_path_factory):
    """ONNX encoder and decoder with SAM 2.1's names and shapes: the decoder's masks are discs
    of radius 40 (in the 1024 frame) around the first positive point."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from torch import nn

    out = tmp_path_factory.mktemp("sam")

    class Enc(nn.Module):
        def forward(self, x):  # noqa: ANN001, ANN202
            m = x.mean()
            return (torch.zeros(1, 256, 64, 64) + m, torch.zeros(1, 32, 256, 256) + m, torch.zeros(1, 64, 128, 128) + m)

    class Dec(nn.Module):
        def forward(self, e, h0, h1, pts, lab):  # noqa: ANN001, ANN202
            yy, xx = torch.meshgrid(torch.arange(256.0), torch.arange(256.0), indexing="ij")
            p = pts[0, 0] / 4  # 1024 -> 256
            d = torch.sqrt((xx + 0.5 - p[0]) ** 2 + (yy + 0.5 - p[1]) ** 2)
            m = (10.0 - d) + 0 * e.mean() + 0 * h0.mean() + 0 * h1.mean() + 0 * lab.sum()
            return torch.stack([m, m - 3, m + 3])[None], torch.tensor([[0.5, 0.9, 0.3]])

    x = torch.zeros(1, 3, 1024, 1024)
    torch.onnx.export(Enc(), (x,), str(out / "encoder.onnx"), input_names=["image"], output_names=["image_embed", "high_res_0", "high_res_1"],
                      dynamo=False, opset_version=17)  # fmt: skip
    feats = Enc()(x)
    torch.onnx.export(Dec(), (*feats, torch.zeros(1, 1, 2), torch.ones(1, 1, dtype=torch.int32)), str(out / "decoder.onnx"),
                      input_names=["image_embed", "high_res_0", "high_res_1", "point_coords", "point_labels"], output_names=["masks", "iou"],
                      dynamic_axes={"point_coords": {1: "n"}, "point_labels": {1: "n"}}, dynamo=False, opset_version=17)  # fmt: skip
    from vexel.runtime.model_store import sha256, write_prompt_acceptance

    card = {"id": "sam-fake", "version": "1", "task": "segment.prompt", "framework": "onnx", "license": "test", "file": "encoder.onnx",
            "sha256": sha256(out / "encoder.onnx"), "training_data": [{"name": "none", "license": "test"}],
            "output": {"files": {"decoder": {"file": "decoder.onnx", "sha256": sha256(out / "decoder.onnx")}}}}  # fmt: skip
    (out / "card.json").write_text(json.dumps(card))
    write_prompt_acceptance(out)
    return out


def test_sam_maps_clicks_through_the_crop(fake_sam):
    from vexel.runtime.prompt import SamOnnx

    sam = SamOnnx(fake_sam / "encoder.onnx", fake_sam / "decoder.onnx")
    img = np.random.default_rng(0).random((300, 400)).astype(np.float32)
    r = sam.predict(img, [(250.0, 120.0)], [1], crop=(150, 50, 350, 250))  # 200 px crop: radius 40/1024*200 = 7.8 px
    m = r.mask(img.shape, index=0)
    ys, xs = np.nonzero(m)
    assert abs(xs.mean() - 250) < 1 and abs(ys.mean() - 120) < 1 and 150 < m.sum() < 230
    assert r.mask(img.shape, threshold=-4, index=0).sum() > m.sum() > r.mask(img.shape, index=1).sum()  # lower threshold or candidate: larger
    assert sam.embed(img, (150, 50, 350, 250)) is sam.embed(img, (150, 50, 350, 250))  # encoded once per crop


def test_sam_import_checks_and_lists(fake_sam, tmp_path, monkeypatch):
    import shutil

    from vexel import plugins
    from vexel.runtime import model_store as store
    from vexel.runtime import prompt

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    saved = dict(plugins._MODELS)
    try:
        bad = tmp_path / "bad"
        shutil.copytree(fake_sam, bad)
        (bad / "decoder.onnx").write_bytes((bad / "decoder.onnx").read_bytes() + b"x")
        with pytest.raises(store.ImportError_, match="decoder.onnx"):
            store.import_model(bad)
        r = store.import_model(fake_sam)
        assert r.card.ref == "sam-fake@1" and [c.ref for c, _ in store.prompt_models()] == ["sam-fake@1"] and not store.installed()
        sam = prompt.load()
        assert sam is not None and sam.ref == "sam-fake@1"
        store.remove("sam-fake@1")
        assert prompt.load() is None
    finally:
        plugins._MODELS.clear()
        plugins._MODELS.update(saved)
