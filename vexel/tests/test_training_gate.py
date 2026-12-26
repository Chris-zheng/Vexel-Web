"""Training quality (docs/plan_next_phase.md 2.1b, Q1 and Q2): which particles a person reviewed,
held-back tests without the unreviewed ones, lower training weight for them, and the gate that
decides whether a new model is switched in."""

from __future__ import annotations

import numpy as np
import pytest

from vexel.packs.sem import annotate
from vexel.packs.sem.corrections import apply_full
from vexel.train import gate

from test_sem_train_roi import _discs, _record, _roi


def _two() -> np.ndarray:
    lab = np.zeros((40, 80), np.int32)
    lab[5:15, 5:15] = 1
    lab[5:15, 30:40] = 2
    lab[25:35, 5:15] = 3
    lab[25:35, 50:70] = 4
    return lab


def test_reviewed_follows_what_the_person_did():
    lab = _two()
    a = apply_full(lab, [])
    assert not a.reviewed[1:].any()  # found automatically, nobody touched them
    assert apply_full(lab, [], base_reviewed=True).reviewed[1:].all()  # imported ground truth
    edits = [{"kind": "confirm", "at": (10, 10)},  # particle 1: looked at, right as found
             {"kind": "add", "polygon": [(60, 2), (75, 2), (75, 15), (60, 15)]},  # a new one
             {"kind": "split", "line": [(60, 24), (60, 36)]},  # particle 4 cut in two
             {"kind": "classify", "at": (35, 10), "cls": 1}]  # particle 2 given a class
    a = apply_full(lab, edits)
    def seen(y: int, x: int) -> bool:
        return bool(a.reviewed[a.labels[y, x]])

    assert int(a.labels.max()) == 6  # four found, one added, one split off
    assert [seen(10, 10), seen(10, 35), seen(30, 10), seen(30, 55), seen(30, 65), seen(8, 70)] == [True, True, False, True, True, True]
    # confirming every particle mostly inside a box
    a = apply_full(lab, [{"kind": "confirm", "polygon": [(0, 0), (20, 0), (20, 40), (0, 40)]}])
    assert [bool(a.reviewed[k]) for k in (1, 2, 3, 4)] == [True, False, True, False]
    # trimming part of a particle counts as reviewing it; deleting it leaves nothing to review
    a = apply_full(lab, [{"kind": "erase", "polygon": [(5, 5), (9, 5), (9, 15), (5, 15)]}, {"kind": "delete", "at": (35, 10)}])
    assert int(a.labels.max()) == 3 and a.reviewed[a.labels[10, 12]] and not a.reviewed[a.labels[30, 10]]


def test_scores_leave_out_the_unreviewed_particles():
    truth = _two()
    pred = truth.copy()
    pred[truth == 3] = 0  # particle 3 missed
    pred[truth == 4] = 0
    pred[25:35, 50:57] = 9  # a much smaller outline on particle 4 (IoU 0.35): a false detection where it counts
    base = annotate.evaluate(pred, truth)
    assert base["objects"] == 4 and base["recall"] == 0.5 and abs(base["precision"] - 2 / 3) < 1e-9
    s = annotate.evaluate(pred, truth, ignore=[3, 4], detail=True)
    assert s["objects"] == 2 and s["recall"] == 1 and s["precision"] == 1  # neither missed nor false: nobody checked them
    assert len(s["truth_objects"]) == 2 and len(s["found_objects"]) == 2


def test_weight_map_lowers_unreviewed_particles_only():
    lab = _two()
    rev = np.array([False, True, False, True, True])
    w = annotate.weight_map(lab, rev)
    assert w[10, 35] == annotate.UNREVIEWED_WEIGHT and w[10, 10] == 1 and w[20, 25] == 1
    assert w[4, 35] == annotate.UNREVIEWED_WEIGHT  # the margin around it: its outline is what nobody checked
    assert annotate.weight_map(lab, np.ones(5, bool)) is None


def test_split_samples_marks_a_finetuned_region():
    img, _truth = _discs()
    ms = _record(img)
    boxes = [[0, 0, 140, 150], [140, 0, 280, 150], [280, 150, 420, 300]]
    rois = [_roi(ms, b) for b in boxes]
    for r in rois:
        r.checked = True
    train, test, notes = annotate.split_samples(ms, img)
    n_test = int(test[0].labels["particles"].max())
    assert len(test[0].ignore["particles"]) == n_test  # all found automatically: none of them is ground truth
    assert all("particles" in t.weights for t in train) and any("weight" in n for n in notes)
    # confirming the held-back region makes it a test again
    held = next(r for r in rois if f"A{r.id} " in test[0].note)
    x0, y0, x1, y1 = held.region
    held.edits.append({"kind": "confirm", "polygon": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]})
    _train, test, _ = annotate.split_samples(ms, img)
    assert test[0].ignore["particles"] == []


def _scores(f_model: float, f_classical: float, n: int, f_current: float | None = None) -> dict:
    out = {"model": {"f1": f_model, "objects": n}, "classical": {"f1": f_classical, "objects": n}}
    if f_current is not None:
        out["current"] = {"f1": f_current, "objects": n}
    return out


def _tiles(hits: dict[str, list[tuple[int, int, int]]]) -> dict[str, dict[int, np.ndarray]]:
    return {k: {i: np.array(c) for i, c in enumerate(v)} for k, v in hits.items()}


def test_gate_rules():
    assert gate.decide(_scores(0.9, 0.5, 10))["verdict"] == "unverified"  # too few objects to tell
    assert gate.decide(_scores(0.1, 0.8, 2))["verdict"] == "worse_classical"  # worse is worse, however little was held back
    assert not gate.decide(_scores(0.9, 0.5, 10))["enabled"]
    assert gate.decide(_scores(0.6, 0.7, 100))["verdict"] == "worse_classical"
    assert gate.decide(_scores(0.8, 0.7, 100, f_current=0.85))["verdict"] == "worse_current"
    g = gate.decide(_scores(0.8, 0.8, 100))
    assert g["enabled"] and g["verdict"] == "same"  # a tie is not worse: switched in, said plainly
    # clearly better on every tile: the interval is above 0
    t = _tiles({"model": [(9, 0, 1)] * 20, "classical": [(5, 3, 5)] * 20})
    g = gate.decide(_scores(0.95, 0.6, 200), t, 20)
    assert g["enabled"] and g["verdict"] == "better" and g["ci"]["classical"][0] > 0
    # better on average but only thanks to two tiles: no clear difference
    t = _tiles({"model": [(5, 0, 0)] * 2 + [(4, 1, 1)] * 18, "classical": [(0, 3, 5)] * 2 + [(4, 1, 1)] * 18})
    g = gate.decide(_scores(0.85, 0.8, 100), t, 20)
    assert g["enabled"] and g["verdict"] == "same" and g["ci"]["classical"][0] <= 0 < g["ci"]["classical"][1]
    assert "不建议使用" in gate.describe(gate.decide(_scores(0.6, 0.7, 100))) and "无法验证" in gate.describe(gate.decide(_scores(1, 0, 3)))


def test_bootstrap_is_paired():
    same = _tiles({"model": [(3, 1, 1), (5, 0, 2), (0, 2, 0)], "classical": [(3, 1, 1), (5, 0, 2), (0, 2, 0)]})
    assert gate.bootstrap(same, 3, "model", "classical") == (0.0, 0.0)


def test_weights_travel_through_a_bundle(tmp_path):
    from vexel.train.bundle import Bundle, Sample, crops, read, write
    from vexel.train.run import class_extras

    lab = _two()
    w = annotate.weight_map(lab, np.array([False, True, False, True, True]))
    smp = Sample(np.zeros(lab.shape, np.float32), {"particles": lab}, "x", weights={"particles": w})
    path = tmp_path / "b.zip"
    write(path, Bundle("sem_particles", ["particles"], "own", False, [smp]))
    back = read(path).samples[0]
    assert np.allclose(back.weights["particles"], w, atol=1e-3)
    (_img, _labs, _cms, wms), = crops(read(path), 64, np.random.default_rng(0), 1, with_weights=True)
    assert wms["particles"].shape == (64, 64) and wms["particles"].min() == pytest.approx(annotate.UNREVIEWED_WEIGHT, abs=1e-3)
    ex = class_extras(None, lab.shape, w)
    assert ex[0][10, 35] == annotate.UNREVIEWED_WEIGHT and ex[0][10, 10] == 1 and (ex[1] == -1).all()


def test_droplet_frames_held_back_against_the_runs_own_result(monkeypatch):
    from vexel.engine import review
    from vexel.train.bundle import Bundle, Sample, split_run

    class FakeInspector:
        def __init__(self, run_dir):
            pass

        def view(self, t, edits=True):
            assert edits is False  # the baseline is the run's result before the corrections
            return np.zeros((8, 8), np.float32), np.full((8, 8), t, np.int32), None

    monkeypatch.setattr(review, "FrameInspector", FakeInspector)
    lab = np.ones((8, 8), np.int32)
    samples = [Sample(np.zeros((8, 8), np.float32), {"droplets": lab}, f"frame {t}") for t in (3, 7, 9, 12, 20)]
    b = Bundle("droplet_cells", ["droplets", "cells"], "own", False, samples)
    one, test, before = split_run(Bundle("droplet_cells", ["droplets", "cells"], "own", False, samples[:2]), "run")
    assert not test and len(one.samples) == 2  # too few corrected frames to hold any back
    rest, test, before = split_run(b, "run")
    assert [s.note for s in test] == ["frame 12 (held back)"] and len(rest.samples) == 4  # every fourth, never trained on
    assert int(before[0].max()) == 12 and "frame 12" not in [s.note for s in rest.samples]
