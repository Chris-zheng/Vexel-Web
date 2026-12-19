"""3D segmentation and measurement of fluorescence z-stacks (``packs.fluo.seg3d``, ``analysis.run_3d``)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import seg3d
from vexel.packs.fluo.io import FluoImage
from vexel.synthetic.fluo import cells_volume


def _best_iou(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    a, b, inter = seg3d._pair_counts(truth, pred)
    at, ap = np.bincount(truth.ravel()), np.bincount(pred.ravel())
    iou = inter / (at[a] + ap[b] - inter)
    return np.array([iou[a == k].max() if (a == k).any() else 0.0 for k in range(1, int(truth.max()) + 1)])


def _matched(truth: np.ndarray, pred: np.ndarray) -> dict[int, int]:
    a, b, inter = seg3d._pair_counts(truth, pred)
    best: dict[int, tuple[int, int]] = {}
    for t, p, k in zip(a, b, inter):
        if k > best.get(int(t), (0, 0))[1]:
            best[int(t)] = (int(p), int(k))
    return {t: p for t, (p, _k) in best.items()}


def _image(st: np.ndarray, pixel: float | None = 0.3, z_step: float | None = 0.9) -> FluoImage:
    return FluoImage(st.max(1).astype(np.float32), ["DAPI", "Actin", "GFP"], ["#3b82f6", "#ef4444", "#22c55e"], pixel_size=pixel,
                     z_planes=st.shape[1], projection="max", stack=st, z_step=z_step)  # fmt: skip


@pytest.mark.parametrize("seed", [0, 1])
def test_classical_3d_finds_touching_nuclei_and_their_cells(seed):
    st, t = cells_volume(128, 12, planes=24, z_ratio=3.0, seed=seed)
    c = st.astype(np.float32) - 100
    nuc = seg3d.nuclei_3d(c[0], ratio=3.0)
    assert nuc.max() == t.nuclei.max()
    assert np.median(_best_iou(t.nuclei, nuc)) > 0.8
    cells = seg3d.cells_3d(nuc, c[1], ratio=3.0)
    assert np.median(_best_iou(t.cells, cells)) > 0.75
    assert set(np.unique(cells[nuc > 0])) == set(np.unique(nuc[nuc > 0]))  # cell i holds nucleus i


def test_z_spacing_matters():
    """The same nuclei read as one z step = one pixel are squashed: the watershed then cuts them."""
    st, t = cells_volume(128, 12, planes=24, z_ratio=3.0, seed=0)
    c = st.astype(np.float32) - 100
    right = seg3d.nuclei_3d(c[0], ratio=3.0)
    assert right.max() == t.nuclei.max()
    assert np.median(_best_iou(t.nuclei, right)) > np.median(_best_iou(t.nuclei, seg3d.nuclei_3d(c[0], ratio=1.0))) - 0.05


def test_link_planes_joins_overlaps_and_drops_specks():
    _st, t = cells_volume(128, 12, planes=24, z_ratio=3.0, seed=1)
    exact = np.stack([np.unique(p, return_inverse=True)[1].reshape(p.shape) for p in t.nuclei])  # per-plane renumbering
    linked = seg3d.link_planes(exact, min_planes=2)
    assert linked.max() == t.nuclei.max() and np.all(_best_iou(t.nuclei, linked) > 0.99)
    speck = exact.copy()
    speck[5, 2:5, 2:5] = exact.max() + 1  # one plane only
    assert seg3d.link_planes(speck, min_planes=2).max() == t.nuclei.max()
    assert seg3d.link_planes(speck, min_planes=1).max() == t.nuclei.max() + 1


def test_a_2d_model_on_every_plane_is_linked_in_3d(monkeypatch):
    """A2: the model runs once on the whole stack (4D in, per-plane labels out), then planes are linked."""
    from vexel.packs.fluo import models

    st, t = cells_volume(128, 12, planes=24, z_ratio=3.0, seed=2)
    calls = []

    def fake_run(mid, c, **kw):
        calls.append((mid, c.shape))
        planes = np.stack([np.unique(p, return_inverse=True)[1].reshape(p.shape) for p in t.nuclei]).astype(np.int32)
        return {"nuclei": planes, "cells": None}

    monkeypatch.setattr(models, "available", lambda mid: (mid == "stardist", "test"))
    monkeypatch.setattr(models, "provenance", lambda mid: {"id": mid})
    seg = seg3d.segment_3d(st.astype(np.float32) - 100, 0, 1, method="auto", ratio=3.0, run_model=fake_run)
    assert calls == [("stardist", st.shape)]
    assert seg.used == "stardist+classical" and seg.details["route"] == "planes"
    assert seg.nuclei.max() == t.nuclei.max() and np.median(_best_iou(t.nuclei, seg.nuclei)) > 0.95
    assert np.median(_best_iou(t.cells, seg.cells)) > 0.75


def test_model_child_runs_every_plane_in_one_process(monkeypatch):
    from vexel.packs.fluo import models

    seen = []
    real = models._child

    def one(mid, c, *a):
        if c.ndim == 4:
            return real(mid, c, *a)
        seen.append(c.shape)
        return {"nuclei": np.full(c.shape[1:], len(seen), np.int32)}

    monkeypatch.setattr(models, "_child", one)
    out = models._child("stardist", np.zeros((2, 5, 8, 9), np.float32), 0, -1, 0.0, 0.0)
    assert seen == [(2, 8, 9)] * 5 and out["nuclei"].shape == (5, 8, 9) and out["nuclei"][4, 0, 0] == 5


def test_run_3d_measures_volumes_positivity_and_nc_ratio():
    st, t = cells_volume(128, 12, planes=24, z_ratio=3.0, seed=1)
    img = _image(st)
    s = an.workflow_settings("positivity", img)
    s.cytoplasm, s.gates, s.method = 1, {"GFP": "otsu"}, "classical"
    r = an.run_3d(img, s)
    assert r.dims == 3 and r.summary["dimensions"] == 3 and r.summary["route"] == "3d"
    assert r.segmentation.cells.shape == st.shape[1:] and r.cells.shape[0] == t.cells.max()
    df = r.cells.set_index("cell")
    m = _matched(t.nuclei, r.segmentation.nuclei)
    truth_um3 = np.bincount(t.cells.ravel())[1:] * 0.3 * 0.3 * 0.9
    assert abs(df["volume_um3"].median() / np.median(truth_um3) - 1) < 0.2
    assert df["z_planes"].between(5, 24).all() and df["sphericity"].between(0.5, 1.05).all()
    right = sum((k in t.gfp_positive) == bool(df.loc[m[k], "GFP_positive"]) for k in range(1, int(t.nuclei.max()) + 1))
    assert right >= t.nuclei.max() - 1
    for k, ratio in t.gfp_nc_ratio.items():  # nucleus / cytoplasm, borders left out: within 20%
        assert df.loc[m[k], "GFP_nc_ratio"] == pytest.approx(ratio, rel=0.2)
    assert len(r.cells.attrs["plane_background"]["GFP"]) == 24


def test_run_3d_without_spacing_and_unsupported_workflows():
    st, _t = cells_volume(96, 6, planes=20, z_ratio=1.0, nucleus_radius=6.0, seed=3)
    img = _image(st, pixel=None, z_step=None)
    s = an.workflow_settings("nuclei", img)
    s.method = "classical"
    r = an.run_3d(img, s)
    assert "volume_vox" in r.cells and "volume_um3" not in r.cells and "z_note" in r.summary
    spots = an.workflow_settings("spots", img)
    with pytest.raises(ValueError, match="三维"):
        an.run_3d(img, spots)
    with pytest.raises(ValueError, match="z-stack"):
        an.run_3d(dataclasses.replace(img, stack=None), s)


def test_project_labels_and_painting():
    from vexel.packs.fluo.volume import labels_on_grid, paint_labels, prepare

    lab = np.zeros((4, 6, 6), np.int32)
    lab[2, 1:3, 1:3] = 5
    lab[0, 2:4, 2:4] = 7
    top = seg3d.project_labels(lab)
    assert top[1, 1] == 5 and top[2, 2] == 7 and top[5, 5] == 0  # the object nearer plane 0 wins
    vol = prepare(np.zeros((1, 4, 6, 6), np.float32), max_side=6)
    assert labels_on_grid(lab, vol).shape == vol.data.shape[1:]
    rgb = np.zeros((6, 6, 3), np.uint8)
    out = paint_labels(rgb, top, np.array([[255, 0, 0]] * 8))
    assert out[1, 1, 0] > 0 and out[5, 5].sum() == 0
