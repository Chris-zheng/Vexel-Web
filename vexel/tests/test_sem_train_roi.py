"""Training regions (ROIs): every particle inside outlined, held-back testing, the completeness
check, and scoring against outlined truth."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from vexel.packs.sem import annotate
from vexel.packs.sem.measure import MeasurementSet


def _discs(seed: int = 0, shape: tuple[int, int] = (300, 420), n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Separate bright discs on a dark background with noise; (image, truth labels)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    truth = np.zeros(shape, np.int32)
    centres: list[tuple[float, float, float]] = []
    while len(centres) < n:
        r = rng.uniform(6, 11)
        cx, cy = rng.uniform(r + 2, w - r - 2), rng.uniform(r + 2, h - r - 2)
        if all(math.hypot(cx - x, cy - y) > r + q + 3 for x, y, q in centres):
            centres.append((cx, cy, r))
            truth[np.hypot(xx - cx, yy - cy) < r] = len(centres)
    img = np.where(truth > 0, 180.0, 60.0)
    img = ndi.gaussian_filter(img, 0.8) + rng.normal(0, 6, shape)
    return img.astype(np.float32), truth


def _record(img: np.ndarray) -> MeasurementSet:
    return MeasurementSet(image={"file": "a.tif", "sha256": "0", "shape": list(img.shape)})


def _roi(ms: MeasurementSet, box: list[float]) -> object:
    spec = ms.add_analysis("particles", box, min_diameter=6.0)
    spec.purpose = "train"
    return spec


def test_scoring_matches_objects_by_overlap():
    _img, truth = _discs()
    s = annotate.evaluate(truth, truth)
    assert s["f1"] == 1 and s["mean_iou"] == 1 and s["diameter_error"] == 0
    half = truth.copy()
    half[np.isin(half, np.arange(1, 21))] = 0  # half the objects missed
    s = annotate.evaluate(half, truth)
    assert s["precision"] == 1 and abs(s["recall"] - 0.5) < 0.03
    grown = ndi.grey_dilation(truth, size=5)  # every object two pixels too wide
    s = annotate.evaluate(grown, truth)
    assert s["f1"] == 1 and 0.1 < s["diameter_error"] < 0.6


def test_training_regions_split_and_hold_back():
    img, truth = _discs()
    ms = _record(img)
    boxes = [[0, 0, 140, 150], [140, 0, 280, 150], [280, 150, 420, 300]]
    rois = [_roi(ms, b) for b in boxes]
    train, test, notes = annotate.split_samples(ms, img)
    assert not train and not test  # nothing confirmed complete yet
    for r in rois:
        r.checked = True
    train, test, notes = annotate.split_samples(ms, img)
    assert len(train) == 2 and len(test) == 1 and "held back" in notes[0]  # three regions: one kept for testing
    rois[2].checked = False
    train, test, _ = annotate.split_samples(ms, img)
    assert len(train) == 2 and len(test) == 2  # two regions: the right quarter of each held back
    assert test[0].image.shape[1] == 140 - round(140 * 0.75)
    # the pre-filled particles of a clean image are the truth inside the region
    labels, (X0, Y0, X1, Y1) = annotate.particle_labels(rois[0], img)
    s = annotate.evaluate(labels, ndi.label(truth[Y0:Y1, X0:X1] > 0)[0])
    assert s["f1"] > 0.9


def test_missing_candidates_find_a_particle_nobody_outlined():
    img, truth = _discs(seed=1)
    ms = _record(img)
    roi = _roi(ms, [0, 0, 210, 300])
    assert annotate.missing_candidates(roi, img) == []  # pre-filled: complete
    # erase one particle from the region's outlines: the check points at it
    k = int(truth[:, :200].max())
    yy, xx = np.nonzero(truth == k)
    cx, cy = float(xx.mean()), float(yy.mean())
    if cx < 200:
        r = 13
        roi.edits.append({"kind": "erase", "polygon": [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]})
        found = annotate.missing_candidates(roi, img)
        assert any(math.hypot(x - cx, y - cy) < 6 for x, y in found), (found, cx, cy)
