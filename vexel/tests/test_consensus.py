"""Consensus selection (docs/plan_segmentation_quality.md S1): the ranking itself, and the SEM
particle methods as candidates."""

from __future__ import annotations

import numpy as np
import pytest


def _discs(centres, r=6, shape=(96, 96)):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    lab = np.zeros(shape, np.int32)
    for i, (y, x) in enumerate(centres, 1):
        lab[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = i
    return lab


GRID = [(y, x) for y in (16, 40, 64, 84) for x in (16, 40, 64, 84)]


def test_the_result_the_others_agree_with_comes_first():
    from vexel.core.consensus import best, rank

    truth = _discs(GRID)
    res = {
        "half": _discs(GRID[:8]),  # misses half
        "good": truth,
        "shifted": _discs([(y + 9, x + 9) for y, x in GRID]),  # all wrong
        "most": _discs(GRID[:14]),
        "none": np.zeros_like(truth),
    }
    r = rank(res)
    assert r[0].key in ("good", "most") and best(res) == r[0].key
    assert r[-1].key == "none" and r[-1].score == -1
    assert [x.key for x in r].index("shifted") > [x.key for x in r].index("half")


def test_two_methods_finding_the_same_objects_is_the_evidence():
    """Two methods agree on the right objects, two others each find a little noise in the same
    place: the agreeing pair wins (joining near-identical results first lost this case)."""
    from vexel.core.consensus import rank

    truth = _discs(GRID)
    noise = _discs([(48, 48)])
    res = {"noise_a": noise, "noise_b": _discs([(48, 48), (10, 80)]), "right_a": truth, "right_b": truth.copy(), "wrong": _discs([(y + 9, x + 9) for y, x in GRID])}
    r = rank(res)
    assert {r[0].key, r[1].key} == {"right_a", "right_b"}
    assert r[0].same_as == [r[1].key]  # marked as the same result, for showing them as one


def test_all_empty_or_one_candidate():
    from vexel.core.consensus import best, rank

    z = np.zeros((32, 32), np.int32)
    assert best({"a": z, "b": z}) is None
    assert rank({"only": _discs(GRID)})[0].score == 1.0


def test_sem_candidates_are_the_particle_methods_in_both_polarities():
    pytest.importorskip("skimage")
    from vexel.packs.sem.consensus import candidates

    rng = np.random.default_rng(0)
    img = 60 + rng.normal(0, 4, (128, 128)).astype(np.float32)
    img[_discs([(y + 16, x + 16) for y, x in GRID if y < 80 and x < 80], shape=(128, 128)) > 0] += 120  # bright particles
    cs = candidates(img)
    keys = [c.key for c in cs]
    assert len(keys) == len(set(keys)) == 7  # threshold, edge, rim in two polarities; spheres once
    assert keys.index("particles:bright") < keys.index("particles:dark")  # the polarity the appearance points to first
    assert {c.label for c in cs} >= {"颗粒·亮", "颗粒·暗", "叠压晶体·亮", "球形颗粒"}
    assert candidates(img, model="m@1")[-1].params == {"model": "m@1"}


def test_sem_choose_ranks_runs_and_can_be_cancelled():
    pytest.importorskip("skimage")
    from vexel.core.instances import evaluate
    from vexel.packs.sem.consensus import choose

    rng = np.random.default_rng(1)
    truth = _discs([(y + 16, x + 16) for y, x in GRID if y < 80 and x < 80], r=7, shape=(128, 128))
    img = 60 + rng.normal(0, 4, truth.shape).astype(np.float32)
    img[truth > 0] += 120
    seen = []
    cs = choose(img, progress=lambda c: seen.append(c.key))
    assert len(seen) == len(cs) == 7
    assert cs[0].score >= max(c.score for c in cs[1:])
    assert evaluate(cs[0].labels, truth)["f1"] > 0.9  # clean bright discs: the pick finds them
    assert choose(img, cancelled=lambda: True) == []
