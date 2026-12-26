"""比较方法 in the fluorescence window (docs/plan_segmentation_quality.md S1): every usable method
segments the image, they are ranked by agreement, and a candidate click sets 分割模型 (nothing is
run). StarDist and InstanSeg are left out without a nuclear channel."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

import tifffile  # noqa: E402

from vexel.synthetic.fluo import NAMES, cells_image  # noqa: E402

pytestmark = pytest.mark.gui


def test_methods_needing_a_nucleus_are_left_out_without_one():
    from vexel.packs.fluo.consensus import methods

    yes = lambda _m: (True, "")  # noqa: E731
    assert methods(0, None, available=yes) == ["stardist", "instanseg", "cellsam", "classical"]  # preferred first
    assert methods(0, 1, available=yes) == ["instanseg", "stardist", "cellsam", "classical"]
    assert methods(None, 1, available=yes) == ["cellsam", "classical"]
    assert methods(None, 1, available=lambda _m: (False, "not installed")) == ["classical"]


def test_cells_grown_by_the_same_watershed_are_one_opinion():
    from types import SimpleNamespace as NS

    from vexel.packs.fluo.consensus import Candidate, family

    fam = lambda m, used, cells=True: family(Candidate(m, m, NS(used=used)), cells)  # noqa: E731
    assert fam("classical", "classical") == fam("stardist", "stardist+classical") == "grown"
    assert fam("instanseg", "instanseg+classical nuclei") == "instanseg" and fam("cellsam", "cellsam") == "cellsam"
    assert fam("stardist", "stardist+classical", cells=False) == "stardist"  # nuclei compared: their own


def test_two_opinions_keep_the_preferred_order():
    from vexel.core.consensus import rank

    a = np.zeros((40, 40), np.int32)
    a[2:8, 2:8], a[20:26, 20:26] = 1, 2
    b = a.copy()
    b[30:36, 2:8] = 3
    c = np.zeros_like(a)
    c[10:16, 30:36] = 1
    res = {"instanseg": c, "stardist": b, "classical": a}
    assert [r.key for r in rank(res, families={"stardist": "grown", "classical": "grown"})][0] == "instanseg"  # two families
    assert [r.key for r in rank(res)][0] != "instanseg"  # three independent opinions: agreement decides


def test_choose_ranks_the_methods(monkeypatch):
    from vexel.packs.fluo import models
    from vexel.packs.fluo.consensus import choose
    from vexel.packs.fluo.segment import nuclei_classical

    monkeypatch.setattr(models, "available", lambda _mid: (True, ""))  # installed or not on this computer
    img, _ = cells_image(192, 10, seed=4)

    def fake(mid, c, *, nuclear, cytoplasm, pixel_size=None, diameter=None):
        nuc = nuclei_classical(c[nuclear])
        if mid == "instanseg":
            nuc = np.where(nuc % 2 == 0, 0, nuc)  # misses half
        return {"nuclei": nuc, "cells": None}

    ranked = choose(img.astype(np.float32), 0, None, use=["classical", "stardist", "instanseg"], run_model=fake)  # nuclei: three opinions
    assert [c.method for c in ranked][-1] == "instanseg"
    assert {ranked[0].method, ranked[1].method} == {"classical", "stardist"} and ranked[0].same_as


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import QCoreApplication
    from qtpy.QtWidgets import QApplication

    QCoreApplication.setOrganizationName("VexelTests")
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    from vexel.ui.fluo_window import FluoWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DEEPCELL_ACCESS_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", None)
    img, _ = cells_image(256, 14, seed=2)
    path = tmp_path / "cells.ome.tif"
    tifffile.imwrite(path, img, ome=True, metadata={"axes": "CYX", "Channel": {"Name": NAMES}, "PhysicalSizeX": 0.325, "PhysicalSizeY": 0.325,
                                                    "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"})  # fmt: skip
    monkeypatch.setattr(FluoWindow, "_ask", lambda self, title, text: True)
    w = FluoWindow()
    w.show()
    assert w.open_path(path)
    yield w
    w.close()


def test_compare_shows_candidates_and_a_click_sets_the_method(window, monkeypatch):
    from vexel.packs.fluo import models
    from vexel.packs.fluo.segment import nuclei_classical

    monkeypatch.setattr(models, "available", lambda mid: (mid == "stardist", "" if mid == "stardist" else "not installed"))

    def fake(mid, c, *, nuclear, cytoplasm, pixel_size=None, diameter=None):  # a stand-in StarDist: every other nucleus
        nuc = nuclei_classical(c[nuclear])
        return {"nuclei": np.where(nuc % 2 == 0, 0, nuc), "cells": None}

    monkeypatch.setattr(models, "run", fake)
    w = window
    assert w.compare_methods(wait=True) is None  # no workflow yet
    assert w.choose_workflow("cells")
    assert not w.compare_row.isVisibleTo(w)
    ranked = w.compare_methods(wait=True)
    assert [c.method for c in ranked] == ["classical", "stardist"] or [c.method for c in ranked] == ["stardist", "classical"]
    shown = w.compare_row.shown()
    assert len(shown) == 2 and "推荐" in shown[0].text()
    other = w._cmp_shown[1].method
    w.compare_row.buttons[1].click()
    assert w.method_combo.currentData() == other and w.compare_row.buttons[1].isChecked()
    assert w.result is None  # nothing was run
    w.set_role(0, "none")  # no nucleus any more: the comparison is gone
    assert not w.compare_row.isVisibleTo(w)
