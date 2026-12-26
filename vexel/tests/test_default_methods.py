"""The ready-made SEM methods, as the window runs them (preset fitted to the image), measure the
samples they are for: the failures the audit found (docs/audit_default_methods.md) stay fixed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_sem_methods as A  # noqa: E402

from vexel.packs.sem import metrology as M  # noqa: E402
from vexel.packs.sem.adapt import adapt  # noqa: E402
from vexel.packs.sem.analysis import PRESETS  # noqa: E402
from vexel.synthetic import sem as S  # noqa: E402


@pytest.mark.parametrize("level", ["clean", "degraded"])
@pytest.mark.parametrize("key", ["pores", "fibres", "traces", "layers", "layers_curved", "profile", "particles_rim", "nested", "tip"])
def test_method_measures_its_sample(key, level):
    r = A.measure(key, 2, level)
    assert r["error"] is None and r["ok"], r


def test_lines_with_bright_edges_are_not_counted_edge_by_edge():
    """Secondary electron images of lines: two bright edge peaks per line."""
    img, tr = S.rough_lines(rows=300, cols=500, seed=1, edge_peaks=True)
    plain, _ = S.rough_lines(rows=300, cols=500, seed=1)
    assert M.bright_edges(img) and not M.bright_edges(plain) and not M.bright_edges(1 - plain)
    assert adapt(PRESETS["lines"], img).preset.params["method"] == "peak" and "method" not in adapt(PRESETS["lines"], plain).preset.params
    assert adapt(PRESETS["lines"], img.T).preset.params["method"] == "peak"  # horizontal lines too
    r = A.measure("lines", 1, "clean")  # the peaks sit just inside the line: 6 % narrow, not 69 %
    assert r["off"]["lines"][0] == 0 and abs(r["off"]["cd_mean"][0]) < 0.08 and abs(r["off"]["pitch"][0]) < 0.01
    from vexel.packs.sem.analysis import AnalysisSpec, run
    from types import SimpleNamespace

    an = run(AnalysisSpec(id=1, recipe="lines", params={"method": "peak"}), img, SimpleNamespace(sx=1e-9, sy=1e-9, pixel_size=1e-9))
    assert any("峰值之间" in w for w in an.extra["notes"]) and not any("峰值之间" in w for w in an.warnings)  # the peaks' own bias is said
    assert any("亮边峰值" in w for w in M.lines_spaces(img).warnings)  # the threshold definition chosen by hand: said
    assert not any("亮边峰值" in w for w in M.lines_spaces(img, method="peak").warnings + M.lines_spaces(plain).warnings)


def test_stripes_are_not_reported_as_layers():
    img, tr = S.layer_stack(seed=2)
    r = M.layers(S.add_stripes(img, 0.05, seed=2))
    assert len(r["layers"]) == 3 and any("很弱的界面" in w for w in r["warnings"])
    assert np.allclose([ly["thickness"] for ly in r["layers"]], tr["thicknesses"], atol=1.0)
    assert not M.layers(img)["warnings"]


def test_sphere_settings_are_left_alone_and_the_size_is_found():
    img, truth = A.spheres(1)
    pr = adapt(PRESETS["particles_spheres"], A.degrade(img, 1, 1.0)).preset
    assert pr.params == PRESETS["particles_spheres"].params
    for seed in (3, 6):
        assert A.measure("particles_spheres", seed, "degraded")["ok"], seed


def test_nucleus_outline_is_not_drawn_too_large():
    r = A.measure("nested_cell", 1, "clean")
    assert abs(r["off"]["ratio_mean"][0]) < 0.05
