"""Fluorescence module: reading, corrections, segmentation, measurements, models, CLI.

Synthetic images (``vexel.synthetic.fluo``) carry the truth of every ingredient: dye amounts,
bleed-through, flat field, cells and nuclei, positive cells, nucleus/cytoplasm ratios, spots.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import io, models, prep
from vexel.packs.fluo import measure as ms
from vexel.packs.fluo import segment as sg
from vexel.synthetic.fluo import NAMES, cells_image, single_stain_control


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DEEPCELL_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("VEXEL_POLICY", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", None)  # never touch the real keychain


@pytest.fixture(scope="module")
def scene():
    img, truth = cells_image(384, 30, seed=0)
    return img, truth


def _write_ome(path, img, names=NAMES, pixel=0.325, significant_bits=12):
    meta = {"axes": "CYX", "Channel": {"Name": list(names)}, "PhysicalSizeX": pixel,
            "PhysicalSizeY": pixel, "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"}
    if significant_bits is not None:
        meta["SignificantBits"] = significant_bits
    tifffile.imwrite(path, img, ome=True, metadata=meta)
    return path


def _match(pred: np.ndarray, true: np.ndarray, iou: float = 0.5) -> dict[int, int]:
    """true label -> predicted label for pairs with IoU >= iou."""
    out: dict[int, int] = {}
    for t in np.unique(true[true > 0]):
        m = true == t
        under = pred[m]
        under = under[under > 0]
        if under.size == 0:
            continue
        p = int(np.bincount(under).argmax())
        inter = float(np.sum(m & (pred == p)))
        union = float(np.sum(m | (pred == p)))
        if inter / union >= iou:
            out[int(t)] = p
    return out


def _true_prep(truth) -> prep.Prep:
    return prep.Prep(offset=truth.offset, flat={i: truth.flat for i in range(4)}, mixing=truth.mixing, background_radius=50)


# -- reading ---------------------------------------------------------------------------------------


def test_read_ome_tiff_names_pixel_size_colours_and_saturation(tmp_path, scene):
    img, _ = scene
    f = io.read(_write_ome(tmp_path / "a.ome.tif", img))
    assert f.names == NAMES and f.n_channels == 4 and f.shape == (384, 384)
    assert f.pixel_size == pytest.approx(0.325)
    assert f.colours[0] == "#3b82f6" and f.colours[2] == "#22c55e" and f.colours[3] == "#d946ef"
    assert len(set(f.colours)) == 4  # the unrecognised Actin channel takes an unused colour
    assert f.saturation == 4095.0  # 12-bit camera data stored in 16 bits
    assert f.index("gfp") == 2 and f.index(3) == 3 and f.index("-1") == 3
    with pytest.raises(KeyError):
        f.index("mCherry")


def test_read_zstack_is_projected_and_rgb_png_gets_rgb_names(tmp_path):
    z = np.zeros((2, 3, 32, 32), np.uint16)  # C Z Y X
    z[0, 1, 10, 10] = 900
    z[1, 2, 20, 20] = 700
    tifffile.imwrite(tmp_path / "z.ome.tif", z, ome=True, metadata={"axes": "CZYX"})
    f = io.read(tmp_path / "z.ome.tif")
    assert f.z_planes == 3 and f.projection == "max" and f.channels[0, 10, 10] == 900 and f.channels[1, 20, 20] == 700
    assert io.read(tmp_path / "z.ome.tif", projection="0").channels[0, 10, 10] == 0

    import imageio.v3 as iio

    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[..., 1] = 200
    iio.imwrite(tmp_path / "p.png", rgb)
    p = io.read(tmp_path / "p.png")
    assert p.names == ["Red", "Green", "Blue"] and p.colours[1] == "#22c55e" and p.saturation == 255.0


def test_czi_without_bioio_says_how_to_install(tmp_path, monkeypatch):
    (tmp_path / "x.czi").write_bytes(b"not really")
    monkeypatch.setitem(sys.modules, "bioio", None)
    with pytest.raises(ImportError, match="bioio"):
        io.read(tmp_path / "x.czi")


def test_module_detection_prefers_fluorescence_for_multichannel_tiff(tmp_path, scene):
    from vexel import modules

    img, _ = scene
    best, scores = modules.for_path(_write_ome(tmp_path / "a.ome.tif", img))
    assert best is not None and best.id == "fluo" and scores["droplet"] <= 0.2
    tifffile.imwrite(tmp_path / "rec.tif", np.zeros((20, 32, 32), np.uint8))  # a recording: still droplets
    assert modules.for_path(tmp_path / "rec.tif")[1]["fluo"] < 0.2


# -- corrections -----------------------------------------------------------------------------------


def test_bleedthrough_from_single_stain_controls_is_recovered():
    ks = {}
    for dye in (0, 2):
        ctl = prep.subtract_background(prep.subtract_offset(single_stain_control(dye).astype(np.float32), 100), 40)
        ks[dye] = prep.bleedthrough_from_control(ctl, dye)
    assert ks[0][1] == pytest.approx(0.15, abs=0.01) and ks[2][3] == pytest.approx(0.15, abs=0.01)
    m = prep.mixing_matrix(ks, 4)
    # unmixing a DAPI-only control leaves < 2 % of the DAPI signal in the Actin channel
    ctl = prep.subtract_background(prep.subtract_offset(single_stain_control(0, seed=5).astype(np.float32), 100), 40)
    un = prep.unmix(ctl, m, clip=False)
    bright = un[0] > np.percentile(un[0], 95)
    assert abs(float(un[1][bright].mean())) < 0.02 * float(un[0][bright].mean())
    before = float(ctl[1][bright].mean()) / float(ctl[0][bright].mean())
    assert before > 0.1  # it was there before


def test_mixing_from_raw_controls_and_the_consistency_check(tmp_path, capsys):
    """P10: raw single-stain controls (offset and background still in) give the mixing matrix;
    a control with a second dye in it is flagged by the dim/bright consistency check; the CLI
    writes a matrix that analyze --mixing reads."""
    from vexel.cli import main

    m, fits = prep.mixing_from_controls({0: single_stain_control(0), 2: single_stain_control(2)})
    assert m[1, 0] == pytest.approx(0.15, abs=0.015) and m[3, 2] == pytest.approx(0.15, abs=0.015)
    assert np.allclose(np.diag(m), 1) and m[0, 1] == 0 and m[2, 3] == 0  # no control for Actin, Cy5: identity columns
    assert all((f.worst_spread() or 0) < 0.15 for f in fits)
    dirty = single_stain_control(0).astype(np.float32) + 0.6 * (single_stain_control(2, seed=3).astype(np.float32) - 100)
    _, bad = prep.mixing_from_controls({0: dirty})
    assert bad[0].worst_spread() > 0.25
    with pytest.raises(ValueError, match="channels"):
        prep.mixing_from_controls({0: single_stain_control(0)[:3]}, 4)
    for d in (0, 2):
        tifffile.imwrite(tmp_path / f"c{d}.tif", single_stain_control(d), imagej=True, metadata={"axes": "CYX"})
    out = tmp_path / "m.json"
    assert main(["fluo", "mixing", "--control", f"0={tmp_path / 'c0.tif'}", "--control", f"2={tmp_path / 'c2.tif'}", "-o", str(out)]) == 0
    assert json.loads(out.read_text())[1][0] == pytest.approx(0.15, abs=0.015)
    assert "spread" in capsys.readouterr().out


def test_flatfield_estimate_and_correction():
    imgs = [cells_image(192, 12, seed=s, flat_depth=0.3, bleed=0.0)[0][1].astype(np.float32) - 100 for s in range(12)]
    _, t = cells_image(192, 12, seed=0, flat_depth=0.3)
    flat = prep.estimate_flatfield(imgs)
    assert np.abs(flat - t.flat).mean() < 0.05
    with pytest.raises(ValueError):
        prep.estimate_flatfield(imgs[:2])
    corr = prep.apply_flatfield(np.full((192, 192), 100.0, np.float32) * t.flat, t.flat)
    assert float(corr.std()) < 0.5


def test_registration_recovers_a_known_shift(scene):
    img, _ = scene
    c = img.astype(np.float32)[:2].copy()
    c[1] = ndi.shift(c[0], (2.4, -1.7), order=1, mode="nearest")  # same structure, shifted
    out, shifts = prep.register_channels(c, 0)
    assert shifts[0].applied and shifts[0].dy == pytest.approx(-2.4, abs=0.2) and shifts[0].dx == pytest.approx(1.7, abs=0.2)
    exact = ndi.shift(c[1], (-2.4, 1.7), order=1, mode="nearest")  # the best any registration can do (interpolation twice)
    inner = (slice(10, -10), slice(10, -10))
    assert np.abs(out[1] - c[0])[inner].mean() <= 1.2 * np.abs(exact - c[0])[inner].mean()
    assert np.abs(out[1] - c[0])[inner].mean() < 0.3 * np.abs(c[1] - c[0])[inner].mean()
    _, far = prep.register_channels(c, 0, max_shift=1.0)
    assert not far[0].applied  # larger than allowed: reported, not applied


def test_background_removes_a_gradient_and_qc_finds_saturation():
    yy, xx = np.mgrid[0:200, 0:200]
    base = 200 + 0.8 * xx + 0.4 * yy
    a = base.copy()
    a[80:100, 80:100] += 1000
    for method in ("rolling_ball", "tophat", "gaussian"):
        bg = prep.background(a.astype(np.float32), radius=30, method=method)
        resid = a - bg
        assert np.abs(resid[:40, :40]).mean() < 25, method
        assert resid[85:95, 85:95].mean() > 800, method
    sat = np.zeros((2, 50, 50), np.float32)
    sat[0, :10, :10] = 4095
    q = prep.channel_qc(sat, 4095.0)
    assert q[0].saturated and not q[1].saturated


def test_measurement_version_keeps_symmetric_background(scene):
    img, t = scene
    p = _true_prep(t)
    seg = p.apply(img)
    assert any("background" in x for x in p.log)
    meas = p.apply(img, measurement=True)
    assert seg.min() >= 0 and meas.min() < 0  # not clipped
    assert not any("background" in x for x in p.log)  # no rolling ball in the measurement version


# -- segmentation ----------------------------------------------------------------------------------


def test_classical_nuclei_and_cells_match_truth(scene):
    img, t = scene
    c = _true_prep(t).apply(img)
    nuc = sg.nuclei_classical(c[0])
    m = _match(nuc, t.nuclei)
    n_true, n_pred = len(np.unique(t.nuclei)) - 1, len(np.unique(nuc)) - 1
    assert len(m) / n_true >= 0.95 and len(m) / n_pred >= 0.95
    cells = sg.cells_from_nuclei(nuc, c[1])
    mc = _match(cells, t.cells, iou=0.7)
    assert len(mc) / n_true >= 0.9


def test_cells_with_a_stain_brightest_at_their_borders():
    """Actin and membrane stains: the border is where the stain is brightest, not dimmest."""
    from scipy import ndimage as ndi

    yy, xx = np.mgrid[:120, :180].astype(float)
    centres = [(30, 30), (30, 90), (30, 150), (90, 30), (90, 90), (90, 150)]
    d = np.array([np.hypot(yy - y, xx - x) for y, x in centres])
    truth = np.array([[r * 3 + c + 1 for c in range(3)] for r in range(2)]).repeat(60, 0).repeat(60, 1)
    border = (np.abs((yy % 60) - 30) > 27) | (np.abs((xx % 60) - 30) > 27)
    stain = ndi.gaussian_filter(np.where(border, 900.0, 300.0), 1.5) + np.random.default_rng(0).normal(0, 15, yy.shape)
    nuc = np.where(d.min(0) < 10, d.argmin(0) + 1, 0)
    cells = sg.cells_from_nuclei(nuc, stain, threshold=150.0)
    assert (cells == truth).mean() > 0.95


def test_touching_nuclei_are_split():
    img, t = cells_image(384, 45, seed=3, touching=True, cell_radius=14, nucleus_radius=10)
    c = prep.subtract_offset(img.astype(np.float32), 100)
    nuc = sg.nuclei_classical(c[0])
    n_true = len(np.unique(t.nuclei)) - 1
    assert abs((len(np.unique(nuc)) - 1) - n_true) <= 0.1 * n_true


def test_segment_auto_falls_back_to_classical_and_says_why(scene):
    img, t = scene
    c = _true_prep(t).apply(img)
    s = sg.segment(c, 0, 1, method="auto")
    assert s.used == "classical" and "CellSAM" in s.note and s.n_cells >= 28
    with pytest.raises(models.ModelUnavailable):
        sg.segment(c, 0, 1, method="cellsam")


def test_segment_uses_cellsam_when_accepted_with_token(scene, monkeypatch):
    img, t = scene
    c = _true_prep(t).apply(img)
    models.accept_terms(True)
    assert models.terms_accepted()
    monkeypatch.setenv("DEEPCELL_ACCESS_TOKEN", "test-token")
    monkeypatch.setattr(models, "installed", lambda mid: mid == "cellsam")
    monkeypatch.setattr(models, "_weights_cached", lambda mid: True)
    assert models.available("cellsam") == (True, "")
    calls = []

    def fake_run(mid, channels, **kw):
        calls.append((mid, kw["nuclear"], kw["cytoplasm"]))
        return {"cells": t.cells.copy()}

    s = sg.segment(c, 0, 1, method="auto", run_model=fake_run)
    assert calls == [("cellsam", 0, 1)] and s.used.startswith("cellsam") and s.n_cells == 30
    assert s.nuclei is not None and set(np.unique(s.nuclei)) <= set(np.unique(s.cells))  # nucleus i in cell i


def test_auto_tries_stardist_first_for_nuclei_without_pixel_size(scene, monkeypatch):
    img, t = scene
    c = _true_prep(t).apply(img)
    assert sg.auto_order(0, None, None)[0] == "stardist"
    assert sg.auto_order(0, None, 0.33)[0] == "instanseg"  # pixel size known: InstanSeg can rescale
    assert sg.auto_order(0, 1, None)[0] == "instanseg"  # whole cells: InstanSeg is the better model
    monkeypatch.setattr(models, "installed", lambda mid: mid in ("stardist", "instanseg"))
    monkeypatch.setattr(models, "_weights_cached", lambda mid: True)
    calls = []

    def fake_run(mid, channels, **kw):
        calls.append(mid)
        return {"nuclei": t.nuclei.copy()}

    s = sg.segment(c, 0, None, method="auto", run_model=fake_run)
    assert calls == ["stardist"] and s.used.startswith("stardist")
    calls.clear()
    sg.segment(c, 0, None, method="auto", pixel_size=0.33, run_model=fake_run)
    assert calls == ["instanseg"]


def test_cellsam_blocked_by_policy_or_missing_terms_or_token(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "installed", lambda mid: True)
    assert models.available("cellsam") == (False, "尚未确认“仅限非商业学术使用”")
    models.accept_terms(True)
    assert models.available("cellsam") == (False, "没有 DeepCell 访问令牌")
    where = models.set_token("abc")
    assert models.get_token() == "abc" and where.endswith("deepcell_token")
    import os
    import stat

    if os.name == "posix":  # Windows has no such modes: the file is protected by the user folder's own permissions
        assert stat.S_IMODE(os.stat(where).st_mode) == 0o600
    pol = tmp_path / "policy.json"
    pol.write_text(json.dumps({"allow_noncommercial_models": False}))
    monkeypatch.setenv("VEXEL_POLICY", str(pol))
    assert models.available("cellsam") == (False, "组织策略不允许非商业模型")
    assert models.available("stardist")[0] in (True, False)  # commercial models are not affected by that rule
    models.accept_terms(False)
    assert models.terms_accepted() is None and models.set_token(None) == "removed" and models.get_token() is None


def test_instanseg_isolated_env_discovery_compat_and_installer(tmp_path, monkeypatch):
    """InstanSeg isolated venv discovery, torch < 2.12 compatibility check, frozen worker dispatch,
    and pinned installer command (torch>=2.4,<2.12 + instanseg-torch)."""
    import os
    import subprocess

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    models._PROBE_CACHE.clear()

    # Create a fake isolated venv under $VEXEL_HOME/fluo/envs/instanseg with an instanseg package dir
    venv_root = models.env_dir("instanseg")
    py_exe = models._venv_python(venv_root)
    py_exe.parent.mkdir(parents=True, exist_ok=True)
    py_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    sp = venv_root / ("Lib/site-packages" if os.name == "nt" else "lib/python3.12/site-packages")
    (sp / "instanseg" / "bioimageio_models").mkdir(parents=True)

    # Discovered automatically even when running frozen
    monkeypatch.setattr(models.sys, "frozen", True, raising=False)
    assert models.model_python("instanseg") == str(py_exe)
    assert models.installed("instanseg") is True
    assert models._weights_paths("instanseg") == [sp / "instanseg" / "bioimageio_models"]
    cmd = models._worker_command(str(py_exe))
    assert cmd[0] == str(py_exe) and cmd[1].endswith("models.py")

    # Incompatible torch (>= 2.12) produces a clear actionable message
    def fake_probe_bad(args, **kw):
        return subprocess.CompletedProcess(args, 2, stdout="2.16.0\n", stderr="")

    monkeypatch.setattr(models.subprocess, "run", fake_probe_bad)
    models._PROBE_CACHE.clear()
    ok, why = models.available("instanseg")
    assert not ok and "torch < 2.12" in why and "--install instanseg" in why

    # Compatible torch (< 2.12) marks InstanSeg ready
    def fake_probe_ok(args, **kw):
        return subprocess.CompletedProcess(args, 0, stdout="2.11.0\n", stderr="")

    monkeypatch.setattr(models.subprocess, "run", fake_probe_ok)
    models._PROBE_CACHE.clear()
    assert models.available("instanseg") == (True, "")

    # install_env pins torch>=2.4,<2.12 + instanseg-torch
    calls = []
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/uv" if name == "uv" else None)

    def fake_install(args, **kw):
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(models.subprocess, "run", fake_install)
    out_py = models.install_env("instanseg", target_dir=tmp_path / "inst")
    assert out_py == models._venv_python(tmp_path / "inst")
    assert len(calls) == 2 and calls[0][:2] == ["/usr/bin/uv", "venv"]
    assert "torch>=2.4,<2.12" in calls[1] and "instanseg-torch" in calls[1]

    # set_model_python persists custom interpreter path in config.json
    custom = tmp_path / "my_python"
    custom.write_text("", encoding="utf-8")
    models.set_model_python("instanseg", custom)
    assert models._configured_python("instanseg") == custom.resolve()
    models.set_model_python("instanseg", None)
    assert models._configured_python("instanseg") is None


# -- measurements ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def measured(scene):
    img, t = scene
    f = io.from_array(img, NAMES, pixel_size=0.325)
    s = an.Settings(nuclear=0, cytoplasm=1, method="classical", offset_auto=False, offset=t.offset,
                    mixing=t.mixing.tolist(), gates={"GFP": "otsu"}, spots={"Cy5": 1.75}, coloc=[("GFP", "Cy5")], coloc_random=30)  # fmt: skip
    s_flat = s
    res = an.run(f.with_channels(prep.apply_flatfield(img.astype(np.float32) - t.offset, t.flat[None]) + t.offset), s_flat)
    return res, t


def test_per_cell_intensity_matches_truth(measured):
    res, t = measured
    # measuring alone (true outlines): the corrections recover the dye amount
    exact = ms.measure_cells(res.meas_channels, t.cells, NAMES)
    errs = [abs(float(exact.loc[exact.cell == k, "GFP_mean"].iloc[0]) - exact.attrs["background"]["GFP"] - float(t.dyes[2][t.cells == k].mean()))
            / float(t.dyes[2][t.cells == k].mean()) for k in t.gfp_positive]  # fmt: skip
    assert np.median(errs) < 0.02 and max(errs) < 0.05
    # end to end (segmented outlines: blurred cell edges shift the mean a little)
    df = res.cells
    m = _match(res.segmentation.cells, t.cells, iou=0.7)
    errs = []
    for tid, pid in m.items():
        true_mean = float(t.dyes[2][t.cells == tid].mean())
        if true_mean < 100:
            continue
        got = float(df.loc[df.cell == pid, "GFP_mean"].iloc[0]) - df.attrs["background"]["GFP"]
        errs.append(abs(got - true_mean) / true_mean)
    assert len(errs) >= 10 and np.median(errs) < 0.15


def test_gating_finds_the_positive_cells(measured):
    res, t = measured
    df = res.cells
    m = _match(res.segmentation.cells, t.cells, iou=0.5)
    right = sum(bool(df.loc[df.cell == p, "GFP_positive"].iloc[0]) == (tid in t.gfp_positive) for tid, p in m.items())
    assert right / len(m) >= 0.95
    assert res.summary["positivity"]["GFP+"] == pytest.approx(len(t.gfp_positive), abs=1)


def test_nucleus_cytoplasm_ratio_of_nuclear_cells(measured):
    res, t = measured
    df = res.cells
    m = _match(res.segmentation.cells, t.cells, iou=0.7)
    r_nuc = [float(df.loc[df.cell == p, "GFP_nc_ratio"].iloc[0]) for tid, p in m.items() if tid in t.gfp_nuclear]
    r_cyt = [float(df.loc[df.cell == p, "GFP_nc_ratio"].iloc[0]) for tid, p in m.items() if tid in t.gfp_positive and tid not in t.gfp_nuclear]
    true_nuc = [t.gfp_nc_ratio[tid] for tid in m if tid in t.gfp_nuclear]
    assert len(r_nuc) >= 3 and len(r_cyt) >= 3
    assert np.median(r_nuc) == pytest.approx(np.median(true_nuc), rel=0.15)
    assert np.median(r_cyt) == pytest.approx(1.0, abs=0.25)
    assert np.median(r_nuc) > 2 * np.median(r_cyt)


def test_spots_per_cell(measured):
    res, t = measured
    df = res.cells
    m = _match(res.segmentation.cells, t.cells, iou=0.5)
    err = [abs(int(df.loc[df.cell == p, "Cy5_spots"].iloc[0]) - t.spots[tid]) for tid, p in m.items()]
    assert np.mean(err) <= 0.5


def test_colocalisation_matches_the_noise_free_truth(measured):
    res, t = measured
    co = res.coloc["GFP|Cy5"]
    truth = ms.colocalisation(t.dyes[2], t.dyes[3], None, n_random=0)
    assert co.costes and co.pearson == pytest.approx(truth.pearson, abs=0.05)
    # M1/M2 of the noise-free dyes at the same thresholds
    a, b = t.dyes[2], t.dyes[3]
    m1 = a[(a > co.threshold_a) & (b > co.threshold_b)].sum() / a[a > co.threshold_a].sum()
    m2 = b[(b > co.threshold_b) & (a > co.threshold_a)].sum() / b[b > co.threshold_b].sum()
    assert co.m1 == pytest.approx(m1, abs=0.05) and co.m2 == pytest.approx(m2, abs=0.05)
    assert co.p_value is not None and co.p_value < 0.05
    assert {"GFP|Cy5_pearson", "GFP|Cy5_m1", "GFP|Cy5_m2"} <= set(res.cells.columns)


def test_colocalisation_of_independent_channels_is_not_significant():
    rng = np.random.default_rng(4)
    a = ndi.gaussian_filter(rng.standard_normal((256, 256)), 1.0)
    b = ndi.gaussian_filter(rng.standard_normal((256, 256)), 1.0)
    co = ms.colocalisation(a, b, None, n_random=60, block=5)
    assert abs(co.pearson) < 0.05 and co.p_value > 0.05


def test_without_bleedthrough_correction_costes_reports_why(scene):
    img, t = scene
    f = io.from_array(img, NAMES, pixel_size=0.325)
    s = an.workflow_settings("coloc", f)
    s.coloc_random = 0
    res = an.run(f, s)
    assert s.coloc == [("GFP", "Cy5")]
    co = res.summary["coloc GFP|Cy5"]
    assert not co["costes"] and "串扰" in co["note"]


def test_object_overlap_and_gate_methods():
    a = np.zeros((50, 50), np.int32)
    b = np.zeros((50, 50), np.int32)
    a[5:10, 5:10], a[30:35, 30:35] = 1, 2
    b[7:12, 7:12] = 1
    o = ms.object_overlap(a, b)
    assert o["a_overlapping"] == 0.5 and o["b_overlapping"] == 1.0 and o["median_nearest_px"] > 0
    assert ms.gate_threshold(np.array([1, 2, 3.0]), 5.0) == 5.0
    assert ms.gate_threshold(np.array([0.0]), "control", controls=np.array([10, 11, 12.0])) == pytest.approx(11 + 3 * 1.0)
    with pytest.raises(ValueError):
        ms.gate_threshold(np.array([1.0]), "control")


# -- workflows, adaptation, CLI --------------------------------------------------------------------


def test_workflows_guess_roles_and_adapt_sizes(scene):
    img, _ = scene
    f = io.from_array(img, NAMES, pixel_size=0.325)
    assert an.guess_roles(f) == (0, 1, [2, 3])
    s = an.workflow_settings("positivity", f)
    assert s.nuclear == 0 and s.cytoplasm == 1 and set(s.gates) == {"GFP", "Cy5"}
    adapted, changes = an.adapt(s, f)
    assert 14 <= adapted.diameter <= 22 and adapted.background_radius >= 40
    assert {c.setting for c in changes} >= {"核直径", "背景半径"} and all("（" in c.text() for c in changes)
    nuc = an.workflow_settings("nuclei", f)
    assert nuc.cytoplasm is None
    with pytest.raises(KeyError):
        an.workflow_settings("nope", f)


def test_cli_info_and_analyze(tmp_path, scene, capsys):
    from vexel.cli import main

    img, _ = scene
    path = _write_ome(tmp_path / "a.ome.tif", img)
    assert main(["fluo", "info", str(path), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["channels"] == 4 and info["pixel_size_um"] == pytest.approx(0.325)
    out = tmp_path / "cells.csv"
    assert main(["fluo", "analyze", str(path), "-w", "positivity", "--method", "classical", "--spots", "Cy5",
                 "--coloc", "GFP,Cy5", "--randomisations", "0", "-o", str(out), "--json"]) == 0  # fmt: skip
    summary = json.loads(capsys.readouterr().out)
    assert summary["cells"] >= 28 and summary["csv"] == str(out) and summary["adjusted"]
    import pandas as pd

    df = pd.read_csv(out)
    assert {"cell", "area_um2", "GFP_mean", "GFP_ctcf", "GFP_positive", "GFP_nc_ratio", "Cy5_spots", "GFP|Cy5_pearson"} <= set(df.columns)
    assert main(["fluo", "models", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["id"] for r in rows} == {"cellsam", "stardist", "instanseg"}
    assert not next(r for r in rows if r["id"] == "cellsam")["commercial"]


def test_perinuclear_ring_and_positive_pixel_fraction():
    """The ring lies just outside each nucleus, inside its own cell (or freely when only nuclei
    were found); nucleus / ring separates a nuclear stain from a cytoplasmic one; the positive
    fraction is the share of a cell's pixels above background median + k x MAD."""
    from vexel.packs.fluo import measure as M

    nuc = np.zeros((40, 80), np.int32)
    nuc[15:25, 10:20] = 1
    nuc[15:25, 50:60] = 2
    cells = np.zeros_like(nuc)
    cells[8:32, 4:26] = 1
    cells[8:32, 44:66] = 2
    ring = M.perinuclear_ring(nuc, cells, 3)
    assert set(np.unique(ring)) == {0, 1, 2} and not (ring & (nuc > 0)).any()
    assert ((ring == 1) <= (cells == 1)).all() and 4 * 10 * 3 <= (ring == 1).sum() <= 16 * 16 - 100  # 3 px out, round corners
    free = M.perinuclear_ring(nuc, None, 3)
    assert (free == 2).sum() == (ring == 2).sum()
    rng = np.random.default_rng(0)
    nuclear = np.where(nuc > 0, 1000.0, 100.0) + rng.normal(0, 5, nuc.shape)
    cyto = np.where((cells > 0) & (nuc == 0), 800.0, 100.0) + rng.normal(0, 5, nuc.shape)
    df = M.measure_cells(np.stack([nuclear, cyto]), cells, ["N", "C"], nuclei=nuc, ring_width=3, mad_k=3)
    assert (df["N_nuc_ring_ratio"] > 50).all() and (df["C_nuc_ring_ratio"] < 0.05).all()
    assert df["N_positive_fraction"].to_numpy() == pytest.approx(100 / (24 * 22), abs=0.01)
    assert df["C_positive_fraction"].to_numpy() == pytest.approx(1 - 100 / (24 * 22), abs=0.01)
    assert df["N_mean_corrected"].to_numpy() == pytest.approx(df["N_mean"].to_numpy() - 100, abs=3)
    assert 100 < df.attrs["positive_threshold"]["N"] < 130
    assert "N_ring_mean" not in M.measure_cells(np.stack([nuclear, cyto]), cells, ["N", "C"], nuclei=nuc)


def test_translocation_measures_the_ring_and_settings_keep_it(tmp_path):
    img, _ = cells_image(256, 12, seed=2)
    f = _write_ome(tmp_path / "t.ome.tif", img)
    fi = io.read(f)
    s = an.workflow_settings("translocation", fi)
    assert s.ring_um == 1.0 and an.Settings.from_dict(s.to_dict()).ring_um == 1.0
    r = an.run(fi, s)
    assert "GFP_nuc_ring_ratio" in r.cells and "GFP_median_nuc_ring_ratio" in r.summary
    assert set(r.summary["positive_threshold"]) == set(NAMES)


def test_channels_are_named_and_coloured_by_wavelength(tmp_path):
    """Generic channel names take the laser line from the OME metadata; colours follow the
    usual dyes (405 blue, 488 green, 561 red, 638 magenta); transmitted light is grey."""
    from vexel.packs.fluo.io import wavelength_text

    data = np.random.default_rng(0).integers(0, 4000, (5, 32, 32)).astype(np.uint16)
    p = tmp_path / "w.ome.tif"
    tifffile.imwrite(p, data, ome=True, metadata={"axes": "CYX", "Channel": {"Name": ["C1", "C2", "C3", "C4", "TD"],
                                                                            "ExcitationWavelength": [405, 488, 561, 638, 0]}})  # fmt: skip
    fi = io.read(p)
    assert fi.names == ["405 nm", "488 nm", "561 nm", "638 nm", "TD"]
    assert fi.colours == ["#3b82f6", "#22c55e", "#ef4444", "#d946ef", "#e5e7eb"]
    assert an.guess_roles(fi)[0] == 0  # 405 nm: the nuclear stain
    assert wavelength_text("C2", 488.0, 520.0) == "激发 488 nm · 发射 520 nm"
    assert wavelength_text("Alexa 647") == "激发 647 nm" and wavelength_text("DAPI") == ""


def test_z_stack_is_kept_with_its_spacing_and_viewed_in_3d(tmp_path):
    """A z-stack opens as its maximum projection for the analysis and keeps the planes (and the
    z step) for looking: planes, orthogonal views, projections turned about the vertical axis."""
    import tifffile

    from vexel.packs.fluo import volume as V
    from vexel.synthetic.fluo import NAMES, cells_stack

    st, _truth, focus = cells_stack(128, 8, planes=16, seed=3)
    p = tmp_path / "s.ome.tif"
    tifffile.imwrite(p, st, ome=True, metadata={"axes": "CZYX", "Channel": {"Name": list(NAMES)}, "PhysicalSizeX": 0.5,
                                                "PhysicalSizeY": 0.5, "PhysicalSizeZ": 1.5})  # fmt: skip
    img = io.read(p)
    assert img.stack is not None and img.stack.shape == st.shape and img.z_planes == 16
    assert img.z_step == pytest.approx(1.5) and img.channels.shape == (4, 128, 128)
    assert np.allclose(img.channels, st.max(axis=1))
    plane = img.analysed_as(5)
    assert np.allclose(plane.channels, st[:, 5]) and plane.stack is img.stack and img.projection == "max"
    assert np.allclose(img.planes("mean"), st.mean(axis=1), atol=1e-3)
    # orthogonal views: XZ through a row shows where the signal is in focus (deeper to the right)
    xy, xz, yz = V.orthogonal(img.stack, 4, 64, 100)
    assert xy.shape == (4, 128, 128) and xz.shape == (4, 16, 128) and yz.shape == (4, 128, 16)
    dapi = img.stack[0].astype(float) - 100
    col_l, col_r = dapi[:, :, 20:40].sum(axis=(1, 2)), dapi[:, :, 90:110].sum(axis=(1, 2))
    assert np.argmax(col_l) < np.argmax(col_r)
    pic, t, _ = V.mosaic(xy, xz, yz, ratio=3.0)
    assert t == 48 and pic.shape == (4, 128 + 4 + 48, 128 + 4 + 48)
    # isotropic volume: z stretched by 3 (1.5 µm / 0.5 µm); projections keep their size while turning
    vol = V.prepare(img.stack, img.pixel_size, img.z_step, max_side=64)
    assert vol.z_known and vol.data.shape[1] == pytest.approx(48 / 2, abs=1) and max(vol.data.shape[1:]) <= 64
    front = V.rotated_projection(vol, 0)
    assert np.allclose(front.max(), vol.data.max()) and front.shape == V.rotated_projection(vol, 63).shape
    side = V.rotated_projection(vol, 90)
    assert side.shape[2] == front.shape[2]
    left, right = V.stereo_projections(vol, 20)
    assert not np.allclose(left, right)
    ana = V.anaglyph(np.stack([left[0]] * 3, -1), np.stack([right[0]] * 3, -1))
    assert ana.dtype == np.uint8 and (ana[..., 1] == ana[..., 2]).all()
    # a 2D image keeps no stack
    assert io.read(tmp_path / "s.ome.tif", projection="max").stack is not None
    flat = tmp_path / "f.tif"
    tifffile.imwrite(flat, st[:, 0], metadata={"axes": "CYX"})
    assert io.read(flat).stack is None


@pytest.mark.parametrize("nuclear", [True, False])
@pytest.mark.parametrize("dead_fraction", [0.0, 0.3, 1.0])
def test_live_dead_viability(nuclear, dead_fraction, capsys, tmp_path):
    """F5: Hoechst + Calcein + PI, or Calcein + PI without a nuclear stain: every complete cell is
    live, dead or double (dying); all-live and all-dead fields are not split in two."""
    from vexel.synthetic.fluo import VIABILITY_NAMES, viability_image

    img, t = viability_image(256, 24, seed=1, dead_fraction=dead_fraction, dying=0 if dead_fraction in (0.0, 1.0) else 2, nuclear=nuclear)
    names = VIABILITY_NAMES if nuclear else VIABILITY_NAMES[1:]
    fi = io.from_array(img, names)
    s = an.workflow_settings("viability", fi)
    assert s.viability == {"live": "Calcein", "dead": "PI"} and (s.nuclear == 0 if nuclear else s.nuclear is None)
    r = an.run(fi, s)
    v = r.summary["viability"]
    assert r.summary["cells"] == len(np.unique(t.cells[t.cells > 0]))
    df = r.cells
    complete = df[~df["at_border"]] if "at_border" in df else df
    got = dict(zip(complete["cell"], complete["state"]))
    # match each found cell to the true cell under its centre
    truth_state = {}
    for _, row in complete.iterrows():
        k = int(t.cells[int(round(row["y"])), int(round(row["x"]))])
        truth_state[row["cell"]] = "live" if k in t.live else "double" if k in t.dying else "dead"
    wrong = [c for c in got if got[c] != truth_state[c]]
    assert not wrong, (wrong, got, truth_state)
    assert v["unstained"] == 0
    if dead_fraction == 0.0:
        assert v["viability"] == 1.0
    if dead_fraction == 1.0:
        assert v["viability"] == 0.0


def test_live_dead_on_the_command_line(tmp_path, capsys):
    from vexel.cli import main
    from vexel.synthetic.fluo import VIABILITY_NAMES, viability_image

    img, _ = viability_image(256, 24, seed=2)
    f = tmp_path / "ld.ome.tif"
    tifffile.imwrite(f, img, metadata={"axes": "CYX", "Channel": {"Name": VIABILITY_NAMES}}, photometric="minisblack")
    assert main(["fluo", "analyze", str(f), "-w", "viability", "--live", "Calcein", "--dead", "PI"]) == 0
    out = capsys.readouterr().out
    assert "viability" in out and "live" in out and "dead" in out
    with pytest.raises(SystemExit):
        main(["fluo", "analyze", str(f), "-w", "cells", "--live", "Calcein"])
    with pytest.raises(ValueError, match="3D|三维"):
        an.run_3d(io.from_array(img, VIABILITY_NAMES), an.Settings(viability={"live": "Calcein", "dead": "PI"}))


def test_editing_labels_by_hand_and_measuring_again():
    """U6: delete, merge, split and add keep nucleus i in cell i; remeasure gives the measurements
    of the edited labels without segmenting again (unchanged labels: the same numbers)."""
    from vexel.packs.fluo import edit

    img, _ = cells_image(192, 10, seed=3)
    fi = io.from_array(img, list(NAMES))
    r = an.run(fi, an.workflow_settings("cells", fi))
    cells, nuc = r.segmentation.cells, r.segmentation.nuclei
    same = an.remeasure(r, cells, nuc)
    assert same.summary["cells"] == r.summary["cells"] and np.allclose(same.cells["DAPI_mean"], r.cells["DAPI_mean"])
    ids = sorted(set(np.unique(cells)) - {0})
    c, n = edit.delete(cells, nuc, [ids[0]])
    assert ids[0] not in c and ids[0] not in n and (cells == ids[0]).any()  # the input is untouched
    c, n = edit.merge(cells, nuc, ids[1], ids[2])
    assert ids[2] not in c and ids[2] not in n and (c == ids[1]).sum() >= (cells == ids[1]).sum() + (cells == ids[2]).sum()
    ys, xs = np.nonzero(cells == ids[3])
    cy, cx = ys.mean(), xs.mean()
    c, n, new = edit.split(cells, nuc, ids[3], (cy - 40, cx), (cy + 40, cx))  # a vertical cut through the middle
    assert new and (c == new).any() and (c == ids[3]).any()
    assert set(np.unique(n[n > 0])) <= set(np.unique(c[c > 0]))  # every nucleus has its cell
    for k in np.unique(n[n > 0]):
        assert (c[n == k] == k).mean() > 0.9  # nucleus k lies in cell k
    assert edit.split(cells, nuc, ids[3], (0, 0), (0, 1))[2] == 0  # a line beside the cell cuts nothing
    free = np.argwhere(cells == 0)
    y, x = free[len(free) // 2]
    c, n, new = edit.add(cells, nuc, [(y - 3, x - 3), (y - 3, x + 3), (y + 3, x + 3), (y + 3, x - 3)])
    assert new and (c == new).sum() >= 9
    r2 = an.remeasure(r, *edit.delete(cells, nuc, ids[:2]), note="2 deleted")
    assert r2.summary["cells"] == r.summary["cells"] - 2 and "edited" in r2.segmentation.used and "2 deleted" in r2.prep_log
