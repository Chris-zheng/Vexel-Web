"""SEM deconvolution options (P3): Wiener for production lines, Lorentzian spot, fixed width,
the noise-amplification QC and deconvolution in batch recipes."""

from __future__ import annotations

from pathlib import Path

import dask.array as da
import numpy as np
import pytest
from scipy import ndimage as ndi

from vexel.core.volume import SpatialVolume
from vexel.packs.sem import process as P
from vexel.synthetic import sem as S


def _blurred(seed: int = 2, noise: float = 0.01) -> np.ndarray:
    img, _ = S.particle_field(rows=220, cols=260, n=25, seed=seed)
    rng = np.random.default_rng(seed)
    return (ndi.gaussian_filter(img, 1.5) + rng.normal(0, noise, img.shape)).astype(np.float32)


def _sharpness(a: np.ndarray) -> float:
    gy, gx = np.gradient(a.astype(np.float64))
    g = np.hypot(gx, gy)
    return float(np.percentile(g, 99.5) / (np.percentile(a, 99) - np.percentile(a, 1)))


def test_records_without_the_new_settings_rebuild_as_before():
    a = _blurred()
    old = P.deconvolve(a, sigma=1.5, iterations=10)  # a step recorded before: no method, psf, balance
    assert np.array_equal(old, P.deconvolve(a, method="rl", psf="gaussian", sigma=1.5, iterations=10, balance=0.0, impl=1))
    st = P.Step(op="deconvolve", params={"iterations": 10})
    vals = P.OPS["deconvolve"].resolve(st.params)
    assert (vals["method"], vals["psf"], vals["impl"], vals["balance"]) == ("rl", "gaussian", 1, 0.0)


@pytest.mark.parametrize(("method", "psf"), [("rl", "gaussian"), ("rl", "lorentzian"), ("wiener", "gaussian"), ("wiener", "lorentzian")])
def test_every_option_sharpens(method, psf):
    a = _blurred()
    out = P.deconvolve(a, method=method, psf=psf, sigma=1.5, impl=2)
    assert out.shape == a.shape and out.dtype == np.float32 and np.isfinite(out).all()
    assert _sharpness(out) > 1.15 * _sharpness(a), (method, psf)


def test_wiener_balance_and_automatic_setting():
    a = _blurred(noise=0.02)
    soft = P.deconvolve(a, method="wiener", sigma=1.5, balance=0.5, damping=0)
    sharp = P.deconvolve(a, method="wiener", sigma=1.5, balance=0.005, damping=0)
    auto = P.deconvolve(a, method="wiener", sigma=1.5, damping=0)
    assert _sharpness(sharp) > _sharpness(auto) > _sharpness(soft)


def test_a_fixed_width_skips_the_estimate(monkeypatch):
    a = _blurred()

    def boom(*_a, **_k):
        raise AssertionError("estimated although the width was given")

    monkeypatch.setattr(P, "psf_sigma", boom)
    P.deconvolve(a, method="wiener", sigma=1.2)
    with pytest.raises(AssertionError):
        P.deconvolve(a, method="wiener")


def test_unknown_options_are_refused():
    with pytest.raises(ValueError):
        P.step("deconvolve", method="blind")
    with pytest.raises(ValueError):
        P.deconvolve(_blurred(), psf="airy")


def test_report_line_names_the_method():
    line = P.describe(P.Processing(steps=[P.step("deconvolve", method="wiener", sigma=1.5)]))[0]
    assert "Wiener" in line and "实现版本" not in line


def _volume(img: np.ndarray) -> SpatialVolume:
    return SpatialVolume(data=da.from_array(img[None, None, None]), spacing={"y": 2.0, "x": 2.0}, space_unit="nm")


def test_batch_recipe_with_wiener_and_noise_qc(tmp_path: Path):
    from vexel.engine import Recipe, run_recipe

    img, _ = S.particle_field(rows=250, cols=300, n=20, seed=4)
    raw = (np.clip(ndi.gaussian_filter(img, 1.2), 0, 1) * 60000).astype(np.uint16)
    rec = Recipe.load("sem_particles")
    prep = [{"op": "deconvolve", "params": {"method": "wiener", "sigma": 1.2}}]  # a production line: fixed width
    d = rec.model_dump()
    for st in d["steps"]:
        if st["id"] == "measure":
            st["params"]["prep"] = prep
            st["qc"] = [{"metric": "prep_noise_ratio.max", "max": 5.0, "on_fail": "warn"}]
    r = run_recipe(Recipe.model_validate(d), _volume(raw), tmp_path / "w", report=False)
    assert r.summary["measure.summary"].get("error") is None and r.summary["measure.summary"]["particles"] > 5
    step = next(s for s in r.provenance["steps"] if s["id"] == "measure")
    assert 0.5 < step["qc"]["prep_noise_ratio.max"] < 5.0 and not step["qc_violations"]
    plain = run_recipe(Recipe.load("sem_particles"), _volume(raw), tmp_path / "p", report=False)
    assert not any(k.startswith("prep_noise_ratio") for k in next(s for s in plain.provenance["steps"] if s["id"] == "measure")["qc"])


def test_window_batch_keeps_segmentation_steps():
    from vexel.packs.sem.record import batch_recipe

    steps = [P.step("background").model_dump(), P.step("deconvolve", method="wiener", sigma=1.4).model_dump(),
             {"op": "local_contrast", "params": {}, "enabled": False}]  # fmt: skip
    rec = batch_recipe("particles", {}, steps=steps)
    ops = [s.op for s in rec.steps]
    assert ops[0] == "sem.background" and ops[-1] == "sem.particles" and "sem.deconvolve" not in ops
    prep = rec.steps[-1].params["prep"]
    assert prep == [{"op": "deconvolve", "params": {"impl": 2, "method": "wiener", "sigma": 1.4}}]
