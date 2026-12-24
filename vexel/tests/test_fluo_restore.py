"""Fluorescence denoising and deconvolution (P5): theoretical and bead PSFs, the optics in the
metadata, restoration before projection, and what segmentation and measurement each use."""

from __future__ import annotations

import dataclasses
import os
import time

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from vexel.ops.prep import decon as D
from vexel.ops.prep import psf as P
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import restore as rs
from vexel.packs.fluo.io import _ome_optics_xml, from_array, read, read_optics
from vexel.synthetic.fluo import NAMES, cells_stack, cells_volume


def _fwhm(profile: np.ndarray, step: float) -> float:
    v = profile / profile.max()
    above = np.flatnonzero(v >= 0.5)
    lo, hi = above[0], above[-1]  # linear interpolation at both half-maximum crossings
    left = lo - (v[lo] - 0.5) / (v[lo] - v[lo - 1])
    right = hi + (v[hi] - 0.5) / (v[hi] - v[hi + 1])
    return float((right - left) * step)


# -- theoretical PSFs ---------------------------------------------------------------------------


def test_widefield_psf_matches_textbook_widths() -> None:
    h = P.widefield_psf(1.4, 520, 0.04, 0.04, n=1.518, shape=(61, 41, 41))
    assert h.shape == (61, 41, 41) and abs(h.sum() - 1) < 1e-9
    assert np.allclose(h, h[::-1]) and np.allclose(h, h[:, ::-1]) and np.allclose(h, h[:, :, ::-1])
    lateral = _fwhm(h[30, 20], 0.04)
    axial = _fwhm(h[:, 20, 20], 0.04)
    assert lateral == pytest.approx(0.51 * 0.52 / 1.4, rel=0.15)  # 0.19 µm
    assert axial == pytest.approx(0.88 * 0.52 / (1.518 - np.sqrt(1.518**2 - 1.4**2)), rel=0.15)  # 0.49 µm


def test_confocal_psf_is_narrower_and_the_pinhole_matters() -> None:
    kw = dict(pixel_um=0.04, z_step_um=0.04, n=1.518, shape=(61, 41, 41))
    wf = P.widefield_psf(1.4, 520, **kw)
    cf = P.confocal_psf(1.4, 488, 520, **kw)
    open_ = P.confocal_psf(1.4, 488, 520, pinhole_au=5.0, **kw)
    assert abs(cf.sum() - 1) < 1e-9
    assert _fwhm(cf[30, 20], 0.04) < _fwhm(wf[30, 20], 0.04)
    assert _fwhm(cf[:, 20, 20], 0.04) < _fwhm(wf[:, 20, 20], 0.04)
    assert _fwhm(open_[:, 20, 20], 0.04) > _fwhm(cf[:, 20, 20], 0.04)  # a wide pinhole loses sectioning


def test_psf_extent_is_capped_by_the_stack() -> None:
    h = P.widefield_psf(1.4, 520, 0.1, 0.2, max_shape=(64, 512, 512))
    assert h.shape[0] <= 25 and h.shape[1] <= 33
    small = P.widefield_psf(1.4, 520, 0.1, 0.2, max_shape=(6, 20, 20))
    assert small.shape[0] <= 5 and small.shape[1] <= 19
    with pytest.raises(ValueError):
        P.widefield_psf(1.6, 520, 0.1, 0.2, n=1.518)  # NA above the immersion index


# -- optics from the metadata -------------------------------------------------------------------

OME = """<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
 <Instrument ID="Instrument:0"><Objective ID="Objective:0" LensNA="1.4" Immersion="Oil" NominalMagnification="63"/></Instrument>
 <Image ID="Image:0"><ObjectiveSettings ID="Objective:0" RefractiveIndex="1.518"/>
  <Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint16" SizeX="64" SizeY="64" SizeC="1" SizeZ="1" SizeT="1"
          PhysicalSizeX="0.1" PhysicalSizeY="0.1">
   <Channel ID="Channel:0:0" Name="GFP" SamplesPerPixel="1" EmissionWavelength="520" ExcitationWavelength="488"
            PinholeSize="56" PinholeSizeUnit="µm" AcquisitionMode="LaserScanningConfocalMicroscopy"/>
   <TiffData/>
  </Pixels></Image></OME>"""


def test_optics_from_ome_xml() -> None:
    o = _ome_optics_xml(OME)
    assert o == {"na": 1.4, "immersion": "oil", "refractive_index": 1.518, "magnification": 63.0, "pinhole_um": [56.0],
                 "modality": "confocal"}  # fmt: skip
    img = from_array(np.zeros((1, 64, 64), np.uint16), ["GFP"], pixel_size=0.1)
    img.optics, img.emission = o, [520.0]
    r = read_optics(img)
    assert r["modality"] == "confocal" and r["na"] == 1.4 and r["refractive_index"] == 1.518
    assert r["pinhole_au"] == pytest.approx(56 / (1.22 * 0.52 * 63 / 1.4), rel=1e-6)  # about 1.96 AU
    assert set(r["known"]) == {"na", "immersion", "refractive_index", "magnification", "pinhole_um", "modality"}


def test_optics_read_from_an_ome_tiff(tmp_path) -> None:
    p = tmp_path / "confocal.ome.tif"
    tifffile.imwrite(p, np.zeros((64, 64), np.uint16), description=OME.replace("µm", "um"), metadata=None)  # TIFF text is ASCII
    img = read(p)
    assert img.optics.get("na") == 1.4 and img.optics.get("modality") == "confocal"


def test_unknown_optics_get_stated_defaults() -> None:
    img = from_array(np.zeros((1, 32, 32), np.uint16), ["C1"], pixel_size=0.3)
    r = read_optics(img)
    assert r == {"na": 0.8, "immersion": "air", "refractive_index": 1.0, "modality": "widefield", "pinhole_au": 1.0, "known": []}
    s = an.Settings(na=1.2, immersion="water", modality="confocal")
    o = rs.optics(img, s)
    assert o["na"] == 1.2 and o["refractive_index"] == 1.333 and o["modality"] == "confocal"


# -- PSF from beads -----------------------------------------------------------------------------


def _beads(seed: int = 0, sigma=(2.0, 1.2, 1.2), n: int = 20, shape=(40, 160, 160)) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    vol = np.zeros(shape, np.float32)
    pts: list[np.ndarray] = []
    for _ in range(20000):  # random positions, every pair farther apart than two crops in y or x
        if len(pts) == n:
            break
        c = rng.uniform([9, 8, 8], np.array(shape) - [9, 8, 8])
        if all(np.max(np.abs(c[1:] - q[1:])) > 26 for q in pts):
            pts.append(c)
    for c in pts:  # sub-pixel positions: the average must re-centre them
        i = np.floor(c).astype(int)
        f = c - i
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = (f[0] if dz else 1 - f[0]) * (f[1] if dy else 1 - f[1]) * (f[2] if dx else 1 - f[2])
                    vol[i[0] + dz, i[1] + dy, i[2] + dx] += 50000 * w
    blurred = ndi.gaussian_filter(vol, sigma) + 100
    return rng.poisson(blurred).astype(np.float32), np.array(pts)


def test_bead_psf_recovers_the_blur() -> None:
    img, pts = _beads()
    psf, n = P.bead_psf(img, (8, 6, 6))
    assert n >= 10 and psf.shape == (17, 13, 13) and abs(psf.sum() - 1) < 1e-9
    assert np.unravel_index(np.argmax(psf), psf.shape) == (8, 6, 6)
    # widths: Gaussian sigma 2 / 1.2 -> FWHM 4.7 / 2.8 voxels (plus a little from averaging)
    assert _fwhm(psf[:, 6, 6], 1.0) == pytest.approx(2.355 * 2.0, rel=0.2)
    assert _fwhm(psf[8, 6], 1.0) == pytest.approx(2.355 * 1.2, rel=0.2)


def test_bead_psf_skips_crowded_and_saturated_beads_and_refuses_empty_images() -> None:
    img, _ = _beads(n=6)
    pair = img.copy()
    pair[20, 60:63, 60:63] += 1500  # two spots side by side: neither is isolated
    pair[20, 60:63, 66:69] += 1500
    _, n_all = P.bead_psf(img, (8, 6, 6))
    _, n_pair = P.bead_psf(pair, (8, 6, 6))
    assert n_pair == n_all  # the close pair is left out
    with pytest.raises(ValueError, match="saturated"):
        P.bead_psf(img, (8, 6, 6), saturation=float(img.min()))
    with pytest.raises(ValueError):
        P.bead_psf(np.random.default_rng(0).normal(100, 1, (20, 64, 64)), (4, 4, 4))


def test_psf_file_round_trip_and_dimensions(tmp_path) -> None:
    h = P.widefield_psf(1.2, 520, 0.1, 0.25, n=1.333, shape=(9, 15, 15))
    path = rs.save_psf(h, tmp_path / "psf.tif", pixel_um=0.1, z_step_um=0.25)
    back = rs.load_psf(path)
    assert back.shape == h.shape and np.allclose(back, h / h.sum(), atol=1e-6)
    img2d = from_array(np.ones((1, 64, 64), np.float32), ["GFP"], pixel_size=0.1)
    s = an.Settings(psf_source="file", psf_path=str(path), decon="rl")
    k, where = rs.channel_psf(img2d, 0, s, 2, (64, 64))
    assert k.shape == (15, 15) and "psf.tif" in where
    flat = rs.save_psf(h[4], tmp_path / "psf2d.tif")
    with pytest.raises(ValueError, match="三维"):
        rs.channel_psf(img2d, 0, an.Settings(psf_source="file", psf_path=str(flat)), 3, (8, 64, 64))


# -- deconvolution of a z-stack -----------------------------------------------------------------


def _blurred_volume(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells of ``cells_volume`` as the true dye density, blurred by a widefield PSF (NA 1.0
    water, 0.2 µm pixels, 0.5 µm planes) with Poisson noise. Returns truth, image, PSF."""
    _, truth = cells_volume(96, 8, planes=24, z_ratio=2.5, seed=seed)
    dye = np.where(truth.nuclei > 0, 300.0, np.where(truth.cells > 0, 120.0, 0.0)).astype(np.float32) + 10.0
    h = P.widefield_psf(1.0, 520, 0.2, 0.5, n=1.333, max_shape=dye.shape)
    from scipy.signal import fftconvolve

    pads = [(k // 2, k // 2) for k in h.shape]
    blurred = np.maximum(fftconvolve(np.pad(dye, pads, mode="reflect"), h, mode="valid"), 0)
    rng = np.random.default_rng(seed)
    return dye, rng.poisson(blurred).astype(np.float32), h


def test_3d_deconvolution_improves_a_synthetic_stack_and_keeps_light() -> None:
    truth, img, h = _blurred_volume()
    out = D.richardson_lucy(img, h, 30, edges="reflect", pad=rs.RL_PAD)
    err_before = np.abs(img - truth).mean()
    err_after = np.abs(out - truth).mean()
    assert err_after < 0.8 * err_before
    # the axial edges get steeper, almost back to the truth's (measured after a light blur, so
    # pixel noise does not count as edges)
    gz_t, gz_b, gz_a = (np.abs(np.diff(ndi.gaussian_filter(a, 0.7), axis=0)).mean() for a in (truth, img, out))
    assert gz_a > 1.5 * gz_b and gz_a < 1.2 * gz_t
    assert out.sum() == pytest.approx(img.sum(), rel=0.02)  # total intensity within 2 %


def test_restore_settings_use_the_images_optics() -> None:
    truth, img, _ = _blurred_volume(1)
    fi = dataclasses.replace(from_array(img[None], ["GFP"], axes="CZYX", pixel_size=0.2), z_step=0.5)
    fi.optics, fi.emission = {"na": 1.0, "immersion": "water"}, [520.0]
    log: list[str] = []
    out = rs.restore(img[None], fi, an.Settings(decon="rl", decon_iterations=30), log)
    assert out.shape == (1, *img.shape) and "NA 1.00" in log[0] and "n 1.333" in log[0]
    assert np.abs(out[0] - truth).mean() < 0.8 * np.abs(img - truth).mean()
    fast = rs.restore(img[None], fi, an.Settings(decon="wiener"))
    assert np.abs(fast[0] - truth).mean() < np.abs(img - truth).mean()


@pytest.mark.benchmark  # wall-clock: shared CI runners took 11–17 s; run with `pytest -m benchmark`
def test_rl_speed_on_a_64x512x512_stack() -> None:
    """Acceptance: 30 iterations of a 64×512² stack in at most 2 s on a laptop (Apple M-series,
    1.8 s measured). A timing test, so a benchmark: not part of the fast or slow CI jobs."""
    rng = np.random.default_rng(0)
    stack = rng.poisson(50, (64, 512, 512)).astype(np.float32)
    h = P.widefield_psf(1.4, 520, 0.1, 0.2, max_shape=stack.shape)
    t = time.perf_counter()
    out = D.richardson_lucy(stack, h, 30, edges="reflect", pad=rs.RL_PAD)
    dt = time.perf_counter() - t
    assert out.shape == stack.shape
    assert dt < float(os.environ.get("VEXEL_DECON_LIMIT", "8"))


def test_half_kernel_lateral_padding_changes_only_the_borders() -> None:
    _, img, h = _blurred_volume(2)
    full = D.richardson_lucy(img, h, 20, pad=1.0)
    half = D.richardson_lucy(img, h, 20, pad=rs.RL_PAD)
    span = float(full.max() - full.min())
    rz, ry, rx = (s // 2 for s in h.shape)
    inner = (slice(rz, -rz), slice(ry, -ry), slice(rx, -rx))
    assert np.abs(full - half)[inner].max() < 0.02 * span
    assert half.sum() == pytest.approx(full.sum(), rel=0.005)


# -- the analysis: order, segmentation vs measurement, records ----------------------------------


def _stack_image() -> tuple[object, an.Settings]:
    st, _, _ = cells_stack(128, 6, planes=12)
    img = dataclasses.replace(from_array(st, list(NAMES), axes="CZYX", pixel_size=0.3), z_step=0.8)
    return img, an.workflow_settings("cells", img)


def test_without_restoration_nothing_changes() -> None:
    img, s = _stack_image()
    old = an.Settings.from_dict({k: v for k, v in s.to_dict().items() if k not in ("decon", "denoise", "flat_path", "psf_source")})
    p = an.make_prep(old, img)
    assert np.array_equal(an.corrected(img, old, p), an.make_prep(old).apply(img.channels))
    assert np.array_equal(an.corrected(img, old, p, measurement=True), an.make_prep(old).apply(img.channels, measurement=True))


def test_restore_runs_on_the_corrected_stack_before_projection() -> None:
    img, s = _stack_image()
    seen = {}

    def spy(data, log):
        seen["shape"], seen["min"] = data.shape, float(data.min())
        log.append("spy")
        return data

    p = an.make_prep(s, img)
    from vexel.packs.fluo.io import _project

    out = p.apply(img.channels, stack=img.stack, restore=spy, project=lambda st: _project(st, "max")[0])
    assert seen["shape"] == img.stack.shape and seen["min"] >= 0  # the whole stack, offset already subtracted
    assert p.log[0].startswith("offset (from the z-stack)") and p.log[1] == "spy"
    offs = [float(v) for v in p.log[0].rsplit(")", 1)[1].split(",")]
    fixed = an.pp.Prep(offset=offs)  # the same offsets: offset subtraction commutes with the max projection
    assert np.allclose(out, fixed.apply(img.channels), atol=0.51)  # (logged offsets are rounded)


def test_automatic_offset_of_a_stack_comes_from_its_planes() -> None:
    """A maximum projection's darkest pixels lie above the camera offset (the brightest of many
    noisy planes); subtracting that from every plane would clip most of the background to 0."""
    st, truth, _ = cells_stack(256, 20, planes=32)
    img = dataclasses.replace(from_array(st, list(NAMES), axes="CZYX", pixel_size=0.3), z_step=0.8)
    p = an.make_prep(an.workflow_settings("cells", img), img)
    seen = {}

    def spy(data, log):
        seen["clipped"] = float((data <= 0).mean())
        return data

    from vexel.packs.fluo.io import _project

    p.apply(img.channels, stack=img.stack, restore=spy, project=lambda x: _project(x, "max")[0])
    assert seen["clipped"] < 0.02  # was about 78 % with the projection's offset
    offs = [float(v) for v in p.log[0].rsplit(")", 1)[1].split(",")]
    assert all(abs(o - truth.offset) < 10 for o in offs)


def test_dye_names_give_wavelengths() -> None:
    img = from_array(np.zeros((5, 16, 16), np.uint16), ["DAPI", "Alexa Fluor 568", "Cy5", "561 nm", "Actin"], pixel_size=0.2)
    assert rs.wavelengths(img, 0) == (358.0, 461.0)
    assert rs.wavelengths(img, 1) == (578.0, 603.0)
    assert rs.wavelengths(img, 2) == (649.0, 670.0)
    assert rs.wavelengths(img, 3) == (561.0, 591.0)  # a laser line: emission taken 30 nm above
    assert rs.wavelengths(img, 4) == (490.0, 520.0)  # nothing known: a green dye
    img.emission = [455.0, None, None, None, None]
    assert rs.wavelengths(img, 0) == (358.0, 455.0)  # the metadata wins
    assert rs.dye_wavelengths("Cy5.5") == (675.0, 694.0) and rs.dye_wavelengths("mCherry") == (587.0, 610.0)


def test_psf_file_is_resampled_to_the_images_voxels(tmp_path) -> None:
    fine = P.widefield_psf(1.2, 520, 0.05, 0.1, n=1.333, shape=(61, 61, 61))
    path = rs.save_psf(fine, tmp_path / "fine.tif", pixel_um=0.05, z_step_um=0.1)
    assert rs.psf_calibration(path) == pytest.approx((0.05, 0.1))
    tifffile.imwrite(tmp_path / "plain.tif", fine.astype(np.float32))
    assert rs.psf_calibration(tmp_path / "plain.tif") == (None, None)
    img = dataclasses.replace(from_array(np.ones((1, 40, 96, 96), np.float32), ["GFP"], axes="CZYX", pixel_size=0.1), z_step=0.2)
    k, where = rs.channel_psf(img, 0, an.Settings(psf_source="file", psf_path=str(path)), 3, (40, 96, 96))
    assert "resampled from 0.05 to 0.1" in where and k.shape == (31, 31, 31)
    assert np.unravel_index(int(np.argmax(k)), k.shape) == (15, 15, 15)
    direct = P.widefield_psf(1.2, 520, 0.1, 0.2, n=1.333, shape=k.shape)
    assert _fwhm(k[15, 15], 0.1) == pytest.approx(_fwhm(direct[15, 15], 0.1), rel=0.06)
    assert _fwhm(k[:, 15, 15], 0.2) == pytest.approx(_fwhm(direct[:, 15, 15], 0.2), rel=0.06)
    same = rs.save_psf(direct, tmp_path / "same.tif", pixel_um=0.1, z_step_um=0.2)
    k2, where2 = rs.channel_psf(img, 0, an.Settings(psf_source="file", psf_path=str(same)), 3, (40, 96, 96))
    assert "matches" in where2 and np.allclose(k2, direct / direct.sum(), atol=1e-6)
    _, where3 = rs.channel_psf(img, 0, an.Settings(psf_source="file", psf_path=str(tmp_path / "plain.tif")), 3, (40, 96, 96))
    assert "not recorded" in where3


def test_segmentation_uses_the_restored_image_measurement_the_corrected_one() -> None:
    img, s = _stack_image()
    s.background_radius = None
    plain = an.run(img, s, adapt_to_image=False)
    s2 = an.Settings.from_dict({**s.to_dict(), "decon": "rl", "decon_iterations": 15})
    dec = an.run(img, s2, adapt_to_image=False)
    assert not np.allclose(dec.seg_channels, plain.seg_channels)
    assert np.array_equal(dec.meas_channels, plain.meas_channels)
    assert any("not denoised or deconvolved" in line for line in dec.prep_log)
    s3 = an.Settings.from_dict({**s2.to_dict(), "measure_deconvolved": True})
    adv = an.run(img, s3, adapt_to_image=False)
    assert not np.allclose(adv.meas_channels, plain.meas_channels)
    assert abs(adv.cells.shape[0] - plain.cells.shape[0]) <= 2


def test_3d_analysis_restores_the_stack() -> None:
    img, s = _stack_image()
    s2 = an.Settings.from_dict({**s.to_dict(), "decon": "rl", "decon_iterations": 10, "denoise": "gaussian"})
    res = an.run_3d(img, s2, adapt_to_image=False)
    assert res.summary["cells"] >= 1
    assert any(line.startswith("deconvolution 3D") for line in res.prep_log)
    assert any(line.startswith("denoise gaussian") for line in res.prep_log)


def test_theoretical_psf_needs_the_scale() -> None:
    st, _, _ = cells_stack(96, 4, planes=8)
    img = from_array(st, list(NAMES), axes="CZYX")
    s = an.Settings.from_dict({**an.workflow_settings("cells", img).to_dict(), "decon": "rl"})
    with pytest.raises(ValueError, match="像素大小"):
        an.run(img, s, adapt_to_image=False)


def test_flat_field_file(tmp_path) -> None:
    img, s = _stack_image()
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w]
    flat = (1.0 + 0.3 * xx / w).astype(np.float32)
    tifffile.imwrite(tmp_path / "flat.tif", flat)
    s.flat_path = str(tmp_path / "flat.tif")
    p = an.make_prep(s, img)
    assert sorted(p.flat) == list(range(img.n_channels))
    res = an.run(img, s, adapt_to_image=False)
    assert any(line.startswith("flat field") for line in res.prep_log)
    tifffile.imwrite(tmp_path / "small.tif", flat[:10, :10])
    s.flat_path = str(tmp_path / "small.tif")
    with pytest.raises(ValueError, match="平场图大小"):
        an.make_prep(s, img)


def test_settings_round_trip_and_batch_recipe() -> None:
    from vexel.packs.fluo.record import batch_recipe

    s = an.Settings(decon="wiener", denoise="median", denoise_strength=2.0, na=1.3, immersion="oil", modality="confocal",
                    flat_path="/x/flat.tif", measure_deconvolved=True)  # fmt: skip
    d = s.to_dict()
    assert an.Settings.from_dict(d) == s
    rec = batch_recipe(d, 4, "cells", z="3d")
    params = rec.steps[0].params["settings"]
    assert params["decon"] == "wiener" and params["na"] == 1.3 and params["flat_path"] == "/x/flat.tif"


def test_measure_deconvolved_runs_restore_only_once(monkeypatch) -> None:
    """run(..., measure_deconvolved=True) must not execute 3D restoration twice."""
    img, s = _stack_image()
    s2 = an.Settings.from_dict({**s.to_dict(), "decon": "rl", "decon_iterations": 5, "measure_deconvolved": True})
    calls = 0
    real_restore = rs.restore

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_restore(*args, **kwargs)

    monkeypatch.setattr(rs, "restore", counted)
    res = an.run(img, s2, adapt_to_image=False)
    assert calls == 1 and res.summary["cells"] >= 1


def test_run_3d_restores_before_linear_unmixing() -> None:
    """run_3d matches run() physical order: offset -> flat -> 3D restore -> linear unmixing."""
    img, s = _stack_image()
    mixing = np.eye(img.n_channels, dtype=np.float64)
    mixing[2, 1] = 0.15
    s2 = an.Settings.from_dict({
        **s.to_dict(),
        "mixing": mixing.tolist(),
        "decon": "rl",
        "decon_iterations": 5,
        "measure_deconvolved": True,
    })
    res = an.run_3d(img, s2, adapt_to_image=False)
    i_decon = next(i for i, line in enumerate(res.prep_log) if line.startswith("deconvolution 3D"))
    i_unmix = next(i for i, line in enumerate(res.prep_log) if "bleed-through removed" in line)
    assert i_decon < i_unmix
    assert float(res.seg_channels.min()) >= 0.0


def test_record_hashes_flat_field_and_psf_inputs_and_detects_change(tmp_path) -> None:
    """flat_path and psf_path are hashed into run_record inputs; changing them fails replay."""
    from vexel.packs.fluo import io as fio
    from vexel.packs.fluo import record

    img, s = _stack_image()
    img_path = fio.write_ome_tiff(tmp_path / "img.ome.tif", img.analysed_as("max"))
    img2d = fio.read(img_path)
    flat_path = tmp_path / "flat.tif"
    tifffile.imwrite(flat_path, np.ones(img2d.shape, np.float32))
    psf_path = tmp_path / "psf.tif"
    psf = P.gaussian_psf(1.2, ndim=2)
    rs.save_psf(psf, psf_path, pixel_um=img2d.pixel_size)

    s2 = an.Settings.from_dict({
        **s.to_dict(),
        "flat_path": str(flat_path),
        "decon": "rl",
        "decon_iterations": 5,
        "psf_source": "file",
        "psf_path": str(psf_path),
    })
    res = an.run(img2d, s2, adapt_to_image=False)
    rec_path = record.save(res, tmp_path / "out.cells.csv", image_path=img_path, workflow="cells")
    rec = record.load(rec_path)
    names = {e["name"]: e for e in rec["inputs"]}
    assert {"image", "flat_field", "psf"} <= set(names)
    assert all(names[k].get("sha256") for k in ("image", "flat_field", "psf"))

    rep_ok = record.replay(rec_path)
    assert rep_ok.reproduced

    # Mutate PSF file on disk: replay must detect the auxiliary input hash change
    rs.save_psf(P.gaussian_psf(2.0, ndim=2), psf_path, pixel_um=img2d.pixel_size)
    rep_bad = record.replay(rec_path)
    assert not rep_bad.reproduced and "input:psf" in rep_bad.differs


def test_wiener_zero_balance_and_anisotropic_tv_divergence() -> None:
    """wiener(balance=0) stays finite; fast _tv_divergence matches np.gradient and supports anisotropic spacing."""
    rng = np.random.default_rng(7)
    img = rng.uniform(10.0, 200.0, (32, 32)).astype(np.float32)
    k = P.gaussian_psf(1.5, ndim=2)
    out = D.wiener(img, k, balance=0.0, reg="laplacian")
    assert np.all(np.isfinite(out))

    vol = rng.uniform(1.0, 100.0, (12, 24, 24)).astype(np.float32)
    # Compare unit-spacing fast TV divergence against np.gradient reference
    grads = np.gradient(vol.astype(np.float64))
    delta = (1e-4 * float(np.abs(vol).max()) + 1e-12) ** 2
    norm = np.sqrt(sum(g * g for g in grads) + delta)
    ref = sum(np.gradient(g / norm, axis=i) for i, g in enumerate(grads))
    got = D._tv_divergence(vol)
    assert np.allclose(got, ref, atol=1e-4, rtol=1e-4)

    # Anisotropic Z spacing (dz = 3 * dxy) reduces Z gradient contribution vs isotropic
    aniso = D._tv_divergence(vol, spacing=(3.0, 1.0, 1.0))
    assert np.all(np.isfinite(aniso)) and not np.allclose(aniso, got)
    rl_tv = D.richardson_lucy(vol, P.gaussian_psf((1.0, 1.0, 1.0)), iterations=4, tv=0.005, spacing=(3.0, 1.0, 1.0))
    assert rl_tv.shape == vol.shape and np.all(np.isfinite(rl_tv))


def test_replay_finds_moved_flat_and_psf_files(tmp_path) -> None:
    """A moved flat-field image or PSF file: looked for next to the record, given with flat= /
    psf= (--flat / --psf), or a clear error before anything runs."""
    import shutil

    from vexel.packs.fluo import io as fio
    from vexel.packs.fluo import record

    img, s = _stack_image()
    src = tmp_path / "src"
    src.mkdir()
    img_path = fio.write_ome_tiff(src / "img.ome.tif", img.analysed_as("max"))
    img2d = fio.read(img_path)
    flat_path = src / "flat.tif"
    tifffile.imwrite(flat_path, np.ones(img2d.shape, np.float32))
    psf_path = rs.save_psf(P.gaussian_psf(1.2, ndim=2), src / "psf.tif", pixel_um=img2d.pixel_size)
    s2 = an.Settings.from_dict({**s.to_dict(), "flat_path": str(flat_path), "decon": "rl", "decon_iterations": 5,
                                "psf_source": "file", "psf_path": str(psf_path)})  # fmt: skip
    res = an.run(img2d, s2, adapt_to_image=False)
    out = tmp_path / "out"
    out.mkdir()
    rec_path = record.save(res, out / "x.cells.csv", image_path=img_path, workflow="cells")
    moved = tmp_path / "moved"
    shutil.move(str(src), str(moved))
    with pytest.raises(FileNotFoundError, match="--flat"):
        record.replay(rec_path, image=moved / "img.ome.tif")
    rep = record.replay(rec_path, image=moved / "img.ome.tif", flat=moved / "flat.tif", psf=moved / "psf.tif")
    assert rep.reproduced
    shutil.copy(moved / "flat.tif", out / "flat.tif")  # next to the record: found without being given
    shutil.copy(moved / "psf.tif", out / "psf.tif")
    assert record.replay(rec_path, image=moved / "img.ome.tif").reproduced
    with pytest.raises(FileNotFoundError):
        record.replay(rec_path, image=moved / "img.ome.tif", flat=tmp_path / "nowhere.tif")


def test_remeasure_reuses_the_runs_measurement_image() -> None:
    img, s = _stack_image()
    s2 = an.Settings.from_dict({**s.to_dict(), "decon": "rl", "decon_iterations": 8, "measure_deconvolved": True, "register_to": 0})
    res = an.run(img, s2, adapt_to_image=False)
    again = an.remeasure(res, res.segmentation.cells, res.segmentation.nuclei)
    assert again.meas_base is res.meas_base
    cols = [c for c in res.cells.columns if c.endswith("_mean")]
    assert np.allclose(res.cells[cols].to_numpy(), again.cells[cols].to_numpy())
    res.meas_base = None  # a result without it (older session): rebuilt the same way as the run
    rebuilt = an.remeasure(res, res.segmentation.cells, res.segmentation.nuclei)
    assert np.allclose(res.cells[cols].to_numpy(), rebuilt.cells[cols].to_numpy(), rtol=1e-5)


def test_multichannel_bead_psf_file_gives_each_channel_its_psf(tmp_path) -> None:
    narrow, _ = _beads(seed=1, sigma=(1.6, 1.0, 1.0), n=10, shape=(32, 128, 128))
    wide, _ = _beads(seed=1, sigma=(2.4, 1.6, 1.6), n=10, shape=(32, 128, 128))
    beads = dataclasses.replace(from_array(np.stack([narrow, wide]), ["GFP", "Cy5"], axes="CZYX", pixel_size=0.1), z_step=0.2)
    psfs, counts = rs.psf_from_beads_all(beads)
    assert len(psfs) == 2 and min(counts) >= 5
    path = rs.save_psf(psfs, tmp_path / "beads_psf.tif", pixel_um=0.1, z_step_um=0.2)
    assert rs.psf_channels(path) == 2 and rs.psf_calibration(path) == pytest.approx((0.1, 0.2))
    sample = dataclasses.replace(from_array(np.ones((2, 32, 96, 96), np.float32), ["GFP", "Cy5"], axes="CZYX", pixel_size=0.1),
                                 z_step=0.2)  # fmt: skip
    s = an.Settings(psf_source="file", psf_path=str(path))
    k0, w0 = rs.channel_psf(sample, 0, s, 3, (32, 96, 96))
    k1, w1 = rs.channel_psf(sample, 1, s, 3, (32, 96, 96))
    c = [n // 2 for n in k0.shape]
    assert "channel 1" in w0 and "channel 2" in w1
    assert _fwhm(k1[c[0], c[1]], 1.0) > 1.3 * _fwhm(k0[c[0], c[1]], 1.0)
    three = dataclasses.replace(from_array(np.ones((3, 32, 96, 96), np.float32), axes="CZYX", pixel_size=0.1), z_step=0.2)
    with pytest.raises(ValueError, match="2 个通道"):
        rs.channel_psf(three, 0, s, 3, (32, 96, 96))


def test_two_photon_psf() -> None:
    kw = dict(pixel_um=0.04, z_step_um=0.04, n=1.333, shape=(81, 41, 41))
    tp = P.twophoton_psf(1.0, 920, **kw)
    assert abs(tp.sum() - 1) < 1e-9
    # Zipfel et al. 2003 (NA > 0.7): lateral FWHM 0.36 µm, axial 1.28 µm at 920 nm, NA 1.0, water
    assert _fwhm(tp[40, 20], 0.04) == pytest.approx(0.36, rel=0.1)
    assert _fwhm(tp[:, 20, 20], 0.04) == pytest.approx(1.28, rel=0.1)
    img = dataclasses.replace(from_array(np.ones((1, 30, 64, 64), np.float32), ["GFP"], axes="CZYX", pixel_size=0.2), z_step=0.5)
    img.optics = {"na": 1.0, "immersion": "water", "modality": "multiphoton"}
    assert read_optics(img)["modality"] == "multiphoton"
    k, where = rs.channel_psf(img, 0, an.Settings(), 3, (30, 64, 64))
    assert "multiphoton" in where and "laser 976 nm" in where  # GFP's 488 nm one-photon peak, doubled


def test_psf_resampling_is_separable_and_stops_at_the_stack() -> None:
    """Enlarging a PSF onto finer voxels: one axis at a time (memory of the PSF's size, not of a
    dense grid of sample points) and no larger than the stack needs."""
    rng = np.random.default_rng(0)
    k = rng.random((65, 129, 129))
    k /= k.sum()
    t = time.perf_counter()
    full, _ = rs.fit_psf(k, 0.1, 0.2, 0.05, 0.1)
    capped, _ = rs.fit_psf(k, 0.1, 0.2, 0.05, 0.1, max_half=(31, 255, 255))
    assert time.perf_counter() - t < 2.0  # was 2.6 s and 4.5 GB for the full one
    assert full.shape == (129, 257, 257) and capped.shape == (63, 257, 257)
    inner = full[33:-33] / full[33:-33].sum()
    assert np.allclose(capped, inner, rtol=1e-9, atol=1e-15)  # the same values, just fewer planes
    # one axis at a time equals interpolating the whole grid (away from the PSF's outer edge)
    from scipy import ndimage as ndi

    small = P.widefield_psf(1.2, 520, 0.05, 0.1, n=1.333, shape=(21, 21, 21))
    out, _ = rs.fit_psf(small, 0.05, 0.1, 0.1, 0.2)
    zz = 10 + np.arange(-5, 6) * 2.0
    sub = (np.arange(5) + 0.5) / 5 - 0.5
    yy = (10 + (np.arange(-5, 6)[:, None] + sub[None, :]) * 2.0).ravel()
    grid = np.meshgrid(zz, yy, yy, indexing="ij")
    dense = ndi.map_coordinates(small, grid, order=1).reshape(11, 11, 5, 11, 5).mean(axis=(2, 4))
    inner = (slice(1, -1),) * 3  # the outer voxels differ: beyond the PSF's edge it now fades to 0
    a, b = out[inner] / out[inner].sum(), dense[inner] / dense[inner].sum()
    assert np.allclose(a, b, rtol=1e-6, atol=1e-12)


def test_replay_refuses_inputs_the_record_did_not_use(tmp_path) -> None:
    from vexel.packs.fluo import io as fio
    from vexel.packs.fluo import record

    img, s = _stack_image()
    img_path = fio.write_ome_tiff(tmp_path / "img.ome.tif", img.analysed_as("max"))
    res = an.run(fio.read(img_path), s, adapt_to_image=False)
    rec_path = record.save(res, tmp_path / "x.cells.csv", image_path=img_path, workflow="cells")
    flat = tmp_path / "flat.tif"
    tifffile.imwrite(flat, np.ones(res.image.shape, np.float32))
    with pytest.raises(ValueError, match="--flat does not apply"):
        record.replay(rec_path, flat=flat)
    with pytest.raises(ValueError, match="--psf does not apply"):
        record.replay(rec_path, psf=flat)
    assert record.replay(rec_path).reproduced


def test_reading_a_tiff_does_not_keep_it_open(tmp_path) -> None:
    """fluo.read loads the pixels and closes the file (an open file is locked on Windows: a
    flat-field image or PSF could not be moved while Vexel runs)."""
    from vexel.packs.fluo import io as fio
    from vexel.readers import open_volume

    path = tmp_path / "flat.tif"
    tifffile.imwrite(path, np.ones((32, 32), np.float32))
    vol = open_volume(path)
    assert vol._closers  # the TIFF reader registers its store
    vol.close()
    assert not vol._closers
    img = fio.read(path)
    assert img.channels.shape == (1, 32, 32)
    path.rename(tmp_path / "moved.tif")  # fails on Windows while the file is still open
