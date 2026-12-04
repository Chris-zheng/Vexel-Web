"""SEM particles that are not uniformly bright or dark: the appearance check and the method it
recommends, the edge barrier on separate particles, the physical SE synthetic images, the
outer-edge rule and SAM refinement (docs/sem_segmentation_review.md, proposals 1-5)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("skimage")


def _se(material: float, *, seed: int = 0, interaction: float = 1.0, power: float = 1.0, layout: str = "isolated", coverage: float = 0.15,
        size: int = 384, invert: bool = False, se: bool = True) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """A secondary-electron image of spheres (exact labels): ``material`` the particles' yield over
    the substrate's (below 1: centres darker than the substrate); ``se`` False: the classic
    look (each particle filled, weak rims)."""
    import vexel.synthetic.particles as SP

    spec = SP.SampleSpec(layout, 30.0, 0.15, coverage, 1.0, 0.0, invert, 0.6, 0.02, 0.0, seed, se, material, power, interaction)
    parts = SP._layout(np.random.default_rng(seed), spec, size, size)
    img, lab = SP.render(size, size, parts, spec, np.random.default_rng(seed + 1))
    return img, SP._clean(lab)


@pytest.mark.parametrize(("se", "invert", "kind", "preset", "extra"), [
    (True, False, "bright_rim", "particles_rim", {"rim_polarity": "bright_rim"}),
    (True, True, "dark_rim", "particles_rim", {"rim_polarity": "dark_rim"}),
    (False, False, "filled_bright", "particles_edge", {"feature": "bright"}),
    (False, True, "filled_dark", "particles", {"feature": "dark"}),
])  # fmt: skip
def test_appearance_names_how_particles_look_and_the_method(se, invert, kind, preset, extra):
    from vexel.packs.sem.appearance import appearance, recommendation

    img, lab = _se(0.75, invert=invert, se=se)
    app = appearance(img)
    assert app.kind == kind, app
    assert app.diameter is not None and 0.75 < app.diameter / 30.0 < 1.35
    key, params, why = recommendation(app)
    assert key == preset and extra.items() <= params.items() and why


def test_appearance_is_unclear_on_texture():
    from vexel.packs.sem.appearance import appearance, recommendation

    rng = np.random.default_rng(0)
    app = appearance(rng.normal(0.5, 0.1, (256, 256)).astype(np.float32))
    assert app.kind == "unclear" and recommendation(app) is None


def test_plan_recommends_the_ring_method_for_bright_rims_with_dark_centres():
    from vexel.packs.sem.plan import make_plan

    img, _ = _se(0.75, layout="mixed", coverage=0.25)
    plan = make_plan(img, trial_run=False, models=False)
    assert plan.preset == "particles_rim" and plan.params["separation"] == "rim" and plan.params["rim_polarity"] == "bright_rim"
    assert plan.appearance["kind"] == "bright_rim" and any("环形颗粒" in r for r in plan.reasons)


def test_adapt_takes_the_rim_polarity_from_the_appearance():
    from vexel.packs.sem.adapt import adapt
    from vexel.packs.sem.analysis import PRESETS

    img, _ = _se(0.75, invert=True)
    ad = adapt(PRESETS["particles_rim"], img)
    assert ad.preset.params["rim_polarity"] == "dark_rim"
    assert any(c.after == "dark_rim" and "暗边亮心" in c.why for c in ad.changes)


def test_edge_barrier_finds_separate_particles():
    """It used to find none: its cues were scaled over the whole image, mostly background."""
    from vexel.packs.sem.annotate import evaluate
    from vexel.packs.sem.segment import edge_labels

    img, lab = _se(1.0, se=False)
    assert evaluate(edge_labels(img, min_diameter=10.0), lab)["f1"] >= 0.8


def test_packed_particles_preset_is_named_for_crystals_and_points_to_rings():
    from vexel.packs.sem.analysis import PRESETS

    pr = PRESETS["particles_edge"]
    assert pr.label == "叠压晶体（亮边）" and pr.short == "叠压晶体" and "环形颗粒" in pr.help


def test_synthetic_se_samples_keep_old_seeds_and_vary_the_centre():
    from vexel.synthetic.particles import sample

    a, la, sa = sample(96, 3)
    b, lb, sb = sample(96, 3, se_fraction=0.0)
    assert np.array_equal(a, b) and np.array_equal(la, lb) and not sa.se
    specs = [sample(96, s, se_fraction=1.0)[2] for s in range(30)]
    assert all(s.se for s in specs)
    mats = [s.material for s in specs]
    assert min(mats) < 0.9 and max(mats) > 1.15  # centres darker than the substrate and brighter


def test_training_jobs_carry_the_se_share():
    from vexel.train.job import SE_FRACTION, example, parse

    assert example().synthetic["se_fraction"] == SE_FRACTION
    old = parse({"format": "vexel-train-job/1", "id": "old", "task": "sem_particles", "model": {"arch": "unet_s"},
                 "data": {"synthetic": {"n_train": 10, "n_val": 2, "size": 64, "seed": 0}}})  # fmt: skip
    assert old.synthetic.get("se_fraction", 0.0) == 0.0  # an old job's data stays as it was


def test_outer_edge_rule_keeps_the_diameter_across_voltages():
    """The same particles at a short and a long interaction range (low and high kV): with the
    rule, their diameters stay within 6 %; the method's own outline drifts outwards."""
    from vexel.packs.sem.edges import outer_edge
    from vexel.packs.sem.segment import rim_labels

    def diameters(interaction: float, rule: bool) -> np.ndarray:
        img, lab = _se(0.75, interaction=interaction, power=0.8 if interaction < 1 else 1.3)
        found = rim_labels(img, polarity="bright_rim", min_diameter=10.0)[0]
        if rule:
            found, info = outer_edge(img, found)
            assert info["redrawn"] > 0 and "1/4" in info["rule"]
        out = []
        for j in range(1, lab.max() + 1):
            ids, n = np.unique(found[lab == j], return_counts=True)
            n, ids = n[ids > 0], ids[ids > 0]
            out.append(2 * np.sqrt((found == ids[np.argmax(n)]).sum() / np.pi) if len(ids) else np.nan)
        return np.array(out)

    lo, hi = diameters(0.5, True), diameters(3.0, True)
    ok = ~np.isnan(lo) & ~np.isnan(hi)
    assert ok.sum() >= 10 and np.median(np.abs(hi[ok] - lo[ok]) / lo[ok]) < 0.06


class _FakeSam:
    """Stands in for SAM: answers each prompt with a disc of ``grow`` times the box's half size
    around the positive point (as 256 x 256 logits over the crop)."""

    ref = "fake-sam@1"

    def __init__(self, grow: float, quality: float = 0.9) -> None:
        self.grow, self.quality, self.calls = grow, quality, 0

    def decode(self, image, points, labels, *, crop, gain=None):  # noqa: ANN001, ANN201
        self.calls += 1
        x0, y0, x1, y1 = crop
        (px, py), (bx0, by0), (bx1, by1) = points
        r = self.grow * 0.5 * min(bx1 - bx0, by1 - by0) / 1.3  # the box was padded by about 15 % a side
        g = (np.arange(256) + 0.5) / 256
        yy, xx = np.meshgrid(y0 + g * (y1 - y0), x0 + g * (x1 - x0), indexing="ij")
        disc = (r - np.hypot(xx - px, yy - py)).astype(np.float32)
        return np.stack([disc, disc - 3, disc + 3]), np.array([self.quality, 0.3, 0.2], np.float32)


def test_sam_refinement_redraws_outlines_and_keeps_doubtful_ones():
    from vexel.packs.sem.refine import refine
    from vexel.packs.sem.segment import rim_labels

    img, lab = _se(0.75)
    found = rim_labels(img, polarity="bright_rim", min_diameter=10.0)[0]
    n = int(found.max())
    r = refine(_FakeSam(1.0), img, found)
    assert r.changed >= 0.8 * n and r.labels.max() <= n and r.crops >= 1
    far = refine(_FakeSam(3.0), img, found)  # outlines three times too large: none accepted
    assert far.changed == 0 and far.kept > 0 and np.array_equal(far.labels > 0, found > 0)
    unsure = refine(_FakeSam(1.0, quality=0.3), img, found)
    assert unsure.changed == 0


def test_particle_measurement_notes_sam_and_the_edge_rule(monkeypatch):
    import vexel.runtime.prompt as P
    from vexel.packs.sem.analysis import particle_base_labels

    img, _ = _se(0.75)
    p = {"model": "", "separation": "rim", "rim_polarity": "bright_rim", "rim_width": 3.0, "rim_gap": 2.0, "min_diameter": 10.0,
         "rim_sensitivity": 0.5, "rim_merge": 0.0, "feature": "bright", "refine_sam": True, "edge_rule": "outer"}  # fmt: skip
    monkeypatch.setattr(P, "load", lambda ref=None: _FakeSam(1.0))
    notes: list[str] = []
    labels, _c = particle_base_labels(img, None, p, notes)
    assert labels is not None and labels.max() > 5
    assert any("fake-sam@1" in n for n in notes) and any(n.startswith("边界：外缘统一定义") for n in notes)
    monkeypatch.setattr(P, "load", lambda ref=None: None)
    notes = []
    particle_base_labels(img, None, p, notes)
    assert any("没有导入 Segment Anything" in n for n in notes)


def test_benchmark_scores_methods_on_outlined_images(tmp_path):
    from PIL import Image

    from vexel.packs.sem import benchmark as B

    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for i, (material, se) in enumerate([(0.75, True), (1.0, False)]):
        img, lab = _se(material, seed=i, se=se, size=256)
        a = img - img.min()
        Image.fromarray((255 * a / a.max()).astype(np.uint8)).save(tmp_path / "images" / f"s{i}.png")
        Image.fromarray(lab.astype(np.uint16)).save(tmp_path / "labels" / f"s{i}.png")
    scores = B.run(tmp_path, log=lambda _m: None)
    assert [s.name for s in scores] == ["s0.png", "s1.png"]
    assert scores[0].appearance == "bright_rim" and scores[0].recommended == "环形·亮边"
    assert scores[0].scores["环形·亮边"]["f1"] > 0.8 > scores[0].scores["颗粒·暗"]["f1"]
    sm = B.summary(scores)
    assert sm["images"] == 2 and sm["recommended"]["images"] == 2 and "叠压晶体·亮" in sm["methods"]
    B.write(scores, tmp_path / "out.json")
    assert (tmp_path / "out.json").stat().st_size > 100


def test_benchmark_reads_a_training_bundle(tmp_path):
    from vexel.packs.sem import benchmark as B
    from vexel.train.bundle import Bundle, Sample, write

    samples = []
    for i in range(2):
        img, lab = _se(0.75, seed=i, size=256)
        samples.append(Sample(img, {"particles": lab}, f"a{i}.tif A1 region [0, 0, 256, 256], 0 correction(s), checked"))
    write(tmp_path / "b.zip", Bundle("sem_particles", ["particles"], "test", False, samples, "test"))
    scores = B.run(tmp_path / "b.zip", log=lambda _m: None)
    assert [s.name for s in scores] == ["a0.tif #1", "a1.tif #2"] and scores[0].scores["环形·亮边"]["f1"] > 0.8
