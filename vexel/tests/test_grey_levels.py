"""Training regions are scaled by the grey levels of the whole image they were cut from, as the
trained model scales the whole image when it is used (docs/eval_retraining.md)."""

from __future__ import annotations

import numpy as np

from test_particle_classes import _record_with_classes, _two_kinds
from vexel.runtime.instances import grey_levels, image_levels, normalise


def _bright_corner() -> tuple[np.ndarray, list]:
    """An image whose brightest part (a contaminated corner) lies outside most training regions."""
    img, discs = _two_kinds()
    img = img.copy()
    img[-24:, -24:] = img.max() * 2
    return img, discs


def test_region_scaled_by_its_image_equals_the_whole_image_there():
    img, _ = _bright_corner()
    lv = grey_levels(img)
    with image_levels(lv):
        cut = normalise(img[20:90, 10:80])
    assert np.array_equal(cut, normalise(img)[20:90, 10:80]) and not np.allclose(cut, normalise(img[20:90, 10:80]))
    two = np.stack([img, img * 7])
    with image_levels(lv):  # known levels are for one channel: several keep their own
        assert np.allclose(normalise(two)[0], normalise(two)[1], atol=1e-5)
    assert not np.allclose(normalise(img[20:90, 10:80]), cut)  # nothing left behind


def test_training_samples_and_the_training_set_keep_the_image_levels(tmp_path):
    from vexel.packs.sem import annotate
    from vexel.train import bundle as B
    from vexel.train.roi_finetune import RoiSample, _normalise_rois
    from vexel.train.trainset import TrainSet

    img, discs = _bright_corner()
    ms = _record_with_classes(img, discs)
    train, test, _ = annotate.split_samples(ms, img)
    want = grey_levels(np.asarray(img, np.float32))
    assert train and test and all(np.allclose(s.levels, want, rtol=1e-3) for s in train + test)
    ts = TrainSet.open(path=tmp_path / "set")
    ts.add("a" * 64, "a.tif", annotate.region_items(ms, img), license="own", customer=False, class_names=["大颗粒", "小颗粒"])
    assert all(np.allclose(s.levels, want, rtol=1e-3) for s in TrainSet.open(path=tmp_path / "set").samples("train"))
    b = B.Bundle("sem_particles", ["particles"], "own", False, [B.Sample(s.image, s.labels, levels=s.levels) for s in train])
    back = B.read(tmp_path / "b.zip", B.write(tmp_path / "b.zip", b), "sem_particles")  # cloud training gets them too
    assert np.allclose(back.samples[0].levels, want, rtol=1e-3)
    s = train[0]
    h, w = s.image.shape
    lo, hi = s.levels
    a, plain = (_normalise_rois([RoiSample("r", (0, 0, w, h), s.image, s.labels["particles"], levels=lv)], False, None)[0].image for lv in (s.levels, None))
    assert np.allclose(a, np.clip((s.image - lo) / (hi - lo), -0.5, 1.5), atol=1e-5) and not np.allclose(a, plain)


def test_the_models_cache_tells_the_levels_apart():
    """The same region with and without its image's levels: two different inputs to the network."""
    from vexel.runtime.model_store import OnnxInstances

    class Net:
        def maps(self, a: np.ndarray) -> np.ndarray:
            return normalise(a)[None]

    m = OnnxInstances.__new__(OnnxInstances)
    m._net, m._last, m.tile, m.overlap = Net(), None, 512, 64
    a = _two_kinds()[0][:60, :60]
    own = m.predict(a, False)
    with image_levels((0.0, 1000.0)):
        other = m.predict(a, False)
    assert not np.allclose(own, other) and np.array_equal(m.predict(a, False), own)
