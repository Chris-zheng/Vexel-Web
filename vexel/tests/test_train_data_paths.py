"""The two faster data paths of online training (docs/plan_dl_platform.md 6.5, N7): training rows
kept on the device (``Pool.on_device``) and synthetic sets kept between jobs
(``store.generate_cached``). Both must give exactly the data of the plain path."""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vexel.train import store
from vexel.train.loop import Part, Pool
from vexel.train.run import class_extras


def _pool() -> Pool:
    rng = np.random.default_rng(0)
    syn = Part(rng.random((7, 1, 16, 16)).astype(np.float16), rng.random((7, 3, 16, 16)).astype(np.float16), np.ones((7, 1), np.float32))
    y5 = np.concatenate([rng.random((3, 3, 16, 16)), np.broadcast_to(class_extras(np.full((16, 16), 2), (16, 16)), (3, 2, 16, 16))], 1)
    real = Part(rng.random((3, 1, 16, 16)).astype(np.float16), y5.astype(np.float16), np.array([[1], [0], [1]], np.float32), repeat=4)
    return Pool([syn, real])


def test_device_pool_gives_the_same_batches():
    pool = _pool()
    dp = pool.on_device("cpu", max_bytes=1 << 30)
    assert dp is not None and len(dp) == len(pool) == 7 + 12
    for idx in (np.arange(len(pool)), np.array([0, 6, 7, 11, 18]), np.array([3, 15])):
        x0, y0, m0 = pool.batch(idx)
        x1, y1, m1 = dp.batch(idx)
        assert np.array_equal(x0, x1.numpy()) and np.array_equal(y0, y1.numpy()) and np.array_equal(m0, m1.numpy())
        assert x1.dtype == torch.float32 and y1.shape[1] == 5


def test_device_pool_declines_what_it_cannot_hold():
    pool = _pool()
    assert pool.on_device("cpu", max_bytes=100) is None  # too big for the budget
    assert pool.on_device("cpu") is None  # no budget off the GPU: fit keeps the plain path there
    pool.parts.append(Part(np.zeros((1, 1, 8, 8), np.float16), np.zeros((1, 3, 8, 8), np.float16), np.ones((1, 1), np.float32)))
    assert pool.on_device("cpu", max_bytes=1 << 30) is None  # crops of another size
    assert Pool().on_device("cpu", max_bytes=1 << 30) is None


def test_synthetic_sets_are_cached_and_identical(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_SYNTH_CACHE", str(tmp_path / "cache"))
    logs: list[str] = []
    a = store.generate_cached(4, 64, 3, task="sem_particles", se_fraction=0.5, workers=1, labels=True, log=logs.append)
    assert not any("from the cache" in s for s in logs)
    b = store.generate_cached(4, 64, 3, task="sem_particles", se_fraction=0.5, workers=1, labels=True, log=logs.append)
    assert any("from the cache" in s for s in logs)
    plain = store.generate(4, 64, 3, task="sem_particles", se_fraction=0.5, workers=1)
    for got in (a, b):
        assert np.array_equal(got.x, plain.x) and np.array_equal(got.y, plain.y) and np.array_equal(got.labels, plain.labels)
    # another seed is another set; only the newest CACHE_KEEP are kept
    monkeypatch.setattr(store, "CACHE_KEEP", 2)
    for seed in (4, 5):
        store.generate_cached(2, 64, seed, task="sem_particles", workers=1, labels=False)
    kept = [d for d in (tmp_path / "cache").iterdir() if not d.name.startswith(".")]
    assert len(kept) == 2


def test_no_cache_without_the_setting_or_over_the_memory_budget(tmp_path, monkeypatch):
    monkeypatch.delenv("VEXEL_SYNTH_CACHE", raising=False)
    assert store.cache_root() is None
    store.generate_cached(2, 64, 0, task="sem_particles", workers=1)
    monkeypatch.setenv("VEXEL_SYNTH_CACHE", str(tmp_path / "c"))
    monkeypatch.setenv("VEXEL_TRAIN_MEMORY_GB", "0.000001")
    store.generate_cached(2, 64, 0, task="sem_particles", workers=1, cache_dir=tmp_path / "disk")
    assert not (tmp_path / "c").exists() or not os.listdir(tmp_path / "c")
