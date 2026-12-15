"""Synthetic training data with a memory ceiling (docs/plan_dl_platform.md D3, gap G5).

A job's synthetic set is generated in chunks by a process pool. When it fits in the memory
budget (``VEXEL_TRAIN_MEMORY_GB``, default 2 GB) it stays in memory as before; otherwise each
chunk is appended to raw files next to the job's output (``DiskArray``) and training reads one
batch at a time (``os.pread``, or seek and read on Windows). The files are not memory-mapped: mapped pages would count
against the process, while reads go through the system's file cache, which the system can drop.

Sample ``i`` still uses seed ``seed * 1_000_003 + i``, so the data is the same in memory, on disk
and on every backend.
"""

from __future__ import annotations

import os
import shutil
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

DEFAULT_BUDGET_GB = 2.0


def budget_bytes() -> int:
    try:
        gb = float(os.environ.get("VEXEL_TRAIN_MEMORY_GB", DEFAULT_BUDGET_GB))
    except ValueError:
        gb = DEFAULT_BUDGET_GB
    return int(max(gb, 0.0) * 1e9)


_SEEK_LOCK = threading.Lock()


def _read_at(fd: int, n: int, offset: int) -> bytes:
    """``n`` bytes of ``fd`` from ``offset``. Windows has no ``os.pread``: seek and read there,
    one thread at a time, since the threads share the file position."""
    if hasattr(os, "pread"):
        return os.pread(fd, n, offset)
    with _SEEK_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, n)


class DiskArray:
    """A read-only array of fixed-shape rows in a raw file: ``a[idx]`` reads the rows ``idx``."""

    def __init__(self, path: Path, dtype: np.dtype, row_shape: tuple[int, ...], n: int) -> None:
        self.path, self.dtype, self.row_shape, self.n = Path(path), np.dtype(dtype), tuple(row_shape), n
        self.row_bytes = int(np.prod(row_shape)) * self.dtype.itemsize
        self._fd: int | None = None

    def __len__(self) -> int:
        return self.n

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.n, *self.row_shape)

    def _file(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))  # Windows opens as text otherwise
        return self._fd

    def __getitem__(self, idx) -> np.ndarray:  # noqa: ANN001
        if isinstance(idx, slice):
            idx = np.arange(self.n)[idx]
        if np.isscalar(idx):
            return self[np.array([idx])][0]
        idx = np.asarray(idx, np.int64)
        out = np.empty((len(idx), *self.row_shape), self.dtype)
        buf = out.reshape(len(idx), -1).view(np.uint8)
        fd = self._file()
        for j, i in enumerate(idx):
            if not 0 <= i < self.n:
                raise IndexError(i)
            got = _read_at(fd, self.row_bytes, int(i) * self.row_bytes)
            buf[j] = np.frombuffer(got, np.uint8)
        return out

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self) -> None:
        self.close()

    def __getstate__(self) -> dict:
        return self.__dict__ | {"_fd": None}


@dataclass
class SynthSet:
    x: np.ndarray | DiskArray  # (n, C, s, s) float16
    y: np.ndarray | DiskArray  # (n, 3 k, s, s) float16
    labels: np.ndarray | DiskArray | None  # (n, k, s, s) int32, kept only when asked for
    on_disk: bool = False


def row_bytes(task: str, size: int, labels: bool) -> int:
    from vexel.train.tasks import TASKS

    t = TASKS[task]
    k = len(t.heads)
    return size * size * (2 * t.channels + 2 * 3 * k + (4 * k if labels else 0))


def generate(n: int, size: int, seed: int, *, task: str, se_fraction: float = 0.0, workers: int = 0, labels: bool = True,
             cache_dir: Path | None = None, budget: int | None = None, log: Callable[[str], None] = lambda s: None) -> SynthSet:  # fmt: skip
    """``n`` synthetic samples of ``task``, in memory when they fit in ``budget`` bytes (or no
    ``cache_dir`` is given), else in files under ``cache_dir``."""
    from vexel.train.run import _one
    from vexel.train.tasks import TASKS

    t = TASKS[task]
    k, c = len(t.heads), t.channels
    budget = budget_bytes() if budget is None else budget
    need = n * row_bytes(task, size, labels)
    on_disk = cache_dir is not None and need > budget
    shapes = {"x": (c, size, size), "y": (3 * k, size, size), "labels": (k, size, size)}
    dtypes = {"x": np.float16, "y": np.float16, "labels": np.int32}
    keys = ["x", "y"] + (["labels"] if labels else [])
    if on_disk:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cache_dir).free
        if need > free * 0.9:
            raise OSError(f"synthetic data needs {need / 1e9:.1f} GB on disk, {free / 1e9:.1f} GB free at {cache_dir}")
        log(f"data: {need / 1e9:.1f} GB is over the memory budget ({budget / 1e9:.1f} GB): written to {cache_dir} in chunks")
        files = {key: open(cache_dir / f"{key}.raw", "wb") for key in keys}  # noqa: SIM115 - closed below
    else:
        arrays = {key: np.empty((n, *shapes[key]), dtypes[key]) for key in keys}
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    chunk = max(16, min(1024, budget // max(4 * row_bytes(task, size, True), 1) if on_disk else n or 1))
    pool = ProcessPoolExecutor(workers) if n >= 32 and workers > 1 else None
    try:
        for start in range(0, n, chunk):
            args = [(task, size, seed * 1_000_003 + i, se_fraction) for i in range(start, min(n, start + chunk))]
            out = list(pool.map(_one, args, chunksize=16)) if pool else [_one(a) for a in args]
            for j, (xi, yi, li) in enumerate(out):
                row = {"x": xi.reshape(shapes["x"]), "y": yi, "labels": li}
                for key in keys:
                    if on_disk:
                        files[key].write(np.ascontiguousarray(row[key], dtypes[key]).tobytes())
                    else:
                        arrays[key][start + j] = row[key]
    finally:
        if pool:
            pool.shutdown()
        if on_disk:
            for f in files.values():
                f.close()
    if on_disk:
        got = {key: DiskArray(cache_dir / f"{key}.raw", dtypes[key], shapes[key], n) for key in keys}
    else:
        got = arrays
    return SynthSet(got["x"], got["y"], got.get("labels"), on_disk)


CACHE_KEEP = 4  # cached sets kept (newest first): a few job sizes of the current source


def _source_hash() -> str:
    """The generator's version: a hash of the vexel package's Python files, so a set made by
    other code is never reused (each deployment with changed code makes its sets once)."""
    import hashlib

    import vexel

    h = hashlib.sha256()
    root = Path(vexel.__file__).parent
    for f in sorted(root.rglob("*.py")):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def cache_root() -> Path | None:
    """Where finished synthetic sets are kept between jobs (``VEXEL_SYNTH_CACHE``; the Modal
    worker sets it to its volume). None: no cache (the desktop makes them each time)."""
    got = os.environ.get("VEXEL_SYNTH_CACHE")
    return Path(got) if got else None


def generate_cached(n: int, size: int, seed: int, *, task: str, se_fraction: float = 0.0, workers: int = 0, labels: bool = True,
                    cache_dir: Path | None = None, log: Callable[[str], None] = lambda s: None) -> SynthSet:  # fmt: skip
    """``generate``, but a set that fits in memory is read from / saved to ``cache_root()``. The
    data is the same either way: a sample depends only on its seed and the generator's code."""
    import hashlib
    import json
    import time
    import uuid

    root = cache_root()
    if root is None or not n or n * row_bytes(task, size, labels) > budget_bytes():
        return generate(n, size, seed, task=task, se_fraction=se_fraction, workers=workers, labels=labels, cache_dir=cache_dir, log=log)
    spec = {"task": task, "n": n, "size": size, "seed": seed, "se_fraction": se_fraction, "labels": labels, "source": _source_hash()}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]
    folder = root / key
    keys = ["x", "y"] + (["labels"] if labels else [])
    if all((folder / f"{k}.npy").is_file() for k in keys):
        t = time.monotonic()
        try:
            got = {k: np.load(folder / f"{k}.npy") for k in keys}
            if all(len(v) == n for v in got.values()):
                os.utime(folder)  # recently used: kept by the pruning below
                log(f"data: {n} synthetic samples read from the cache in {time.monotonic() - t:.0f} s")
                return SynthSet(got["x"], got["y"], got.get("labels"), False)
        except (OSError, ValueError):
            pass
    got_set = generate(n, size, seed, task=task, se_fraction=se_fraction, workers=workers, labels=labels)
    try:
        tmp = root / f".tmp-{key}-{uuid.uuid4().hex[:8]}"
        tmp.mkdir(parents=True)
        for k in keys:
            np.save(tmp / f"{k}.npy", getattr(got_set, k))
        if folder.exists():  # another job saved it meanwhile
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            os.replace(tmp, folder)
        old = sorted((d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")), key=lambda d: d.stat().st_mtime, reverse=True)
        stale = [d for d in root.glob(".tmp-*") if d.stat().st_mtime < time.time() - 3600]  # left by a stopped job
        for d in old[CACHE_KEEP:] + stale:
            shutil.rmtree(d, ignore_errors=True)
    except OSError as e:  # the cache is a convenience: training goes on
        log(f"data: not cached ({e})")
    return got_set


__all__ = ["CACHE_KEEP", "DEFAULT_BUDGET_GB", "DiskArray", "SynthSet", "budget_bytes", "cache_root", "generate", "generate_cached", "row_bytes"]
