"""1,000-frame continuous soak test checking memory stability and zero monotonic leak (P2 M2.4)."""

from __future__ import annotations

import gc
import json
import time
import tracemalloc
from typing import Any

import numpy as np


def run_soak_test(n_frames: int = 1000) -> dict[str, Any]:
    from vexel.packs.sem.objects import particles

    rng = np.random.default_rng(2026)
    base = np.full((96, 96), 25, dtype=np.uint8)
    yy, xx = np.ogrid[:96, :96]
    base[(yy - 32) ** 2 + (xx - 32) ** 2 <= 10**2] = 210
    base[(yy - 64) ** 2 + (xx - 64) ** 2 <= 12**2] = 200

    # Warm-up imports and caches
    for _ in range(5):
        particles(base)
    gc.collect()

    tracemalloc.start()
    t0 = time.perf_counter()
    mem_samples: list[int] = []
    for i in range(n_frames):
        frame = np.clip(base.astype(np.int16) + rng.integers(-2, 3, size=base.shape), 0, 255).astype(np.uint8)
        res = particles(frame)
        assert len(res["particles"]) == 2
        if (i + 1) % 200 == 0:
            gc.collect()
            cur, _peak = tracemalloc.get_traced_memory()
            mem_samples.append(cur)
    elapsed = time.perf_counter() - t0
    cur_end, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    first_mem = max(mem_samples[0], 1) if mem_samples else max(cur_end, 1)
    net_growth_bytes = (mem_samples[-1] - first_mem) if len(mem_samples) >= 2 else 0
    growth_ratio = net_growth_bytes / first_mem
    return {
        "n_frames": n_frames,
        "elapsed_s": round(elapsed, 3),
        "mem_samples_bytes": mem_samples,
        "peak_bytes": peak,
        "net_growth_bytes": net_growth_bytes,
        "net_growth_ratio": round(growth_ratio, 4),
        "ok": net_growth_bytes < 512 * 1024 or growth_ratio < 0.15,
    }


if __name__ == "__main__":
    rep = run_soak_test()
    print(json.dumps(rep, indent=2))
    if not rep["ok"]:
        raise SystemExit(1)
