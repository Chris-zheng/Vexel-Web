"""Sparse deconvolution against Richardson–Lucy on synthetic filaments and puncta
(docs/eval_sparse_deconvolution.md). Run: ``python scripts/eval_sparse_decon.py``.

Truth: 25 random lines and 150 points (1–3×) on 384², plus two parallel lines 4 px apart;
blurred by a Gaussian PSF σ = 2 px, scaled to ``photons``, +5 offset, Poisson noise, offset
subtracted and clipped at 0 (as ② 预处理 does). Error: RMS against the truth blurred by
σ = 0.7 px, after matching the total intensity, divided by that reference's standard deviation.
Dip: 1 − (the value between the two close lines) / (the lower of the two lines); above 0 the
lines are told apart."""

from __future__ import annotations

import time

import numpy as np
from scipy import ndimage as ndi

from vexel.ops.prep import decon, sparse
from vexel.ops.prep.psf import gaussian_psf

N = 384


def truth(rng: np.random.Generator) -> np.ndarray:
    t = np.zeros((N, N), np.float32)
    for _ in range(25):
        y0, x0 = rng.uniform(0, N, 2)
        ang, length = rng.uniform(0, np.pi), rng.uniform(60, 200)
        s = np.linspace(0, length, int(length * 3))
        ys, xs = (y0 + s * np.sin(ang)).astype(int), (x0 + s * np.cos(ang)).astype(int)
        ok = (ys >= 0) & (ys < N) & (xs >= 0) & (xs < N)
        t[ys[ok], xs[ok]] = 1.0
    for _ in range(150):
        y, x = rng.integers(0, N, 2)
        t[y, x] = rng.uniform(1, 3)
    t[300:360, 40] = 1
    t[300:360, 44] = 1
    return t


def main() -> None:
    rng = np.random.default_rng(0)
    t = truth(rng)
    k = gaussian_psf(2.0)
    ref = ndi.gaussian_filter(t, 0.7)

    def score(x: np.ndarray) -> tuple[float, float]:
        x = x / max(float(x.sum()), 1e-9) * float(ref.sum())
        prof = x[300:360, 36:49].mean(0)
        return float(np.sqrt(np.mean((x - ref) ** 2)) / ref.std()), float(1 - prof[6] / max(min(prof[4], prof[8]), 1e-9))

    runs = {
        "RL 30": lambda img: decon.richardson_lucy(img, k, 30),
        "RL 100": lambda img: decon.richardson_lucy(img, k, 100),
        "sparse 0 + RL 30": lambda img: sparse.sparse_deconvolution(img, k, 30, sparsity=0),
        "sparse 0.02 + RL 30 (default)": lambda img: sparse.sparse_deconvolution(img, k, 30),
        "sparse 0.05 + RL 30": lambda img: sparse.sparse_deconvolution(img, k, 30, sparsity=0.05),
        "sparse 0.02 + RL 100": lambda img: sparse.sparse_deconvolution(img, k, 100),
    }
    print("photons | auto fidelity | " + " | ".join(runs))
    for photons in (20, 50, 200, 500, 2000):
        clean = ndi.convolve(t, k, mode="reflect") * photons
        img = np.maximum(rng.poisson(clean + 5).astype(np.float32) - 5, 0)
        cells = []
        for fn in runs.values():
            t0 = time.time()
            e, d = score(fn(img))
            cells.append(f"{e:.3f} / {d:+.2f} ({(time.time() - t0) * 1000:.0f} ms)")
        print(f"{photons} | {sparse.auto_fidelity(img):.0f} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
