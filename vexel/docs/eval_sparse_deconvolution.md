# Sparse deconvolution: evaluation (2026-12-25)

荧光细胞 ② 预处理 → 反卷积 now has a fourth method, **稀疏反卷积** (sparse deconvolution; Zhao, Li et al., *Nat. Biotechnol.* 40, 606–617, 2022). It runs in two steps:

1. A sparse-Hessian reconstruction without the PSF: continuous structures, a mostly dark background.
2. Richardson–Lucy with the PSF.

The code is in `src/vexel/ops/prep/sparse.py` and the step in `packs/fluo/restore.py`. The method is our own implementation of the paper's model, solved by split Bregman. It is not a port of the authors' code.

Two parts of the paper are left out:

- The ×2 upsampling. The result keeps the pixel grid, so measurements keep their pixel size.
- The wavelet background. ② 均一化/去背景 does the background instead.

## Settings

| Setting | Default | In the form |
|---|---|---|
| 保真度 (fidelity) | 0 = automatic: 0.8 ÷ the relative noise, kept within 5–1000 | yes |
| 稀疏度 (sparsity) | 0.02: the ℓ1 weight relative to fidelity | yes |
| 迭代次数 (Richardson–Lucy iterations) | 30, the same setting RL uses | yes |
| Hessian iterations | 50 | no (records only) |
| z 连续性 (z continuity) | 1 | no (records only) |

Sparsity is relative to fidelity, so 0.02 means roughly "dim signal below 2 % of the bright end is pushed to 0". The paper's defaults of 150 and 10 correspond to 0.067.

The image is scaled by its 99.9th percentile, so the same values work for 8-, 12- and 16-bit data.

## Accuracy

`scripts/eval_sparse_decon.py` builds 384² synthetic images of 25 filaments and 150 puncta, plus two lines 4 px apart. The PSF is a Gaussian with σ = 2 px. Poisson noise is added, then the offset is subtracted.

Each cell gives the error first: RMS against the truth blurred by σ = 0.7 px, relative to that reference's standard deviation. Lower is better.

After the slash comes the dip between the two close lines. Above 0 means the two lines are told apart.

| Peak photons | RL 30 | RL 100 | **sparse 0.02 + RL 30 (default)** | sparse 0.05 + RL 30 | sparse 0.02 + RL 100 |
|---|---|---|---|---|---|
| 20 | 0.811 / −0.65 | 0.891 / −0.74 | **0.813** / −0.43 | 0.735 / −0.42 | 0.806 / −0.53 |
| 50 | 0.589 / +0.02 | 0.631 / +0.43 | **0.563** / −0.08 | 0.440 / −0.04 | 0.536 / +0.26 |
| 200 | 0.347 / +0.04 | 0.350 / +0.49 | **0.305** / +0.04 | 0.333 / −0.01 | 0.370 / +0.53 |
| 500 | 0.287 / +0.07 | 0.293 / +0.53 | **0.268** / +0.08 | 0.318 / +0.01 | 0.395 / +0.58 |
| 2000 | 0.259 / +0.09 | 0.283 / +0.54 | **0.254** / +0.10 | 0.335 / +0.02 | 0.508 / +0.62 |

What the table shows:

- **The default is never worse than RL 30.** The error is lower from 50 to 2000 photons and the same at 20. The gain is in noise: the dip, which measures separation of the close lines, is the same as RL 30's.
- **Stronger sparsity (0.05) helps only very noisy images.** At 20–50 photons it is the best column. At 500 photons and above, it pushes faint filaments to 0.
- **More iterations sharpen.** At 100 iterations the dip rises to +0.5…+0.6 for both methods. Against the 0.7 px reference, the error then rises at high photon counts, because the points come out sharper than the reference. For close structures, more iterations after the sparse step are the way to go. Plain RL 100 is noisier at low photon counts (0.631 vs 0.536 at 50 photons).
- **The Hessian step alone is a good denoiser.** At 200 photons it has 0.6× the error of the raw image and beats a 1 px Gaussian blur (`tests/test_sparse_decon.py`).

The best fidelity for the Hessian step was measured at each noise level. It was 0.5–1.0 divided by the relative noise, which is where the automatic rule comes from:

| Photons | Relative noise | Best fidelity |
|---|---|---|
| 20 | 0.087 | 10 |
| 50 | 0.050 | 20 |
| 200 | 0.015 | 40 |
| 500 | 0.012 | 80 |
| 2000 | 0.003 | 160 |

**Not yet tested on real images.** No real confocal or widefield stack has been run through it. The synthetic PSF is Gaussian, not the microscope's.

## Speed and memory

These figures are for the Hessian step with 50 iterations on one channel, on an M-series laptop. Richardson–Lucy comes on top: 0.1 s for 1024² and 30 iterations.

| Image | Time | Peak memory |
|---|---|---|
| 1024² | 0.75 s | 0.07 GB |
| 2048² | 1.4 s | 0.21 GB |
| 40 × 512² | 8.6 s | 0.9 GB |
| 40 × 1024² | 34 s | 3.6 GB (23× the stack) |

The first version took 7.4 s for 1024² and 100 iterations. Writing each Bregman update as one clip made it 8× faster, with identical results. 50 iterations reach nearly all the gain of 100. With the default followed by RL 30, the error at 200 photons was 0.330 / 0.319 / 0.312 / 0.305 / 0.299 for 10 / 20 / 30 / 50 / 100 Hessian iterations, and 0.274 / 0.271 / 0.268 / 0.267 for 20 / 30 / 50 / 100 at 500 photons.

## A fix found on the way

Richardson–Lucy diverged on images with large exact-zero regions. That is what the sparse step leaves, and an offset-subtracted image clipped at 0 can have it too. Where the estimate had gone to 0, the FFT's rounding made the blurred estimate slightly negative. Dividing by it sent the values to ±1e24 within 60 iterations, and to NaN by 100.

The blurred estimate is now kept above 10⁻⁶ × the image mean, and the estimate is kept ≥ 0 (`ops/prep/decon.py`). On ordinary images nothing changes: the existing restoration and SEM deconvolution tests pass unchanged.

## Open

- Run it on a real confocal stack and a real widefield image, compare with RL and Wiener, and decide whether 0.02 stays the default.
- SEM's 反卷积 does not offer it. The method was made for fluorescence, where light is sparse on a dark background.
- The ② preview runs it on the whole shown picture. A 2048² channel takes about 2 s per change. This adds to the case for the manual 「运行反卷积」 button proposed earlier.
