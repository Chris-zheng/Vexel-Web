// ---------------------------------------------------------------------------
// Multi-Scale Feature Fusion Adaptive Preprocessing
//   O(W*H) integral-image 3-scale (fine / mid / coarse) local contrast &
//   bandpass structure fusion with MAD noise-gating and dynamic-range
//   auto-adaptation for low-contrast microscopy & SEM specimens.
// ---------------------------------------------------------------------------

export interface LowContrastAssessment {
  p05: number;
  p50: number;
  p95: number;
  dynamicRange: number;
  globalStd: number;
  noiseSigma: number;
  contrastToNoise: number;
  isLowContrast: boolean;
  adaptiveGain: number; // [0.28 .. 1.0], higher for lower-contrast inputs
}

export interface MultiScaleFusionOptions {
  baseScalePx?: number;
  detailWeight?: number;
  noiseSuppression?: number;
  fusionStrength?: number;
  autoAdapt?: boolean;
}

export interface MultiScaleFusionStats {
  scales: [number, number, number];
  beforeDynamicRange: number;
  afterDynamicRange: number;
  noiseSigma: number;
  effectiveBlend: number;
  isLowContrast: boolean;
  autoAdapt: boolean;
}

export interface MultiScaleFusionResult {
  gray: Float32Array;
  stats: MultiScaleFusionStats;
}

/**
 * Deterministic contrast & noise-floor telemetry over the active working FOV.
 * Uses strided percentile sampling and 2D Laplacian MAD for robust shot-noise estimation.
 */
export function assessLowContrastScore(
  src: Float32Array,
  w: number,
  cropRows: number
): LowContrastAssessment {
  const rows = Math.max(1, Math.min(cropRows, Math.floor(src.length / Math.max(1, w))));
  const totalN = w * rows;
  if (totalN === 0) {
    return {
      p05: 0,
      p50: 127.5,
      p95: 255,
      dynamicRange: 255,
      globalStd: 64,
      noiseSigma: 2,
      contrastToNoise: 127.5,
      isLowContrast: false,
      adaptiveGain: 0.35,
    };
  }

  // Strided sample for deterministic percentiles & mean/std (<= ~65k samples)
  const stride = Math.max(1, Math.floor(totalN / 65536));
  const samples: number[] = [];
  let sum = 0;
  let sum2 = 0;
  for (let i = 0; i < totalN; i += stride) {
    const v = src[i];
    samples.push(v);
    sum += v;
    sum2 += v * v;
  }
  samples.sort((a, b) => a - b);
  const n = Math.max(1, samples.length);
  const p05 = samples[Math.min(n - 1, Math.floor(n * 0.05))];
  const p50 = samples[Math.min(n - 1, Math.floor(n * 0.5))];
  const p95 = samples[Math.min(n - 1, Math.floor(n * 0.95))];
  const dynamicRange = Math.max(0, p95 - p05);
  const mean = sum / n;
  const globalStd = Math.sqrt(Math.max(0, sum2 / n - mean * mean));

  // Robust shot-noise estimation via normalized 2D Laplacian MAD
  const lapSamples: number[] = [];
  const stepY = Math.max(1, Math.floor(rows / 160));
  const stepX = Math.max(1, Math.floor(w / 160));
  if (w >= 3 && rows >= 3) {
    for (let y = 1; y < rows - 1; y += stepY) {
      const row = y * w;
      for (let x = 1; x < w - 1; x += stepX) {
        const lap =
          Math.abs(
            4 * src[row + x] -
              src[row + x - 1] -
              src[row + x + 1] -
              src[row - w + x] -
              src[row + w + x]
          ) * 0.25;
        lapSamples.push(lap);
      }
    }
  }
  let noiseSigma = 2.0;
  if (lapSamples.length > 0) {
    lapSamples.sort((a, b) => a - b);
    const medLap = lapSamples[Math.floor(lapSamples.length * 0.5)];
    // Convert MAD of (Laplacian/4) to Gaussian noise sigma (sqrt(20)/4 ≈ 1.118)
    noiseSigma = Math.max(0.5, (medLap * 1.4826) / 1.118);
  }

  const contrastToNoise = dynamicRange / Math.max(noiseSigma, 1.0);
  const isLowContrast = dynamicRange < 92 || globalStd < 26 || contrastToNoise < 9.5;

  // Smooth adaptive gain: high (~1.0) on compressed low-contrast images, gentle (~0.32) on wide-DR images
  const drDeficit = Math.max(0, Math.min(1, (155 - dynamicRange) / 110));
  const stdDeficit = Math.max(0, Math.min(1, (48 - globalStd) / 34));
  const deficit = Math.max(drDeficit, stdDeficit * 0.9);
  const adaptiveGain = Number((0.32 + 0.68 * deficit).toFixed(3));

  return {
    p05,
    p50,
    p95,
    dynamicRange,
    globalStd,
    noiseSigma,
    contrastToNoise,
    isLowContrast,
    adaptiveGain,
  };
}

/**
 * Multi-Scale Feature Fusion Adaptive Preprocessing:
 * Extracts fine / mid / coarse local statistics & bandpass DoB structure cues via O(W*H)
 * summed-area tables, gates flat background noise using MAD noise-floor estimation, and
 * adaptively weights scales per pixel to lift low-contrast specimens cleanly for segmentation.
 */
export function applyMultiScaleAdaptiveFusion(
  src: Float32Array,
  w: number,
  h: number,
  cropRows: number,
  options: MultiScaleFusionOptions = {}
): MultiScaleFusionResult {
  const out = new Float32Array(src);
  const rows = Math.max(1, Math.min(h, cropRows));

  const baseScalePx = Math.max(6, Math.min(48, Math.round(options.baseScalePx ?? 16)));
  const detailWeight = Math.max(0, Math.min(1, Number(options.detailWeight ?? 0.45)));
  const noiseSuppression = Math.max(0.1, Math.min(1, Number(options.noiseSuppression ?? 0.55)));
  const fusionStrength = Math.max(0.1, Math.min(1, Number(options.fusionStrength ?? 0.78)));
  const autoAdapt = options.autoAdapt !== false;

  const rFine = Math.max(2, Math.round(baseScalePx * 0.35));
  const rMid = Math.max(rFine + 2, baseScalePx);
  const rCoarse = Math.min(96, Math.max(rMid + 6, Math.round(baseScalePx * 2.25)));

  const before = assessLowContrastScore(src, w, rows);
  const effectiveBlend = autoAdapt
    ? Math.max(0.12, Math.min(1.0, fusionStrength * (0.38 + 0.62 * before.adaptiveGain)))
    : fusionStrength;

  // Mild 3x3 binomial pre-smooth (edge-preserving, suppresses 1px shot noise spikes)
  const baseBuf = new Float32Array(w * rows);
  for (let y = 0; y < rows; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < rows ? y + 1 : rows - 1;
    const r0 = ym * w;
    const r1 = y * w;
    const r2 = yp * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;
      baseBuf[r1 + x] =
        (src[r0 + xm] +
          2 * src[r0 + x] +
          src[r0 + xp] +
          2 * src[r1 + xm] +
          4 * src[r1 + x] +
          2 * src[r1 + xp] +
          src[r2 + xm] +
          2 * src[r2 + x] +
          src[r2 + xp]) *
        0.0625;
    }
  }

  // Build O(W*H) 2D summed-area tables over baseBuf for I and I^2
  const stride = w + 1;
  const sat1 = new Float64Array(stride * (rows + 1));
  const sat2 = new Float64Array(stride * (rows + 1));
  for (let y = 0; y < rows; y++) {
    let rowS1 = 0;
    let rowS2 = 0;
    const srcRow = y * w;
    const dstRow = (y + 1) * stride;
    const prevRow = y * stride;
    for (let x = 0; x < w; x++) {
      const v = baseBuf[srcRow + x];
      rowS1 += v;
      rowS2 += v * v;
      sat1[dstRow + x + 1] = sat1[prevRow + x + 1] + rowS1;
      sat2[dstRow + x + 1] = sat2[prevRow + x + 1] + rowS2;
    }
  }

  // Adaptive scale noise floors prevent flat-region amplification while preserving weak features
  const nSig = before.noiseSigma;
  const gStd = before.globalStd;
  const floor1 = Math.max(3.5, nSig * (1.2 + 2.6 * noiseSuppression), gStd * 0.11);
  const floor2 = Math.max(4.0, nSig * (1.0 + 2.2 * noiseSuppression), gStd * 0.14);
  const floor3 = Math.max(4.5, nSig * (0.9 + 1.8 * noiseSuppression), gStd * 0.16);
  const floor1Sq = floor1 * floor1;
  const floor2Sq = floor2 * floor2;
  const floor3Sq = floor3 * floor3;

  // Contrast gain multiplier (stronger when input DR is severely compressed)
  const responseSpread = autoAdapt ? 112 + 16 * before.adaptiveGain : 120;

  // Global polarity-preserving baseline anchor so broad object interiors keep polarity without reintroducing shading
  const globalSpan = Math.max(24, before.p95 - before.p05);

  for (let y = 0; y < rows; y++) {
    const srcRow = y * w;

    // Precompute vertical bounds for the 3 scales
    const y0a = y - rFine > 0 ? y - rFine : 0;
    const y1a = y + rFine < rows - 1 ? y + rFine : rows - 1;
    const r0a = y0a * stride;
    const r1a = (y1a + 1) * stride;
    const hA = y1a - y0a + 1;

    const y0b = y - rMid > 0 ? y - rMid : 0;
    const y1b = y + rMid < rows - 1 ? y + rMid : rows - 1;
    const r0b = y0b * stride;
    const r1b = (y1b + 1) * stride;
    const hB = y1b - y0b + 1;

    const y0c = y - rCoarse > 0 ? y - rCoarse : 0;
    const y1c = y + rCoarse < rows - 1 ? y + rCoarse : rows - 1;
    const r0c = y0c * stride;
    const r1c = (y1c + 1) * stride;
    const hC = y1c - y0c + 1;

    for (let x = 0; x < w; x++) {
      const idx = srcRow + x;
      const v0 = baseBuf[idx];
      const vRaw = src[idx];

      // Scale 1 (Fine)
      const x0a = x - rFine > 0 ? x - rFine : 0;
      const x1a = x + rFine < w - 1 ? x + rFine : w - 1;
      const areaA = (x1a - x0a + 1) * hA;
      const s1a = sat1[r1a + x1a + 1] - sat1[r0a + x1a + 1] - sat1[r1a + x0a] + sat1[r0a + x0a];
      const s2a = sat2[r1a + x1a + 1] - sat2[r0a + x1a + 1] - sat2[r1a + x0a] + sat2[r0a + x0a];
      const mu1 = s1a / areaA;
      const var1 = Math.max(0, s2a / areaA - mu1 * mu1);
      const sig1 = Math.sqrt(var1);

      // Scale 2 (Mid)
      const x0b = x - rMid > 0 ? x - rMid : 0;
      const x1b = x + rMid < w - 1 ? x + rMid : w - 1;
      const areaB = (x1b - x0b + 1) * hB;
      const s1b = sat1[r1b + x1b + 1] - sat1[r0b + x1b + 1] - sat1[r1b + x0b] + sat1[r0b + x0b];
      const s2b = sat2[r1b + x1b + 1] - sat2[r0b + x1b + 1] - sat2[r1b + x0b] + sat2[r0b + x0b];
      const mu2 = s1b / areaB;
      const var2 = Math.max(0, s2b / areaB - mu2 * mu2);
      const sig2 = Math.sqrt(var2);

      // Scale 3 (Coarse)
      const x0c = x - rCoarse > 0 ? x - rCoarse : 0;
      const x1c = x + rCoarse < w - 1 ? x + rCoarse : w - 1;
      const areaC = (x1c - x0c + 1) * hC;
      const s1c = sat1[r1c + x1c + 1] - sat1[r0c + x1c + 1] - sat1[r1c + x0c] + sat1[r0c + x0c];
      const s2c = sat2[r1c + x1c + 1] - sat2[r0c + x1c + 1] - sat2[r1c + x0c] + sat2[r0c + x0c];
      const mu3 = s1c / areaC;
      const var3 = Math.max(0, s2c / areaC - mu3 * mu3);
      const sig3 = Math.sqrt(var3);

      // Smooth noise-gated local contrast responses in (-1, 1)
      const d1 = sig1 > floor1 ? sig1 : floor1;
      const d2 = sig2 > floor2 ? sig2 : floor2;
      const d3 = sig3 > floor3 ? sig3 : floor3;

      const z1 = Math.tanh((v0 - mu1) / (1.25 * d1));
      const z2 = Math.tanh((v0 - mu2) / (1.25 * d2));
      const z3 = Math.tanh((v0 - mu3) / (1.25 * d3));

      // Per-pixel SNR activity gates (suppresses noise amplification in flat background)
      const act1 = var1 / (var1 + floor1Sq);
      const act2 = var2 / (var2 + floor2Sq);
      const act3 = var3 / (var3 + floor3Sq);

      // Adaptive scale fusion weights: crisp edges lean on fine scale, solid low-contrast bodies lean on mid+coarse
      const w1 = (0.16 + 0.54 * detailWeight) * (0.22 + 0.78 * act1);
      const w2 = 0.44 * (0.35 + 0.65 * act2);
      const w3 = (0.58 - 0.30 * detailWeight) * (0.45 + 0.55 * act3);
      const wSum = w1 + w2 + w3;

      // Multi-scale Difference-of-Box (bandpass) structural detail cue
      const dobFine = (v0 - mu1) / d1;
      const dobMid = (mu1 - mu2) / d2;
      const detailCue = Math.tanh(0.75 * (dobFine + 0.55 * dobMid)) * act1;

      // Combine local multi-scale fusion with subtle global-rank anchor
      const globalAnchor = Math.tanh(((v0 - before.p50) / (0.65 * globalSpan)) * 0.9);
      const fusedLocal = (w1 * z1 + w2 * z2 + w3 * z3) / wSum;
      const combined = 0.84 * fusedLocal + 0.08 * globalAnchor + 0.2 * detailWeight * detailCue;

      const enhanced = 127.5 + Math.max(-1, Math.min(1, combined)) * responseSpread;

      // Suppress pure flat-noise jitter by attenuating blend slightly when all 3 scales are below noise floor
      const peakAct = Math.max(act1, act2, act3);
      const pixelBlend = effectiveBlend * (0.55 + 0.45 * peakAct);

      const blended = vRaw * (1 - pixelBlend) + enhanced * pixelBlend;
      out[idx] = blended < 0 ? 0 : blended > 255 ? 255 : blended;
    }
  }

  const after = assessLowContrastScore(out, w, rows);
  return {
    gray: out,
    stats: {
      scales: [rFine, rMid, rCoarse],
      beforeDynamicRange: Number(before.dynamicRange.toFixed(1)),
      afterDynamicRange: Number(after.dynamicRange.toFixed(1)),
      noiseSigma: Number(before.noiseSigma.toFixed(2)),
      effectiveBlend: Number(effectiveBlend.toFixed(2)),
      isLowContrast: before.isLowContrast,
      autoAdapt,
    },
  };
}
