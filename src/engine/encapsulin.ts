import type {
  DetectionObject,
  HumanCorrection,
  OverlayShape,
  Specimen,
  SummaryMetric,
} from '../types/vexel';
import { assessLowContrastScore } from './multiscaleFusion';

export type EncapsulinPolarity = 'auto' | 'dark_on_bright' | 'bright_shell';

export interface EncapsulinParams {
  minDiameterPx: number;
  maxDiameterPx: number;
  ringSensitivity: number; // 0.15 .. 0.95 (higher = more sensitive)
  minCircularity: number; // 0.40 .. 0.95
  boundaryAnchor: 'membrane_outer' | 'shadow_outer';
  polarity?: EncapsulinPolarity;
  detectCargo: boolean;
  excludeBorder: boolean;
  probMap?: Float32Array;
  probThreshold?: number;
  corrections?: HumanCorrection[];
}

export interface EncapsulinDetectionResult {
  objects: DetectionObject[];
  shapes: OverlayShape[];
  summary: SummaryMetric[];
  summaryMap: Record<string, number | string | null>;
  histogram?: {
    labelZh: string;
    labelEn: string;
    unit: string;
    values: number[];
    mean: number;
  };
  warnings: string[];
}

interface CandidateRing {
  cx: number;
  cy: number;
  r: number;
  score: number;
  ringCompleteness: number;
  shellContrast: number;
  cargoContrast: number;
  fgFrac?: number;
}

function bilinearSample(gray: Float32Array, w: number, h: number, x: number, y: number): number {
  const cx = Math.max(0, Math.min(w - 1.001, x));
  const cy = Math.max(0, Math.min(h - 1.001, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const fx = cx - x0;
  const fy = cy - y0;
  const i00 = y0 * w + x0;
  const i10 = i00 + 1;
  const i01 = i00 + w;
  const i11 = i01 + 1;
  const top = gray[i00] * (1 - fx) + gray[i10] * fx;
  const bot = gray[i01] * (1 - fx) + gray[i11] * fx;
  return top * (1 - fy) + bot * fy;
}

function downsampleArea(
  src: Float32Array,
  w: number,
  h: number,
  targetW: number,
  targetH: number
): Float32Array {
  if (targetW === w && targetH === h) return new Float32Array(src);
  const out = new Float32Array(targetW * targetH);
  const sx = w / targetW;
  const sy = h / targetH;
  for (let ty = 0; ty < targetH; ty++) {
    const y0 = Math.floor(ty * sy);
    const y1 = Math.min(h, Math.max(y0 + 1, Math.ceil((ty + 1) * sy)));
    for (let tx = 0; tx < targetW; tx++) {
      const x0 = Math.floor(tx * sx);
      const x1 = Math.min(w, Math.max(x0 + 1, Math.ceil((tx + 1) * sx)));
      let sum = 0;
      let cnt = 0;
      for (let y = y0; y < y1; y++) {
        const off = y * w;
        for (let x = x0; x < x1; x++) {
          sum += src[off + x];
          cnt++;
        }
      }
      out[ty * targetW + tx] = cnt > 0 ? sum / cnt : 0;
    }
  }
  return out;
}

function smooth3x3(src: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < h ? y + 1 : h - 1;
    const r0 = ym * w;
    const r1 = y * w;
    const r2 = yp * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;
      out[r1 + x] =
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
  return out;
}

function computeSobel(gray: Float32Array, w: number, h: number): { gx: Float32Array; gy: Float32Array } {
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w;
    const r1 = y * w;
    const r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const tl = gray[r0 + x - 1];
      const tc = gray[r0 + x];
      const tr = gray[r0 + x + 1];
      const ml = gray[r1 + x - 1];
      const mr = gray[r1 + x + 1];
      const bl = gray[r2 + x - 1];
      const bc = gray[r2 + x];
      const br = gray[r2 + x + 1];
      gx[r1 + x] = (tr + 2 * mr + br - (tl + 2 * ml + bl)) * 0.25;
      gy[r1 + x] = (bl + 2 * bc + br - (tl + 2 * tc + tr)) * 0.25;
    }
  }
  return { gx, gy };
}

function percentileSorted(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p)));
  return sorted[idx];
}

function polygonAreaAndPerimeter(pts: Array<[number, number]>): { area: number; perimeter: number } {
  let area2 = 0;
  let perim = 0;
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const [x0, y0] = pts[i];
    const [x1, y1] = pts[(i + 1) % n];
    area2 += x0 * y1 - x1 * y0;
    perim += Math.hypot(x1 - x0, y1 - y0);
  }
  return { area: Math.abs(area2) * 0.5, perimeter: perim };
}

/**
 * Estimates a smooth local bright background envelope using a coarse grid of high percentiles
 * (92nd percentile per block, blended with global p92 so dense particle clusters never pull
 * the background surface downward).
 */
function estimateBrightBackgroundMap(
  gray: Float32Array,
  w: number,
  h: number,
  blockSize: number,
  globalBg: number
): Float32Array {
  const bs = Math.max(16, Math.round(blockSize));
  const gw = Math.max(2, Math.ceil(w / bs));
  const gh = Math.max(2, Math.ceil(h / bs));
  const grid = new Float32Array(gw * gh);

  for (let gy = 0; gy < gh; gy++) {
    const y0 = gy * bs;
    const y1 = Math.min(h, y0 + bs);
    for (let gx = 0; gx < gw; gx++) {
      const x0 = gx * bs;
      const x1 = Math.min(w, x0 + bs);
      const vals: number[] = [];
      const step = Math.max(1, Math.floor(Math.sqrt(((x1 - x0) * (y1 - y0)) / 256)));
      for (let y = y0; y < y1; y += step) {
        const off = y * w;
        for (let x = x0; x < x1; x += step) {
          vals.push(gray[off + x]);
        }
      }
      vals.sort((a, b) => a - b);
      const localHigh = percentileSorted(vals, 0.92);
      // Never drop dramatically below global bright background inside dense clusters
      grid[gy * gw + gx] = Math.max(localHigh, globalBg * 0.90);
    }
  }

  // Smooth the coarse background grid
  const smoothGrid = smooth3x3(grid, gw, gh);
  const bgMap = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = ((y + 0.5) / h) * gh - 0.5;
    const by0 = Math.max(0, Math.min(gh - 1, Math.floor(fy)));
    const by1 = Math.min(gh - 1, by0 + 1);
    const wy = Math.max(0, Math.min(1, fy - by0));
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const fx = ((x + 0.5) / w) * gw - 0.5;
      const bx0 = Math.max(0, Math.min(gw - 1, Math.floor(fx)));
      const bx1 = Math.min(gw - 1, bx0 + 1);
      const wx = Math.max(0, Math.min(1, fx - bx0));
      const top = smoothGrid[by0 * gw + bx0] * (1 - wx) + smoothGrid[by0 * gw + bx1] * wx;
      const bot = smoothGrid[by1 * gw + bx0] * (1 - wx) + smoothGrid[by1 * gw + bx1] * wx;
      bgMap[rowOff + x] = top * (1 - wy) + bot * wy;
    }
  }
  return bgMap;
}

/**
 * Automatically determines whether Encapsulins appear as:
 *   - 'dark_on_bright': Bright-field / negative-stain TEM where background is bright & flat
 *     and Encapsulins are darker concentric-ring particles (dark outer rim, lighter inner membrane, dark core/cargo).
 *   - 'bright_shell': Mid/dark-background micrographs where the protein shell is brighter than the surrounding background.
 */
function detectEncapsulinPolarity(
  workSmooth: Float32Array,
  gx: Float32Array,
  gy: Float32Array,
  w: number,
  h: number
): 'dark_on_bright' | 'bright_shell' {
  const n = w * h;
  const samples: number[] = [];
  const step = Math.max(1, Math.floor(n / 12000));
  for (let i = 0; i < n; i += step) samples.push(workSmooth[i]);
  samples.sort((a, b) => a - b);

  const p15 = percentileSorted(samples, 0.15);
  const p50 = percentileSorted(samples, 0.50);
  const p82 = percentileSorted(samples, 0.82);
  const p95 = percentileSorted(samples, 0.95);

  // Measure mean gradient magnitude in the brightest tail vs the darker/mid body:
  // On bright-background TEM, bright pixels are flat smooth background (low gradient),
  // whereas darker pixels are textured Encapsulin rings/cores (high gradient).
  let brightGradSum = 0;
  let brightCnt = 0;
  let bodyGradSum = 0;
  let bodyCnt = 0;
  for (let y = 2; y < h - 2; y += 2) {
    const off = y * w;
    for (let x = 2; x < w - 2; x += 2) {
      const idx = off + x;
      const v = workSmooth[idx];
      const gMag = Math.hypot(gx[idx], gy[idx]);
      if (v >= p82) {
        brightGradSum += gMag;
        brightCnt++;
      } else if (v <= p50 && v >= p15 * 0.5) {
        bodyGradSum += gMag;
        bodyCnt++;
      }
    }
  }

  const brightGrad = brightCnt > 0 ? brightGradSum / brightCnt : 999;
  const bodyGrad = bodyCnt > 0 ? bodyGradSum / bodyCnt : 0;

  // Bright smooth background + substantial dark foreground dynamic range below p95
  // (works even on severely underexposed/darkened bright-field TEM micrographs)
  if (p95 >= 95 && p95 - p50 >= 16 && brightGrad < bodyGrad * 0.88) {
    return 'dark_on_bright';
  }
  return 'bright_shell';
}

/**
 * Mode A: Bright-field / Negative-Stain TEM Encapsulin Detector ('dark_on_bright').
 * Handles tightly packed clusters, wide size ranges (small to large cages), faint/pale shells,
 * dark-core cages, and partially clipped border cages while rejecting white interstitial gaps.
 */
function detectDarkOnBrightCandidates(
  workSmooth: Float32Array,
  gx: Float32Array,
  gy: Float32Array,
  workW: number,
  workH: number,
  scale: number,
  minDiaPx: number,
  maxDiaPx: number,
  ringSensitivity: number
): CandidateRing[] {
  const n = workW * workH;
  const samples: number[] = [];
  const sampleStep = Math.max(1, Math.floor(n / 16384));
  for (let i = 0; i < n; i += sampleStep) samples.push(workSmooth[i]);
  samples.sort((a, b) => a - b);

  const p05 = percentileSorted(samples, 0.05);
  const p92 = percentileSorted(samples, 0.92);
  const p98 = percentileSorted(samples, 0.98);
  const robustSpan = Math.max(24, p98 - p05);
  const workStats = assessLowContrastScore(workSmooth, workW, workH);
  const noiseFloor = Math.max(1.8, workStats.noiseSigma);

  // Smooth local bright background envelope + per-pixel darkness below local white background
  const blockPx = Math.max(28, Math.min(Math.min(workW, workH) * 0.45, maxDiaPx * scale * 1.35));
  const bgMap = estimateBrightBackgroundMap(workSmooth, workW, workH, blockPx, p92);
  const darkness = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    darkness[i] = Math.max(0, bgMap[i] - workSmooth[i]);
  }

  // Estimate background darkness noise from brightest 20% pixels
  const darkSamples: number[] = [];
  for (let i = 0; i < n; i += sampleStep) darkSamples.push(darkness[i]);
  darkSamples.sort((a, b) => a - b);
  const bgDarkP20 = percentileSorted(darkSamples, 0.20);
  const sensShift = (0.66 - ringSensitivity) * 0.07; // lower threshold when sensitivity is high
  const fgThresh = Math.max(
    11,
    bgDarkP20 + Math.max(noiseFloor * 2.2, robustSpan * (0.115 + sensShift))
  );

  // Precompute soft foreground membership [0..1] for fast interior solidity & foreground-step evaluation
  const fgSoft = new Float32Array(n);
  const fgRamp = Math.max(8, fgThresh * 0.65);
  for (let i = 0; i < n; i++) {
    const d = darkness[i];
    if (d <= fgThresh * 0.45) fgSoft[i] = 0;
    else if (d >= fgThresh + fgRamp) fgSoft[i] = 1;
    else fgSoft[i] = (d - fgThresh * 0.45) / (fgThresh * 0.55 + fgRamp);
  }

  // Build geometric radius ladder in working space.
  const autoMinWorkR = Math.max(4.5, Math.min(8.5, Math.min(workW, workH) * 0.023));
  const minR = Math.max(minDiaPx <= 14 ? autoMinWorkR : 4.0, (minDiaPx * 0.5) * scale);
  const maxR = Math.min(
    Math.min(workW, workH) * 0.28,
    Math.max(minR + 2, (maxDiaPx * 0.5) * scale)
  );
  const radii: number[] = [];
  let rCur = minR;
  while (rCur <= maxR + 0.01 && radii.length < 18) {
    radii.push(rCur);
    rCur = Math.max(rCur + 1.35, rCur * 1.12);
  }
  if (radii.length === 0) radii.push(minR);

  // Second smoother image for larger radii so 3x3 Sobel gradients don't bias toward tiny dark cargo specks
  const workSmoothWide = smooth3x3(smooth3x3(workSmooth, workW, workH), workW, workH);
  const { gx: gxW, gy: gyW } = computeSobel(workSmoothWide, workW, workH);

  // 16 angular directions (4 per quadrant) for fast coarse 3D scale-space scan,
  // and 24 directions (6 per quadrant) for high-precision peak refinement.
  const KCoarse = 16;
  const cosC = new Float32Array(KCoarse);
  const sinC = new Float32Array(KCoarse);
  for (let k = 0; k < KCoarse; k++) {
    const th = (k / KCoarse) * Math.PI * 2;
    cosC[k] = Math.cos(th);
    sinC[k] = Math.sin(th);
  }
  const KRef = 24;
  const cosR = new Float32Array(KRef);
  const sinR = new Float32Array(KRef);
  for (let k = 0; k < KRef; k++) {
    const th = (k / KRef) * Math.PI * 2;
    cosR[k] = Math.cos(th);
    sinR[k] = Math.sin(th);
  }

  const contrastNorm = Math.max(14, robustSpan * 0.25);
  const gradNormScale = Math.max(5.5, robustSpan * 0.085);
  const wMax = workW - 2;
  const hMax = workH - 2;

  // Evaluate a dark-on-bright concentric Encapsulin candidate at (cx, cy, r)
  const evalDarkCage = (
    cx: number,
    cy: number,
    r: number,
    refine: boolean
  ): {
    score: number;
    completeness: number;
    shellContrast: number;
    cargoContrast: number;
    fgFrac: number;
  } => {
    const cxi = Math.max(1, Math.min(wMax, Math.round(cx)));
    const cyi = Math.max(1, Math.min(hMax, Math.round(cy)));
    const cIdx = cyi * workW + cxi;
    // Reject pure white background holes (allow pale hollow-centered Encapsulins whose center is lightly shaded)
    const centerDark = darkness[cIdx];
    if (centerDark < fgThresh * 0.22) {
      return { score: 0, completeness: 0, shellContrast: 0, cargoContrast: 0, fgFrac: 0 };
    }

    const useWide = r >= 9.5;
    const gxUse = useWide ? gxW : gx;
    const gyUse = useWide ? gyW : gy;
    const imgUse = useWide ? workSmoothWide : workSmooth;
    const K = refine ? KRef : KCoarse;
    const cosK = refine ? cosR : cosC;
    const sinK = refine ? sinR : sinC;
    const qStep = K >> 2;
    const minQuadHits = refine ? 2 : 1;

    const rCore = r * 0.42;
    const rMem = r * 0.70;
    const rRim = r * 0.90;
    const rWall = r * 0.99;
    const rOut = r * 1.14;
    const rOutFar = r * 1.28;

    let validRays = 0;
    let sumFgIn = fgSoft[cIdx];
    let cntFgIn = 1;
    let sumFgOut = 0;
    let bgGapRays = 0;
    let sumOutStep = 0;
    let sumOutGrad = 0;
    let sumRimValley = 0;
    let sumDarkIn = centerDark;
    let cntDarkIn = 1;

    let boundarySupport = 0;
    let q0 = 0;
    let q1 = 0;
    let q2 = 0;
    let q3 = 0;
    let inMin = imgUse[cIdx];
    let inMax = inMin;

    for (let k = 0; k < K; k++) {
      const ca = cosK[k];
      const sa = sinK[k];

      const rxRim = Math.round(cx + ca * rRim);
      const ryRim = Math.round(cy + sa * rRim);
      const rxOut = Math.round(cx + ca * rOut);
      const ryOut = Math.round(cy + sa * rOut);

      // Allow border-clipped cages by skipping out-of-bounds rays instead of rejecting the whole cage
      if (rxRim < 1 || rxRim > wMax || ryRim < 1 || ryRim > hMax || rxOut < 1 || rxOut > wMax || ryOut < 1 || ryOut > hMax) {
        continue;
      }
      validRays++;

      const rxCore = Math.max(1, Math.min(wMax, Math.round(cx + ca * rCore)));
      const ryCore = Math.max(1, Math.min(hMax, Math.round(cy + sa * rCore)));
      const rxMem = Math.max(1, Math.min(wMax, Math.round(cx + ca * rMem)));
      const ryMem = Math.max(1, Math.min(hMax, Math.round(cy + sa * rMem)));

      const idxCore = ryCore * workW + rxCore;
      const idxMem = ryMem * workW + rxMem;
      const idxRim = ryRim * workW + rxRim;
      const idxOut = ryOut * workW + rxOut;

      const vCore = imgUse[idxCore];
      const vMem = imgUse[idxMem];
      const vRim = imgUse[idxRim];
      const vOut = imgUse[idxOut];

      if (vCore < inMin) inMin = vCore;
      if (vCore > inMax) inMax = vCore;

      const fgOut = fgSoft[idxOut];
      const rxFar = Math.round(cx + ca * rOutFar);
      const ryFar = Math.round(cy + sa * rOutFar);
      const fgFar =
        rxFar >= 1 && rxFar <= wMax && ryFar >= 1 && ryFar <= hMax
          ? fgSoft[ryFar * workW + rxFar]
          : fgOut;

      if (fgOut < 0.46 || fgFar < 0.46) {
        bgGapRays++;
      }

      sumFgIn += fgSoft[idxCore] + fgSoft[idxMem] + fgSoft[idxRim];
      cntFgIn += 3;
      sumFgOut += fgOut;

      if ((k & 1) === 0) {
        sumDarkIn += darkness[idxCore] + darkness[idxMem];
        cntDarkIn += 2;
      }

      const wx = Math.max(1, Math.min(wMax, Math.round(cx + ca * rWall)));
      const wy = Math.max(1, Math.min(hMax, Math.round(cy + sa * rWall)));
      const wIdx = wy * workW + wx;
      const outGrad = gxUse[wIdx] * ca + gyUse[wIdx] * sa;

      const outStep = vOut - vRim;
      const rimValley = Math.max(0, vMem - vRim) * 0.55 + Math.max(0, vOut - vRim) * 0.45;

      sumOutStep += Math.max(-contrastNorm * 0.25, outStep);
      if (outGrad > 0) sumOutGrad += outGrad;
      sumRimValley += rimValley;

      const isSupported =
        outGrad > gradNormScale * 0.22 ||
        outStep > contrastNorm * 0.18 ||
        (vMem - vRim > noiseFloor * 0.95 && vOut - vRim > noiseFloor * 0.45);

      if (isSupported) {
        boundarySupport++;
        if (k < qStep) q0++;
        else if (k < qStep * 2) q1++;
        else if (k < qStep * 3) q2++;
        else q3++;
      }
    }

    if (validRays < K * 0.48) {
      return { score: 0, completeness: 0, shellContrast: 0, cargoContrast: 0, fgFrac: 0 };
    }

    const fgIn = sumFgIn / cntFgIn;
    const fgOut = sumFgOut / validRays;
    const bgGapFrac = bgGapRays / validRays;
    const meanDarkIn = sumDarkIn / cntDarkIn;

    // Foreground fill inside candidate disk (recalls pale cages while rejecting white pockets where fgIn < 0.25)
    if (fgIn < 0.54 || meanDarkIn < fgThresh * 0.58) {
      return { score: 0, completeness: 0, shellContrast: 0, cargoContrast: 0, fgFrac: fgIn };
    }

    const completeness = boundarySupport / validRays;
    const minComp = Math.max(0.38, Math.min(0.74, 0.42 + (1 - ringSensitivity) * 0.30));
    if (completeness < minComp) {
      return { score: 0, completeness, shellContrast: 0, cargoContrast: 0, fgFrac: fgIn };
    }

    const activeQuads =
      (q0 >= minQuadHits ? 1 : 0) +
      (q1 >= minQuadHits ? 1 : 0) +
      (q2 >= minQuadHits ? 1 : 0) +
      (q3 >= minQuadHits ? 1 : 0);
    const minQuads = validRays < K * 0.82 ? 2 : 3;
    if (activeQuads < minQuads) {
      return { score: 0, completeness, shellContrast: 0, cargoContrast: 0, fgFrac: fgIn };
    }

    const gradScore = Math.min(2.2, (sumOutGrad / validRays) / gradNormScale);
    const stepScore = Math.min(2.2, Math.max(0, sumOutStep / validRays) / contrastNorm);
    const valleyScore = Math.min(2.2, (sumRimValley / validRays) / (contrastNorm * 0.60));

    // Anti-cargo-dot gate: reject buried solid inner dots with neither bright exterior gaps nor dark rim valley
    if (bgGapFrac < 0.08 && valleyScore < 0.30 && fgOut > 0.82) {
      return { score: 0, completeness: 0, shellContrast: 0, cargoContrast: 0, fgFrac: fgIn };
    }

    const fgStep = Math.max(0, fgIn - fgOut);
    const bgPresenceFactor = 0.52 + 0.48 * Math.min(1, bgGapFrac / 0.35);
    const fgStepFactor = 0.62 + 0.68 * fgStep;
    const cargoContrast = Math.max(0, (inMax - inMin) / contrastNorm);

    const score =
      (0.36 * gradScore + 0.32 * stepScore + 0.32 * valleyScore) *
      Math.pow(completeness, 1.30) *
      Math.pow(fgIn, 1.15) *
      bgPresenceFactor *
      fgStepFactor;

    return {
      score,
      completeness,
      shellContrast: stepScore + valleyScore * 0.5,
      cargoContrast,
      fgFrac: fgIn,
    };
  };

  // Multi-scale 3D scale-space (x, y, r) scan so individual cages inside dense clusters are NEVER
  // overwritten by a giant multi-cage wrapper at a larger radius!
  const stride = workW > 200 ? 2 : 1;
  const gridW = Math.ceil(workW / stride);
  const gridH = Math.ceil(workH / stride);
  const gridN = gridW * gridH;
  const numR = radii.length;
  const scoreCube = new Float32Array(numR * gridN);

  const edgePad = Math.max(2, Math.floor((minR * 0.4) / stride));
  for (let gyIdx = edgePad; gyIdx < gridH - edgePad; gyIdx++) {
    const cy = gyIdx * stride;
    for (let gxIdx = edgePad; gxIdx < gridW - edgePad; gxIdx++) {
      const cx = gxIdx * stride;
      // Fast foreground gate: skip pure white background immediately!
      if (darkness[Math.min(workH - 1, cy) * workW + Math.min(workW - 1, cx)] < fgThresh * 0.22) {
        continue;
      }
      const gIdx = gyIdx * gridW + gxIdx;
      for (let ri = 0; ri < numR; ri++) {
        const res = evalDarkCage(cx, cy, radii[ri], false);
        if (res.score > 0) {
          scoreCube[ri * gridN + gIdx] = res.score;
        }
      }
    }
  }

  // Stage 1: Gather 3D scale-space local maxima (5x5 spatial x 3 radius levels)
  const absThreshold = 0.20 + (1 - ringSensitivity) * 0.46;
  const rawCandidates: CandidateRing[] = [];
  for (let ri = 0; ri < numR; ri++) {
    const rOff = ri * gridN;
    for (let gyIdx = edgePad + 1; gyIdx < gridH - edgePad - 1; gyIdx++) {
      for (let gxIdx = edgePad + 1; gxIdx < gridW - edgePad - 1; gxIdx++) {
        const gIdx = gyIdx * gridW + gxIdx;
        const s = scoreCube[rOff + gIdx];
        if (s < absThreshold) continue;

        let isPeak = true;
        const drMin = Math.max(0, ri - 1);
        const drMax = Math.min(numR - 1, ri + 1);
        for (let nr = drMin; nr <= drMax && isPeak; nr++) {
          const nOff = nr * gridN;
          const spWin = nr === ri ? 2 : 1;
          for (let dy = -spWin; dy <= spWin && isPeak; dy++) {
            const ny = gyIdx + dy;
            if (ny < 0 || ny >= gridH) continue;
            for (let dx = -spWin; dx <= spWin; dx++) {
              if (nr === ri && dx === 0 && dy === 0) continue;
              const nx = gxIdx + dx;
              if (nx < 0 || nx >= gridW) continue;
              if (scoreCube[nOff + ny * gridW + nx] > s) {
                isPeak = false;
                break;
              }
            }
          }
        }
        if (!isPeak) continue;

        // Sub-grid center + radius refinement with 24-ray precision
        let refX = gxIdx * stride;
        let refY = gyIdx * stride;
        let refR = radii[ri];
        let refRes = evalDarkCage(refX, refY, refR, true);

        for (let dy = -stride; dy <= stride; dy++) {
          for (let dx = -stride; dx <= stride; dx++) {
            for (const rf of [0.92, 1.0, 1.08]) {
              const nr = Math.max(minR, Math.min(maxR, radii[ri] * rf));
              const res = evalDarkCage(gxIdx * stride + dx, gyIdx * stride + dy, nr, true);
              if (res.score > refRes.score) {
                refRes = res;
                refX = gxIdx * stride + dx;
                refY = gyIdx * stride + dy;
                refR = nr;
              }
            }
          }
        }

        rawCandidates.push({
          cx: refX / scale,
          cy: refY / scale,
          r: refR / scale,
          score: refRes.score,
          ringCompleteness: refRes.completeness,
          shellContrast: refRes.shellContrast,
          cargoContrast: refRes.cargoContrast,
          fgFrac: refRes.fgFrac,
        });
      }
    }
  }

  // Stage 2: Multi-Cage Wrapper Rejection!
  // Only discard a large candidate if >= 2 mutually non-overlapping valid smaller Encapsulins
  // side-by-side inside it account for >= 44% of its area (so genuine large pale cages containing
  // small dark cargo speckles are NEVER falsely split!).
  rawCandidates.sort((a, b) => b.score - a.score);
  const filteredCandidates: CandidateRing[] = [];
  for (let i = 0; i < rawCandidates.length; i++) {
    const big = rawCandidates[i];
    if (big.r > (minR / scale) * 1.65) {
      const innerCands: CandidateRing[] = [];
      for (let j = 0; j < rawCandidates.length; j++) {
        if (j === i) continue;
        const small = rawCandidates[j];
        if (small.r > big.r * 0.72) continue;
        if (small.r < big.r * 0.36) continue;
        if (small.score < Math.max(absThreshold, big.score * 0.52)) continue;
        const d = Math.hypot(small.cx - big.cx, small.cy - big.cy);
        if (d <= big.r * 0.88) {
          innerCands.push(small);
        }
      }
      if (innerCands.length >= 2) {
        innerCands.sort((a, b) => b.score - a.score);
        const packedInner: CandidateRing[] = [];
        let innerAreaSum = 0;
        for (const ic of innerCands) {
          let ov = false;
          for (const pk of packedInner) {
            if (Math.hypot(ic.cx - pk.cx, ic.cy - pk.cy) < (ic.r + pk.r) * 0.72) {
              ov = true;
              break;
            }
          }
          if (!ov) {
            packedInner.push(ic);
            innerAreaSum += ic.r * ic.r;
          }
        }
        if (packedInner.length >= 2 && innerAreaSum >= big.r * big.r * 0.44) {
          continue;
        }
      }
    }
    filteredCandidates.push(big);
  }

  // Stage 3: Smart Non-Maximum Suppression for densely packed multi-size clusters
  const nmsKept: CandidateRing[] = [];
  for (let i = 0; i < filteredCandidates.length; i++) {
    const c = filteredCandidates[i];
    let overlaps = false;
    for (let j = 0; j < nmsKept.length; j++) {
      const k = nmsKept[j];
      const dist = Math.hypot(c.cx - k.cx, c.cy - k.cy);
      const sumR = c.r + k.r;
      const minPairR = Math.min(c.r, k.r);
      if (dist < sumR * 0.76 || dist < minPairR * 1.05) {
        overlaps = true;
        break;
      }
    }
    if (!overlaps) nmsKept.push(c);
  }

  // Stage 4: Gentle post-NMS relative cutoff + dominant-population tiny crevice speck pruning
  const refIdx = Math.min(Math.max(2, Math.floor(nmsKept.length * 0.15)), Math.max(0, nmsKept.length - 1));
  const robustPeakRef = nmsKept.length > 0 ? nmsKept[refIdx].score : 0;
  const relThreshold = robustPeakRef * (0.14 + (1 - ringSensitivity) * 0.26);
  const finalThreshold = Math.max(absThreshold, relThreshold);
  const passed = nmsKept.filter((c) => c.score >= finalThreshold);

  // Prune tiny dark crevice fragments far smaller than the dominant Encapsulin population
  if (passed.length >= 8) {
    const topHalf = passed.slice(0, Math.max(6, Math.ceil(passed.length * 0.5)));
    const radiiSorted = topHalf.map((c) => c.r).sort((a, b) => a - b);
    const scoresSorted = topHalf.map((c) => c.score).sort((a, b) => a - b);
    const medR = percentileSorted(radiiSorted, 0.5);
    const medScore = percentileSorted(scoresSorted, 0.5);
    return passed.filter((c) => !(c.r < medR * 0.56 && c.score < medScore * 0.88));
  }
  return passed;
}

/**
 * Mode B: Bright-Shell Encapsulin Detector ('bright_shell').
 * Targets mid/dark-background micrographs where the bright protein shell rises sharply above
 * an outer dark shadow halo and surrounds a light interior cavity with dark cargo granules.
 */
function detectBrightShellCandidates(
  workSmooth: Float32Array,
  gx: Float32Array,
  gy: Float32Array,
  workW: number,
  workH: number,
  scale: number,
  minDiaPx: number,
  maxDiaPx: number,
  ringSensitivity: number
): CandidateRing[] {
  const workSamples: number[] = [];
  const sampleStep = Math.max(1, Math.floor((workW * workH) / 16384));
  for (let i = 0; i < workW * workH; i += sampleStep) workSamples.push(workSmooth[i]);
  workSamples.sort((a, b) => a - b);
  const p02 = percentileSorted(workSamples, 0.02);
  const p98 = percentileSorted(workSamples, 0.98);
  const robustSpan = Math.max(16, p98 - p02);
  const workStats = assessLowContrastScore(workSmooth, workW, workH);
  const noiseFloor = Math.max(1.5, workStats.noiseSigma);
  const contrastScale = Math.max(7.5, robustSpan * 0.18, noiseFloor * 2.5);

  const sensScale = 1.25 - ringSensitivity * 0.70;
  const minRawShellDiff = Math.max(noiseFloor * 1.85 * sensScale, robustSpan * 0.085 * sensScale);
  const minCompleteness = Math.max(0.40, Math.min(0.80, 0.44 + (1 - ringSensitivity) * 0.36));
  const minGradCompleteness = Math.max(0.35, Math.min(0.75, 0.40 + (1 - ringSensitivity) * 0.34));

  const minR = Math.max(3.5, (minDiaPx * 0.5) * scale);
  const maxR = Math.min(
    Math.min(workW, workH) * 0.45,
    Math.max(minR + 1.5, (maxDiaPx * 0.5) * scale)
  );
  const radii: number[] = [];
  let rCur = minR;
  while (rCur <= maxR + 0.01 && radii.length < 24) {
    radii.push(rCur);
    rCur = Math.max(rCur + 1.2, rCur * 1.11);
  }
  if (radii.length === 0) radii.push(minR);

  const K = 20;
  const cosK = new Float32Array(K);
  const sinK = new Float32Array(K);
  for (let k = 0; k < K; k++) {
    const theta = (k / K) * Math.PI * 2;
    cosK[k] = Math.cos(theta);
    sinK[k] = Math.sin(theta);
  }

  const evalRing = (
    cx: number,
    cy: number,
    r: number
  ): { score: number; completeness: number; shellContrast: number; cargoContrast: number } => {
    const rMemA = r * 0.78;
    const rMemB = r * 0.86;
    const rWall = r * 0.95;
    const rOutA = r * 1.04;
    const rOutB = r * 1.13;
    const rIn = r * 0.40;

    if (
      cx - rOutB < 1 ||
      cx + rOutB >= workW - 1 ||
      cy - rOutB < 1 ||
      cy + rOutB >= workH - 1
    ) {
      return { score: 0, completeness: 0, shellContrast: 0, cargoContrast: 0 };
    }

    let sumMem = 0;
    let sumOut = 0;
    let sumMemSq = 0;
    let sumGrad = 0;
    let positiveAngles = 0;
    let gradPositiveAngles = 0;
    let q0 = 0;
    let q1 = 0;
    let q2 = 0;
    let q3 = 0;
    const interiorVals: number[] = [bilinearSample(workSmooth, workW, workH, cx, cy)];

    for (let k = 0; k < K; k++) {
      const ca = cosK[k];
      const sa = sinK[k];

      const vMem =
        0.5 *
        (bilinearSample(workSmooth, workW, workH, cx + ca * rMemA, cy + sa * rMemA) +
          bilinearSample(workSmooth, workW, workH, cx + ca * rMemB, cy + sa * rMemB));
      const vOut =
        0.5 *
        (bilinearSample(workSmooth, workW, workH, cx + ca * rOutA, cy + sa * rOutA) +
          bilinearSample(workSmooth, workW, workH, cx + ca * rOutB, cy + sa * rOutB));

      const wx = Math.max(1, Math.min(workW - 2, Math.round(cx + ca * rWall)));
      const wy = Math.max(1, Math.min(workH - 2, Math.round(cy + sa * rWall)));
      const wIdx = wy * workW + wx;
      const radGrad = -(gx[wIdx] * ca + gy[wIdx] * sa);

      sumMem += vMem;
      sumOut += vOut;
      sumMemSq += vMem * vMem;

      const diff = vMem - vOut;
      if (diff > minRawShellDiff * 0.48) {
        positiveAngles++;
        if (k < 5) q0++;
        else if (k < 10) q1++;
        else if (k < 15) q2++;
        else q3++;
      }
      if (radGrad > contrastScale * 0.08) {
        gradPositiveAngles++;
        sumGrad += radGrad;
      }

      if ((k & 1) === 0) {
        interiorVals.push(bilinearSample(workSmooth, workW, workH, cx + ca * rIn, cy + sa * rIn));
      }
    }

    const meanMem = sumMem / K;
    const meanOut = sumOut / K;
    const rawShellDiff = meanMem - meanOut;
    if (rawShellDiff < minRawShellDiff) {
      return { score: 0, completeness: 0, shellContrast: 0, cargoContrast: 0 };
    }

    const activeQuadrants =
      (q0 >= 2 ? 1 : 0) + (q1 >= 2 ? 1 : 0) + (q2 >= 2 ? 1 : 0) + (q3 >= 2 ? 1 : 0);
    if (activeQuadrants < 3) {
      return { score: 0, completeness: positiveAngles / K, shellContrast: 0, cargoContrast: 0 };
    }

    const completeness = positiveAngles / K;
    const gradCompleteness = gradPositiveAngles / K;
    if (completeness < minCompleteness || gradCompleteness < minGradCompleteness) {
      return { score: 0, completeness, shellContrast: 0, cargoContrast: 0 };
    }

    const memVar = Math.max(0, sumMemSq / K - meanMem * meanMem);
    const memStd = Math.sqrt(memVar);
    const uniformity = 1 / (1 + Math.max(0, memStd / Math.max(1, rawShellDiff) - 0.60) * 1.15);

    interiorVals.sort((a, b) => a - b);
    const inBg = percentileSorted(interiorVals, 0.78);
    const inDark = percentileSorted(interiorVals, 0.15);
    const meanIn = interiorVals.reduce((a, b) => a + b, 0) / interiorVals.length;
    const isHollowRing = meanMem > meanIn + noiseFloor * 0.45;
    if (!isHollowRing && activeQuadrants < 4) {
      return { score: 0, completeness, shellContrast: 0, cargoContrast: 0 };
    }

    const cavityBgContrast = (inBg - meanOut) / contrastScale;
    const cavityFactor = cavityBgContrast >= -0.1 ? 1.0 : Math.max(0.35, 0.95 + cavityBgContrast * 0.5);

    const shellContrast = rawShellDiff / contrastScale;
    const gradNorm = (sumGrad / K) / (contrastScale * 0.42);

    const cargoContrast = Math.max(0, (inBg - inDark) / contrastScale);
    const cargoBonus = 1 + Math.min(0.30, Math.max(0, cargoContrast - 0.20) * 0.24);
    const ringSignatureBonus = isHollowRing
      ? 1 + Math.min(0.24, ((meanMem - meanIn) / contrastScale) * 0.20)
      : 0.85;

    const score =
      (0.58 * shellContrast + 0.42 * gradNorm) *
      Math.pow(completeness, 1.35) *
      Math.pow(gradCompleteness, 0.75) *
      uniformity *
      cavityFactor *
      cargoBonus *
      ringSignatureBonus;

    return { score, completeness, shellContrast, cargoContrast };
  };

  const stride = workW > 220 ? 2 : 1;
  const gridW = Math.ceil(workW / stride);
  const gridH = Math.ceil(workH / stride);
  const bestScore = new Float32Array(gridW * gridH);
  const bestRadius = new Float32Array(gridW * gridH);
  const bestComp = new Float32Array(gridW * gridH);
  const bestShell = new Float32Array(gridW * gridH);
  const bestCargo = new Float32Array(gridW * gridH);

  const margin = Math.max(2, Math.floor((minR * 0.75) / stride));
  for (let gyIdx = margin; gyIdx < gridH - margin; gyIdx++) {
    const cy = gyIdx * stride;
    for (let gxIdx = margin; gxIdx < gridW - margin; gxIdx++) {
      const cx = gxIdx * stride;
      let topS = 0;
      let topR = minR;
      let topComp = 0;
      let topShell = 0;
      let topCargo = 0;
      for (let ri = 0; ri < radii.length; ri++) {
        const r = radii[ri];
        const res = evalRing(cx, cy, r);
        if (res.score > topS) {
          topS = res.score;
          topR = r;
          topComp = res.completeness;
          topShell = res.shellContrast;
          topCargo = res.cargoContrast;
        }
      }
      const gIdx = gyIdx * gridW + gxIdx;
      bestScore[gIdx] = topS;
      bestRadius[gIdx] = topR;
      bestComp[gIdx] = topComp;
      bestShell[gIdx] = topShell;
      bestCargo[gIdx] = topCargo;
    }
  }

  const absThreshold = 0.36 + (1 - ringSensitivity) * 0.74;
  const rawCandidates: CandidateRing[] = [];
  for (let gyIdx = margin + 1; gyIdx < gridH - margin - 1; gyIdx++) {
    for (let gxIdx = margin + 1; gxIdx < gridW - margin - 1; gxIdx++) {
      const gIdx = gyIdx * gridW + gxIdx;
      const s = bestScore[gIdx];
      if (s < absThreshold) continue;
      let isPeak = true;
      for (let dy = -1; dy <= 1 && isPeak; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          if (bestScore[(gyIdx + dy) * gridW + (gxIdx + dx)] > s) {
            isPeak = false;
            break;
          }
        }
      }
      if (!isPeak) continue;

      let refX = gxIdx * stride;
      let refY = gyIdx * stride;
      let refR = bestRadius[gIdx];
      let refS = s;
      let refComp = bestComp[gIdx];
      let refShell = bestShell[gIdx];
      let refCargo = bestCargo[gIdx];

      for (let dy = -stride; dy <= stride; dy++) {
        for (let dx = -stride; dx <= stride; dx++) {
          for (const rf of [0.92, 1.0, 1.08]) {
            const nr = Math.max(minR, Math.min(maxR, bestRadius[gIdx] * rf));
            const res = evalRing(gxIdx * stride + dx, gyIdx * stride + dy, nr);
            if (res.score > refS) {
              refS = res.score;
              refX = gxIdx * stride + dx;
              refY = gyIdx * stride + dy;
              refR = nr;
              refComp = res.completeness;
              refShell = res.shellContrast;
              refCargo = res.cargoContrast;
            }
          }
        }
      }

      rawCandidates.push({
        cx: refX / scale,
        cy: refY / scale,
        r: refR / scale,
        score: refS,
        ringCompleteness: refComp,
        shellContrast: refShell,
        cargoContrast: refCargo,
      });
    }
  }

  rawCandidates.sort((a, b) => b.score - a.score);
  const nmsKept: CandidateRing[] = [];
  for (let i = 0; i < rawCandidates.length; i++) {
    const c = rawCandidates[i];
    let overlaps = false;
    for (let j = 0; j < nmsKept.length; j++) {
      const k = nmsKept[j];
      const dist = Math.hypot(c.cx - k.cx, c.cy - k.cy);
      if (dist < (c.r + k.r) * 0.68) {
        overlaps = true;
        break;
      }
    }
    if (!overlaps) nmsKept.push(c);
  }

  const robustPeakRef =
    nmsKept.length >= 4
      ? nmsKept[Math.min(2, Math.floor(nmsKept.length * 0.15))].score
      : nmsKept[0]?.score ?? 0;
  const relThreshold = robustPeakRef * (0.16 + (1 - ringSensitivity) * 0.32);
  const finalThreshold = Math.max(absThreshold, relThreshold);
  return nmsKept.filter((c) => c.score >= finalThreshold);
}

/**
 * Fast 2-pass Chamfer Euclidean Distance Transform on a binary foreground mask.
 */
function computeFastDistTransform(mask: Uint8Array, w: number, h: number): Float32Array {
  const n = w * h;
  const dist = new Float32Array(n);
  const INF = 1e6;
  for (let i = 0; i < n; i++) {
    dist[i] = mask[i] ? INF : 0;
  }
  const DIAG = 1.41421356;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      if (!mask[i]) continue;
      let d = dist[i];
      if (x > 0) d = Math.min(d, dist[i - 1] + 1);
      if (y > 0) {
        d = Math.min(d, dist[i - w] + 1);
        if (x > 0) d = Math.min(d, dist[i - w - 1] + DIAG);
        if (x + 1 < w) d = Math.min(d, dist[i - w + 1] + DIAG);
      }
      dist[i] = d;
    }
  }
  for (let y = h - 1; y >= 0; y--) {
    const row = y * w;
    for (let x = w - 1; x >= 0; x--) {
      const i = row + x;
      if (!mask[i]) continue;
      let d = dist[i];
      if (x + 1 < w) d = Math.min(d, dist[i + 1] + 1);
      if (y + 1 < h) {
        d = Math.min(d, dist[i + w] + 1);
        if (x + 1 < w) d = Math.min(d, dist[i + w + 1] + DIAG);
        if (x > 0) d = Math.min(d, dist[i + w - 1] + DIAG);
      }
      dist[i] = d;
    }
  }
  for (let i = 0; i < n; i++) {
    if (dist[i] >= INF * 0.5) dist[i] = 1;
  }
  return dist;
}

/**
 * Extract individual Encapsulin nanocage instances directly from an upstream DL probability map
 * (`model.segment`, e.g., 3-class boundary-aware local MLP or Python U-Net ONNX).
 * Performs interior hole-filling (for hollow ring predictions), distance-transform + probability
 * seed detection, and watershed separation of touching cages across the entire image.
 */
function detectCandidatesFromProbMap(
  probMap: Float32Array,
  fullW: number,
  fullH: number,
  workW: number,
  workH: number,
  scale: number,
  minDiaPx: number,
  maxDiaPx: number,
  probThreshold: number
): { candidates: CandidateRing[]; effThresh: number } {
  const n = workW * workH;
  const workProb = downsampleArea(probMap.subarray(0, fullW * fullH), fullW, fullH, workW, workH);

  // Calibrate effective threshold smoothly if the model outputs slightly softer probabilities
  const samples: number[] = [];
  const stride = Math.max(1, Math.floor(n / 8192));
  for (let i = 0; i < n; i += stride) samples.push(workProb[i]);
  samples.sort((a, b) => a - b);
  const p98 = percentileSorted(samples, 0.98);
  const p50 = percentileSorted(samples, 0.5);
  let effThresh = Math.max(0.15, Math.min(0.92, probThreshold));
  if (p98 < effThresh && p98 > Math.max(0.22, p50 + 0.12)) {
    effThresh = Math.max(0.22, p50 + (p98 - p50) * 0.58);
  }

  const fg = new Uint8Array(n);
  let fgCount = 0;
  for (let i = 0; i < n; i++) {
    if (workProb[i] >= effThresh) {
      fg[i] = 1;
      fgCount++;
    }
  }
  if (fgCount < 8) {
    return { candidates: [], effThresh };
  }

  // Fill enclosed holes inside ring-shaped DL predictions so each Encapsulin cage forms a solid disk
  const visitedBg = new Uint8Array(n);
  const queue = new Int32Array(n);
  let qHead = 0;
  let qTail = 0;
  for (let x = 0; x < workW; x++) {
    const top = x;
    const bot = (workH - 1) * workW + x;
    if (!fg[top] && !visitedBg[top]) {
      visitedBg[top] = 1;
      queue[qTail++] = top;
    }
    if (!fg[bot] && !visitedBg[bot]) {
      visitedBg[bot] = 1;
      queue[qTail++] = bot;
    }
  }
  for (let y = 1; y < workH - 1; y++) {
    const left = y * workW;
    const right = left + workW - 1;
    if (!fg[left] && !visitedBg[left]) {
      visitedBg[left] = 1;
      queue[qTail++] = left;
    }
    if (!fg[right] && !visitedBg[right]) {
      visitedBg[right] = 1;
      queue[qTail++] = right;
    }
  }
  while (qHead < qTail) {
    const cur = queue[qHead++];
    const cx = cur % workW;
    const cy = (cur - cx) / workW;
    if (cx > 0 && !fg[cur - 1] && !visitedBg[cur - 1]) {
      visitedBg[cur - 1] = 1;
      queue[qTail++] = cur - 1;
    }
    if (cx + 1 < workW && !fg[cur + 1] && !visitedBg[cur + 1]) {
      visitedBg[cur + 1] = 1;
      queue[qTail++] = cur + 1;
    }
    if (cy > 0 && !fg[cur - workW] && !visitedBg[cur - workW]) {
      visitedBg[cur - workW] = 1;
      queue[qTail++] = cur - workW;
    }
    if (cy + 1 < workH && !fg[cur + workW] && !visitedBg[cur + workW]) {
      visitedBg[cur + workW] = 1;
      queue[qTail++] = cur + workW;
    }
  }

  const maxHolePx = Math.max(16, Math.round(Math.PI * Math.pow((maxDiaPx * 0.42) * scale, 2)));
  const holeSeen = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (fg[i] || visitedBg[i] || holeSeen[i]) continue;
    let hHead = 0;
    let hTail = 0;
    queue[hTail++] = i;
    holeSeen[i] = 1;
    while (hHead < hTail) {
      const cur = queue[hHead++];
      const cx = cur % workW;
      const cy = (cur - cx) / workW;
      if (cx > 0 && !fg[cur - 1] && !visitedBg[cur - 1] && !holeSeen[cur - 1]) {
        holeSeen[cur - 1] = 1;
        queue[hTail++] = cur - 1;
      }
      if (cx + 1 < workW && !fg[cur + 1] && !visitedBg[cur + 1] && !holeSeen[cur + 1]) {
        holeSeen[cur + 1] = 1;
        queue[hTail++] = cur + 1;
      }
      if (cy > 0 && !fg[cur - workW] && !visitedBg[cur - workW] && !holeSeen[cur - workW]) {
        holeSeen[cur - workW] = 1;
        queue[hTail++] = cur - workW;
      }
      if (cy + 1 < workH && !fg[cur + workW] && !visitedBg[cur + workW] && !holeSeen[cur + workW]) {
        holeSeen[cur + workW] = 1;
        queue[hTail++] = cur + workW;
      }
    }
    if (hTail <= maxHolePx) {
      for (let k = 0; k < hTail; k++) fg[queue[k]] = 1;
    }
  }

  // Distance transform + probability-weighted peak map for splitting touching DL cages
  const dist = computeFastDistTransform(fg, workW, workH);
  const scoreMap = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (!fg[i]) continue;
    scoreMap[i] = dist[i] * (0.62 + 0.38 * workProb[i]);
  }
  const smoothScore = smooth3x3(scoreMap, workW, workH);

  const minRWork = Math.max(1.5, minDiaPx * 0.32 * scale);
  const rawPeaks: Array<{ x: number; y: number; r: number; s: number }> = [];
  const winR = Math.max(2, Math.min(4, Math.round(minRWork * 0.7)));
  for (let y = 1; y < workH - 1; y++) {
    const row = y * workW;
    for (let x = 1; x < workW - 1; x++) {
      const idx = row + x;
      if (!fg[idx] || dist[idx] < minRWork) continue;
      const sc = smoothScore[idx];
      let isMax = true;
      const y0 = Math.max(0, y - winR);
      const y1 = Math.min(workH - 1, y + winR);
      const x0 = Math.max(0, x - winR);
      const x1 = Math.min(workW - 1, x + winR);
      for (let yy = y0; yy <= y1 && isMax; yy++) {
        const nRow = yy * workW;
        for (let xx = x0; xx <= x1; xx++) {
          if (xx === x && yy === y) continue;
          const ns = smoothScore[nRow + xx];
          if (ns > sc || (ns === sc && (yy < y || (yy === y && xx < x)))) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) {
        rawPeaks.push({ x, y, r: dist[idx], s: sc });
      }
    }
  }
  rawPeaks.sort((a, b) => b.s - a.s);

  // Merge duplicate peaks inside the same cage unless separated by a clear neck or probability crevice
  const seeds: Array<{ x: number; y: number; r: number; s: number }> = [];
  const hasNeckBetween = (ax: number, ay: number, ar: number, bx: number, by: number, br: number): boolean => {
    const steps = Math.max(4, Math.min(48, Math.round(Math.hypot(bx - ax, by - ay))));
    const minEnd = Math.min(ar, br);
    let minD = Infinity;
    let minP = Infinity;
    for (let k = 1; k < steps; k++) {
      const t = k / steps;
      const sx = Math.round(ax + (bx - ax) * t);
      const sy = Math.round(ay + (by - ay) * t);
      const idx = sy * workW + sx;
      if (!fg[idx]) return true;
      if (dist[idx] < minD) minD = dist[idx];
      if (workProb[idx] < minP) minP = workProb[idx];
    }
    return minD < minEnd * 0.64 || minP < effThresh * 0.96;
  };

  for (const pk of rawPeaks) {
    let suppress = false;
    for (const s of seeds) {
      const d = Math.hypot(pk.x - s.x, pk.y - s.y);
      const minGap = Math.max(minRWork * 1.3, (pk.r + s.r) * 0.62);
      if (d < minGap && !hasNeckBetween(pk.x, pk.y, pk.r, s.x, s.y, s.r)) {
        suppress = true;
        break;
      }
    }
    if (!suppress) seeds.push(pk);
  }

  // Label every foreground connected component: assign multi-seed components via Voronoi-in-mask + BFS watershed
  const labels = new Int32Array(n);
  if (seeds.length > 0) {
    // Seeded multi-source bucket priority queue (quantized 0..255 by smoothScore)
    const buckets: number[][] = Array.from({ length: 256 }, () => []);
    let maxScoreVal = 1e-3;
    for (let i = 0; i < n; i++) {
      if (smoothScore[i] > maxScoreVal) maxScoreVal = smoothScore[i];
    }
    for (let si = 0; si < seeds.length; si++) {
      const idx = seeds[si].y * workW + seeds[si].x;
      if (labels[idx] !== 0) continue;
      labels[idx] = si + 1;
      const b = Math.min(255, Math.max(0, Math.round((smoothScore[idx] / maxScoreVal) * 255)));
      buckets[b].push(idx);
    }
    let topB = 255;
    while (topB >= 0) {
      if (buckets[topB].length === 0) {
        topB--;
        continue;
      }
      const cur = buckets[topB].pop()!;
      const lbl = labels[cur];
      const cx = cur % workW;
      const cy = (cur - cx) / workW;
      const nbs = [
        cx > 0 ? cur - 1 : -1,
        cx + 1 < workW ? cur + 1 : -1,
        cy > 0 ? cur - workW : -1,
        cy + 1 < workH ? cur + workW : -1,
      ];
      for (const nb of nbs) {
        if (nb < 0 || !fg[nb] || labels[nb] !== 0) continue;
        labels[nb] = lbl;
        const b = Math.min(255, Math.max(0, Math.round((smoothScore[nb] / maxScoreVal) * 255)));
        buckets[b].push(nb);
        if (b > topB) topB = b;
      }
    }
  }

  // Also capture any remaining valid foreground connected components that were smaller than winR
  let nextLabel = seeds.length + 1;
  for (let i = 0; i < n; i++) {
    if (!fg[i] || labels[i] !== 0) continue;
    const lbl = nextLabel++;
    let cHead = 0;
    let cTail = 0;
    queue[cTail++] = i;
    labels[i] = lbl;
    while (cHead < cTail) {
      const cur = queue[cHead++];
      const cx = cur % workW;
      const cy = (cur - cx) / workW;
      if (cx > 0 && fg[cur - 1] && labels[cur - 1] === 0) {
        labels[cur - 1] = lbl;
        queue[cTail++] = cur - 1;
      }
      if (cx + 1 < workW && fg[cur + 1] && labels[cur + 1] === 0) {
        labels[cur + 1] = lbl;
        queue[cTail++] = cur + 1;
      }
      if (cy > 0 && fg[cur - workW] && labels[cur - workW] === 0) {
        labels[cur - workW] = lbl;
        queue[cTail++] = cur - workW;
      }
      if (cy + 1 < workH && fg[cur + workW] && labels[cur + workW] === 0) {
        labels[cur + workW] = lbl;
        queue[cTail++] = cur + workW;
      }
    }
  }

  // Aggregate each labeled instance into a CandidateRing in full-resolution coordinates
  const countLabels = nextLabel;
  const sumX = new Float64Array(countLabels);
  const sumY = new Float64Array(countLabels);
  const sumP = new Float64Array(countLabels);
  const area = new Int32Array(countLabels);
  for (let y = 0; y < workH; y++) {
    const row = y * workW;
    for (let x = 0; x < workW; x++) {
      const lbl = labels[row + x];
      if (lbl <= 0) continue;
      sumX[lbl] += x;
      sumY[lbl] += y;
      sumP[lbl] += workProb[row + x];
      area[lbl]++;
    }
  }

  const candidates: CandidateRing[] = [];
  for (let lbl = 1; lbl < countLabels; lbl++) {
    const a = area[lbl];
    if (a < 5) continue;
    const eqRWork = Math.sqrt(a / Math.PI);
    const fullDia = (eqRWork * 2) / scale;
    if (fullDia < minDiaPx * 0.65 || fullDia > maxDiaPx * 1.4) continue;
    const meanP = sumP[lbl] / a;
    candidates.push({
      cx: (sumX[lbl] / a + 0.5) / scale,
      cy: (sumY[lbl] / a + 0.5) / scale,
      r: eqRWork / scale,
      score: meanP,
      ringCompleteness: Math.min(1, Math.max(0.45, meanP)),
      shellContrast: meanP,
      cargoContrast: 0,
      fgFrac: 1,
    });
  }

  return { candidates, effThresh };
}

/**
 * Concentric-Ring Encapsulin Nanocage Detector:
 * Automatically adapts to BOTH negative-stain bright-field TEM ('dark_on_bright': dark outer shadow rim,
 * lighter inner protein shell, dark interior cargo on bright background, including dense clusters)
 * AND bright-shell dark-halo micrographs ('bright_shell'), with 36-ray Voronoi-clamped sub-pixel
 * contour snapping and dark interior cargo quantification.
 * When an upstream `model.segment` probability map (`probMap`) is supplied, executes DL-guided
 * watershed instance extraction and probability-contour snapping across the entire image.
 */
export function runEncapsulinSegmentation(
  specimen: Specimen,
  gray: Float32Array,
  width: number,
  cropRows: number,
  params: EncapsulinParams
): EncapsulinDetectionResult {
  const h = Math.max(1, Math.min(cropRows, Math.floor(gray.length / Math.max(1, width))));
  const minDiaPx = Math.max(8, Number(params.minDiameterPx) || 12);
  const maxDiaPx = Math.max(minDiaPx + 4, Number(params.maxDiameterPx) || 180);
  const ringSensitivity = Math.max(0.15, Math.min(0.95, Number(params.ringSensitivity) || 0.66));
  const minCircularity = Math.max(0.40, Math.min(0.95, Number(params.minCircularity) || 0.60));
  const boundaryAnchor = params.boundaryAnchor === 'shadow_outer' ? 'shadow_outer' : 'membrane_outer';
  const detectCargo = params.detectCargo !== false;
  const excludeBorder = Boolean(params.excludeBorder);
  const probMap =
    params.probMap && params.probMap.length >= width * h ? params.probMap : undefined;
  const probThreshold = params.probThreshold ?? 0.5;
  const corrections = params.corrections ?? [];

  const stats = assessLowContrastScore(gray, width, h);

  // Fast working resolution (320px max) keeps multi-scale concentric search well under 1s on 1K+ micrographs
  const maxDim = Math.max(width, h);
  const scale = maxDim > 320 ? 320 / maxDim : 1.0;
  const workW = Math.max(32, Math.round(width * scale));
  const workH = Math.max(32, Math.round(h * scale));

  let resolvedPolarity: 'dark_on_bright' | 'bright_shell' = 'dark_on_bright';
  let kept: CandidateRing[];
  let effProbThresh = probThreshold;

  if (probMap) {
    const dlRes = detectCandidatesFromProbMap(
      probMap,
      width,
      h,
      workW,
      workH,
      scale,
      minDiaPx,
      maxDiaPx,
      probThreshold
    );
    kept = dlRes.candidates;
    effProbThresh = dlRes.effThresh;
  } else {
    const workRaw = downsampleArea(gray.subarray(0, width * h), width, h, workW, workH);
    const workSmooth = smooth3x3(workRaw, workW, workH);
    const { gx, gy } = computeSobel(workSmooth, workW, workH);

    resolvedPolarity =
      params.polarity === 'dark_on_bright' || params.polarity === 'bright_shell'
        ? params.polarity
        : detectEncapsulinPolarity(workSmooth, gx, gy, workW, workH);

    kept =
      resolvedPolarity === 'dark_on_bright'
        ? detectDarkOnBrightCandidates(
            workSmooth,
            gx,
            gy,
            workW,
            workH,
            scale,
            minDiaPx,
            maxDiaPx,
            ringSensitivity
          )
        : detectBrightShellCandidates(
            workSmooth,
            gx,
            gy,
            workW,
            workH,
            scale,
            minDiaPx,
            maxDiaPx,
            ringSensitivity
          );
  }

  // Full-resolution 36-ray Voronoi-clamped sub-pixel contour snapping + dark interior cargo quantification
  const fullSmooth = smooth3x3(gray.subarray(0, width * h), width, h);
  const pxSize = specimen.calibration.pixelSize;
  const unit = specimen.calibration.spaceUnit;
  const M = 36;

  // Compute robust contrast reference for cargo quantification
  const fullSamples: number[] = [];
  const fStep = Math.max(1, Math.floor((width * h) / 16384));
  for (let i = 0; i < width * h; i += fStep) fullSamples.push(fullSmooth[i]);
  fullSamples.sort((a, b) => a - b);
  const cargoContrastRef = Math.max(
    8,
    (percentileSorted(fullSamples, 0.98) - percentileSorted(fullSamples, 0.02)) * 0.18
  );

  const excludedIds = new Set(
    corrections
      .filter((c) => c.field === 'excluded' && c.newValue === true)
      .map((c) => c.objectId)
  );

  const objects: DetectionObject[] = [];
  const shapes: OverlayShape[] = [];
  const diametersPhys: number[] = [];
  let loadedCount = 0;
  let totalCargoParticles = 0;

  let nextId = 1;
  for (let i = 0; i < kept.length; i++) {
    const cand = kept[i];
    if (excludedIds.has(nextId)) {
      nextId++;
      continue;
    }

    const rRays = new Float32Array(M);

    for (let m = 0; m < M; m++) {
      const theta = (m / M) * Math.PI * 2;
      const ca = Math.cos(theta);
      const sa = Math.sin(theta);

      // Compute power-diagram (Voronoi) contact limit against all neighboring Encapsulins so touching masks never overlap
      let maxVoronoiR = cand.r * (probMap ? 1.48 : 1.24);
      for (let j = 0; j < kept.length; j++) {
        if (j === i) continue;
        const nb = kept[j];
        const dx = nb.cx - cand.cx;
        const dy = nb.cy - cand.cy;
        const distSq = dx * dx + dy * dy;
        const reach = (cand.r + nb.r) * 1.4;
        if (distSq > reach * reach) continue;
        const dot = dx * ca + dy * sa;
        if (dot <= 0.1) continue;
        const splitR = (distSq + cand.r * cand.r - nb.r * nb.r) / (2 * dot);
        if (splitR > cand.r * 0.5 && splitR < maxVoronoiR) {
          maxVoronoiR = splitR * 0.985;
        }
      }

      if (probMap) {
        // DL probability-guided boundary snapping: march outward from core until probMap crosses effProbThresh
        const rMax = Math.max(3, Math.min(maxVoronoiR, cand.r * 1.45));
        const steps = Math.max(10, Math.round(rMax * 1.5));
        let lastInsideR = Math.min(rMax, cand.r * 0.5);
        let sawInside = false;
        let boundaryR = Math.min(rMax, cand.r);
        let prevP = bilinearSample(probMap, width, h, cand.cx, cand.cy);
        if (prevP >= effProbThresh) sawInside = true;

        for (let sIdx = 1; sIdx <= steps; sIdx++) {
          const rr = (rMax * sIdx) / steps;
          const px = cand.cx + ca * rr;
          const py = cand.cy + sa * rr;
          if (px < 0 || px >= width - 1 || py < 0 || py >= h - 1) {
            boundaryR = rr;
            break;
          }
          const pv = bilinearSample(probMap, width, h, px, py);
          if (pv >= effProbThresh) {
            sawInside = true;
            lastInsideR = rr;
            boundaryR = rr;
          } else if (sawInside && rr >= cand.r * 0.45) {
            // Sub-pixel linear crossing of effProbThresh
            const denom = Math.max(1e-4, prevP - pv);
            const frac = Math.max(0, Math.min(1, (prevP - effProbThresh) / denom));
            boundaryR = ((sIdx - 1 + frac) * rMax) / steps;
            break;
          }
          prevP = pv;
        }
        rRays[m] = Math.min(maxVoronoiR, sawInside ? Math.max(lastInsideR * 0.85, boundaryR) : Math.min(rMax, cand.r));
      } else if (resolvedPolarity === 'dark_on_bright') {
        // Dark-rimmed particle on bright background: locate outer dark rim trough near 0.72R..1.05R,
        // then snap outward to steepest dark->bright outer edge (or contact crease).
        const rStart = Math.max(2, cand.r * 0.74);
        const rEnd = Math.max(rStart + 2, Math.min(maxVoronoiR, cand.r * 1.22));
        const steps = Math.max(8, Math.round((rEnd - rStart) * 1.6));

        let bestRiseR = Math.min(rEnd, cand.r * 0.98);
        let bestRise = -Infinity;
        let darkRimR = Math.min(rEnd, cand.r * 0.92);
        let darkRimVal = Infinity;

        let prevVal = bilinearSample(fullSmooth, width, h, cand.cx + ca * rStart, cand.cy + sa * rStart);
        for (let sIdx = 1; sIdx <= steps; sIdx++) {
          const rr = rStart + ((rEnd - rStart) * sIdx) / steps;
          const px = cand.cx + ca * rr;
          const py = cand.cy + sa * rr;
          if (px < 0 || px >= width - 1 || py < 0 || py >= h - 1) break;
          const v = bilinearSample(fullSmooth, width, h, px, py);
          if (rr <= cand.r * 1.04 && v < darkRimVal) {
            darkRimVal = v;
            darkRimR = rr;
          }
          const rise = v - prevVal;
          // Slightly prefer rises close to the estimated radius cand.r
          const distPenalty = 1 - 0.18 * Math.min(1, Math.abs(rr - cand.r) / Math.max(4, cand.r * 0.35));
          const weightedRise = rise * distPenalty;
          if (weightedRise > bestRise) {
            bestRise = weightedRise;
            bestRiseR = rr;
          }
          prevVal = v;
        }

        if (bestRise > stats.noiseSigma * 0.35) {
          rRays[m] =
            boundaryAnchor === 'shadow_outer'
              ? Math.min(maxVoronoiR, bestRiseR + Math.max(0.8, cand.r * 0.04))
              : Math.min(maxVoronoiR, bestRiseR);
        } else {
          // On a tightly touching side with no bright gap, anchor cleanly at the dark rim / Voronoi contact wall
          rRays[m] = Math.min(maxVoronoiR, Math.max(darkRimR, cand.r * 0.94));
        }
      } else {
        // Bright-shell polarity: find bright membrane peak near 0.60R..1.04R, then step outward to outer wall/shadow
        const rSearchStart = Math.max(2, cand.r * 0.60);
        const rSearchEnd = cand.r * 1.04;
        let bestMemR = cand.r * 0.82;
        let bestMemVal = -Infinity;
        const stepsMem = Math.max(6, Math.round((rSearchEnd - rSearchStart) * 2));
        for (let sIdx = 0; sIdx <= stepsMem; sIdx++) {
          const rr = rSearchStart + ((rSearchEnd - rSearchStart) * sIdx) / stepsMem;
          const v = bilinearSample(fullSmooth, width, h, cand.cx + ca * rr, cand.cy + sa * rr);
          if (v > bestMemVal) {
            bestMemVal = v;
            bestMemR = rr;
          }
        }

        const rOutEnd = Math.min(maxVoronoiR * 1.06, cand.r * 1.32);
        const stepsOut = Math.max(6, Math.round((rOutEnd - bestMemR) * 2));
        let steepestDropR = Math.min(rOutEnd, bestMemR + Math.max(1.2, cand.r * 0.14));
        let steepestDrop = -Infinity;
        let troughR = steepestDropR;
        let troughVal = Infinity;

        let prevVal = bestMemVal;
        for (let sIdx = 1; sIdx <= stepsOut; sIdx++) {
          const rr = bestMemR + ((rOutEnd - bestMemR) * sIdx) / stepsOut;
          const v = bilinearSample(fullSmooth, width, h, cand.cx + ca * rr, cand.cy + sa * rr);
          const drop = prevVal - v;
          if (drop > steepestDrop) {
            steepestDrop = drop;
            steepestDropR = rr;
          }
          if (v < troughVal) {
            troughVal = v;
            troughR = rr;
          }
          prevVal = v;
        }

        if (boundaryAnchor === 'shadow_outer') {
          rRays[m] = Math.min(maxVoronoiR, Math.min(cand.r * 1.32, troughR + Math.max(1.0, cand.r * 0.08)));
        } else {
          rRays[m] = Math.min(maxVoronoiR, steepestDropR);
        }
      }
    }

    // Circular median + Gaussian regularization to preserve smooth nearly-circular shell boundary
    const medRays = new Float32Array(M);
    for (let m = 0; m < M; m++) {
      const win = [
        rRays[(m - 2 + M) % M],
        rRays[(m - 1 + M) % M],
        rRays[m],
        rRays[(m + 1) % M],
        rRays[(m + 2) % M],
      ].sort((a, b) => a - b);
      medRays[m] = win[2];
    }
    const smoothRays = new Float32Array(M);
    let meanRay = 0;
    for (let m = 0; m < M; m++) {
      const sr = 0.2 * medRays[(m - 1 + M) % M] + 0.6 * medRays[m] + 0.2 * medRays[(m + 1) % M];
      smoothRays[m] = sr;
      meanRay += sr;
    }
    meanRay /= M;

    const poly: Array<[number, number]> = [];
    let touchingBorder = false;
    const radialClampLo = probMap ? 0.62 : 0.78;
    const radialClampHi = probMap ? 1.38 : 1.22;
    for (let m = 0; m < M; m++) {
      const theta = (m / M) * Math.PI * 2;
      const rr = Math.max(meanRay * radialClampLo, Math.min(meanRay * radialClampHi, smoothRays[m]));
      const px = Math.max(0, Math.min(width - 1, cand.cx + Math.cos(theta) * rr));
      const py = Math.max(0, Math.min(h - 1, cand.cy + Math.sin(theta) * rr));
      if (px <= 1.5 || py <= 1.5 || px >= width - 2.5 || py >= h - 2.5) {
        touchingBorder = true;
      }
      poly.push([Number(px.toFixed(1)), Number(py.toFixed(1))]);
    }

    if (excludeBorder && touchingBorder) continue;

    const { area: areaPx, perimeter: perimPx } = polygonAreaAndPerimeter(poly);
    const eqDiaPx = Math.sqrt((4 * areaPx) / Math.PI);
    if (eqDiaPx < minDiaPx * (probMap ? 0.65 : 0.78) || eqDiaPx > maxDiaPx * 1.35) continue;

    const circularity = perimPx > 0 ? Math.min(1, (4 * Math.PI * areaPx) / (perimPx * perimPx)) : 0;
    const effMinCirc = probMap ? Math.min(minCircularity, 0.42) : minCircularity;
    if (circularity < effMinCirc) continue;

    // Quantify dark encapsulated cargo granules inside the cavity (r < 0.60 * meanRay)
    let cargoCount = 0;
    let cargoAreaPct = 0;
    if (detectCargo && meanRay >= 5) {
      const innerR = meanRay * 0.60;
      const x0 = Math.max(0, Math.floor(cand.cx - innerR));
      const x1 = Math.min(width - 1, Math.ceil(cand.cx + innerR));
      const y0 = Math.max(0, Math.floor(cand.cy - innerR));
      const y1 = Math.min(h - 1, Math.ceil(cand.cy + innerR));
      const innerVals: number[] = [];
      for (let y = y0; y <= y1; y++) {
        const dy = y - cand.cy;
        for (let x = x0; x <= x1; x++) {
          const dx = x - cand.cx;
          if (dx * dx + dy * dy <= innerR * innerR) {
            innerVals.push(gray[y * width + x]);
          }
        }
      }
      if (innerVals.length >= 12) {
        const sortedIn = [...innerVals].sort((a, b) => a - b);
        const cavityBg = percentileSorted(sortedIn, 0.78);
        const cavityLow = percentileSorted(sortedIn, 0.12);
        const dropDepth = cavityBg - cavityLow;
        const darkThreshold = cavityBg - Math.max(stats.noiseSigma * 1.9, dropDepth * 0.45);

        if (dropDepth > Math.max(stats.noiseSigma * 1.6, cargoContrastRef * 0.35)) {
          const bw = x1 - x0 + 1;
          const bh = y1 - y0 + 1;
          const darkMask = new Uint8Array(bw * bh);
          let darkPx = 0;
          for (let y = y0; y <= y1; y++) {
            const dy = y - cand.cy;
            for (let x = x0; x <= x1; x++) {
              const dx = x - cand.cx;
              if (dx * dx + dy * dy <= innerR * innerR && gray[y * width + x] < darkThreshold) {
                darkMask[(y - y0) * bw + (x - x0)] = 1;
                darkPx++;
              }
            }
          }
          const visited = new Uint8Array(bw * bh);
          const q = new Int32Array(bw * bh);
          const minCargoPx = Math.max(2, Math.round(innerVals.length * 0.012));
          for (let idx = 0; idx < bw * bh; idx++) {
            if (!darkMask[idx] || visited[idx]) continue;
            let head = 0;
            let tail = 0;
            q[tail++] = idx;
            visited[idx] = 1;
            let compSz = 0;
            while (head < tail) {
              const cur = q[head++];
              compSz++;
              const cxLocal = cur % bw;
              const cyLocal = (cur - cxLocal) / bw;
              if (cxLocal > 0 && darkMask[cur - 1] && !visited[cur - 1]) {
                visited[cur - 1] = 1;
                q[tail++] = cur - 1;
              }
              if (cxLocal + 1 < bw && darkMask[cur + 1] && !visited[cur + 1]) {
                visited[cur + 1] = 1;
                q[tail++] = cur + 1;
              }
              if (cyLocal > 0 && darkMask[cur - bw] && !visited[cur - bw]) {
                visited[cur - bw] = 1;
                q[tail++] = cur - bw;
              }
              if (cyLocal + 1 < bh && darkMask[cur + bw] && !visited[cur + bw]) {
                visited[cur + bw] = 1;
                q[tail++] = cur + bw;
              }
            }
            if (compSz >= minCargoPx && compSz <= innerVals.length * 0.65) {
              cargoCount++;
            }
          }
          if (cargoCount > 0) {
            cargoAreaPct = Number(((darkPx / innerVals.length) * 100).toFixed(1));
            loadedCount++;
            totalCargoParticles += cargoCount;
          }
        }
      }
    }

    const diaPhys = Number((eqDiaPx * pxSize).toFixed(2));
    const areaPhys = Number((areaPx * pxSize * pxSize).toFixed(2));
    const confidence = Number(Math.max(0.5, Math.min(0.99, 0.55 + cand.ringCompleteness * 0.42)).toFixed(2));

    const cls: DetectionObject['cls'] = detectCargo
      ? cargoCount > 0
        ? 'positive'
        : 'negative'
      : circularity < 0.80
      ? 'irregular'
      : 'normal';

    const id = nextId++;
    diametersPhys.push(diaPhys);

    objects.push({
      id,
      kind: 'particle',
      x: Number(cand.cx.toFixed(1)),
      y: Number(cand.cy.toFixed(1)),
      diameter: diaPhys,
      area: areaPhys,
      circularity: Number(circularity.toFixed(3)),
      solidity: Number(Math.min(1, circularity + 0.04).toFixed(3)),
      subRegionCount: detectCargo ? cargoCount : undefined,
      subAreaRatioPct: detectCargo ? cargoAreaPct : undefined,
      cls,
      flagged: false,
      confidence,
    });

    shapes.push({
      id: `enc_${id}`,
      kind: 'polygon',
      points: poly,
      color: '#06B6D4',
      fill: 'rgba(6, 182, 212, 0.46)',
      label: `#${id}`,
      objectId: id,
      layer: 'segmentation',
    });
  }

  const count = objects.length;
  const meanDia = count > 0 ? diametersPhys.reduce((a, b) => a + b, 0) / count : 0;
  const stdDia =
    count > 1
      ? Math.sqrt(
          diametersPhys.reduce((acc, v) => acc + (v - meanDia) * (v - meanDia), 0) / (count - 1)
        )
      : 0;
  const cvPct = meanDia > 0 ? (stdDia / meanDia) * 100 : 0;
  const sortedDias = [...diametersPhys].sort((a, b) => a - b);
  const d50 = count > 0 ? percentileSorted(sortedDias, 0.5) : 0;
  const meanCirc =
    count > 0 ? objects.reduce((acc, o) => acc + (o.circularity ?? 0), 0) / count : 0;
  const loadedPct = count > 0 ? (loadedCount / count) * 100 : 0;
  const avgCargo = count > 0 ? totalCargoParticles / count : 0;

  const summary: SummaryMetric[] = [
    {
      key: 'encapsulin_count',
      labelZh: '封装蛋白数量',
      labelEn: 'Encapsulin Count',
      value: count,
      unit: '',
      highlight: true,
    },
    {
      key: 'mean_diameter',
      labelZh: '平均直径',
      labelEn: 'Mean Diameter',
      value: count > 0 ? Number(meanDia.toFixed(2)) : null,
      unit,
      highlight: true,
    },
    {
      key: 'diameter_d50',
      labelZh: '中位直径 D50',
      labelEn: 'Median D50',
      value: count > 0 ? Number(d50.toFixed(2)) : null,
      unit,
    },
    {
      key: 'diameter_cv',
      labelZh: '直径变异系数 CV',
      labelEn: 'Diameter CV',
      value: count > 1 ? Number(cvPct.toFixed(1)) : null,
      unit: '%',
    },
    {
      key: 'mean_circularity',
      labelZh: '平均圆度',
      labelEn: 'Mean Circularity',
      value: count > 0 ? Number(meanCirc.toFixed(3)) : null,
      unit: '',
    },
  ];

  if (detectCargo) {
    summary.push({
      key: 'cargo_loaded_pct',
      labelZh: '含包裹颗粒比例',
      labelEn: 'Cargo-Loaded Rate',
      value: count > 0 ? Number(loadedPct.toFixed(1)) : null,
      unit: '%',
      detailZh: `检出含深色内部颗粒 ${loadedCount}/${count} 个（均值 ${avgCargo.toFixed(1)} 粒/笼）`,
      detailEn: `${loadedCount}/${count} cages contain dark interior cargo (avg ${avgCargo.toFixed(1)}/cage)`,
    });
  }

  const summaryMap: Record<string, number | string | null> = {
    encapsulin_count: count,
    particle_count: count,
    mean_diameter: count > 0 ? Number(meanDia.toFixed(2)) : null,
    diameter_d50: count > 0 ? Number(d50.toFixed(2)) : null,
    diameter_cv: count > 1 ? Number(cvPct.toFixed(1)) : null,
    mean_circularity: count > 0 ? Number(meanCirc.toFixed(3)) : null,
    cargo_loaded_pct: detectCargo && count > 0 ? Number(loadedPct.toFixed(1)) : null,
    avg_cargo_count: detectCargo && count > 0 ? Number(avgCargo.toFixed(2)) : null,
  };

  return {
    objects,
    shapes,
    summary,
    summaryMap,
    histogram:
      diametersPhys.length > 0
        ? {
            labelZh: '封装蛋白直径分布',
            labelEn: 'Encapsulin Diameter Distribution',
            unit,
            values: diametersPhys,
            mean: Number(meanDia.toFixed(2)),
          }
        : undefined,
    warnings: [],
  };
}
