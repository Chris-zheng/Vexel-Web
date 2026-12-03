import type {
  AdaptedParamAdjustment,
  AdaptiveParamReport,
  ImageAdaptationProfile,
  UnifiedRecipe,
  WorkflowStep,
} from '../types/vexel';
import { assessLowContrastScore } from './multiscaleFusion';

/**
 * Canonical balanced microscopy baseline used when an auto-adaptive recipe
 * does not have a user-saved reference image profile yet.
 */
export const CANONICAL_REFERENCE_PROFILE: ImageAdaptationProfile = {
  meanBrightness: 128,
  dynamicRange: 140,
  globalStd: 42,
  noiseSigma: 5.5,
  contrastToNoise: 25.5,
  bgGradient: 24,
  polaritySkew: 0,
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function roundToStep(v: number, step: number, lo: number, hi: number): number {
  const clamped = clamp(v, lo, hi);
  if (step <= 0) return clamped;
  const snapped = Math.round(clamped / step) * step;
  const decimals = step < 0.1 ? 2 : step < 1 ? 2 : 0;
  return Number(clamp(snapped, lo, hi).toFixed(decimals));
}

/**
 * Computes deterministic, fast O(N_sampled) brightness, contrast, shot-noise,
 * and uneven-illumination diagnostics for any microscopy grayscale frame.
 */
export function computeImageAdaptationProfile(
  gray: Float32Array,
  width: number,
  height: number,
  cropRows?: number
): ImageAdaptationProfile {
  const rows = Math.max(1, Math.min(cropRows ?? height, height, Math.floor(gray.length / Math.max(1, width))));
  const base = assessLowContrastScore(gray, width, rows);

  // Measure uneven illumination / vignetting / ice-thickness gradient via 4x4 spatial grid block medians
  const gridN = 4;
  const blockMedians: number[] = [];
  if (width >= 16 && rows >= 16) {
    const bw = Math.floor(width / gridN);
    const bh = Math.floor(rows / gridN);
    for (let gy = 0; gy < gridN; gy++) {
      for (let gx = 0; gx < gridN; gx++) {
        const x0 = gx * bw;
        const y0 = gy * bh;
        const x1 = gx === gridN - 1 ? width : x0 + bw;
        const y1 = gy === gridN - 1 ? rows : y0 + bh;
        const stepX = Math.max(1, Math.floor((x1 - x0) / 14));
        const stepY = Math.max(1, Math.floor((y1 - y0) / 14));
        const vals: number[] = [];
        for (let y = y0; y < y1; y += stepY) {
          const rowOff = y * width;
          for (let x = x0; x < x1; x += stepX) {
            vals.push(gray[rowOff + x]);
          }
        }
        if (vals.length > 0) {
          vals.sort((a, b) => a - b);
          blockMedians.push(vals[Math.floor(vals.length * 0.5)]);
        }
      }
    }
  }

  let bgGradient = 0;
  if (blockMedians.length >= 2) {
    let minB = Infinity;
    let maxB = -Infinity;
    for (let i = 0; i < blockMedians.length; i++) {
      if (blockMedians[i] < minB) minB = blockMedians[i];
      if (blockMedians[i] > maxB) maxB = blockMedians[i];
    }
    bgGradient = Math.max(0, maxB - minB);
  }

  const polaritySkew = (base.p95 - base.p50) - (base.p50 - base.p05);

  return {
    meanBrightness: Number(base.p50.toFixed(1)),
    dynamicRange: Number(base.dynamicRange.toFixed(1)),
    globalStd: Number(base.globalStd.toFixed(1)),
    noiseSigma: Number(base.noiseSigma.toFixed(2)),
    contrastToNoise: Number(base.contrastToNoise.toFixed(1)),
    bgGradient: Number(bgGradient.toFixed(1)),
    polaritySkew: Number(polaritySkew.toFixed(1)),
  };
}

/**
 * Keeps the workflow step structure and order 100% invariant, while smoothly
 * adapting each enabled step's parameter values to the target image's
 * brightness, contrast, illumination gradient, and shot-noise level.
 */
export function adaptRecipeForImage(
  recipe: UnifiedRecipe,
  gray: Float32Array,
  width: number,
  height: number,
  cropRows?: number
): { adaptedRecipe: UnifiedRecipe; report?: AdaptiveParamReport } {
  if (!recipe.autoAdaptParams) {
    return { adaptedRecipe: recipe, report: undefined };
  }

  const target = computeImageAdaptationProfile(gray, width, height, cropRows);
  const usedSavedReference = Boolean(recipe.referenceProfile);
  const ref = recipe.referenceProfile ?? CANONICAL_REFERENCE_PROFILE;

  const noiseRatio = clamp(target.noiseSigma / Math.max(2.0, ref.noiseSigma), 0.45, 2.4);
  const snrRatio = clamp(target.contrastToNoise / Math.max(4.0, ref.contrastToNoise), 0.35, 2.2);
  const drRatio = clamp(target.dynamicRange / Math.max(24, ref.dynamicRange), 0.4, 2.0);
  const gradDelta = clamp((target.bgGradient - ref.bgGradient) / 60, -0.7, 1.0);
  const brightnessDelta = target.meanBrightness - ref.meanBrightness;

  const noisePct = Math.round((noiseRatio - 1) * 100);
  const drPct = Math.round((drRatio - 1) * 100);
  const snrPct = Math.round((snrRatio - 1) * 100);

  const adjustments: AdaptedParamAdjustment[] = [];

  const adaptedSteps: WorkflowStep[] = recipe.steps.map((step) => {
    if (!step.enabled) return step;
    const nextParams: Record<string, number | boolean | string> = { ...step.params };
    const op = step.op === 'sem.flatten_bg' ? 'sem.background' : step.op;

    const applyNum = (
      key: string,
      baseDefault: number,
      computed: number,
      stepSize: number,
      lo: number,
      hi: number,
      reasonZh: string,
      reasonEn: string
    ) => {
      const baseVal = Number(step.params[key] ?? baseDefault);
      const nextVal = roundToStep(computed, stepSize, lo, hi);
      if (Math.abs(nextVal - baseVal) >= Math.max(stepSize * 0.5, 1e-4)) {
        nextParams[key] = nextVal;
        adjustments.push({
          stepId: step.id,
          op: step.op,
          paramKey: key,
          baseValue: baseVal,
          adaptedValue: nextVal,
          reasonZh,
          reasonEn,
        });
      }
    };

    if (op === 'sem.denoise') {
      const baseSigma = Number(step.params.sigma ?? 1.0);
      const targetSigma = baseSigma * Math.pow(noiseRatio, 0.65);
      applyNum(
        'sigma',
        1.0,
        targetSigma,
        0.1,
        0.4,
        3.0,
        noiseRatio > 1
          ? `图像噪点偏高 (${noisePct >= 0 ? '+' : ''}${noisePct}%)，增强平滑去噪`
          : `图像较干净 (${noisePct}%)，降低平滑以保留精细边缘`,
        noiseRatio > 1
          ? `Higher shot noise (${noisePct >= 0 ? '+' : ''}${noisePct}%), boosted denoise σ`
          : `Cleaner image (${noisePct}% noise), eased smoothing to preserve crisp edges`
      );
    } else if (op === 'sem.background') {
      const baseStr = Number(step.params.strength ?? 0.85);
      const targetStr = baseStr + gradDelta * 0.25;
      applyNum(
        'strength',
        0.85,
        targetStr,
        0.05,
        0.2,
        1.0,
        gradDelta > 0
          ? `背底光照不均 (Δ=${target.bgGradient.toFixed(0)})，增强背景校平`
          : `背底较平坦 (Δ=${target.bgGradient.toFixed(0)})，温和校平防过校正`,
        gradDelta > 0
          ? `Stronger illumination gradient (Δ=${target.bgGradient.toFixed(0)}), increased flattening`
          : `Flatter background (Δ=${target.bgGradient.toFixed(0)}), gentler leveling`
      );
    } else if (op === 'sem.local_contrast') {
      const baseClip = Number(step.params.clipLimit ?? 2.5);
      const baseBlend = Number(step.params.blend ?? 0.85);
      // Lift contrast when dynamic range is compressed, but cap when noise is high
      const drBoost = clamp(1 / Math.sqrt(drRatio), 0.75, 1.45);
      const noiseDamp = noiseRatio > 1.25 ? clamp(1 / Math.pow(noiseRatio, 0.45), 0.62, 1.0) : 1.0;
      applyNum(
        'clipLimit',
        2.5,
        baseClip * drBoost * noiseDamp,
        0.1,
        1.0,
        4.5,
        noiseRatio > 1.25
          ? `高噪点 (${noisePct}%) 抑制局部过增强，防止噪点放大`
          : `动态范围变化 (${drPct >= 0 ? '+' : ''}${drPct}%)，自适应局部对比度`,
        noiseRatio > 1.25
          ? `High noise (${noisePct}%), capped CLAHE clip limit to avoid noise amplification`
          : `Dynamic range shift (${drPct >= 0 ? '+' : ''}${drPct}%), adapted local contrast`
      );
      applyNum(
        'blend',
        0.85,
        baseBlend * clamp(1 + (1 - drRatio) * 0.25, 0.75, 1.2),
        0.05,
        0.2,
        1.0,
        `根据当前图像动态范围 (${target.dynamicRange.toFixed(0)}) 调节混合强度`,
        `Adapted blend to image dynamic range (${target.dynamicRange.toFixed(0)})`
      );
    } else if (op === 'sem.multiscale_fusion') {
      const baseNs = Number(step.params.noiseSuppression ?? 0.55);
      const baseFs = Number(step.params.fusionStrength ?? 0.78);
      const baseDw = Number(step.params.detailWeight ?? 0.45);
      applyNum(
        'noiseSuppression',
        0.55,
        baseNs + (noiseRatio - 1) * 0.28,
        0.05,
        0.15,
        0.95,
        noiseRatio > 1
          ? `噪点偏高 (σ=${target.noiseSigma.toFixed(1)})，提高多尺度噪点门控`
          : `低噪点 (σ=${target.noiseSigma.toFixed(1)})，放宽细节门控保留弱信号`,
        noiseRatio > 1
          ? `Higher noise (σ=${target.noiseSigma.toFixed(1)}), raised noise gating`
          : `Low noise (σ=${target.noiseSigma.toFixed(1)}), relaxed gating to keep faint details`
      );
      applyNum(
        'fusionStrength',
        0.78,
        baseFs + (1 - drRatio) * 0.22,
        0.05,
        0.25,
        1.0,
        drRatio < 1
          ? `对比度/亮度偏弱 (DR=${target.dynamicRange.toFixed(0)})，提升多尺度融合强度`
          : `图像对比度充足 (DR=${target.dynamicRange.toFixed(0)})，温和融合防过曝`,
        drRatio < 1
          ? `Lower contrast (DR=${target.dynamicRange.toFixed(0)}), boosted multiscale fusion`
          : `Strong contrast (DR=${target.dynamicRange.toFixed(0)}), gentler fusion`
      );
      if (noiseRatio > 1.25 || noiseRatio < 0.75) {
        applyNum(
          'detailWeight',
          0.45,
          baseDw * clamp(1 / Math.pow(noiseRatio, 0.35), 0.65, 1.25),
          0.05,
          0.15,
          0.85,
          noiseRatio > 1
            ? `高噪点下调高频细节权重，抑制颗粒假边缘`
            : `高信噪比上调细节权重，锐化微弱环壳`,
          noiseRatio > 1
            ? `Reduced fine detail weight under high noise`
            : `Increased detail weight under high SNR`
        );
      }
    } else if (op === 'sem.coherence_enhance') {
      const baseAlong = Number(step.params.alongSigma ?? 3.2);
      const baseSharp = Number(step.params.sharpen ?? 0.45);
      applyNum(
        'alongSigma',
        3.2,
        baseAlong * Math.pow(noiseRatio, 0.35),
        0.2,
        1.2,
        6.0,
        `按信噪比自适应相干平滑尺度`,
        `Adapted coherence smoothing scale to SNR`
      );
      applyNum(
        'sharpen',
        0.45,
        baseSharp * clamp(1 / Math.pow(noiseRatio, 0.4), 0.5, 1.25),
        0.05,
        0.1,
        0.9,
        `按噪点水平控制锐化强度防伪影`,
        `Scaled sharpening inversely with noise`
      );
    } else if (op === 'sem.destripe') {
      const baseStr = Number(step.params.strength ?? 0.8);
      if (noiseRatio > 1.4) {
        applyNum(
          'strength',
          0.8,
          baseStr * clamp(1 / Math.pow(noiseRatio, 0.25), 0.7, 1.0),
          0.05,
          0.2,
          1.0,
          `高各向同性噪点下略降去条纹强度防失真`,
          `Slightly tempered destripe under heavy isotropic noise`
        );
      }
    } else if (op === 'threshold.segment') {
      const method = String(step.params.method ?? 'otsu');
      if (method === 'manual') {
        const baseManual = Number(step.params.manualThreshold ?? 128);
        // Linear brightness & dynamic-range invariance mapping
        const mapped = target.meanBrightness + (baseManual - ref.meanBrightness) * drRatio;
        applyNum(
          'manualThreshold',
          128,
          mapped,
          1,
          5,
          250,
          `亮度偏移 (${brightnessDelta >= 0 ? '+' : ''}${brightnessDelta.toFixed(0)}) 与动态范围变化，自动映射阈值`,
          `Remapped manual threshold for brightness (${brightnessDelta >= 0 ? '+' : ''}${brightnessDelta.toFixed(0)}) & DR`
        );
      } else {
        const baseOff = Number(step.params.thresholdOffset ?? 0);
        // Keep recall stable on dimmer/low-contrast images
        const offsetShift = (1 - drRatio) * -6 + clamp(brightnessDelta / 40, -3, 3);
        applyNum(
          'thresholdOffset',
          0,
          baseOff + offsetShift,
          1,
          -40,
          40,
          `根据图像亮暗 (${target.meanBrightness.toFixed(0)}) 与动态范围微调阈值偏置`,
          `Adapted threshold offset for brightness (${target.meanBrightness.toFixed(0)}) & DR`
        );
      }
    } else if (op === 'sem.particles') {
      const baseBarrier = Number(step.params.edgeBarrierStrength ?? 0.65);
      const baseSplit = Number(step.params.splitSensitivity ?? 0.55);
      const snrFactor = clamp(Math.pow(snrRatio, 0.28), 0.78, 1.18);
      applyNum(
        'edgeBarrierStrength',
        0.65,
        baseBarrier * snrFactor,
        0.05,
        0.2,
        0.95,
        snrRatio < 1
          ? `信噪比偏低 (${snrPct}%)，略微柔和亮边屏障以防噪点过分割`
          : `信噪比良好 (+${snrPct}%)，强化边界屏障精准拆分粘连颗粒`,
        snrRatio < 1
          ? `Lower SNR (${snrPct}%), softened edge barrier to prevent noise over-splitting`
          : `Higher SNR (+${snrPct}%), firmer barrier for touching particles`
      );
      applyNum(
        'splitSensitivity',
        0.55,
        baseSplit * clamp(Math.pow(snrRatio, 0.22), 0.8, 1.15),
        0.05,
        0.2,
        0.9,
        snrRatio < 1
          ? `低信噪比下降低拆分灵敏度，保持完整单体颗粒`
          : `高信噪比下提升拆分灵敏度，分离密集颗粒`,
        snrRatio < 1
          ? `Lowered split sensitivity under lower SNR to keep intact particles`
          : `Raised split sensitivity under higher SNR`
      );
      if (noiseRatio > 1.5 && step.params.EdgeRefinement === 'sobel_3x3') {
        nextParams.EdgeRefinement = 'sobel_5x5';
        adjustments.push({
          stepId: step.id,
          op: step.op,
          paramKey: 'EdgeRefinement',
          baseValue: 'sobel_3x3',
          adaptedValue: 'sobel_5x5',
          reasonZh: `高噪点 (σ=${target.noiseSigma.toFixed(1)}) 自动切换至抗噪 Sobel 5×5`,
          reasonEn: `High noise (σ=${target.noiseSigma.toFixed(1)}), switched to noise-resistant Sobel 5×5`,
        });
      }
    } else if (op === 'sem.encapsulin') {
      const baseRingSens = Number(step.params.ringSensitivity ?? 0.68);
      // Since sem.encapsulin internally normalizes against robust dynamic span, apply only subtle cross-image nudges
      const noisePenalty = noiseRatio > 1.35 ? -Math.min(0.08, (noiseRatio - 1.35) * 0.045) : 0;
      const lowContrastLift =
        noiseRatio <= 1.35 && drRatio < 0.72 ? Math.min(0.04, (0.72 - drRatio) * 0.12) : 0;
      applyNum(
        'ringSensitivity',
        0.68,
        baseRingSens + lowContrastLift + noisePenalty,
        0.02,
        0.35,
        0.88,
        noiseRatio > 1.35
          ? `高噪点 (σ=${target.noiseSigma.toFixed(1)}) 下收紧同心环灵敏度防噪点过检`
          : `根据当前图像对比度 (DR=${target.dynamicRange.toFixed(0)}) 微调同心环灵敏度`,
        noiseRatio > 1.35
          ? `Tightened ring sensitivity under elevated noise (σ=${target.noiseSigma.toFixed(1)})`
          : `Fine-tuned concentric ring sensitivity to image dynamic range (${target.dynamicRange.toFixed(0)})`
      );
    } else if (op === 'sem.holes' || op === 'sem.pores' || op === 'cell.segment') {
      if (step.params.sensitivity !== undefined) {
        const baseSens = Number(step.params.sensitivity);
        applyNum(
          'sensitivity',
          baseSens,
          baseSens * clamp(Math.pow(snrRatio, 0.25), 0.8, 1.2),
          0.05,
          0.1,
          0.95,
          `按当前图像信噪比 (${target.contrastToNoise.toFixed(1)}) 调节检测灵敏度`,
          `Adapted detection sensitivity to image CNR (${target.contrastToNoise.toFixed(1)})`
        );
      }
      if (step.params.contrastBias !== undefined) {
        const baseBias = Number(step.params.contrastBias);
        applyNum(
          'contrastBias',
          baseBias,
          baseBias + (1 - drRatio) * -0.15,
          0.05,
          -0.5,
          0.5,
          `按动态范围变化自适应对比度偏置`,
          `Adapted contrast bias to dynamic range`
        );
      }
    } else if (op === 'model.segment') {
      const baseProb = Number(step.params.probThreshold ?? 0.5);
      // Keep model threshold tight (±0.08) so low-SNR images recover weak cages without flooding background
      const probShift = clamp((snrRatio - 1) * 0.08, -0.08, 0.06);
      applyNum(
        'probThreshold',
        0.5,
        baseProb + probShift,
        0.02,
        0.25,
        0.85,
        snrRatio < 1
          ? `低信噪比下微调模型置信阈值以防漏检`
          : `高信噪比下微调模型置信阈值提升边界纯净度`,
        snrRatio < 1
          ? `Lowered model probability threshold slightly for low-SNR recall`
          : `Tightened model probability threshold under high SNR`
      );
    }

    return { ...step, params: nextParams };
  });

  const adaptedRecipe: UnifiedRecipe = {
    ...recipe,
    steps: adaptedSteps,
  };

  return {
    adaptedRecipe,
    report: {
      enabled: true,
      targetProfile: target,
      referenceProfile: ref,
      usedSavedReference,
      adjustments,
    },
  };
}
