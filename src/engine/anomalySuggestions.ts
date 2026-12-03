import type {
  HumanCorrection,
  RunResult,
  Specimen,
  UnifiedRecipe,
} from '../types/vexel';
import { assessLowContrastScore } from './multiscaleFusion';

export interface SuggestedParamFix {
  stepId: string;
  key?: string;
  value?: number | boolean | string;
  toggleEnable?: boolean;
  summaryZh: string;
  summaryEn: string;
}

export interface CorrectionSuggestion {
  id: string;
  severity: 'high' | 'medium';
  anomalyZh: string;
  anomalyEn: string;
  titleZh: string;
  titleEn: string;
  detailZh: string;
  detailEn: string;
  corrections: Array<Omit<HumanCorrection, 'id' | 'timestamp'>>;
  paramFix?: SuggestedParamFix;
  affectedObjectIds: number[];
}

/**
 * Inspects RunResult metadata (objects, QC warnings, summary metrics, and active recipe steps)
 * to suggest concrete HumanCorrection entries and one-click noise/threshold adjustments.
 */
export function suggestCorrectionsFromAnomalies(
  specimen: Specimen,
  recipe: UnifiedRecipe,
  result: RunResult
): CorrectionSuggestion[] {
  const suggestions: CorrectionSuggestion[] = [];
  const activeObjects = result.objects.filter((o) => !o.excluded);
  const coveredExcludeIds = new Set<number>();

  // 1. SEM LER/LWR denoise bias anomaly
  const denoiseStep = recipe.steps.find((s) => s.enabled && s.op === 'sem.denoise');
  const hasLinesStep = recipe.steps.some((s) => s.enabled && s.op === 'sem.lines');
  if (denoiseStep && hasLinesStep) {
    suggestions.push({
      id: 'fix_ler_denoise_bias',
      severity: 'high',
      anomalyZh: 'LER/LWR 去噪偏差',
      anomalyEn: 'LER/LWR Denoise Bias',
      titleZh: '关闭粗糙度测量前的高斯去噪',
      titleEn: 'Disable Gaussian denoise before LER/LWR',
      detailZh: '平滑滤波会人为压低线边缘粗糙度 3σ 数值，建议关闭 sem.denoise 以恢复无偏测量。',
      detailEn: 'Gaussian smoothing artificially suppresses 3σ LER/LWR; disable sem.denoise for unbiased edges.',
      corrections: [],
      paramFix: {
        stepId: denoiseStep.id,
        toggleEnable: true,
        summaryZh: 'sem.denoise → 关闭',
        summaryEn: 'sem.denoise → OFF',
      },
      affectedObjectIds: [],
    });
  }

  // 2. Microfluidics droplet size outliers
  const dropletStep = recipe.steps.find((s) => s.enabled && s.op === 'droplet.analyze');
  const sizeOutliers = activeObjects.filter(
    (o) => o.kind === 'droplet' && o.flagged && /Size outlier|粒径异常/i.test(o.flagReason ?? '')
  );
  if (sizeOutliers.length > 0) {
    sizeOutliers.forEach((o) => coveredExcludeIds.add(o.id));
    suggestions.push({
      id: 'fix_droplet_size_outliers',
      severity: 'high',
      anomalyZh: `粒径离群 (${sizeOutliers.length})`,
      anomalyEn: `Size Outlier (${sizeOutliers.length})`,
      titleZh: `排除 ${sizeOutliers.length} 个异常尺寸液滴`,
      titleEn: `Exclude ${sizeOutliers.length} oversized/outlier droplet(s)`,
      detailZh: `目标 ${sizeOutliers.map((o) => `#${o.id}`).join(', ')} 偏离均值超过 2σ，排除后可修正粒径 CV 与平均体积。`,
      detailEn: `Object(s) ${sizeOutliers.map((o) => `#${o.id}`).join(', ')} deviate >2σ from mean; excluding restores unbiased CV.`,
      corrections: sizeOutliers.map((o) => ({
        specimenId: specimen.id,
        objectId: o.id,
        field: 'excluded',
        oldValue: false,
        newValue: true,
      })),
      affectedObjectIds: sizeOutliers.map((o) => o.id),
    });
  }

  // 3. Microfluidics high cell count / noise-contrast threshold anomaly
  const highCellDrops = activeObjects.filter(
    (o) => o.kind === 'droplet' && o.cells !== undefined && o.cells >= 3
  );
  if (dropletStep && highCellDrops.length > 0) {
    const curContrast = Number(dropletStep.params.cellContrast ?? 36);
    const nextContrast = Math.min(120, curContrast + 12);
    if (nextContrast > curContrast) {
      suggestions.push({
        id: 'fix_cell_noise_threshold',
        severity: 'medium',
        anomalyZh: `高包裹/暗噪点 (${highCellDrops.length})`,
        anomalyEn: `High Cell / Noise (${highCellDrops.length})`,
        titleZh: '提高细胞对比度噪声阈值',
        titleEn: 'Raise cell noise contrast threshold',
        detailZh: `检出 ${highCellDrops.length} 个 ≥3 细胞液滴，提高对比度阈值可滤除液滴暗环与微小杂质误计。`,
        detailEn: `${highCellDrops.length} droplet(s) have ≥3 cells; raising contrast suppresses optical-ring noise spots.`,
        corrections: highCellDrops.map((o) => ({
          specimenId: specimen.id,
          objectId: o.id,
          field: 'cells',
          oldValue: o.cells,
          newValue: Math.max(0, (o.cells ?? 1) - 1),
        })),
        paramFix: {
          stepId: dropletStep.id,
          key: 'cellContrast',
          value: nextContrast,
          summaryZh: `cellContrast: ${curContrast} → ${nextContrast}`,
          summaryEn: `cellContrast: ${curContrast} → ${nextContrast}`,
        },
        affectedObjectIds: highCellDrops.map((o) => o.id),
      });
    }
  }

  // 4. Microfluidics borderline fluorescence threshold
  const nearFluoDrops = activeObjects.filter(
    (o) =>
      o.kind === 'droplet' &&
      o.positive !== undefined &&
      o.flagged &&
      /Near threshold|近阳性阈值/i.test(o.flagReason ?? '')
  );
  if (nearFluoDrops.length > 0 && dropletStep) {
    const avgFluo =
      nearFluoDrops.reduce((acc, o) => acc + (o.fluoIntensity ?? 90), 0) / nearFluoDrops.length;
    const suggestedThresh = Math.min(240, Math.max(20, Math.round((avgFluo + 10) / 5) * 5));
    const curThresh = Number(dropletStep.params.fluoThreshold ?? 0);
    suggestions.push({
      id: 'fix_fluo_borderline',
      severity: 'medium',
      anomalyZh: `荧光近阈值 (${nearFluoDrops.length})`,
      anomalyEn: `Borderline Fluo (${nearFluoDrops.length})`,
      titleZh: '校准荧光阳性噪声阈值并复核边界液滴',
      titleEn: 'Tighten fluorescence noise threshold & call borderline drops',
      detailZh: `目标 ${nearFluoDrops.map((o) => `#${o.id}`).join(', ')} 荧光强度贴近自动阈值，锁定噪声阈值并标记边界弱信号为阴性。`,
      detailEn: `Object(s) ${nearFluoDrops.map((o) => `#${o.id}`).join(', ')} sit near auto-Otsu cutoff; locks threshold above noise floor.`,
      corrections: nearFluoDrops
        .filter((o) => o.positive)
        .map((o) => ({
          specimenId: specimen.id,
          objectId: o.id,
          field: 'positive',
          oldValue: true,
          newValue: false,
        })),
      paramFix:
        curThresh !== suggestedThresh
          ? {
              stepId: dropletStep.id,
              key: 'fluoThreshold',
              value: suggestedThresh,
              summaryZh: `fluoThreshold: ${curThresh === 0 ? 'Auto' : curThresh} → ${suggestedThresh}`,
              summaryEn: `fluoThreshold: ${curThresh === 0 ? 'Auto' : curThresh} → ${suggestedThresh}`,
            }
          : undefined,
      affectedObjectIds: nearFluoDrops.map((o) => o.id),
    });
  }

  // 5. SEM Particle outliers
  const particleStep = recipe.steps.find((s) => s.enabled && s.op === 'sem.particles');
  const particleOutliers = activeObjects.filter((o) => o.kind === 'particle' && o.cls === 'outlier');
  if (particleOutliers.length > 0) {
    particleOutliers.forEach((o) => coveredExcludeIds.add(o.id));
    const curMinDia = particleStep ? Number(particleStep.params.minDiameterPx ?? 10) : 10;
    const nextMinDia = Math.min(80, curMinDia + 4);
    suggestions.push({
      id: 'fix_sem_particle_outliers',
      severity: 'high',
      anomalyZh: `异常颗粒/异物 (${particleOutliers.length})`,
      anomalyEn: `Particle Outlier (${particleOutliers.length})`,
      titleZh: `排除 ${particleOutliers.length} 个异物颗粒并收紧尺寸下限`,
      titleEn: `Exclude ${particleOutliers.length} outlier debris & raise noise floor`,
      detailZh: `目标 ${particleOutliers.map((o) => `#${o.id}`).join(', ')} 被判为离群异物，排除后可防止体积分布 d90 偏移。`,
      detailEn: `Object(s) ${particleOutliers.map((o) => `#${o.id}`).join(', ')} flagged as outliers; excluding prevents d90 skew.`,
      corrections: particleOutliers.map((o) => ({
        specimenId: specimen.id,
        objectId: o.id,
        field: 'excluded',
        oldValue: false,
        newValue: true,
      })),
      paramFix:
        particleStep && nextMinDia > curMinDia
          ? {
              stepId: particleStep.id,
              key: 'minDiameterPx',
              value: nextMinDia,
              summaryZh: `minDiameterPx: ${curMinDia} → ${nextMinDia} px`,
              summaryEn: `minDiameterPx: ${curMinDia} → ${nextMinDia} px`,
            }
          : undefined,
      affectedObjectIds: particleOutliers.map((o) => o.id),
    });
  }

  // 6. SEM Particle agglomerates
  const flaggedAggs = activeObjects.filter((o) => o.kind === 'particle' && o.cls === 'agglomerate');
  if (flaggedAggs.length > 0) {
    flaggedAggs.forEach((o) => coveredExcludeIds.add(o.id));
    const filterStep = recipe.steps.find((s) => s.op === 'filter.objects');
    suggestions.push({
      id: 'fix_sem_exclude_agglomerates',
      severity: 'medium',
      anomalyZh: `颗粒团聚体 (${flaggedAggs.length})`,
      anomalyEn: `Agglomerates (${flaggedAggs.length})`,
      titleZh: `从单颗粒统计中排除 ${flaggedAggs.length} 个团聚体`,
      titleEn: `Exclude ${flaggedAggs.length} agglomerate(s) from primary sizing`,
      detailZh: `将粘连体 ${flaggedAggs.map((o) => `#${o.id}`).join(', ')} 移出单颗粒粒径分布统计，保留至纠错记录用于模型训练。`,
      detailEn: `Removes touching clusters from single-particle sizing while logging corrections for Active Learning.`,
      corrections: flaggedAggs.map((o) => ({
        specimenId: specimen.id,
        objectId: o.id,
        field: 'excluded',
        oldValue: false,
        newValue: true,
      })),
      paramFix:
        filterStep && filterStep.enabled && Number(filterStep.params.minCircularity ?? 0) < 0.65
          ? {
              stepId: filterStep.id,
              key: 'minCircularity',
              value: 0.65,
              summaryZh: 'minCircularity → 0.65',
              summaryEn: 'minCircularity → 0.65',
            }
          : undefined,
      affectedObjectIds: flaggedAggs.map((o) => o.id),
    });
  }

  // 7. SEM Contact holes: merged vias
  const holesStep = recipe.steps.find((s) => s.enabled && s.op === 'sem.holes');
  const mergedHoles = activeObjects.filter(
    (o) => o.kind === 'hole' && o.flagged && /Merged via|双孔粘连/i.test(o.flagReason ?? '')
  );
  if (mergedHoles.length > 0) {
    mergedHoles.forEach((o) => coveredExcludeIds.add(o.id));
    const curLevel = holesStep ? Number(holesStep.params.level ?? 0.5) : 0.5;
    const nextLevel = Math.min(0.8, Number((curLevel + 0.05).toFixed(2)));
    suggestions.push({
      id: 'fix_sem_merged_holes',
      severity: 'high',
      anomalyZh: `双孔粘连 (${mergedHoles.length})`,
      anomalyEn: `Merged Vias (${mergedHoles.length})`,
      titleZh: `排除 ${mergedHoles.length} 处粘连孔并微调边缘阈值`,
      titleEn: `Exclude ${mergedHoles.length} merged via(s) & raise edge threshold`,
      detailZh: `目标 ${mergedHoles.map((o) => `#${o.id}`).join(', ')} 疑似相邻孔粘连，排除并提高阈值以锐化孔边缘。`,
      detailEn: `Object(s) ${mergedHoles.map((o) => `#${o.id}`).join(', ')} appear merged; excluding & raising edge level improves separation.`,
      corrections: mergedHoles.map((o) => ({
        specimenId: specimen.id,
        objectId: o.id,
        field: 'excluded',
        oldValue: false,
        newValue: true,
      })),
      paramFix:
        holesStep && nextLevel > curLevel
          ? {
              stepId: holesStep.id,
              key: 'level',
              value: nextLevel,
              summaryZh: `edge level: ${curLevel} → ${nextLevel}`,
              summaryEn: `edge level: ${curLevel} → ${nextLevel}`,
            }
          : undefined,
      affectedObjectIds: mergedHoles.map((o) => o.id),
    });
  }

  // 8. Generic low-confidence detections
  const lowConfObjects = activeObjects.filter(
    (o) => o.confidence < 0.8 && !coveredExcludeIds.has(o.id) && o.cls !== 'missing'
  );
  const modelStep = recipe.steps.find((s) => s.enabled && s.op === 'model.segment');
  if (lowConfObjects.length > 0) {
    const curProb = modelStep ? Number(modelStep.params.probThreshold ?? 0.5) : 0.5;
    const nextProb = Math.min(0.85, Number((curProb + 0.1).toFixed(2)));
    suggestions.push({
      id: 'fix_low_confidence_noise',
      severity: 'medium',
      anomalyZh: `低置信目标 (${lowConfObjects.length})`,
      anomalyEn: `Low Confidence (${lowConfObjects.length})`,
      titleZh: `剔除 ${lowConfObjects.length} 个低置信噪声目标`,
      titleEn: `Exclude ${lowConfObjects.length} low-confidence detection(s)`,
      detailZh: `置信度 < 80% 的目标疑似背景噪声，建议一键排除。`,
      detailEn: `Detections below 80% confidence are likely background noise.`,
      corrections: lowConfObjects.map((o) => ({
        specimenId: specimen.id,
        objectId: o.id,
        field: 'excluded',
        oldValue: false,
        newValue: true,
      })),
      paramFix:
        modelStep && nextProb > curProb
          ? {
              stepId: modelStep.id,
              key: 'probThreshold',
              value: nextProb,
              summaryZh: `probThreshold: ${curProb} → ${nextProb}`,
              summaryEn: `probThreshold: ${curProb} → ${nextProb}`,
            }
          : undefined,
      affectedObjectIds: lowConfObjects.map((o) => o.id),
    });
  }

  // 9. Low-contrast specimen with multi-scale fusion disabled
  const disabledFusion = recipe.steps.find((s) => !s.enabled && s.op === 'sem.multiscale_fusion');
  if (disabledFusion && !hasLinesStep && suggestions.length < 4) {
    const lc = assessLowContrastScore(
      specimen.gray,
      specimen.width,
      specimen.calibration.cropRows ?? specimen.height
    );
    if (lc.isLowContrast) {
      suggestions.push({
        id: 'fix_enable_multiscale_fusion',
        severity: 'high',
        anomalyZh: `低对比度样本 (DR=${lc.dynamicRange.toFixed(0)})`,
        anomalyEn: `Low Contrast (DR=${lc.dynamicRange.toFixed(0)})`,
        titleZh: '启用多尺度特征融合自适应预处理',
        titleEn: 'Enable Multi-Scale Adaptive Feature Fusion',
        detailZh: '融合细/中/粗三尺度局部对比度并门控平坦噪声，可显著改善弱对比边界分割稳定性。',
        detailEn: 'Fuses fine/mid/coarse local contrast with noise gating to lift low-contrast boundaries cleanly.',
        corrections: [],
        paramFix: {
          stepId: disabledFusion.id,
          toggleEnable: true,
          summaryZh: 'sem.multiscale_fusion → 开启',
          summaryEn: 'sem.multiscale_fusion → ON',
        },
        affectedObjectIds: [],
      });
    }
  }

  // 10. Background noise when preprocess disabled
  const disabledBg = recipe.steps.find((s) => !s.enabled && s.op === 'sem.background');
  if (disabledBg && result.warnings.length > 0 && suggestions.length < 4) {
    suggestions.push({
      id: 'fix_enable_background_level',
      severity: 'medium',
      anomalyZh: '背底不均 / 噪声抑制',
      anomalyEn: 'Background Noise',
      titleZh: '启用背景校平算子以稳定分割阈值',
      titleEn: 'Enable background levelling to stabilize thresholding',
      detailZh: '开启 sem.background 可扣除光照与背底梯度干扰。',
      detailEn: 'Enabling sem.background removes illumination gradient.',
      corrections: [],
      paramFix: {
        stepId: disabledBg.id,
        toggleEnable: true,
        summaryZh: 'sem.background → 开启',
        summaryEn: 'sem.background → ON',
      },
      affectedObjectIds: [],
    });
  }

  return suggestions;
}
