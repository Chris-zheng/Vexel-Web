import type { Lang, OperatorSpec, RunResult, Specimen } from '../types/vexel';
import { AUTO_CROP_STEP_ID, OPERATOR_CATALOG, RAW_SOURCE_STEP_ID } from './operators';

export interface StepPerformancePoint {
  index: number;
  stepId: string;
  op: string;
  shortName: string;
  fullName: string;
  category: OperatorSpec['category'] | 'other';
  durationMs: number;
  cumulativeMs: number;
  sharePct: number;
  isBottleneck: boolean;
  qcSummary: string;
}

export interface WorkflowPerformanceReport {
  totalDurationMs: number;
  stepSumMs: number;
  overheadMs: number;
  avgStepMs: number;
  stepCount: number;
  bottleneckStep: StepPerformancePoint | null;
  steps: StepPerformancePoint[];
}

export interface ComparableStageOption {
  id: string;
  order: number;
  op: string;
  label: string;
  shortLabel: string;
  durationMs: number;
  qcSummary: string;
  isRawSource: boolean;
  isCropOnly: boolean;
  hasOwnImageTransform: boolean;
  gray?: Float32Array;
  probMap?: Float32Array;
  showFinalOverlays: boolean;
}

function shortenLabel(label: string, maxLen = 16): string {
  const trimmed = label.trim();
  if (trimmed.length <= maxLen) return trimmed;
  return `${trimmed.slice(0, maxLen - 1)}…`;
}

/**
 * Compute per-step execution latency, cumulative processing time, percentage shares,
 * and bottleneck identification for the Workflow Inspector Performance Dashboard.
 */
export function buildWorkflowPerformanceMetrics(
  result: RunResult | null,
  lang: Lang
): WorkflowPerformanceReport {
  if (!result) {
    return {
      totalDurationMs: 0,
      stepSumMs: 0,
      overheadMs: 0,
      avgStepMs: 0,
      stepCount: 0,
      bottleneckStep: null,
      steps: [],
    };
  }

  const rawRows: Array<{
    stepId: string;
    op: string;
    fullName: string;
    durationMs: number;
    qcSummary: string;
  }> =
    result.stepPreviews.length > 0
      ? result.stepPreviews.map((sp) => ({
          stepId: sp.stepId,
          op: sp.op,
          fullName: lang === 'zh' ? sp.labelZh : sp.labelEn,
          durationMs: Math.max(0, Number(sp.durationMs) || 0),
          qcSummary: sp.qcSummary || '',
        }))
      : (result.provenance.steps ?? []).map((ps) => {
          const spec = OPERATOR_CATALOG.find((o) => o.op === ps.op);
          return {
            stepId: ps.id,
            op: ps.op,
            fullName: spec ? (lang === 'zh' ? spec.labelZh : spec.labelEn) : ps.op,
            durationMs: Math.max(0, Number(ps.durationMs) || 0),
            qcSummary: ps.qc || '',
          };
        });

  const stepSumMs = rawRows.reduce((acc, r) => acc + r.durationMs, 0);
  const denom = stepSumMs > 0 ? stepSumMs : 1;

  let maxDuration = -1;
  let maxIndex = -1;
  rawRows.forEach((r, idx) => {
    if (r.durationMs > maxDuration) {
      maxDuration = r.durationMs;
      maxIndex = idx;
    }
  });

  let cumulative = 0;
  const steps: StepPerformancePoint[] = rawRows.map((row, idx) => {
    cumulative += row.durationMs;
    const sharePct = stepSumMs > 0 ? (row.durationMs / denom) * 100 : 0;
    const spec = OPERATOR_CATALOG.find((o) => o.op === row.op);
    const isBottleneck =
      idx === maxIndex &&
      row.durationMs > 0 &&
      (rawRows.length === 1 || sharePct >= 30 || maxDuration > 0);
    return {
      index: idx + 1,
      stepId: row.stepId,
      op: row.op,
      shortName: `${idx + 1}. ${shortenLabel(row.fullName, 14)}`,
      fullName: row.fullName,
      category: spec?.category ?? 'other',
      durationMs: Number(row.durationMs.toFixed(2)),
      cumulativeMs: Number(cumulative.toFixed(2)),
      sharePct: Number(sharePct.toFixed(1)),
      isBottleneck,
      qcSummary: row.qcSummary,
    };
  });

  const totalDurationMs = Math.max(
    Number((result.durationMs || 0).toFixed(2)),
    Number(stepSumMs.toFixed(2))
  );
  const overheadMs = Number(Math.max(0, totalDurationMs - stepSumMs).toFixed(2));
  const avgStepMs =
    steps.length > 0 ? Number((stepSumMs / steps.length).toFixed(2)) : 0;
  const bottleneckStep = steps.find((s) => s.isBottleneck) ?? null;

  return {
    totalDurationMs,
    stepSumMs: Number(stepSumMs.toFixed(2)),
    overheadMs,
    avgStepMs,
    stepCount: steps.length,
    bottleneckStep,
    steps,
  };
}

/**
 * Build the ordered list of inspectable workflow stages for side-by-side comparison
 * in ScientificCanvas: Stage 0 (Original Source) plus every executed step preview
 * with cumulative intermediate grayscale image propagation.
 */
export function buildComparableStageOptions(
  specimen: Specimen,
  result: RunResult | null,
  lang: Lang
): ComparableStageOption[] {
  const options: ComparableStageOption[] = [
    {
      id: RAW_SOURCE_STEP_ID,
      order: 0,
      op: 'source.original',
      label: lang === 'zh' ? '0. 原始输入图像' : '0. Original Input',
      shortLabel: lang === 'zh' ? '0. 原图' : '0. Original',
      durationMs: 0,
      qcSummary: `${specimen.width}×${specimen.height} px`,
      isRawSource: true,
      isCropOnly: false,
      hasOwnImageTransform: true,
      gray: undefined,
      probMap: undefined,
      showFinalOverlays: false,
    },
  ];

  if (!result || result.stepPreviews.length === 0) return options;

  let runningGray: Float32Array | undefined = undefined;
  const lastIdx = result.stepPreviews.length - 1;

  result.stepPreviews.forEach((sp, idx) => {
    const isCropOnly = sp.stepId === AUTO_CROP_STEP_ID;
    const hasOwn = Boolean(sp.gray || sp.probMap || isCropOnly);
    if (sp.gray) {
      runningGray = sp.gray;
    }
    const baseName = lang === 'zh' ? sp.labelZh : sp.labelEn;
    const isFinal = idx === lastIdx;
    const spec = OPERATOR_CATALOG.find((o) => o.op === sp.op);
    const isSegOrModel =
      isFinal || spec?.category === 'segment' || spec?.category === 'model' || spec?.category === 'metrology';

    options.push({
      id: sp.stepId,
      order: idx + 1,
      op: sp.op,
      label: `${idx + 1}. ${baseName}`,
      shortLabel: `${idx + 1}. ${shortenLabel(baseName, 14)}`,
      durationMs: Number((sp.durationMs || 0).toFixed(1)),
      qcSummary: sp.qcSummary || '',
      isRawSource: false,
      isCropOnly,
      hasOwnImageTransform: hasOwn,
      gray: isCropOnly ? undefined : (sp.gray ?? runningGray),
      probMap: sp.probMap,
      showFinalOverlays: isSegOrModel && result.shapes.length > 0,
    });
  });

  return options;
}

/**
 * Pick sensible default Left/Right stage IDs for side-by-side comparison.
 */
export function resolveDefaultCompareStages(
  options: ComparableStageOption[],
  preferredLeftId?: string | null,
  preferredRightId?: string | null
): { leftId: string; rightId: string } {
  if (options.length === 0) {
    return { leftId: RAW_SOURCE_STEP_ID, rightId: RAW_SOURCE_STEP_ID };
  }
  const validIds = new Set(options.map((o) => o.id));
  const fallbackLeft = options[0].id;
  const fallbackRight = options.length > 1 ? options[options.length - 1].id : options[0].id;

  const leftId =
    preferredLeftId && validIds.has(preferredLeftId) ? preferredLeftId : fallbackLeft;
  let rightId =
    preferredRightId && validIds.has(preferredRightId) ? preferredRightId : fallbackRight;

  if (rightId === leftId && options.length > 1) {
    rightId = options[options.length - 1].id !== leftId
      ? options[options.length - 1].id
      : options[0].id;
  }
  return { leftId, rightId };
}
