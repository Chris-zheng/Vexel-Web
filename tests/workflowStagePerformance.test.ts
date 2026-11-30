import { describe, expect, it } from 'vitest';
import {
  buildComparableStageOptions,
  buildWorkflowPerformanceMetrics,
  resolveDefaultCompareStages,
} from '../src/engine/workflowPerformance';
import { RAW_SOURCE_STEP_ID } from '../src/engine/operators';
import type { RunResult, Specimen } from '../src/types/vexel';

function makeSpecimen(): Specimen {
  const width = 4;
  const height = 4;
  const rgba = new Uint8ClampedArray(width * height * 4).fill(120);
  const gray = new Float32Array(width * height).fill(120);
  return {
    id: 'spec_test',
    name: 'test_sem.tif',
    modality: 'sem',
    subType: 'sem_particles',
    width,
    height,
    frames: 1,
    channels: 1,
    rgba,
    gray,
    calibration: {
      pixelSize: 10,
      spaceUnit: 'nm',
      source: 'metadata',
      confirmed: true,
    },
    sha256: 'abc123',
    descriptionZh: '',
    descriptionEn: '',
  };
}

function makeRunResult(): RunResult {
  const step1Gray = new Float32Array(16).fill(140);
  const step2Gray = new Float32Array(16).fill(190);
  return {
    recipe: {
      schemaVersion: 1,
      id: 'sem_particles',
      name: 'SEM Particles',
      nameZh: 'SEM 颗粒分析',
      nameEn: 'SEM Particles',
      modality: 'sem',
      descriptionZh: '',
      descriptionEn: '',
      seed: 42,
      steps: [],
      qcRules: [],
    },
    recipeDigest: 'rec_1',
    resultDigest: 'res_1',
    executedAt: '2026-11-30T00:00:00.000Z',
    durationMs: 50,
    status: 'completed',
    summary: [],
    summaryMap: {},
    objects: [],
    shapes: [
      {
        id: 's1',
        kind: 'circle',
        points: [
          [2, 2],
          [1, 1],
        ],
        color: '#06B6D4',
        layer: 'segmentation',
      },
    ],
    stepPreviews: [
      {
        stepId: 'step_bg',
        op: 'sem.flatten_bg',
        labelZh: '背景均一化',
        labelEn: 'Flatten Background',
        durationMs: 8.5,
        gray: step1Gray,
        qcSummary: 'radius=40',
      },
      {
        stepId: 'step_fuse',
        op: 'preprocess.multiscale_fusion',
        labelZh: '多尺度特征融合',
        labelEn: 'Multi-Scale Fusion',
        durationMs: 28.5,
        gray: step2Gray,
        qcSummary: 'strength=0.75',
      },
      {
        stepId: 'step_seg',
        op: 'sem.particles',
        labelZh: '颗粒分割',
        labelEn: 'Particle Segmentation',
        durationMs: 11.0,
        qcSummary: '1 object',
      },
    ],
    warnings: [],
    provenance: {
      engine: 'vexel-web',
      engineVersion: '1.0.0',
      inputName: 'test_sem.tif',
      inputSha256: 'abc123',
      recipeId: 'sem_particles',
      recipeDigest: 'rec_1',
      resultDigest: 'res_1',
      calibrated: true,
      pixelSize: 10,
      spaceUnit: 'nm',
      modelRefs: [],
      correctionsApplied: 0,
      steps: [],
    },
  };
}

describe('Workflow Performance Dashboard metrics', () => {
  it('computes per-step duration, cumulative latency, share %, and identifies bottleneck', () => {
    const report = buildWorkflowPerformanceMetrics(makeRunResult(), 'en');
    expect(report.stepCount).toBe(3);
    expect(report.stepSumMs).toBe(48);
    expect(report.totalDurationMs).toBe(50);
    expect(report.overheadMs).toBe(2);
    expect(report.avgStepMs).toBe(16);
    expect(report.bottleneckStep?.stepId).toBe('step_fuse');
    expect(report.bottleneckStep?.isBottleneck).toBe(true);
    expect(report.steps[0].cumulativeMs).toBe(8.5);
    expect(report.steps[1].cumulativeMs).toBe(37);
    expect(report.steps[2].cumulativeMs).toBe(48);
    expect(report.steps[1].sharePct).toBeCloseTo(59.4, 1);
  });

  it('handles null result gracefully', () => {
    const report = buildWorkflowPerformanceMetrics(null, 'zh');
    expect(report.stepCount).toBe(0);
    expect(report.bottleneckStep).toBeNull();
    expect(report.steps).toEqual([]);
  });
});

describe('Compare Workflow Stages options & defaults', () => {
  it('propagates intermediate grayscale outputs across steps and flags final segmentation overlays', () => {
    const specimen = makeSpecimen();
    const result = makeRunResult();
    const options = buildComparableStageOptions(specimen, result, 'en');
    expect(options).toHaveLength(4);
    expect(options[0].id).toBe(RAW_SOURCE_STEP_ID);
    expect(options[0].isRawSource).toBe(true);
    expect(options[1].gray?.[0]).toBe(140);
    expect(options[2].gray?.[0]).toBe(190);
    // Segmentation step inherits last transformed gray image and displays final overlays
    expect(options[3].gray?.[0]).toBe(190);
    expect(options[3].showFinalOverlays).toBe(true);

    const defaults = resolveDefaultCompareStages(options, 'invalid_id', '');
    expect(defaults.leftId).toBe(RAW_SOURCE_STEP_ID);
    expect(defaults.rightId).toBe('step_seg');
  });
});
