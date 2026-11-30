import { describe, expect, it } from 'vitest';
import type { BatchRow, Specimen } from '../src/types/vexel';
import {
  BatchExecutionController,
  buildBatchD3Segments,
  computeBatchProgressSummary,
  type BatchRunPhase,
} from '../src/engine/batchRunner';

function makeDummySpecimen(id: string, name: string): Specimen {
  return {
    id,
    name,
    modality: 'sem',
    subType: 'sem_particles',
    width: 16,
    height: 16,
    frames: 1,
    channels: 1,
    rgba: new Uint8ClampedArray(16 * 16 * 4),
    gray: new Float32Array(16 * 16),
    calibration: {
      pixelSize: 1,
      spaceUnit: 'nm',
      source: 'manual',
      confirmed: true,
    },
    sha256: 'test_sha256',
    descriptionZh: '',
    descriptionEn: '',
  };
}

function makeRows(count: number): BatchRow[] {
  return Array.from({ length: count }, (_, i) => ({
    id: `row_${i + 1}`,
    specimen: makeDummySpecimen(`spec_${i + 1}`, `sample_${i + 1}.tif`),
    group: i < 3 ? 'Control' : 'Treated',
    replicate: `R${(i % 3) + 1}`,
    status: 'pending',
    warnings: [],
  }));
}

describe('BatchProgressMonitor math & interruptible BatchExecutionController', () => {
  it('computes accurate summary metrics and contiguous D3 segments summing to 1', () => {
    const rows = makeRows(6);
    rows[0] = { ...rows[0], status: 'completed', durationMs: 120 };
    rows[1] = { ...rows[1], status: 'warning', durationMs: 180, warnings: ['Low SNR'] };
    rows[2] = { ...rows[2], status: 'failed', durationMs: 90, error: 'Decode error' };
    rows[3] = { ...rows[3], status: 'running' };
    // rows[4], rows[5] remain 'pending'

    const summary = computeBatchProgressSummary(rows);
    expect(summary.total).toBe(6);
    expect(summary.completed).toBe(1);
    expect(summary.warning).toBe(1);
    expect(summary.succeeded).toBe(2);
    expect(summary.failed).toBe(1);
    expect(summary.running).toBe(1);
    expect(summary.pending).toBe(2);
    expect(summary.processed).toBe(3);
    expect(summary.percent).toBe(50);
    expect(summary.currentIndex).toBe(3);
    expect(summary.currentRow?.id).toBe('row_4');
    expect(summary.avgDurationMs).toBeCloseTo(130, 5);
    expect(summary.etaMs).toBe(390);

    const segments = buildBatchD3Segments(summary);
    const totalFrac = segments.reduce((acc, s) => acc + s.fraction, 0);
    expect(totalFrac).toBeCloseTo(1, 6);
    expect(segments[0].startFraction).toBe(0);
    expect(segments[segments.length - 1].endFraction).toBeCloseTo(1, 6);
  });

  it('supports mid-flow pause and resume without re-running already completed rows', async () => {
    const controller = new BatchExecutionController();
    const initial = makeRows(5);
    const executedIds: string[] = [];
    const phases: BatchRunPhase[] = [];
    let latestRows: BatchRow[] = initial;

    let pausedSnapshot: BatchRow[] | null = null;
    const runPromise = controller.run(
      initial,
      async (row) => {
        executedIds.push(row.id);
        if (row.id === 'row_2') {
          controller.pause();
        }
        return {
          ...row,
          status: 'completed',
          durationMs: 42,
        };
      },
      {
        onRowsUpdate: (r) => {
          latestRows = r;
        },
        onPhaseChange: (p) => {
          phases.push(p);
          if (p === 'paused') {
            pausedSnapshot = latestRows.map((x) => ({ ...x }));
            // Resume asynchronously after verifying paused state
            setTimeout(() => controller.resume(), 15);
          }
        },
      },
      { stepDelayMs: 5 }
    );

    const { rows, outcome } = await runPromise;
    expect(outcome).toBe('completed');
    expect(phases).toContain('paused');
    expect(pausedSnapshot).not.toBeNull();
    expect(pausedSnapshot!.filter((r) => r.status === 'completed')).toHaveLength(2);
    expect(pausedSnapshot!.filter((r) => r.status === 'pending')).toHaveLength(3);
    expect(executedIds).toEqual(['row_1', 'row_2', 'row_3', 'row_4', 'row_5']);
    expect(rows.every((r) => r.status === 'completed')).toBe(true);
  });

  it('supports mid-flow stop cleanly, preserving completed results and leaving no row stuck running', async () => {
    const controller = new BatchExecutionController();
    const initial = makeRows(5);
    const phases: BatchRunPhase[] = [];

    const { rows, outcome } = await controller.run(
      initial,
      async (row) => {
        if (row.id === 'row_2') {
          controller.stop();
        }
        return {
          ...row,
          status: 'completed',
          durationMs: 50,
        };
      },
      {
        onRowsUpdate: () => {},
        onPhaseChange: (p) => phases.push(p),
      },
      { stepDelayMs: 5 }
    );

    expect(outcome).toBe('stopped');
    expect(phases[phases.length - 1]).toBe('stopped');
    expect(rows.filter((r) => r.status === 'completed')).toHaveLength(2);
    expect(rows.filter((r) => r.status === 'pending')).toHaveLength(3);
    expect(rows.some((r) => r.status === 'running')).toBe(false);
  });

  it('isolates per-specimen failures and continues remaining specimens', async () => {
    const controller = new BatchExecutionController();
    const initial = makeRows(4);

    const { rows, outcome } = await controller.run(
      initial,
      async (row) => {
        if (row.id === 'row_2') {
          throw new Error('Corrupt TIFF header');
        }
        return {
          ...row,
          status: row.id === 'row_3' ? 'warning' : 'completed',
          durationMs: 35,
          warnings: row.id === 'row_3' ? ['Edge clipping'] : [],
        };
      },
      {
        onRowsUpdate: () => {},
        onPhaseChange: () => {},
      },
      { stepDelayMs: 0 }
    );

    expect(outcome).toBe('completed');
    expect(rows.map((r) => r.status)).toEqual(['completed', 'failed', 'warning', 'completed']);
    expect(rows[1].error).toBe('Corrupt TIFF header');
  });
});
