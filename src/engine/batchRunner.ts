import type { BatchRow } from '../types/vexel';

export type BatchRunPhase = 'idle' | 'running' | 'paused' | 'stopped' | 'completed';

export interface BatchProgressSummary {
  total: number;
  completed: number;
  warning: number;
  succeeded: number;
  failed: number;
  running: number;
  pending: number;
  processed: number;
  percent: number;
  avgDurationMs: number;
  etaMs: number | null;
  currentRow: BatchRow | null;
  currentIndex: number;
}

export interface BatchD3Segment {
  key: 'completed' | 'warning' | 'failed' | 'running' | 'pending';
  count: number;
  fraction: number;
  startFraction: number;
  endFraction: number;
  labelZh: string;
  labelEn: string;
}

/**
 * Computes real-time batch progress counts, completion ratio, and ETA
 * from the live BatchRow queue.
 */
export function computeBatchProgressSummary(rows: BatchRow[]): BatchProgressSummary {
  const total = rows.length;
  let completed = 0;
  let warning = 0;
  let failed = 0;
  let running = 0;
  let pending = 0;
  let durationSum = 0;
  let durationCount = 0;
  let currentRow: BatchRow | null = null;
  let currentIndex = -1;

  for (let i = 0; i < total; i++) {
    const r = rows[i];
    switch (r.status) {
      case 'completed':
        completed += 1;
        break;
      case 'warning':
        warning += 1;
        break;
      case 'failed':
        failed += 1;
        break;
      case 'running':
        running += 1;
        if (!currentRow) {
          currentRow = r;
          currentIndex = i;
        }
        break;
      case 'pending':
      default:
        pending += 1;
        break;
    }
    if (
      (r.status === 'completed' || r.status === 'warning' || r.status === 'failed') &&
      typeof r.durationMs === 'number' &&
      Number.isFinite(r.durationMs) &&
      r.durationMs >= 0
    ) {
      durationSum += r.durationMs;
      durationCount += 1;
    }
  }

  const succeeded = completed + warning;
  const processed = succeeded + failed;
  const percent = total > 0 ? Math.round((processed / total) * 100) : 0;
  const avgDurationMs = durationCount > 0 ? durationSum / durationCount : 0;
  const remaining = pending + running;
  const etaMs =
    remaining > 0 && durationCount > 0
      ? Math.round(remaining * Math.max(avgDurationMs, 60))
      : null;

  return {
    total,
    completed,
    warning,
    succeeded,
    failed,
    running,
    pending,
    processed,
    percent,
    avgDurationMs,
    etaMs,
    currentRow,
    currentIndex,
  };
}

/**
 * Builds contiguous proportional [startFraction, endFraction] segments
 * consumed directly by the D3 stacked progress bar and radial arc ring.
 */
export function buildBatchD3Segments(summary: BatchProgressSummary): BatchD3Segment[] {
  const total = Math.max(1, summary.total);
  const raw: Array<{
    key: BatchD3Segment['key'];
    count: number;
    labelZh: string;
    labelEn: string;
  }> = [
    { key: 'completed', count: summary.completed, labelZh: '成功', labelEn: 'Succeeded' },
    { key: 'warning', count: summary.warning, labelZh: '质控预警', labelEn: 'QC Warning' },
    { key: 'failed', count: summary.failed, labelZh: '失败', labelEn: 'Failed' },
    { key: 'running', count: summary.running, labelZh: '执行中', labelEn: 'Running' },
    { key: 'pending', count: summary.pending, labelZh: '等待中', labelEn: 'Pending' },
  ];

  let cursor = 0;
  return raw.map((item) => {
    const fraction = summary.total > 0 ? item.count / total : item.key === 'pending' ? 1 : 0;
    const startFraction = cursor;
    cursor += fraction;
    return {
      ...item,
      fraction,
      startFraction,
      endFraction: Math.min(1, cursor),
    };
  });
}

export interface ControllableBatchOptions {
  /** Minimum delay (ms) between steps so the UI paints each live update smoothly. Default: 90ms. */
  stepDelayMs?: number;
  /** Optional index predicate; defaults to running rows whose status === 'pending'. */
  shouldProcessRow?: (row: BatchRow) => boolean;
}

export interface ControllableBatchCallbacks {
  onRowsUpdate: (rows: BatchRow[]) => void;
  onPhaseChange: (phase: BatchRunPhase) => void;
  onComplete?: (finalRows: BatchRow[], outcome: 'completed' | 'stopped') => void;
}

/**
 * Interruptible sequential batch executor supporting pause, resume, and stop mid-flow.
 * Guarantees failure isolation per row and ensures no row is left stuck in 'running' on stop.
 */
export class BatchExecutionController {
  private paused = false;
  private stopped = false;
  private activeRunToken = 0;
  private resumeWaiters: Array<() => void> = [];

  get isPaused(): boolean {
    return this.paused;
  }

  get isStopped(): boolean {
    return this.stopped;
  }

  pause(): void {
    this.paused = true;
  }

  resume(): void {
    if (!this.paused) return;
    this.paused = false;
    const waiters = this.resumeWaiters.splice(0, this.resumeWaiters.length);
    for (const resolve of waiters) resolve();
  }

  stop(): void {
    this.stopped = true;
    this.paused = false;
    const waiters = this.resumeWaiters.splice(0, this.resumeWaiters.length);
    for (const resolve of waiters) resolve();
  }

  private waitIfPaused(token: number): Promise<void> {
    if (!this.paused || this.stopped || token !== this.activeRunToken) {
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      this.resumeWaiters.push(resolve);
    });
  }

  private yieldFrame(ms: number): Promise<void> {
    if (ms <= 0) {
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      setTimeout(resolve, ms);
    });
  }

  async run(
    initialRows: BatchRow[],
    processRow: (row: BatchRow) => BatchRow | Promise<BatchRow>,
    callbacks: ControllableBatchCallbacks,
    options: ControllableBatchOptions = {}
  ): Promise<{ rows: BatchRow[]; outcome: 'completed' | 'stopped' }> {
    const token = ++this.activeRunToken;
    this.paused = false;
    this.stopped = false;
    this.resumeWaiters = [];

    const stepDelayMs = options.stepDelayMs ?? 90;
    const shouldProcess =
      options.shouldProcessRow ?? ((r: BatchRow) => r.status === 'pending');

    let working: BatchRow[] = initialRows.map((r) => ({ ...r }));
    callbacks.onPhaseChange('running');
    callbacks.onRowsUpdate(working);

    for (let i = 0; i < working.length; i++) {
      if (this.stopped || token !== this.activeRunToken) {
        break;
      }

      if (!shouldProcess(working[i])) {
        continue;
      }

      if (this.paused) {
        callbacks.onPhaseChange('paused');
        await this.waitIfPaused(token);
        if (this.stopped || token !== this.activeRunToken) {
          break;
        }
        callbacks.onPhaseChange('running');
      }

      // Mark current specimen as running and paint before heavy compute
      working = working.map((r, idx) =>
        idx === i ? { ...r, status: 'running', error: undefined } : r
      );
      callbacks.onRowsUpdate(working);
      await this.yieldFrame(stepDelayMs);

      if (this.stopped || token !== this.activeRunToken) {
        // Revert unstarted running row back to pending
        working = working.map((r, idx) =>
          idx === i && r.status === 'running' ? { ...r, status: 'pending' } : r
        );
        callbacks.onRowsUpdate(working);
        break;
      }

      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      let processedRow: BatchRow;
      try {
        processedRow = await processRow(working[i]);
      } catch (err) {
        const dt = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        processedRow = {
          ...working[i],
          status: 'failed',
          durationMs: Math.round(dt * 10) / 10,
          error: err instanceof Error ? err.message : String(err),
          warnings: [],
        };
      }

      if (token !== this.activeRunToken) {
        break;
      }

      working = working.map((r, idx) => (idx === i ? processedRow : r));
      callbacks.onRowsUpdate(working);

      if (this.stopped) {
        break;
      }

      if (this.paused) {
        // Check if any remaining rows still need processing before entering paused state
        const hasMore = working.slice(i + 1).some((r) => shouldProcess(r));
        if (hasMore) {
          callbacks.onPhaseChange('paused');
          await this.waitIfPaused(token);
          if (this.stopped || token !== this.activeRunToken) {
            break;
          }
          callbacks.onPhaseChange('running');
        }
      }
    }

    // Ensure no row is ever left in 'running' state after exit
    working = working.map((r) => (r.status === 'running' ? { ...r, status: 'pending' } : r));
    const outcome: 'completed' | 'stopped' = this.stopped ? 'stopped' : 'completed';

    if (token === this.activeRunToken) {
      callbacks.onRowsUpdate(working);
      callbacks.onPhaseChange(outcome);
      callbacks.onComplete?.(working, outcome);
    }

    return { rows: working, outcome };
  }
}
