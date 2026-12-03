import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  BatchRow,
  HumanCorrection,
  Lang,
  Specimen,
  UnifiedRecipe,
} from '../types/vexel';
import { BUILTIN_RECIPES, buildAutoPlan, executeRecipe } from '../engine/operators';
import { BatchExecutionController, type BatchRunPhase } from '../engine/batchRunner';
import type { TrainedLocalModel } from '../engine/mlRuntime';

interface UseBatchQueueOptions {
  activeRecipe: UnifiedRecipe;
  corrections: HumanCorrection[];
  localModels: Map<string, TrainedLocalModel>;
  lang: Lang;
  showToast: (msg: string, options?: { undoable?: boolean }) => void;
}

/**
 * Encapsulates real-time interruptible batch execution state, timer, and Pause/Resume/Stop/Retry controls.
 */
export function useBatchQueue({
  activeRecipe,
  corrections,
  localModels,
  lang,
  showToast,
}: UseBatchQueueOptions) {
  const [batchRows, setBatchRows] = useState<BatchRow[]>([]);
  const [batchRunning, setBatchRunning] = useState(false);
  const [batchPhase, setBatchPhase] = useState<BatchRunPhase>('idle');
  const [batchElapsedMs, setBatchElapsedMs] = useState(0);
  const batchControllerRef = useRef(new BatchExecutionController());
  const batchTimerStateRef = useRef({ accumulatedMs: 0, resumedAt: 0 });

  useEffect(() => {
    if (batchPhase !== 'running') return;
    if (batchTimerStateRef.current.resumedAt === 0) {
      batchTimerStateRef.current.resumedAt = performance.now();
    }
    const id = window.setInterval(() => {
      const { accumulatedMs, resumedAt } = batchTimerStateRef.current;
      if (resumedAt > 0) {
        setBatchElapsedMs(accumulatedMs + (performance.now() - resumedAt));
      }
    }, 100);
    return () => window.clearInterval(id);
  }, [batchPhase]);

  useEffect(() => {
    const controller = batchControllerRef.current;
    return () => {
      controller.stop();
    };
  }, []);

  const executeSingleBatchRow = useCallback(
    (row: BatchRow): BatchRow => {
      const effectiveSpec: Specimen = row.pixelSizeOverride
        ? {
            ...row.specimen,
            calibration: {
              ...row.specimen.calibration,
              pixelSize: row.pixelSizeOverride,
              confirmed: true,
            },
          }
        : row.specimen;

      let recipeForRow = activeRecipe;
      if (effectiveSpec.modality !== activeRecipe.modality) {
        const auto = buildAutoPlan(effectiveSpec, '', localModels);
        recipeForRow = auto.suggestedRecipe;
      } else if (effectiveSpec.subType === 'sem_particles' && activeRecipe.id === 'sem_lines') {
        recipeForRow = BUILTIN_RECIPES.find((r) => r.id === 'sem_particles') ?? activeRecipe;
      } else if (effectiveSpec.subType === 'sem_lines' && activeRecipe.id === 'sem_particles') {
        recipeForRow = BUILTIN_RECIPES.find((r) => r.id === 'sem_lines') ?? activeRecipe;
      }

      const res = executeRecipe(effectiveSpec, recipeForRow, {
        corrections,
        localModels,
      });
      return {
        ...row,
        specimen: effectiveSpec,
        status: res.warnings.length > 0 ? 'warning' : 'completed',
        durationMs: res.durationMs,
        warnings: res.warnings,
        error: undefined,
        result: res,
      };
    },
    [activeRecipe, corrections, localModels]
  );

  const launchBatchQueue = useCallback(
    (seedRows: BatchRow[], resetClock: boolean) => {
      if (seedRows.length === 0) return;
      if (resetClock) {
        batchTimerStateRef.current = { accumulatedMs: 0, resumedAt: performance.now() };
        setBatchElapsedMs(0);
      } else {
        batchTimerStateRef.current.resumedAt = performance.now();
      }
      setBatchRunning(true);
      void batchControllerRef.current.run(
        seedRows,
        executeSingleBatchRow,
        {
          onRowsUpdate: (nextRows) => setBatchRows(nextRows),
          onPhaseChange: (nextPhase) => {
            setBatchPhase(nextPhase);
            if (nextPhase === 'running') {
              setBatchRunning(true);
              if (batchTimerStateRef.current.resumedAt === 0) {
                batchTimerStateRef.current.resumedAt = performance.now();
              }
            } else {
              if (batchTimerStateRef.current.resumedAt > 0) {
                batchTimerStateRef.current.accumulatedMs +=
                  performance.now() - batchTimerStateRef.current.resumedAt;
                batchTimerStateRef.current.resumedAt = 0;
                setBatchElapsedMs(batchTimerStateRef.current.accumulatedMs);
              }
              if (nextPhase !== 'paused') {
                setBatchRunning(false);
              }
            }
          },
          onComplete: (finalRows, outcome) => {
            const okCount = finalRows.filter(
              (r) => r.status === 'completed' || r.status === 'warning'
            ).length;
            const failCount = finalRows.filter((r) => r.status === 'failed').length;
            if (outcome === 'completed') {
              showToast(
                lang === 'zh'
                  ? `批量完成：${okCount} 成功${failCount > 0 ? `，${failCount} 失败` : ''}（共 ${finalRows.length}）`
                  : `Batch done: ${okCount} ok${failCount > 0 ? `, ${failCount} failed` : ''} (${finalRows.length} total)`
              );
            } else {
              showToast(
                lang === 'zh'
                  ? `批量已停止：保留 ${okCount} 个已完成结果`
                  : `Batch stopped: kept ${okCount} completed`
              );
            }
          },
        },
        { stepDelayMs: 140 }
      );
    },
    [executeSingleBatchRow, lang, showToast]
  );

  const handleRunBatch = useCallback(() => {
    if (batchRows.length === 0) return;
    const freshRows: BatchRow[] = batchRows.map((r) => ({
      ...r,
      status: 'pending',
      durationMs: undefined,
      warnings: [],
      error: undefined,
      result: undefined,
    }));
    launchBatchQueue(freshRows, true);
  }, [batchRows, launchBatchQueue]);

  const handlePauseBatch = useCallback(() => {
    if (batchPhase !== 'running') return;
    batchControllerRef.current.pause();
    if (batchTimerStateRef.current.resumedAt > 0) {
      batchTimerStateRef.current.accumulatedMs +=
        performance.now() - batchTimerStateRef.current.resumedAt;
      batchTimerStateRef.current.resumedAt = 0;
      setBatchElapsedMs(batchTimerStateRef.current.accumulatedMs);
    }
    setBatchPhase('paused');
    showToast(lang === 'zh' ? '批量已暂停' : 'Batch paused');
  }, [batchPhase, lang, showToast]);

  const handleResumeBatch = useCallback(() => {
    if (batchControllerRef.current.isPaused) {
      batchTimerStateRef.current.resumedAt = performance.now();
      setBatchPhase('running');
      batchControllerRef.current.resume();
      return;
    }
    if (batchRows.some((r) => r.status === 'pending')) {
      launchBatchQueue(batchRows, false);
    }
  }, [batchRows, launchBatchQueue]);

  const handleStopBatch = useCallback(() => {
    batchControllerRef.current.stop();
    if (batchTimerStateRef.current.resumedAt > 0) {
      batchTimerStateRef.current.accumulatedMs +=
        performance.now() - batchTimerStateRef.current.resumedAt;
      batchTimerStateRef.current.resumedAt = 0;
      setBatchElapsedMs(batchTimerStateRef.current.accumulatedMs);
    }
    setBatchRows((prev) =>
      prev.map((r) => (r.status === 'running' ? { ...r, status: 'pending' } : r))
    );
    setBatchRunning(false);
    setBatchPhase('stopped');
  }, []);

  const handleRetryFailedBatch = useCallback(() => {
    if (!batchRows.some((r) => r.status === 'failed')) return;
    const retryRows: BatchRow[] = batchRows.map((r) =>
      r.status === 'failed'
        ? { ...r, status: 'pending', error: undefined, durationMs: undefined, warnings: [] }
        : r
    );
    launchBatchQueue(retryRows, false);
  }, [batchRows, launchBatchQueue]);

  const handleChangeBatchRows = useCallback(
    (nextRows: BatchRow[]) => {
      if (batchPhase === 'running' || batchPhase === 'paused') {
        batchControllerRef.current.stop();
        setBatchRunning(false);
        setBatchPhase('idle');
      }
      if (nextRows.length === 0 || nextRows.every((r) => r.status === 'pending')) {
        batchTimerStateRef.current = { accumulatedMs: 0, resumedAt: 0 };
        setBatchElapsedMs(0);
        setBatchPhase('idle');
      }
      setBatchRows(nextRows);
    },
    [batchPhase]
  );

  return {
    batchRows,
    setBatchRows,
    batchRunning,
    batchPhase,
    batchElapsedMs,
    handleRunBatch,
    handlePauseBatch,
    handleResumeBatch,
    handleStopBatch,
    handleRetryFailedBatch,
    handleChangeBatchRows,
  };
}
