import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  Globe,
  Keyboard,
  Moon,
  Server,
  SlidersHorizontal,
  Sun,
  XCircle,
} from 'lucide-react';
import { useClickOutside } from './hooks/useClickOutside';
import type {
  AnnotationStroke,
  AppView,
  BatchRow,
  Calibration,
  HumanCorrection,
  LLMProviderConfig,
  LLMProviderInfo,
  Lang,
  LowConfidenceSegment,
  ManualMeasurement,
  ModelCard,
  ModelOcclusionMode,
  OccludedDisplayMode,
  PlanProposal,
  PromptPoint,
  RefinedBoundaryProposal,
  RoiRect,
  RunResult,
  RunVersionSnapshot,
  Specimen,
  ToolMode,
  TrainingRoiBox,
  UnifiedRecipe,
  VolumeAnalysisResult,
} from './types/vexel';
import { ACCEPTED_MICROSCOPY_EXTENSIONS } from './engine/microscopyDecoder';
import { generateSyntheticKidney3DStack } from './engine/volume3d';
import { runVolumeAnalysis3DAsync } from './engine/volumeAnalysisRunner';
import {
  applyInfoBarCropToSpecimen,
  applyVisionInspectionToSpecimen,
  decodeUploadedImage,
  getBuiltinSpecimens,
  loadEncapsulinSpecimen,
  loadKidneySectionSpecimen,
} from './engine/samples';
import { BUILTIN_MODELS, type TrainedLocalModel } from './engine/mlRuntime';
import { importExistingShapesIntoRoiStrokes } from './engine/roiTraining';
import {
  deleteLocalModel,
  deleteOnnxModel,
  loadAllLocalModels,
  loadAllOnnxModels,
  saveLocalModel,
  saveOnnxModel,
  type PersistedOnnxModel,
} from './engine/modelStore';
import { disposeOnnxSession, predictOnnxModelTiled } from './engine/onnxRuntime';
import {
  BUILTIN_RECIPES,
  OPERATOR_CATALOG,
  RAW_SOURCE_STEP_ID,
  UNRECOGNIZED_MANUAL_RECIPE,
  UNRECOGNIZED_MANUAL_RECIPE_ID,
  buildAutoPlan,
  buildModelUpgradedSteps,
  ensureAdaptiveMultiScaleFusionStep,
  executePreprocessOnly,
  executeRecipe,
  probeSpecimenFingerprint,
} from './engine/operators';
import { assessLowContrastScore } from './engine/multiscaleFusion';
import { computeImageAdaptationProfile } from './engine/adaptiveWorkflow';
import {
  exportAnnotatedSvg,
  exportHtmlReport,
  exportObjectsCsv,
  exportReproducePy,
  exportSingleExcel,
  exportVexflow,
} from './engine/exporters';
import { t } from './i18n/strings';
import { TopBar } from './components/TopBar';
import { AgentCommandBar } from './components/AgentCommandBar';
import { ScientificCanvas } from './components/ScientificCanvas';
import {
  InspectorPanel,
  type CorrectionSuggestion,
  type ResultsSubTab,
} from './components/InspectorPanel';
import { WorkflowStudio } from './components/WorkflowStudio';
import { ModelHub } from './components/ModelHub';
import { BatchCenter } from './components/BatchCenter';
import { Studio3DView } from './components/Studio3DView';
import { WorkflowStepperBar } from './components/WorkflowStepperBar';
import { PreferencesModal, ShortcutSheetModal } from './components/PreferencesModal';
import { useBatchQueue } from './hooks/useBatchQueue';
import {
  checkPythonEngine,
  detectDesktopPythonEnv,
  runPythonSemMeasure,
} from './engine/pythonBridge';
import {
  WHEEL_SENSITIVITY_FACTOR,
  loadUiPreferences,
  matchesShortcutEvent,
  nextWorkflowStep,
  prevWorkflowStep,
  resolveShortcuts,
  saveUiPreferences,
  type OverlayStyleMode,
  type UiPreferences,
  type WorkflowStageId,
} from './engine/uiPreferences';

function specimenToDownsampledDataUrl(specimen: Specimen): string {
  const maxDim = 512;
  const scale = Math.min(1, maxDim / Math.max(specimen.width, specimen.height));
  const w = Math.max(16, Math.round(specimen.width * scale));
  const h = Math.max(16, Math.round(specimen.height * scale));
  const src = document.createElement('canvas');
  src.width = specimen.width;
  src.height = specimen.height;
  const sctx = src.getContext('2d')!;
  sctx.putImageData(new ImageData(new Uint8ClampedArray(specimen.rgba), specimen.width, specimen.height), 0, 0);

  const dst = document.createElement('canvas');
  dst.width = w;
  dst.height = h;
  const dctx = dst.getContext('2d')!;
  dctx.drawImage(src, 0, 0, w, h);
  return dst.toDataURL('image/jpeg', 0.82);
}

export default function App() {
  const initialSpecimens = useMemo(() => getBuiltinSpecimens(), []);

  const [lang, setLang] = useState<Lang>('zh');
  const [darkMode, setDarkMode] = useState(true);
  const [view, setView] = useState<AppView>('workbench');
  const [resultsSubTab, setResultsSubTab] = useState<ResultsSubTab>('metrics');

  // Multi-LLM Provider selection (server-side secret status; zero browser API key inputs)
  const [providers, setProviders] = useState<LLMProviderInfo[]>([]);
  const [providerConfig, setProviderConfig] = useState<LLMProviderConfig>(() => {
    try {
      const raw = localStorage.getItem('vexel_llm_provider_v1');
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed?.provider && parsed?.model) return parsed;
      }
    } catch {
      // ignore storage errors
    }
    return {
      provider: 'gemini',
      model: 'gemini-4-hydrogen',
      ollamaBaseUrl: 'http://127.0.0.1:11434',
    };
  });

  // Engine / Compliance settings
  const [enginePopoverOpen, setEnginePopoverOpen] = useState(false);
  const engineTriggerRef = useRef<HTMLButtonElement>(null);
  const enginePopoverRef = useRef<HTMLDivElement>(null);
  useClickOutside(enginePopoverOpen, [engineTriggerRef, enginePopoverRef], () =>
    setEnginePopoverOpen(false)
  );
  const desktopEnv = useMemo(() => detectDesktopPythonEnv(), []);
  const [engineMode, setEngineMode] = useState<'web' | 'python'>(desktopEnv.defaultEngineMode);
  const [pythonUrl, setPythonUrl] = useState(desktopEnv.defaultPythonUrl);
  const engineModeRef = useRef<'web' | 'python'>(desktopEnv.defaultEngineMode);
  const pythonUrlRef = useRef<string>(desktopEnv.defaultPythonUrl);
  const pythonRunSeqRef = useRef<number>(0);
  const langRef = useRef<Lang>(lang);
  useEffect(() => {
    engineModeRef.current = engineMode;
  }, [engineMode]);
  useEffect(() => {
    pythonUrlRef.current = pythonUrl;
  }, [pythonUrl]);
  useEffect(() => {
    langRef.current = lang;
  }, [lang]);
  const [pythonCheckState, setPythonCheckState] = useState<{
    status: 'idle' | 'checking' | 'ok' | 'error';
    message?: string;
  }>({ status: 'idle' });
  const [offlinePolicy, setOfflinePolicy] = useState(false);

  // Unified Phase 3 workflow, canvas interactivity & customizable preferences
  const [uiPrefs, setUiPrefs] = useState<UiPreferences>(() => loadUiPreferences());
  const [workflowStep, setWorkflowStep] = useState<WorkflowStageId>('import');
  const [skippedSteps, setSkippedSteps] = useState<Set<WorkflowStageId>>(() => new Set());
  const [expertMode, setExpertMode] = useState(false);
  const [classificationEnabled, setClassificationEnabled] = useState(false);
  const [selectedObjectIds, setSelectedObjectIds] = useState<number[]>([]);
  const [wheelThresholdMode, setWheelThresholdMode] = useState(
    () => loadUiPreferences().wheelMode === 'threshold'
  );
  const [splitCompareOn, setSplitCompareOn] = useState(false);
  const [compareStagesOn, setCompareStagesOn] = useState(false);
  const [compareLeftStageId, setCompareLeftStageId] = useState<string>(RAW_SOURCE_STEP_ID);
  const [compareRightStageId, setCompareRightStageId] = useState<string>('');
  const [peekOriginal, setPeekOriginal] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [overlayOpacity, setOverlayOpacity] = useState<number>(
    () => loadUiPreferences().overlayOpacity
  );
  const [overlayStyleMode, setOverlayStyleMode] = useState<OverlayStyleMode>(
    () => loadUiPreferences().overlayStyle
  );
  const [hudMessage, setHudMessage] = useState<string | null>(null);
  const hudTimerRef = useRef<number | null>(null);
  const wheelDebounceRef = useRef<number | null>(null);
  const [prefsOpen, setPrefsOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [aiCommandOpen, setAiCommandOpen] = useState(false);

  // Undo snapshot stack for one-click clear & delete actions
  const undoStackRef = useRef<
    Array<{
      specimenId: string;
      result: RunResult | null;
      measurements: ManualMeasurement[];
      strokes: AnnotationStroke[];
      prompts: PromptPoint[];
      roi: RoiRect | null;
      corrections: HumanCorrection[];
    }>
  >([]);

  // Specimens & active state
  const [specimens, setSpecimens] = useState<Specimen[]>(initialSpecimens);
  const [activeSpecimenId, setActiveSpecimenId] = useState<string>(initialSpecimens[0].id);

  // Trained & imported models (built-in + IndexedDB-persisted Few-Shot DL & offline ONNX binaries)
  const [models, setModels] = useState<ModelCard[]>(BUILTIN_MODELS);
  const [localModels, setLocalModels] = useState<Map<string, TrainedLocalModel>>(() => new Map());
  const [onnxModels, setOnnxModels] = useState<Map<string, PersistedOnnxModel>>(() => new Map());
  const onnxModelsRef = useRef<Map<string, PersistedOnnxModel>>(new Map());
  const onnxProbCacheRef = useRef<Map<string, Float32Array>>(new Map());
  const onnxRunSeqRef = useRef<number>(0);

  // Workflow, Result-First plan, custom saved workflows, and execution results
  const [activeRecipe, setActiveRecipe] = useState<UnifiedRecipe>(() =>
    JSON.parse(JSON.stringify(BUILTIN_RECIPES[0]))
  );
  const [savedWorkflows, setSavedWorkflows] = useState<UnifiedRecipe[]>(() => {
    try {
      const raw = localStorage.getItem('vexel_saved_workflows_v1');
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  });
  const [importInspecting, setImportInspecting] = useState(false);
  const [autoRunOnImport, setAutoRunOnImport] = useState(false);
  const [planProposal, setPlanProposal] = useState<PlanProposal | null>(null);
  const [planAccepted, setPlanAccepted] = useState(false);
  const [runResult, setRunResult] = useState<RunResult | null>(null);
  const [resultsBySpecimen, setResultsBySpecimen] = useState<Record<string, RunResult | null>>({});
  const [recipesBySpecimen, setRecipesBySpecimen] = useState<Record<string, UnifiedRecipe>>({});
  const [segmentationActivatedBySpecimen, setSegmentationActivatedBySpecimen] = useState<
    Record<string, boolean>
  >({});
  const segmentationActivatedRef = useRef<Record<string, boolean>>({});
  const setSpecimenSegActivated = useCallback((specimenId: string, active: boolean) => {
    segmentationActivatedRef.current = { ...segmentationActivatedRef.current, [specimenId]: active };
    setSegmentationActivatedBySpecimen((prev) => ({ ...prev, [specimenId]: active }));
  }, []);
  const [pendingCropDraftBySpecimen, setPendingCropDraftBySpecimen] = useState<
    Record<string, { cropPx: number; barPosition: 'bottom' | 'top' | 'none' }>
  >({});
  const [manualCalLineBySpecimen, setManualCalLineBySpecimen] = useState<
    Record<string, { p1: [number, number]; p2: [number, number]; lengthPx: number; snapped?: boolean } | null>
  >({});
  const [aiLoading, setAiLoading] = useState(false);

  // Canvas interaction state
  const [selectedStepId, setSelectedStepId] = useState<string | null>(null);
  const [selectedObjectId, setSelectedObjectId] = useState<number | null>(null);
  const [toolMode, setToolMode] = useState<ToolMode>('pan');
  const [brushClassId, setBrushClassId] = useState(1);
  const [brushRadius, setBrushRadius] = useState(9);

  // Per-specimen annotations, prompts, measurements, ROI, and human review corrections
  const [strokesBySpecimen, setStrokesBySpecimen] = useState<Record<string, AnnotationStroke[]>>({});
  const [promptsBySpecimen, setPromptsBySpecimen] = useState<Record<string, PromptPoint[]>>({});
  const [measurementsBySpecimen, setMeasurementsBySpecimen] = useState<Record<string, ManualMeasurement[]>>({});
  const [roiBySpecimen, setRoiBySpecimen] = useState<Record<string, RoiRect | null>>({});
  const roiBySpecimenRef = useRef<Record<string, RoiRect | null>>({});
  const [corrections, setCorrections] = useState<HumanCorrection[]>([]);
  const [showLowConfHighlight, setShowLowConfHighlight] = useState(false);
  const [lowConfThreshold, setLowConfThreshold] = useState(0.65);
  const [occludedDisplayMode, setOccludedDisplayMode] = useState<OccludedDisplayMode>('highlight');
  const [dismissedLowConfBySpecimen, setDismissedLowConfBySpecimen] = useState<Record<string, string[]>>({});
  const [activeCorrectionSegId, setActiveCorrectionSegId] = useState<string | null>(null);
  const [runHistoryBySpecimen, setRunHistoryBySpecimen] = useState<
    Record<string, RunVersionSnapshot[]>
  >({});

  // Multi-ROI manual segmentation -> deep learning training boxes per specimen
  const [trainingRoisBySpecimen, setTrainingRoisBySpecimen] = useState<Record<string, TrainingRoiBox[]>>({});
  const [activeTrainingRoiId, setActiveTrainingRoiId] = useState<string | null>(null);

  // Shared 3D volumetric analysis summary (synced between 3D Lab & Workbench Stage 4 Results)
  const [sharedVolumeAnalysis, setSharedVolumeAnalysis] = useState<VolumeAnalysisResult | null>(null);
  const [analyzing3DQuick, setAnalyzing3DQuick] = useState(false);

  // Toast notice (iframe-safe replacement for window.alert, with optional clickable Undo button)
  const [toastState, setToastState] = useState<{ message: string; undoable?: boolean } | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const canvasSnapshotRef = useRef<() => string | undefined>(() => undefined);
  const snapshotDebounceRef = useRef<number | null>(null);

  const showToast = useCallback((msg: string, options?: { undoable?: boolean }) => {
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    setToastState({ message: msg, undoable: options?.undoable });
    toastTimerRef.current = window.setTimeout(() => {
      setToastState((cur) => (cur?.message === msg ? null : cur));
      toastTimerRef.current = null;
    }, options?.undoable ? 4500 : 3200);
  }, []);

  const flashHud = useCallback((text: string) => {
    if (hudTimerRef.current !== null) window.clearTimeout(hudTimerRef.current);
    setHudMessage(text);
    hudTimerRef.current = window.setTimeout(() => {
      setHudMessage(null);
      hudTimerRef.current = null;
    }, 1200);
  }, []);

  // Auto-probe local Python engine when launched from `vexel desktop` or `?engine=python`
  useEffect(() => {
    if (!desktopEnv.isDesktopShell && desktopEnv.defaultEngineMode !== 'python') return;
    let cancelled = false;
    setPythonCheckState({ status: 'checking' });
    void checkPythonEngine(desktopEnv.defaultPythonUrl).then((res) => {
      if (cancelled) return;
      if (res.ok && res.data) {
        setPythonCheckState({
          status: 'ok',
          message: `Connected (${res.data.engine} ${res.data.version ?? ''})`,
        });
        setEngineMode('python');
      } else {
        setPythonCheckState({
          status: 'error',
          message: res.error ?? 'Local Python engine unreachable (using Web engine)',
        });
      }
    });
    return () => {
      cancelled = true;
    };
  }, [desktopEnv]);

  const handleRunQuick3DAnalysis = useCallback(async () => {
    setAnalyzing3DQuick(true);
    try {
      const vol = generateSyntheticKidney3DStack();
      const res = await runVolumeAnalysis3DAsync(vol, {
        cellThreshold: 0,
        nucleusDarkRatio: 0.65,
        minCellVoxels: 45,
      });
      setSharedVolumeAnalysis(res);
      showToast(
        lang === 'zh'
          ? `3D 体分析完成：检出 ${res.cellCount} 个 3D 细胞，平均核质比 ${res.meanNcVolumePct.toFixed(1)}%`
          : `3D Analysis done: ${res.cellCount} cells, mean N/C ${res.meanNcVolumePct.toFixed(1)}%`
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err));
    } finally {
      setAnalyzing3DQuick(false);
    }
  }, [lang, showToast]);

  const activeSpecimen = useMemo(
    () => specimens.find((s) => s.id === activeSpecimenId) ?? specimens[0],
    [specimens, activeSpecimenId]
  );

  // Sync dark mode class on <html>
  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add('dark');
    else root.classList.remove('dark');
  }, [darkMode]);

  // Persist user-saved custom workflows
  useEffect(() => {
    try {
      localStorage.setItem('vexel_saved_workflows_v1', JSON.stringify(savedWorkflows));
    } catch {
      // Ignore quota errors
    }
  }, [savedWorkflows]);

  // Persist chosen LLM provider & model (no secret stored)
  useEffect(() => {
    try {
      localStorage.setItem('vexel_llm_provider_v1', JSON.stringify(providerConfig));
    } catch {
      // Ignore quota errors
    }
  }, [providerConfig]);

  // Fetch server-side LLM provider readiness
  useEffect(() => {
    let active = true;
    fetch('/api/v1/ai/providers')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (active && Array.isArray(data?.providers)) {
          setProviders(data.providers);
        }
      })
      .catch(() => {
        // Fallback catalog inside AgentCommandBar handles offline state
      });
    return () => {
      active = false;
    };
  }, []);

  // Restore IndexedDB-persisted locally trained DL models & offline ONNX binaries on startup
  useEffect(() => {
    let active = true;
    Promise.all([loadAllLocalModels(), loadAllOnnxModels()])
      .then(([persistedLocals, persistedOnnx]) => {
        if (!active) return;
        if (persistedLocals.length > 0) {
          setLocalModels((prev) => {
            const next = new Map(prev);
            for (const m of persistedLocals) next.set(m.card.ref, m);
            return next;
          });
        }
        if (persistedOnnx.length > 0) {
          setOnnxModels((prev) => {
            const next = new Map(prev);
            for (const o of persistedOnnx) next.set(o.ref, o);
            onnxModelsRef.current = next;
            return next;
          });
        }
        if (persistedLocals.length > 0 || persistedOnnx.length > 0) {
          const restoredCards = [
            ...persistedOnnx.map((o) => o.card),
            ...persistedLocals.map((m) => m.card),
          ];
          setModels((prev) => {
            const restoredRefs = new Set(restoredCards.map((c) => c.ref));
            return [...restoredCards, ...prev.filter((m) => !restoredRefs.has(m.ref))];
          });
        }
      })
      .catch(() => {
        // IndexedDB optional fallback
      });
    return () => {
      active = false;
    };
  }, []);

  const recordRunSnapshot = useCallback(
    (specimenId: string, res: RunResult, label: string) => {
      setRunHistoryBySpecimen((prev) => {
        const list = prev[specimenId] ?? [];
        const last = list[list.length - 1];
        if (last && last.result.resultDigest === res.resultDigest) {
          return prev;
        }
        const nextVer = (last?.version ?? 0) + 1;
        const entry: RunVersionSnapshot = {
          id: `run_${Date.now()}_${nextVer}_${Math.random().toString(36).slice(2, 5)}`,
          version: nextVer,
          label,
          timestamp: res.executedAt,
          result: res,
        };
        return {
          ...prev,
          [specimenId]: [...list.slice(-11), entry],
        };
      });
    },
    []
  );

  // Execute active recipe deterministically for a specimen (immediate compute; triggers real async onnxruntime-web tiled inference when an imported ONNX binary model is active)
  const runWorkflow = useCallback(
    (
      spec: Specimen,
      rec: UnifiedRecipe,
      corrs: HumanCorrection[],
      lModels: Map<string, TrainedLocalModel>,
      versionLabel?: string,
      debounceSnapshot = false,
      roiOverride?: RoiRect | null
    ) => {
      const effectiveRoi =
        roiOverride !== undefined ? roiOverride : (roiBySpecimenRef.current[spec.id] ?? null);
      const roiKey = effectiveRoi
        ? `${Math.round(effectiveRoi.x)}_${Math.round(effectiveRoi.y)}_${Math.round(effectiveRoi.width)}_${Math.round(effectiveRoi.height)}`
        : 'full';

      // Attach any already-cached real ONNX probability maps for enabled model.segment steps
      const precomputedProbMaps = new Map<string, Float32Array>();
      const pendingOnnxModels: PersistedOnnxModel[] = [];
      for (const step of rec.steps) {
        if (!step.enabled || step.op !== 'model.segment' || !step.modelRef) continue;
        const onnxRec = onnxModelsRef.current.get(step.modelRef);
        if (!onnxRec) continue;
        const cacheKey = `${onnxRec.ref}:${spec.sha256}:${roiKey}`;
        const cached = onnxProbCacheRef.current.get(cacheKey);
        if (cached) {
          precomputedProbMaps.set(onnxRec.ref, cached);
        } else {
          pendingOnnxModels.push(onnxRec);
        }
      }

      const res = executeRecipe(spec, rec, {
        corrections: corrs,
        localModels: lModels,
        precomputedProbMaps: precomputedProbMaps.size > 0 ? precomputedProbMaps : undefined,
        roi: effectiveRoi,
      });
      setSpecimenSegActivated(spec.id, true);
      setRunResult(res);
      setResultsBySpecimen((prev) => ({ ...prev, [spec.id]: res }));
      setRecipesBySpecimen((prev) => ({ ...prev, [spec.id]: rec }));

      // Kick off real local Python scientific compute when Python engine mode is active for SEM specimens
      if (
        engineModeRef.current === 'python' &&
        spec.modality === 'sem' &&
        pendingOnnxModels.length === 0 &&
        !rec.steps.some((s) => s.enabled && s.op === 'model.segment')
      ) {
        const pySeq = ++pythonRunSeqRef.current;
        void runPythonSemMeasure(pythonUrlRef.current, spec, rec, langRef.current, effectiveRoi)
          .then((pyRes) => {
            if (pySeq !== pythonRunSeqRef.current) return;
            const mergedRes: RunResult = {
              ...pyRes,
              processedGray: res.processedGray,
              preModelGray: res.preModelGray,
            };
            setRunResult(mergedRes);
            setResultsBySpecimen((prev) => ({ ...prev, [spec.id]: mergedRes }));
            recordRunSnapshot(spec.id, mergedRes, `${rec.id} (Python)`);
          })
          .catch(() => {
            // Silently retain instant Web TS fallback when local Python server is offline
          });
      }

      // Kick off real offline onnxruntime-web tiled inference for uncached imported ONNX binaries
      if (pendingOnnxModels.length > 0) {
        const seq = ++onnxRunSeqRef.current;
        const fullCropRows = spec.calibration.cropRows ?? spec.height;
        const rx = effectiveRoi ? Math.max(0, Math.round(effectiveRoi.x)) : 0;
        const ry = effectiveRoi ? Math.max(0, Math.round(effectiveRoi.y)) : 0;
        const rw = effectiveRoi
          ? Math.max(1, Math.min(spec.width - rx, Math.round(effectiveRoi.width)))
          : spec.width;
        const rh = effectiveRoi
          ? Math.max(1, Math.min(fullCropRows - ry, Math.round(effectiveRoi.height)))
          : spec.height;
        const baseGray = res.preModelGray ?? spec.gray;
        let workGray: Float32Array;
        if (effectiveRoi) {
          workGray = new Float32Array(rw * rh);
          for (let y = 0; y < rh; y++) {
            const srcOff = (ry + y) * spec.width + rx;
            const dstOff = y * rw;
            for (let x = 0; x < rw; x++) workGray[dstOff + x] = baseGray[srcOff + x];
          }
        } else {
          workGray = baseGray;
        }
        const workCropRows = effectiveRoi ? rh : fullCropRows;

        Promise.all(
          pendingOnnxModels.map(async (onnxRec) => {
            const prob = await predictOnnxModelTiled(onnxRec, workGray, rw, rh, {
              cropRows: workCropRows,
              tileSize: onnxRec.card.tileSize ?? 512,
              overlap: 32,
            });
            const cacheKey = `${onnxRec.ref}:${spec.sha256}:${roiKey}`;
            onnxProbCacheRef.current.set(cacheKey, prob);
            return [onnxRec.ref, prob] as const;
          })
        )
          .then((entries) => {
            if (seq !== onnxRunSeqRef.current) return;
            const freshMap = new Map(precomputedProbMaps);
            for (const [ref, prob] of entries) freshMap.set(ref, prob);
            const updatedRes = executeRecipe(spec, rec, {
              corrections: corrs,
              localModels: lModels,
              precomputedProbMaps: freshMap,
              roi: effectiveRoi,
            });
            setRunResult(updatedRes);
            setResultsBySpecimen((prev) => ({ ...prev, [spec.id]: updatedRes }));
            recordRunSnapshot(spec.id, updatedRes, `${entries[0][0]} (ONNX WASM)`);
          })
          .catch((err) => {
            showToast(
              `ONNX inference error: ${err instanceof Error ? err.message : String(err)}`
            );
          });
      }

      const autoLabel =
        versionLabel ??
        (res.provenance.modelRefs.length > 0
          ? res.provenance.modelRefs[0].split('@')[0]
          : res.provenance.correctionsApplied > 0
          ? `${rec.id} (+${res.provenance.correctionsApplied} edits)`
          : rec.id);
      if (debounceSnapshot) {
        if (snapshotDebounceRef.current !== null) {
          window.clearTimeout(snapshotDebounceRef.current);
        }
        snapshotDebounceRef.current = window.setTimeout(() => {
          recordRunSnapshot(spec.id, res, autoLabel);
          snapshotDebounceRef.current = null;
        }, 500);
      } else {
        if (snapshotDebounceRef.current !== null) {
          window.clearTimeout(snapshotDebounceRef.current);
          snapshotDebounceRef.current = null;
        }
        recordRunSnapshot(spec.id, res, autoLabel);
      }
      return res;
    },
    [recordRunSnapshot, setSpecimenSegActivated, showToast]
  );

  // Preprocess-only preview: executes ONLY enabled preprocessing operators (zero segmentation, zero AI models, zero overlays)
  const runPreprocessPreview = useCallback(
    (spec: Specimen, rec: UnifiedRecipe, roiOverride?: RoiRect | null) => {
      const effectiveRoi =
        roiOverride !== undefined ? roiOverride : (roiBySpecimenRef.current[spec.id] ?? null);
      const res = executePreprocessOnly(spec, rec, { roi: effectiveRoi });
      setRunResult(res);
      setResultsBySpecimen((prev) => ({ ...prev, [spec.id]: res }));
      setRecipesBySpecimen((prev) => ({ ...prev, [spec.id]: rec }));
      return res;
    },
    []
  );

  // Full-auto recognition & execution (used for built-in demo specimens or opt-in auto-run)
  const selectSpecimenAndPlan = useCallback(
    (spec: Specimen, lModels: Map<string, TrainedLocalModel>, corrs: HumanCorrection[]) => {
      const proposal = buildAutoPlan(spec, '', lModels);
      const clonedRec: UnifiedRecipe = JSON.parse(JSON.stringify(proposal.suggestedRecipe));
      setPlanProposal(proposal);
      setPlanAccepted(false);
      setActiveRecipe(clonedRec);
      setSelectedStepId(null);
      setSelectedObjectId(null);
      setActiveCorrectionSegId(null);
      const specRoi = roiBySpecimenRef.current[spec.id] ?? null;
      const res = executeRecipe(spec, clonedRec, {
        corrections: corrs,
        localModels: lModels,
        roi: specRoi,
      });
      setRunResult(res);
      setSpecimenSegActivated(spec.id, true);
      setResultsBySpecimen((prev) => ({ ...prev, [spec.id]: res }));
      setRecipesBySpecimen((prev) => ({ ...prev, [spec.id]: clonedRec }));
      recordRunSnapshot(spec.id, res, `Auto · ${clonedRec.id}`);
    },
    [recordRunSnapshot, setSpecimenSegActivated]
  );

  // Semi-auto non-executing staging for newly imported / unopened specimens:
  // Proposes info-bar crop, calibration, and workflow suggestion WITHOUT running segmentation or loading models.
  const stageSpecimenForSemiAuto = useCallback(
    (spec: Specimen, lModels: Map<string, TrainedLocalModel>) => {
      const proposal = buildAutoPlan(spec, '', lModels, undefined, { runTrial: false });
      const clonedRec: UnifiedRecipe = JSON.parse(JSON.stringify(proposal.suggestedRecipe));
      setPlanProposal(proposal);
      setPlanAccepted(false);
      setActiveRecipe(clonedRec);
      setSelectedStepId(null);
      setSelectedObjectId(null);
      setActiveCorrectionSegId(null);
      setRunResult(null);
      setSpecimenSegActivated(spec.id, false);
      setResultsBySpecimen((prev) => ({ ...prev, [spec.id]: null }));
      setRecipesBySpecimen((prev) => ({ ...prev, [spec.id]: clonedRec }));
      const rep = spec.importReport;
      const proposedPx = rep?.proposedCropBarPx ?? 0;
      const pos: 'bottom' | 'top' | 'none' =
        proposedPx > 0 && rep?.barPosition && rep.barPosition !== 'none'
          ? rep.barPosition
          : 'bottom';
      setPendingCropDraftBySpecimen((prev) => ({
        ...prev,
        [spec.id]: { cropPx: proposedPx, barPosition: pos },
      }));
    },
    [setSpecimenSegActivated]
  );

  // Manual ROI update — recomputes immediately ONLY if workflow has already executed; otherwise stages ROI cleanly
  const handleChangeRoi = useCallback(
    (nextRoi: RoiRect | null) => {
      const nextMap = { ...roiBySpecimenRef.current, [activeSpecimen.id]: nextRoi };
      roiBySpecimenRef.current = nextMap;
      setRoiBySpecimen(nextMap);
      setSelectedObjectId(null);
      const isSegActive = Boolean(segmentationActivatedRef.current[activeSpecimen.id]);
      if (isSegActive) {
        runWorkflow(
          activeSpecimen,
          activeRecipe,
          corrections,
          localModels,
          nextRoi ? `ROI ${Math.round(nextRoi.width)}×${Math.round(nextRoi.height)}` : `${activeRecipe.id} (Full FOV)`,
          false,
          nextRoi
        );
      } else if (runResult) {
        runPreprocessPreview(activeSpecimen, activeRecipe, nextRoi);
      }
      showToast(
        nextRoi
          ? isSegActive
            ? lang === 'zh'
              ? `已设置 ROI (${Math.round(nextRoi.width)}×${Math.round(nextRoi.height)} px)，流程与模型训练将仅在 ROI 内执行`
              : `ROI set (${Math.round(nextRoi.width)}×${Math.round(nextRoi.height)} px) — pipeline & training scoped to ROI`
            : lang === 'zh'
            ? `已框选 ROI (${Math.round(nextRoi.width)}×${Math.round(nextRoi.height)} px)，进入分割步骤并执行后将仅在 ROI 内计算`
            : `ROI set (${Math.round(nextRoi.width)}×${Math.round(nextRoi.height)} px) — will scope computation when segmentation runs`
          : lang === 'zh'
          ? '已清除 ROI，恢复全视场范围'
          : 'ROI cleared — restored full FOV scope'
      );
    },
    [activeSpecimen, activeRecipe, corrections, localModels, runResult, runWorkflow, runPreprocessPreview, showToast, lang]
  );

  // Initial mount: load real TEM Encapsulin & Kidney specimens cleanly WITHOUT auto-running segmentation or loading AI models
  useEffect(() => {
    let cancelled = false;
    Promise.allSettled([loadEncapsulinSpecimen(), loadKidneySectionSpecimen()]).then((results) => {
      if (cancelled) return;
      const loaded: Specimen[] = [];
      for (const r of results) {
        if (r.status === 'fulfilled') loaded.push(r.value);
      }
      if (loaded.length > 0) {
        const loadedIds = new Set(loaded.map((s) => s.id));
        setSpecimens((prev) => [...loaded, ...prev.filter((s) => !loadedIds.has(s.id))]);
        setActiveSpecimenId(loaded[0].id);
        stageSpecimenForSemiAuto(loaded[0], localModels);
      } else {
        stageSpecimenForSemiAuto(initialSpecimens[0], localModels);
      }
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSwitchSpecimen = (id: string) => {
    const found = specimens.find((s) => s.id === id);
    if (!found) return;
    setActiveSpecimenId(found.id);
    setSelectedStepId(null);
    setSelectedObjectId(null);
    setActiveCorrectionSegId(null);

    // Preserve prior execution / semi-auto staging state if already visited
    if (Object.prototype.hasOwnProperty.call(resultsBySpecimen, found.id)) {
      const cachedRes = resultsBySpecimen[found.id];
      const cachedRec = recipesBySpecimen[found.id] ?? activeRecipe;
      const isSegActive = Boolean(segmentationActivatedRef.current[found.id]);
      setActiveRecipe(cachedRec);
      setRunResult(cachedRes);
      const prop = buildAutoPlan(found, '', localModels, undefined, { runTrial: false });
      setPlanProposal({ ...prop, suggestedRecipe: cachedRec });
      setPlanAccepted(isSegActive);
      return;
    }

    if (autoRunOnImport) {
      selectSpecimenAndPlan(found, localModels, corrections);
    } else {
      stageSpecimenForSemiAuto(found, localModels);
    }
  };

  const processUploadedFile = async (file: File) => {
    try {
      // Decode image; in default semi-auto mode (autoRunOnImport=false), do NOT auto-crop or auto-run analysis
      const { specimen: localSpec, originalPreviewBase64 } = await decodeUploadedImage(file, {
        autoCrop: autoRunOnImport,
      });
      setSpecimens((prev) => [localSpec, ...prev]);
      setActiveSpecimenId(localSpec.id);
      setView('workbench');

      const rep = localSpec.importReport;
      if (autoRunOnImport) {
        selectSpecimenAndPlan(localSpec, localModels, corrections);
        setWorkflowStep('segment');
        showToast(
          lang === 'zh'
            ? `全自动模式已导入「${localSpec.name}」并完成初步分析`
            : `Full-auto imported "${localSpec.name}" and executed analysis`
        );
      } else {
        stageSpecimenForSemiAuto(localSpec, localModels);
        setWorkflowStep('import');
        const hasProposedCrop = (rep?.proposedCropBarPx ?? 0) > 0;
        showToast(
          lang === 'zh'
            ? `已导入「${localSpec.name}」（半自动模式）：请先完成物理标定（可参考或手动描测信息栏比例尺）${hasProposedCrop ? `，再确认裁切 ${rep?.proposedCropBarPx}px 信息栏` : ''}并选定工作流执行`
            : `Imported "${localSpec.name}" (Semi-Auto): calibrate scale bar first${hasProposedCrop ? `, then confirm ${rep?.proposedCropBarPx}px info-bar crop` : ''} & run workflow`
        );
      }

      // Optional background Vision + Scale Bar OCR refinement (updates reference suggestions ONLY; never auto-runs in semi-auto mode)
      if (!offlinePolicy) {
        setImportInspecting(true);
        try {
          const resp = await fetch('/api/v1/ai/inspect-image', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              fileName: localSpec.name,
              imageBase64: originalPreviewBase64,
              localHint: rep,
              lang,
              provider: providerConfig.provider,
              model: providerConfig.model,
            }),
          });
          if (resp.ok) {
            const data = await resp.json();
            if (data?.source === 'vision' && data?.inspection) {
              let updatedRef: Specimen | null = null;
              setSpecimens((prev) =>
                prev.map((s) => {
                  if (s.id !== localSpec.id) return s;
                  updatedRef = applyVisionInspectionToSpecimen(s, data.inspection);
                  return updatedRef;
                })
              );
              const refinedSpec = updatedRef ?? applyVisionInspectionToSpecimen(localSpec, data.inspection);
              setActiveSpecimenId((curId) => {
                if (curId === refinedSpec.id) {
                  if (autoRunOnImport) {
                    selectSpecimenAndPlan(refinedSpec, localModels, corrections);
                  } else {
                    const updatedProposal = buildAutoPlan(
                      refinedSpec,
                      '',
                      localModels,
                      undefined,
                      { runTrial: false }
                    );
                    setPlanProposal(updatedProposal);
                  }
                }
                return curId;
              });
              const rRep = refinedSpec.importReport;
              if (rRep?.recognized) {
                showToast(
                  lang === 'zh'
                    ? `AI 参考识别更新：${rRep.sceneLabelZh}${rRep.scaleBarValue && rRep.scaleBarUnit ? ` · 标尺参考 ${rRep.scaleBarValue} ${rRep.scaleBarUnit}` : ''}（待用户确认）`
                    : `AI reference hint: ${rRep.sceneLabelEn}${rRep.scaleBarValue && rRep.scaleBarUnit ? ` · Scale ~${rRep.scaleBarValue} ${rRep.scaleBarUnit}` : ''} (awaiting confirmation)`
                );
              }
            }
          }
        } catch {
          // Graceful silent fallback to local inspection
        } finally {
          setImportInspecting(false);
        }
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Image decode failed');
    }
  };

  const handleUploadSpecimen = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      await processUploadedFile(file);
    } finally {
      e.target.value = '';
    }
  };

  // Semi-auto Step 1: Adjust live crop outline on canvas before confirming
  const handleUpdatePendingCropDraft = (draft: {
    cropPx: number;
    barPosition: 'bottom' | 'top' | 'none';
  }) => {
    setPendingCropDraftBySpecimen((prev) => ({
      ...prev,
      [activeSpecimen.id]: draft,
    }));
  };

  // Semi-auto Step 1: Confirm info-bar crop OR skip crop (keeps rawRgba reversible)
  const handleConfirmInfoBarCrop = (
    cropPx: number,
    barPosition: 'bottom' | 'top' | 'none'
  ) => {
    const croppedSpec = applyInfoBarCropToSpecimen(activeSpecimen, cropPx, barPosition);
    const heightChanged = croppedSpec.height !== activeSpecimen.height;
    setSpecimens((prev) => prev.map((s) => (s.id === croppedSpec.id ? croppedSpec : s)));
    setPendingCropDraftBySpecimen((prev) => ({
      ...prev,
      [croppedSpec.id]: {
        cropPx: croppedSpec.importReport?.croppedBarPx ?? 0,
        barPosition: croppedSpec.importReport?.barPosition ?? 'bottom',
      },
    }));

    let effectiveRoi = roiBySpecimenRef.current[croppedSpec.id] ?? null;
    if (heightChanged && effectiveRoi) {
      effectiveRoi = null;
      const nextRoiMap = { ...roiBySpecimenRef.current, [croppedSpec.id]: null };
      roiBySpecimenRef.current = nextRoiMap;
      setRoiBySpecimen(nextRoiMap);
    }

    if (segmentationActivatedRef.current[croppedSpec.id]) {
      runWorkflow(
        croppedSpec,
        activeRecipe,
        corrections,
        localModels,
        cropPx > 0 ? `Crop ${cropPx}px` : 'Uncropped',
        false,
        effectiveRoi
      );
    } else if (runResult) {
      runPreprocessPreview(croppedSpec, activeRecipe, effectiveRoi);
    } else if (planProposal) {
      const nextProp = buildAutoPlan(croppedSpec, '', localModels, undefined, { runTrial: false });
      setPlanProposal({ ...nextProp, suggestedRecipe: activeRecipe });
    }

    showToast(
      cropPx > 0 && barPosition !== 'none'
        ? lang === 'zh'
          ? `已确认裁切${barPosition === 'top' ? '顶部' : '底部'} ${cropPx} px 信息栏（有效视场 ${croppedSpec.width}×${croppedSpec.height} px）`
          : `Confirmed ${barPosition} info-bar crop (${cropPx} px → ${croppedSpec.width}×${croppedSpec.height} px)`
        : lang === 'zh'
        ? '已跳过信息栏裁切，保留完整原始视场'
        : 'Skipped info-bar crop — keeping full original FOV'
    );
  };

  // Revert info-bar crop back to pending confirmation so user can re-adjust cut line on canvas
  const handleRevertInfoBarCrop = () => {
    const restored = applyInfoBarCropToSpecimen(activeSpecimen, 0, 'none');
    const prevProposed =
      activeSpecimen.rawCroppedBarPx ??
      activeSpecimen.importReport?.proposedCropBarPx ??
      0;
    const prevPos =
      activeSpecimen.rawBarPosition && activeSpecimen.rawBarPosition !== 'none'
        ? activeSpecimen.rawBarPosition
        : activeSpecimen.importReport?.barPosition && activeSpecimen.importReport.barPosition !== 'none'
        ? activeSpecimen.importReport.barPosition
        : 'bottom';
    const pendingSpec: Specimen = {
      ...restored,
      importReport: restored.importReport
        ? {
            ...restored.importReport,
            barPosition: prevPos,
            proposedCropBarPx: prevProposed,
            cropStatus: 'pending',
          }
        : undefined,
    };
    setSpecimens((prev) => prev.map((s) => (s.id === pendingSpec.id ? pendingSpec : s)));
    setPendingCropDraftBySpecimen((prev) => ({
      ...prev,
      [pendingSpec.id]: { cropPx: prevProposed, barPosition: prevPos },
    }));
    if (segmentationActivatedRef.current[pendingSpec.id]) {
      runWorkflow(pendingSpec, activeRecipe, corrections, localModels, 'Revert crop');
    } else if (runResult) {
      runPreprocessPreview(pendingSpec, activeRecipe);
    }
    showToast(
      lang === 'zh'
        ? '已恢复完整原图，可重新调整信息栏裁切区域'
        : 'Restored original image — adjust info-bar crop region'
    );
  };

  // Explicit user-confirmed workflow execution
  const handleRunActiveWorkflow = (recipeOverride?: UnifiedRecipe) => {
    const targetRec = recipeOverride ?? activeRecipe;
    setActiveRecipe(targetRec);
    setPlanAccepted(true);
    setSelectedStepId(null);
    setSelectedObjectId(null);
    runWorkflow(
      activeSpecimen,
      targetRec,
      corrections,
      localModels,
      targetRec.isCustom ? targetRec.name : targetRec.id
    );
    if (workflowStep === 'import') {
      setWorkflowStep('segment');
    }
    showToast(
      lang === 'zh'
        ? `已开始执行工作流：${targetRec.isCustom ? targetRec.name : targetRec.nameZh}`
        : `Executed workflow: ${targetRec.isCustom ? targetRec.name : targetRec.nameEn}`
    );
  };

  // Switch workflow from Canvas top bar or Stage 1 selector:
  // If analysis has already started (runResult !== null), runs live immediately;
  // If in semi-auto pending staging (runResult === null), stages the chosen workflow cleanly without premature execution unless runNow=true.
  const handleSelectWorkflow = (workflowId: string, options?: { runNow?: boolean }) => {
    let cloned: UnifiedRecipe | null = null;
    if (workflowId === UNRECOGNIZED_MANUAL_RECIPE_ID) {
      cloned = JSON.parse(JSON.stringify(UNRECOGNIZED_MANUAL_RECIPE));
    } else {
      const found =
        savedWorkflows.find((w) => w.id === workflowId) ??
        BUILTIN_RECIPES.find((r) => r.id === workflowId);
      if (found) cloned = JSON.parse(JSON.stringify(found));
    }
    if (!cloned) return;

    // Auto-activate multi-scale feature fusion on low-contrast specimens (except custom DL/saved recipes, unbiased LER/LWR sem_lines, or empty manual mode)
    if (
      !cloned.isCustom &&
      cloned.id !== UNRECOGNIZED_MANUAL_RECIPE_ID &&
      cloned.id !== 'sem_lines'
    ) {
      const contrastInfo = assessLowContrastScore(
        activeSpecimen.gray,
        activeSpecimen.width,
        activeSpecimen.calibration.cropRows ?? activeSpecimen.height
      );
      if (contrastInfo.isLowContrast) {
        cloned = ensureAdaptiveMultiScaleFusionStep(cloned, {
          enable: true,
          fusionStrength: contrastInfo.dynamicRange < 60 ? 0.88 : 0.8,
        });
      }
    }

    setActiveRecipe(cloned);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: cloned! }));
    setSelectedStepId(null);
    setSelectedObjectId(null);

    const shouldExecute =
      options?.runNow === true ||
      (options?.runNow !== false && Boolean(segmentationActivatedRef.current[activeSpecimen.id]));
    if (shouldExecute) {
      setPlanAccepted(true);
      runWorkflow(activeSpecimen, cloned, corrections, localModels, cloned.isCustom ? cloned.name : cloned.id);
      showToast(
        lang === 'zh'
          ? `已切换并执行工作流：${cloned.isCustom ? cloned.name : cloned.nameZh}`
          : `Switched & ran workflow: ${cloned.isCustom ? cloned.name : cloned.nameEn}`
      );
    } else {
      showToast(
        lang === 'zh'
          ? `已选定工作流「${cloned.isCustom ? cloned.name : cloned.nameZh}」，点击「执行分析」或调整参数后开始计算`
          : `Selected "${cloned.isCustom ? cloned.name : cloned.nameEn}" — click Run Workflow or tune parameters to execute`
      );
    }
  };

  // Save current workflow under a user-defined custom name (with reference brightness/noise profile for cross-image adaptation)
  const handleSaveCustomWorkflow = (customName: string, recipeOverride?: UnifiedRecipe) => {
    const src = recipeOverride ?? activeRecipe;
    const trimmed = customName.trim();
    if (!trimmed) return;
    const id = `custom_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
    const referenceProfile = computeImageAdaptationProfile(
      activeSpecimen.gray,
      activeSpecimen.width,
      activeSpecimen.height,
      activeSpecimen.calibration.cropRows ?? activeSpecimen.height
    );
    const saved: UnifiedRecipe = {
      ...JSON.parse(JSON.stringify(src)),
      id,
      name: trimmed,
      nameZh: trimmed,
      nameEn: trimmed,
      isCustom: true,
      savedAt: new Date().toISOString(),
      autoAdaptParams: src.autoAdaptParams ?? true,
      referenceProfile,
    };
    setSavedWorkflows((prev) => [saved, ...prev]);
    setActiveRecipe(saved);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: saved }));
    showToast(
      lang === 'zh'
        ? `已保存工作流「${trimmed}」（已记录基线亮暗/噪点，支持跨图参数自适应）`
        : `Saved workflow "${trimmed}" (baseline brightness/noise profile captured for auto-adaptation)`
    );
  };

  const handleToggleAutoAdaptParams = () => {
    const nextEnabled = !activeRecipe.autoAdaptParams;
    const nextRef =
      activeRecipe.referenceProfile ??
      computeImageAdaptationProfile(
        activeSpecimen.gray,
        activeSpecimen.width,
        activeSpecimen.height,
        activeSpecimen.calibration.cropRows ?? activeSpecimen.height
      );
    const updated: UnifiedRecipe = {
      ...activeRecipe,
      autoAdaptParams: nextEnabled,
      referenceProfile: nextRef,
    };
    setActiveRecipe(updated);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: updated }));
    if (updated.isCustom) {
      setSavedWorkflows((prev) => prev.map((w) => (w.id === updated.id ? updated : w)));
    }
    if (segmentationActivatedRef.current[activeSpecimen.id] || workflowStep === 'segment' || workflowStep === 'report') {
      runWorkflow(activeSpecimen, updated, corrections, localModels);
    }
  };

  const handleDeleteCustomWorkflow = (workflowId: string) => {
    const target = savedWorkflows.find((w) => w.id === workflowId);
    setSavedWorkflows((prev) => prev.filter((w) => w.id !== workflowId));
    if (activeRecipe.id === workflowId) {
      const fallback: UnifiedRecipe = JSON.parse(
        JSON.stringify(BUILTIN_RECIPES[0])
      );
      setActiveRecipe(fallback);
      setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: fallback }));
      if (runResult) {
        runWorkflow(activeSpecimen, fallback, corrections, localModels);
      }
    }
    if (target) {
      showToast(
        lang === 'zh'
          ? `已删除自定义工作流「${target.name}」`
          : `Deleted custom workflow "${target.name}"`
      );
    }
  };

  // Calibration updates — recomputes full segmentation ONLY if segmentation was already activated
  const updateActiveCalibration = (cal: Calibration) => {
    const updatedSpec: Specimen = { ...activeSpecimen, calibration: cal };
    setSpecimens((prev) => prev.map((s) => (s.id === updatedSpec.id ? updatedSpec : s)));
    const isSegActive = Boolean(segmentationActivatedRef.current[updatedSpec.id]);
    if (isSegActive) {
      runWorkflow(updatedSpec, activeRecipe, corrections, localModels);
    } else if (runResult) {
      runPreprocessPreview(updatedSpec, activeRecipe);
    }
    if (planProposal) {
      const updatedPlan = buildAutoPlan(updatedSpec, '', localModels, undefined, {
        runTrial: isSegActive,
      });
      setPlanProposal({ ...updatedPlan, suggestedRecipe: activeRecipe });
    }
  };

  const handleConfirmCalibration = () => {
    updateActiveCalibration({ ...activeSpecimen.calibration, confirmed: true });
    setManualCalLineBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }));
    if (toolMode === 'calibrate_line') setToolMode('pan');
    showToast(lang === 'zh' ? '物理标定已确认并写入溯源记录' : 'Physical calibration confirmed');
  };

  // AI Natural-Language Goal Planning (calls server /api/v1/ai/plan with graceful offline fallback)
  const handleAiGoal = async (goal: string, sendImage: boolean) => {
    setAiLoading(true);
    try {
      if (offlinePolicy) {
        const proposal = buildAutoPlan(activeSpecimen, goal, localModels, {
          planner: 'rules',
          model: 'offline-deterministic-rules',
          fallbackReason:
            lang === 'zh'
              ? '离线合规模式已启用，已使用本地规则引擎完成规划。'
              : 'Offline compliance active; planned with local deterministic rules.',
        });
        setPlanProposal(proposal);
        setPlanAccepted(false);
        setActiveRecipe(JSON.parse(JSON.stringify(proposal.suggestedRecipe)));
        runWorkflow(activeSpecimen, proposal.suggestedRecipe, corrections, localModels);
        return;
      }

      const payload = {
        goal,
        modality: activeSpecimen.modality,
        fingerprint: probeSpecimenFingerprint(activeSpecimen),
        availableRecipes: BUILTIN_RECIPES.map((r) => ({
          id: r.id,
          modality: r.modality,
          name: r.nameEn,
        })),
        availableModels: models.map((m) => ({ ref: m.ref, task: m.task, modality: m.modality })),
        currentSteps: activeRecipe.steps.map((s) => ({
          op: s.op,
          enabled: s.enabled,
          params: s.params,
          modelRef: s.modelRef,
        })),
        sendImage,
        imageBase64: sendImage ? specimenToDownsampledDataUrl(activeSpecimen) : null,
        lang,
        provider: providerConfig.provider,
        model: providerConfig.model,
        ollamaBaseUrl: providerConfig.ollamaBaseUrl,
      };

      const resp = await fetch('/api/v1/ai/plan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (data?.domainBlocked && typeof data?.fallbackReason === 'string') {
        showToast(data.fallbackReason);
        return;
      }
      const proposal = buildAutoPlan(activeSpecimen, goal, localModels, data);
      setPlanProposal(proposal);
      setPlanAccepted(false);
      setActiveRecipe(JSON.parse(JSON.stringify(proposal.suggestedRecipe)));
      setSelectedStepId(null);
      runWorkflow(activeSpecimen, proposal.suggestedRecipe, corrections, localModels);
    } catch {
      const proposal = buildAutoPlan(activeSpecimen, goal, localModels, {
        planner: 'rules',
        model: 'offline-deterministic-rules',
        fallbackReason:
          lang === 'zh'
            ? '云端规划不可达，已自动回退至本地确定性规则引擎。'
            : 'Planner service unreachable; fell back to local rules engine.',
      });
      setPlanProposal(proposal);
      setPlanAccepted(false);
      setActiveRecipe(JSON.parse(JSON.stringify(proposal.suggestedRecipe)));
      runWorkflow(activeSpecimen, proposal.suggestedRecipe, corrections, localModels);
    } finally {
      setAiLoading(false);
    }
  };

  // Parameter & Step Mutations (preprocess-only preview before segmentation is activated; full live recompute once activated)
  const applyRecipeChange = (
    next: UnifiedRecipe,
    debounceSnapshot = false,
    isPreprocessMutation = false
  ) => {
    setActiveRecipe(next);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: next }));
    if (isPreprocessMutation && !segmentationActivatedRef.current[activeSpecimen.id]) {
      runPreprocessPreview(activeSpecimen, next);
    } else {
      runWorkflow(activeSpecimen, next, corrections, localModels, undefined, debounceSnapshot);
    }
  };

  const handleUpdateStepParam = (stepId: string, key: string, value: number | boolean | string) => {
    const targetStep = activeRecipe.steps.find((s) => s.id === stepId);
    const resolvedOp = targetStep?.op === 'sem.flatten_bg' ? 'sem.background' : targetStep?.op;
    const spec = OPERATOR_CATALOG.find((o) => o.op === resolvedOp);
    if (key === 'occlusionHandling') {
      setOccludedDisplayMode(value === 'hide' ? 'hide' : 'highlight');
    }
    const next: UnifiedRecipe = {
      ...activeRecipe,
      steps: activeRecipe.steps.map((s) =>
        s.id === stepId ? { ...s, enabled: true, params: { ...s.params, [key]: value } } : s
      ),
    };
    applyRecipeChange(next, true, spec?.category === 'preprocess');

    // Ensure the canvas immediately displays the visual effect of the parameter being adjusted
    if (spec?.category === 'preprocess' || spec?.category === 'segment' || spec?.category === 'model') {
      setSelectedStepId(stepId);
    } else {
      setSelectedStepId(null);
    }
  };

  // Sync model-level Occlusion Handling & Curvature/Overlap Boundary Fit config across Model Stage, Workflow & Canvas
  const handleUpdateModelOcclusionConfig = (patch: {
    occlusionMode?: ModelOcclusionMode;
    curvatureBoundaryFit?: boolean;
    overlapConfidenceThreshold?: number;
  }) => {
    if (patch.occlusionMode !== undefined) {
      setOccludedDisplayMode(patch.occlusionMode === 'hide' ? 'hide' : 'highlight');
    }
    const next: UnifiedRecipe = {
      ...activeRecipe,
      steps: activeRecipe.steps.map((s) => {
        if (s.op === 'model.segment') {
          return {
            ...s,
            params: {
              ...s.params,
              ...(patch.occlusionMode !== undefined ? { occlusionHandling: patch.occlusionMode } : {}),
              ...(patch.curvatureBoundaryFit !== undefined
                ? { curvatureBoundaryFit: patch.curvatureBoundaryFit }
                : {}),
              ...(patch.overlapConfidenceThreshold !== undefined
                ? { overlapConfidenceThreshold: patch.overlapConfidenceThreshold }
                : {}),
            },
          };
        }
        if (s.op === 'sem.particles') {
          return {
            ...s,
            params: {
              ...s.params,
              ...(patch.curvatureBoundaryFit !== undefined
                ? { curvatureBoundaryFit: patch.curvatureBoundaryFit }
                : {}),
              ...(patch.overlapConfidenceThreshold !== undefined
                ? { overlapConfidenceThreshold: patch.overlapConfidenceThreshold }
                : {}),
            },
          };
        }
        return s;
      }),
    };
    setActiveRecipe(next);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: next }));
    if (
      runResult &&
      (patch.curvatureBoundaryFit !== undefined || patch.overlapConfidenceThreshold !== undefined)
    ) {
      runWorkflow(activeSpecimen, next, corrections, localModels, 'Boundary fit update', true);
    }
  };

  const handleResetStepParams = (stepId: string) => {
    const step = activeRecipe.steps.find((s) => s.id === stepId);
    const resolvedOp = step?.op === 'sem.flatten_bg' ? 'sem.background' : step?.op;
    const spec = OPERATOR_CATALOG.find((o) => o.op === resolvedOp);
    if (!step || !spec) return;
    const defaults: Record<string, number | boolean | string> = {};
    for (const p of spec.params) defaults[p.key] = p.defaultValue;
    const next: UnifiedRecipe = {
      ...activeRecipe,
      steps: activeRecipe.steps.map((s) => (s.id === stepId ? { ...s, params: defaults } : s)),
    };
    applyRecipeChange(next, false, spec.category === 'preprocess');
  };

  const handleToggleStepEnabled = (stepId: string) => {
    const target = activeRecipe.steps.find((s) => s.id === stepId);
    const resolvedOp = target?.op === 'sem.flatten_bg' ? 'sem.background' : target?.op;
    const spec = OPERATOR_CATALOG.find((o) => o.op === resolvedOp);
    const next: UnifiedRecipe = {
      ...activeRecipe,
      steps: activeRecipe.steps.map((s) => (s.id === stepId ? { ...s, enabled: !s.enabled } : s)),
    };
    applyRecipeChange(next, false, spec?.category === 'preprocess');
    const toggled = next.steps.find((s) => s.id === stepId);
    if (toggled && !toggled.enabled && selectedStepId === stepId) {
      setSelectedStepId(null);
    }
  };

  const handleChangeModelRef = (stepId: string, modelRef: string) => {
    const next: UnifiedRecipe = {
      ...activeRecipe,
      steps: activeRecipe.steps.map((s) =>
        s.id === stepId ? { ...s, enabled: true, modelRef } : s
      ),
    };
    applyRecipeChange(next);
    setSelectedStepId(stepId);
  };

  // Bind a Trained Model from Model Hub directly into active workflow
  const handleBindModelFromHub = (modelRef: string) => {
    const nextSteps = buildModelUpgradedSteps(activeRecipe.steps, modelRef, activeSpecimen, {
      stepIdPrefix: 'model',
    });
    const nextRecipe: UnifiedRecipe = { ...activeRecipe, steps: nextSteps };
    setActiveRecipe(nextRecipe);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: nextRecipe }));
    roiBySpecimenRef.current = { ...roiBySpecimenRef.current, [activeSpecimen.id]: null };
    setRoiBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }));
    setShowOverlay(true);
    setPlanAccepted(true);
    setSelectedStepId(null);
    const res = runWorkflow(activeSpecimen, nextRecipe, corrections, localModels, modelRef, false, null);
    setView('workbench');
    showToast(
      lang === 'zh'
        ? `已将模型 ${modelRef} 绑定至工作流并完成全图推理（检出 ${res.objects.length} 个目标）`
        : `Bound model ${modelRef} and segmented full image (${res.objects.length} objects)`
    );
  };

  // Unbind active AI model step and return to classical segmentation pipeline
  const handleUnbindModel = () => {
    const hasEnabledModel = activeRecipe.steps.some(
      (s) => s.op === 'model.segment' && s.enabled
    );
    if (!hasEnabledModel) return;
    const nextSteps = activeRecipe.steps.map((s) =>
      s.op === 'model.segment' ? { ...s, enabled: false } : s
    );
    const nextRecipe: UnifiedRecipe = { ...activeRecipe, steps: nextSteps };
    setActiveRecipe(nextRecipe);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: nextRecipe }));
    setSelectedStepId(null);
    runWorkflow(activeSpecimen, nextRecipe, corrections, localModels);
    showToast(
      lang === 'zh'
        ? '已解绑 AI 模型，恢复经典算法分割流程'
        : 'Unbound AI model — switched back to classical segmentation pipeline'
    );
  };

  // Publish locally trained Active Learning model, persist to IndexedDB & immediately run full-image on Workbench
  const handlePublishLocalModel = (trained: TrainedLocalModel) => {
    const nextMap = new Map(localModels);
    nextMap.set(trained.card.ref, trained);
    setLocalModels(nextMap);
    setModels((prev) => [trained.card, ...prev.filter((m) => m.ref !== trained.card.ref)]);
    void saveLocalModel(trained);

    const nextSteps = buildModelUpgradedSteps(activeRecipe.steps, trained.card.ref, activeSpecimen, {
      stepIdPrefix: 'local_model',
    });
    const nextRecipe: UnifiedRecipe = { ...activeRecipe, steps: nextSteps };
    setActiveRecipe(nextRecipe);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: nextRecipe }));
    roiBySpecimenRef.current = { ...roiBySpecimenRef.current, [activeSpecimen.id]: null };
    setRoiBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }));
    setShowOverlay(true);
    setPlanAccepted(true);
    setSelectedStepId(null);
    const res = runWorkflow(
      activeSpecimen,
      nextRecipe,
      corrections,
      nextMap,
      trained.card.ref,
      false,
      null
    );
    showToast(
      lang === 'zh'
        ? `本地模型 ${trained.card.ref} 已保存并完成全图分割（检出 ${res.objects.length} 个目标）`
        : `Saved ${trained.card.ref} and segmented full image (${res.objects.length} objects)`
    );
  };

  // Manual Refine -> Deep Learning Recipe Upgrade (updates current recipe or saves a new recipe version & runs full-image)
  const handleRefineRecipeWithTrainedModel = (
    trained: TrainedLocalModel,
    saveMode: 'update' | 'save_as_new',
    newRecipeName?: string
  ) => {
    const nextMap = new Map(localModels);
    nextMap.set(trained.card.ref, trained);
    setLocalModels(nextMap);
    setModels((prev) => [trained.card, ...prev.filter((m) => m.ref !== trained.card.ref)]);
    void saveLocalModel(trained);

    // Embed the newly trained 3-class boundary-aware DL model strictly after Pre-processing and before downstream
    // instance extraction (automatically appending an extractor if starting from Pure Manual mode).
    const nextSteps = buildModelUpgradedSteps(activeRecipe.steps, trained.card.ref, activeSpecimen, {
      stepIdPrefix: 'local_model',
    });

    const referenceProfile =
      activeRecipe.referenceProfile ??
      computeImageAdaptationProfile(
        activeSpecimen.gray,
        activeSpecimen.width,
        activeSpecimen.height,
        activeSpecimen.calibration.cropRows ?? activeSpecimen.height
      );

    let finalRecipe: UnifiedRecipe = {
      ...activeRecipe,
      steps: nextSteps,
      autoAdaptParams: activeRecipe.autoAdaptParams ?? true,
      referenceProfile,
    };

    if (saveMode === 'save_as_new') {
      const title =
        (newRecipeName || '').trim() ||
        `${lang === 'zh' ? activeRecipe.nameZh : activeRecipe.nameEn} (${lang === 'zh' ? 'AI精修' : 'AI Refined'})`;
      const id = `custom_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
      finalRecipe = {
        ...JSON.parse(JSON.stringify(finalRecipe)),
        id,
        name: title,
        nameZh: title,
        nameEn: title,
        isCustom: true,
        savedAt: new Date().toISOString(),
      };
      setSavedWorkflows((prev) => [finalRecipe, ...prev]);
    } else if (finalRecipe.isCustom) {
      finalRecipe = { ...finalRecipe, savedAt: new Date().toISOString() };
      setSavedWorkflows((prev) =>
        prev.map((w) => (w.id === finalRecipe.id ? finalRecipe : w))
      );
    }

    // Clear any specimen-scoped analysis ROI so the newly trained DL recipe executes across the entire image
    roiBySpecimenRef.current = { ...roiBySpecimenRef.current, [activeSpecimen.id]: null };
    setRoiBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }));
    setActiveRecipe(finalRecipe);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: finalRecipe }));
    setShowOverlay(true);
    setPlanAccepted(true);
    setSelectedStepId(null);

    const res = runWorkflow(
      activeSpecimen,
      finalRecipe,
      corrections,
      nextMap,
      trained.card.ref,
      false,
      null
    );

    showToast(
      lang === 'zh'
        ? `深度学习已完善配方「${finalRecipe.isCustom ? finalRecipe.name : finalRecipe.nameZh}」（mIoU ${(trained.metrics.meanIoU * 100).toFixed(1)}%），已在全图分割出 ${res.objects.length} 个目标`
        : `Recipe "${finalRecipe.isCustom ? finalRecipe.name : finalRecipe.nameEn}" upgraded with DL (mIoU ${(trained.metrics.meanIoU * 100).toFixed(1)}%) — segmented ${res.objects.length} objects across full image`
    );
  };

  // Phase 2 Python Deep Engine -> Save exported 3-ch U-Net ONNX binary into IndexedDB & upgrade active recipe
  const handleRefineRecipeWithOnnxModel = (
    record: PersistedOnnxModel,
    saveMode: 'update' | 'save_as_new',
    newRecipeName?: string,
    metrics?: { meanIoU?: number; macroF1?: number; durationMs?: number }
  ) => {
    const nextOnnx = new Map(onnxModelsRef.current);
    nextOnnx.set(record.ref, record);
    onnxModelsRef.current = nextOnnx;
    setOnnxModels(nextOnnx);
    setModels((prev) => [record.card, ...prev.filter((m) => m.ref !== record.ref)]);
    void saveOnnxModel(record);

    // Clear stale probability cache for this model ref so fresh tiled ONNX inference executes
    for (const k of Array.from(onnxProbCacheRef.current.keys())) {
      if (k.startsWith(`${record.ref}:`)) onnxProbCacheRef.current.delete(k);
    }

    const nextSteps = buildModelUpgradedSteps(activeRecipe.steps, record.ref, activeSpecimen, {
      stepIdPrefix: 'onnx_model',
    });

    const referenceProfile =
      activeRecipe.referenceProfile ??
      computeImageAdaptationProfile(
        activeSpecimen.gray,
        activeSpecimen.width,
        activeSpecimen.height,
        activeSpecimen.calibration.cropRows ?? activeSpecimen.height
      );

    let finalRecipe: UnifiedRecipe = {
      ...activeRecipe,
      steps: nextSteps,
      autoAdaptParams: activeRecipe.autoAdaptParams ?? true,
      referenceProfile,
    };
    if (saveMode === 'save_as_new') {
      const title =
        (newRecipeName || '').trim() ||
        `${lang === 'zh' ? activeRecipe.nameZh : activeRecipe.nameEn} (${lang === 'zh' ? 'U-Net精修' : 'U-Net Refined'})`;
      const id = `custom_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
      finalRecipe = {
        ...JSON.parse(JSON.stringify(finalRecipe)),
        id,
        name: title,
        nameZh: title,
        nameEn: title,
        isCustom: true,
        savedAt: new Date().toISOString(),
      };
      setSavedWorkflows((prev) => [finalRecipe, ...prev]);
    } else if (finalRecipe.isCustom) {
      finalRecipe = { ...finalRecipe, savedAt: new Date().toISOString() };
      setSavedWorkflows((prev) =>
        prev.map((w) => (w.id === finalRecipe.id ? finalRecipe : w))
      );
    }

    roiBySpecimenRef.current = { ...roiBySpecimenRef.current, [activeSpecimen.id]: null };
    setRoiBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }));
    setActiveRecipe(finalRecipe);
    setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: finalRecipe }));
    setShowOverlay(true);
    setPlanAccepted(true);
    setSelectedStepId(null);
    runWorkflow(activeSpecimen, finalRecipe, corrections, localModels, record.ref, false, null);

    const f1Pct = ((metrics?.macroF1 ?? metrics?.meanIoU ?? 0) * 100).toFixed(1);
    showToast(
      lang === 'zh'
        ? `Python U-Net 模型 ${record.ref} 已回传并升级配方「${finalRecipe.isCustom ? finalRecipe.name : finalRecipe.nameZh}」（F1 ${f1Pct}%），正在离线 ONNX 推理全图`
        : `Python U-Net ${record.ref} saved & bound to "${finalRecipe.isCustom ? finalRecipe.name : finalRecipe.nameEn}" (F1 ${f1Pct}%) — running full-image ONNX inference`
    );
  };

  // Register SHA-256 verified ONNX model card exported from Local/Cloud GPU LoRA training
  const handleImportOnnxModel = (card: ModelCard) => {
    setModels((prev) => [card, ...prev.filter((m) => m.ref !== card.ref)]);
    showToast(
      lang === 'zh'
        ? `已校验并入库 GPU ONNX 模型：${card.ref}`
        : `Verified and registered GPU ONNX model: ${card.ref}`
    );
  };

  // Persist & register a real offline `.onnx` binary validated by onnxruntime-web
  const handleImportOnnxBinary = (record: PersistedOnnxModel) => {
    const nextOnnx = new Map(onnxModels);
    nextOnnx.set(record.ref, record);
    onnxModelsRef.current = nextOnnx;
    setOnnxModels(nextOnnx);
    setModels((prev) => [record.card, ...prev.filter((m) => m.ref !== record.ref)]);
    void saveOnnxModel(record);
    showToast(
      lang === 'zh'
        ? `ONNX 权重已校验入库（支持浏览器离线 WASM 推理）：${record.ref}`
        : `ONNX binary verified & saved for offline WASM inference: ${record.ref}`
    );
  };

  // Import a portable SHA-256 verified `.vexmodel.json` local DL model into IndexedDB
  const handleImportLocalModelJson = (trained: TrainedLocalModel) => {
    const nextMap = new Map(localModels);
    nextMap.set(trained.card.ref, trained);
    setLocalModels(nextMap);
    setModels((prev) => [trained.card, ...prev.filter((m) => m.ref !== trained.card.ref)]);
    void saveLocalModel(trained);
    showToast(
      lang === 'zh'
        ? `已校验 SHA-256 并导入本地模型：${trained.card.ref}`
        : `Verified SHA-256 and imported local model: ${trained.card.ref}`
    );
  };

  // Delete a persisted local DL model or imported ONNX binary from IndexedDB
  const handleDeletePersistedModel = (ref: string) => {
    if (localModels.has(ref)) {
      const nextMap = new Map(localModels);
      nextMap.delete(ref);
      setLocalModels(nextMap);
      void deleteLocalModel(ref);
    }
    if (onnxModels.has(ref)) {
      const nextOnnx = new Map(onnxModels);
      nextOnnx.delete(ref);
      onnxModelsRef.current = nextOnnx;
      setOnnxModels(nextOnnx);
      for (const key of Array.from(onnxProbCacheRef.current.keys())) {
        if (key.startsWith(`${ref}:`)) onnxProbCacheRef.current.delete(key);
      }
      void disposeOnnxSession(ref);
      void deleteOnnxModel(ref);
    }
    setModels((prev) => prev.filter((m) => m.ref !== ref));
    showToast(
      lang === 'zh' ? `已从本地模型库移除：${ref}` : `Removed persisted model: ${ref}`
    );
  };

  // Human review correction ledger
  const handleAddCorrection = (corr: Omit<HumanCorrection, 'id' | 'timestamp'>) => {
    const nextEntry: HumanCorrection = {
      ...corr,
      id: `corr_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
      timestamp: new Date().toISOString(),
    };
    const nextList = [...corrections, nextEntry];
    setCorrections(nextList);
    runWorkflow(activeSpecimen, activeRecipe, nextList, localModels);
  };

  // Apply SAM-refined segment boundary directly onto active runResult and refresh calibrated morphometry
  const handleApplyRefinedBoundary = (proposal: RefinedBoundaryProposal) => {
    if (!runResult) return;
    const m = proposal.metrics;
    const nextShapes = runResult.shapes.map((s) => {
      const isMatch =
        s.id === proposal.shapeId ||
        (s.objectId === proposal.objectId &&
          s.layer !== 'roi' &&
          s.layer !== 'manual' &&
          s.layer !== 'flags' &&
          (s.kind === 'polygon' || s.kind === 'circle' || s.kind === 'box'));
      if (!isMatch) return s;
      return {
        ...s,
        kind: 'polygon' as const,
        points: proposal.refinedPoints,
        holes: proposal.refinedHoles.length > 0 ? proposal.refinedHoles : undefined,
        dashed: false,
      };
    });

    const nextObjects = runResult.objects.map((o) => {
      if (o.id !== proposal.objectId) return o;
      return {
        ...o,
        x: m.cx,
        y: m.cy,
        area: m.areaPhys,
        diameter: m.equivDiameterPhys,
        width: m.widthPhys,
        circularity: m.circularity,
        aspectRatio: m.aspectRatio,
        orientationDeg: m.orientationDeg,
        boundaryFitScore: m.confidence,
        confidence: Number(Math.max(o.confidence, m.confidence).toFixed(2)),
        flagged: false,
        flagReason: undefined,
        reason: lang === 'zh' ? 'SAM 边界精修已确认' : 'SAM boundary refined',
      };
    });

    // Recompute summary metrics & histogram mean for active non-excluded objects
    const activeObjs = nextObjects.filter((o) => !o.excluded);
    const dias = activeObjs
      .map((o) => o.diameter)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const areas = activeObjs
      .map((o) => o.area)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const meanDia = dias.length > 0 ? dias.reduce((a, b) => a + b, 0) / dias.length : undefined;
    const meanArea = areas.length > 0 ? areas.reduce((a, b) => a + b, 0) / areas.length : undefined;

    const nextSummary = runResult.summary.map((item) => {
      if (
        meanDia !== undefined &&
        (item.key === 'mean_diameter' || item.key === 'mean_equiv_diameter' || item.key === 'd_mean')
      ) {
        return {
          ...item,
          value: Number(meanDia.toFixed(2)),
        };
      }
      if (meanArea !== undefined && (item.key === 'mean_area' || item.key === 'avg_area')) {
        return { ...item, value: Number(meanArea.toFixed(2)) };
      }
      return item;
    });

    const nextSummaryMap = { ...runResult.summaryMap };
    for (const s of nextSummary) {
      nextSummaryMap[s.key] = s.value;
    }

    const nextHistogram =
      runResult.histogram && dias.length > 0 && meanDia !== undefined
        ? {
            ...runResult.histogram,
            values: dias,
            mean: Number(meanDia.toFixed(2)),
          }
        : runResult.histogram;

    const nextResult: RunResult = {
      ...runResult,
      shapes: nextShapes,
      objects: nextObjects,
      summary: nextSummary,
      summaryMap: nextSummaryMap,
      histogram: nextHistogram,
      resultDigest: `${runResult.resultDigest.slice(0, 14)}_ref${proposal.objectId}_${Date.now().toString(36)}`,
    };

    setRunResult(nextResult);
    setResultsBySpecimen((prev) => ({
      ...prev,
      [activeSpecimen.id]: nextResult,
    }));
    setSelectedObjectId(proposal.objectId);

    const edgeSign = proposal.edgeGainPct >= 0 ? '+' : '';
    showToast(
      lang === 'zh'
        ? `已精修目标 #${proposal.objectId} 边界（面积 ${m.areaPhys.toFixed(1)} ${m.areaUnit}，边缘贴合 ${edgeSign}${proposal.edgeGainPct.toFixed(0)}%）`
        : `Refined boundary for #${proposal.objectId} (Area ${m.areaPhys.toFixed(1)} ${m.areaUnit}, Edge Snap ${edgeSign}${proposal.edgeGainPct.toFixed(0)}%)`
    );
  };

  // Atomic one-click application for anomaly-suggested HumanCorrections & parameter/noise threshold fixes
  const handleApplySuggestedFix = (suggestions: CorrectionSuggestion[]) => {
    if (suggestions.length === 0) return;
    const now = new Date().toISOString();
    const added: HumanCorrection[] = [];
    let nextRecipe: UnifiedRecipe = activeRecipe;
    let recipeChanged = false;

    for (const suggestion of suggestions) {
      suggestion.corrections.forEach((c, idx) => {
        added.push({
          ...c,
          id: `corr_${Date.now()}_${added.length}_${idx}_${Math.random().toString(36).slice(2, 5)}`,
          timestamp: now,
        });
      });

      if (suggestion.paramFix) {
        const pf = suggestion.paramFix;
        nextRecipe = {
          ...nextRecipe,
          steps: nextRecipe.steps.map((s) => {
            if (s.id !== pf.stepId) return s;
            if (pf.toggleEnable) return { ...s, enabled: !s.enabled };
            if (pf.key !== undefined && pf.value !== undefined) {
              return { ...s, params: { ...s.params, [pf.key]: pf.value } };
            }
            return s;
          }),
        };
        recipeChanged = true;
      }
    }

    if (recipeChanged) {
      setActiveRecipe(nextRecipe);
    }

    const nextCorrections = added.length > 0 ? [...corrections, ...added] : corrections;
    if (added.length > 0) {
      setCorrections(nextCorrections);
    }

    runWorkflow(activeSpecimen, nextRecipe, nextCorrections, localModels);
    const label =
      suggestions.length === 1
        ? lang === 'zh'
          ? `已应用修复：${suggestions[0].titleZh}`
          : `Applied fix: ${suggestions[0].titleEn}`
        : lang === 'zh'
        ? `已批量应用 ${suggestions.length} 项异常修复（${added.length} 条纠错）`
        : `Applied ${suggestions.length} anomaly fixes (${added.length} correction edits)`;
    showToast(label);
  };

  // Delete single or all HumanCorrection records for the active specimen
  const handleDeleteCorrection = (id: string) => {
    const nextList = corrections.filter((c) => c.id !== id);
    setCorrections(nextList);
    runWorkflow(activeSpecimen, activeRecipe, nextList, localModels, 'Revert edit');
  };

  const handleClearCorrections = () => {
    const nextList = corrections.filter((c) => c.specimenId !== activeSpecimen.id);
    setCorrections(nextList);
    runWorkflow(activeSpecimen, activeRecipe, nextList, localModels, 'Cleared edits');
  };

  // Individual deletion for canvas strokes, SAM prompts, and manual measurements
  const handleDeleteStroke = (id: string) => {
    setStrokesBySpecimen((prev) => ({
      ...prev,
      [activeSpecimen.id]: (prev[activeSpecimen.id] ?? []).filter((s) => s.id !== id),
    }));
  };

  const handleDeletePrompt = (id: string) => {
    setPromptsBySpecimen((prev) => ({
      ...prev,
      [activeSpecimen.id]: (prev[activeSpecimen.id] ?? []).filter((p) => p.id !== id),
    }));
  };

  const handleDeleteMeasurement = (id: string) => {
    setMeasurementsBySpecimen((prev) => ({
      ...prev,
      [activeSpecimen.id]: (prev[activeSpecimen.id] ?? []).filter((m) => m.id !== id),
    }));
  };

  // Generate an alternate execution version immediately when user clicks Compare on a 1-version specimen
  const handleGenerateComparisonBaseline = () => {
    const altRecipe: UnifiedRecipe = JSON.parse(JSON.stringify(activeRecipe));
    const bgStep = altRecipe.steps.find((s) => s.op === 'sem.background');
    const dropletStep = altRecipe.steps.find((s) => s.op === 'droplet.analyze');
    const linesStep = altRecipe.steps.find((s) => s.op === 'sem.lines');
    const holesStep = altRecipe.steps.find((s) => s.op === 'sem.holes');
    const particlesStep = altRecipe.steps.find((s) => s.op === 'sem.particles');
    const fibresStep = altRecipe.steps.find((s) => s.op === 'sem.fibres');
    const intensitySegStep = altRecipe.steps.find((s) => s.op === 'generic.intensity_seg');

    let altLabel = 'Alternate';
    if (dropletStep) {
      const cur = Number(dropletStep.params.cellContrast ?? 36);
      dropletStep.params.cellContrast = Math.min(120, cur + 14);
      altLabel = `cellContrast=${dropletStep.params.cellContrast}`;
    } else if (linesStep) {
      linesStep.params.method = linesStep.params.method === 'gradient' ? 'threshold' : 'gradient';
      altLabel = `edge=${linesStep.params.method}`;
    } else if (holesStep) {
      const cur = Number(holesStep.params.level ?? 0.5);
      holesStep.params.level = Number(Math.min(0.8, cur + 0.08).toFixed(2));
      altLabel = `level=${holesStep.params.level}`;
    } else if (particlesStep) {
      const cur = Number(particlesStep.params.minDiameterPx ?? 10);
      particlesStep.params.minDiameterPx = Math.min(80, cur + 6);
      altLabel = `minDia=${particlesStep.params.minDiameterPx}px`;
    } else if (fibresStep) {
      const cur = Number(fibresStep.params.thresholdBias ?? 0.5);
      fibresStep.params.thresholdBias = Number(Math.min(0.85, cur + 0.1).toFixed(2));
      altLabel = `bias=${fibresStep.params.thresholdBias}`;
    } else if (intensitySegStep) {
      intensitySegStep.params.method =
        intensitySegStep.params.method === 'adaptive' ? 'otsu' : 'adaptive';
      altLabel = `seg=${intensitySegStep.params.method}`;
    } else if (bgStep) {
      bgStep.enabled = !bgStep.enabled;
      altLabel = `bg=${bgStep.enabled ? 'ON' : 'OFF'}`;
    }

    const res = executeRecipe(activeSpecimen, altRecipe, {
      corrections,
      localModels,
      roi: roiBySpecimenRef.current[activeSpecimen.id] ?? null,
    });
    recordRunSnapshot(activeSpecimen.id, res, altLabel);
    showToast(
      lang === 'zh'
        ? `已生成对照版本 (${altLabel})，可在右侧查看指标差异`
        : `Generated comparison run (${altLabel})`
    );
  };

  // Real-time interruptible batch queue controller (extracted hook)
  const {
    batchRows,
    batchRunning,
    batchPhase,
    batchElapsedMs,
    handleRunBatch,
    handlePauseBatch,
    handleResumeBatch,
    handleStopBatch,
    handleRetryFailedBatch,
    handleChangeBatchRows,
  } = useBatchQueue({
    activeRecipe,
    corrections,
    localModels,
    lang,
    showToast,
  });

  // Jump from Batch Abnormal Queue straight to Canvas Review tab
  const handleInspectBatchRow = (row: BatchRow) => {
    setSpecimens((prev) =>
      prev.some((s) => s.id === row.specimen.id) ? prev : [row.specimen, ...prev]
    );
    setActiveSpecimenId(row.specimen.id);
    if (row.result) {
      setActiveRecipe(row.result.recipe);
      setRunResult(row.result);
      setResultsBySpecimen((prev) => ({ ...prev, [row.specimen.id]: row.result! }));
      setRecipesBySpecimen((prev) => ({ ...prev, [row.specimen.id]: row.result!.recipe }));
      setPlanProposal(buildAutoPlan(row.specimen, '', localModels, undefined, { runTrial: false }));
      setPlanAccepted(true);
    } else {
      selectSpecimenAndPlan(row.specimen, localModels, corrections);
    }
    setSelectedStepId(null);
    setWorkflowStep('report');
    setResultsSubTab('review');
    setView('workbench');
  };

  // Verify local Python `vexel serve` / `vexel desktop` engine bridge
  const checkPythonBridge = async () => {
    setPythonCheckState({ status: 'checking' });
    const res = await checkPythonEngine(pythonUrl);
    if (res.ok && res.data) {
      setPythonCheckState({
        status: 'ok',
        message: `Connected (${res.data.engine} ${res.data.version ?? ''})`,
      });
      setEngineMode('python');
      showToast(
        lang === 'zh'
          ? `已连接本地 Python 引擎 (${res.data.version ?? 'v0.3'})`
          : `Connected to local Python engine (${res.data.version ?? 'v0.3'})`
      );
    } else {
      setPythonCheckState({
        status: 'error',
        message: res.error ?? 'Connection refused',
      });
    }
  };

  const activeModelRef = useMemo(
    () => activeRecipe.steps.find((s) => s.op === 'model.segment' && s.enabled)?.modelRef,
    [activeRecipe]
  );

  const activeStrokes = strokesBySpecimen[activeSpecimen.id] ?? [];
  const activePrompts = promptsBySpecimen[activeSpecimen.id] ?? [];
  const activeMeasurements = measurementsBySpecimen[activeSpecimen.id] ?? [];
  const activeDismissedLowConfIds = dismissedLowConfBySpecimen[activeSpecimen.id] ?? [];

  // Derived 5-step workflow completion indicators
  const doneWorkflowSteps = useMemo(() => {
    const done = new Set<WorkflowStageId>(['import']);
    if (
      activeSpecimen.calibration.confirmed ||
      (activeSpecimen.calibration.cropRows !== undefined &&
        activeSpecimen.calibration.cropRows < activeSpecimen.height) ||
      activeRecipe.steps.some(
        (s) =>
          s.enabled &&
          (s.op === 'sem.destripe' ||
            s.op === 'sem.background' ||
            s.op === 'sem.flatten_bg' ||
            s.op === 'sem.denoise' ||
            s.op === 'sem.multiscale_fusion' ||
            s.op === 'preprocess.multiscale_fusion')
      )
    ) {
      done.add('preprocess');
    }
    if (activeMeasurements.length > 0) done.add('measure');
    if (runResult && runResult.objects.length > 0) done.add('segment');
    return done;
  }, [activeSpecimen, activeRecipe, activeMeasurements.length, runResult]);

  const hasAnyOverlay = Boolean(
    (runResult && (runResult.shapes.length > 0 || runResult.objects.length > 0)) ||
      activeMeasurements.length > 0 ||
      activeStrokes.length > 0 ||
      activePrompts.length > 0 ||
      roiBySpecimen[activeSpecimen.id]
  );

  // Push single Undo snapshot before destructive clear / delete operations
  const pushUndoSnapshot = useCallback(() => {
    undoStackRef.current.push({
      specimenId: activeSpecimen.id,
      result: runResult,
      measurements: [...(measurementsBySpecimen[activeSpecimen.id] ?? [])],
      strokes: [...(strokesBySpecimen[activeSpecimen.id] ?? [])],
      prompts: [...(promptsBySpecimen[activeSpecimen.id] ?? [])],
      roi: roiBySpecimen[activeSpecimen.id] ?? null,
      corrections: [...corrections],
    });
    if (undoStackRef.current.length > 20) undoStackRef.current.shift();
  }, [
    activeSpecimen.id,
    runResult,
    measurementsBySpecimen,
    strokesBySpecimen,
    promptsBySpecimen,
    roiBySpecimen,
    corrections,
  ]);

  const handleUndoLastAction = useCallback(() => {
    const stack = undoStackRef.current;
    for (let i = stack.length - 1; i >= 0; i--) {
      if (stack[i].specimenId === activeSpecimen.id) {
        const snap = stack.splice(i, 1)[0];
        setRunResult(snap.result);
        setResultsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: snap.result }));
        setMeasurementsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: snap.measurements }));
        setStrokesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: snap.strokes }));
        setPromptsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: snap.prompts }));
        roiBySpecimenRef.current = { ...roiBySpecimenRef.current, [activeSpecimen.id]: snap.roi };
        setRoiBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: snap.roi }));
        setCorrections(snap.corrections);
        showToast(lang === 'zh' ? '已撤销上一步清空/删除操作' : 'Restored previous state');
        return;
      }
    }
    showToast(lang === 'zh' ? '当前没有可撤销的操作' : 'Nothing to undo');
  }, [activeSpecimen.id, lang, showToast]);

  const handleClearMeasurementsWithUndo = useCallback(() => {
    const cur = measurementsBySpecimen[activeSpecimen.id] ?? [];
    if (cur.length === 0) {
      showToast(lang === 'zh' ? '当前没有手动测量记录' : 'No manual measurements to clear');
      return;
    }
    pushUndoSnapshot();
    setMeasurementsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }));
    showToast(
      lang === 'zh' ? `已删除全部 ${cur.length} 条手动测量` : `Cleared ${cur.length} manual measurements`,
      { undoable: true }
    );
  }, [activeSpecimen.id, measurementsBySpecimen, pushUndoSnapshot, lang, showToast]);

  const handleClearAnalysesWithUndo = useCallback(() => {
    if (!runResult) {
      showToast(lang === 'zh' ? '当前没有分割结果可清空' : 'No segmentation results to clear');
      return;
    }
    pushUndoSnapshot();
    setRunResult(null);
    setResultsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }));
    setSelectedObjectId(null);
    setSelectedObjectIds([]);
    setActiveCorrectionSegId(null);
    showToast(lang === 'zh' ? '已清空当前分割结果与掩膜' : 'Cleared segmentation results & overlays', {
      undoable: true,
    });
  }, [activeSpecimen.id, runResult, pushUndoSnapshot, lang, showToast]);

  const handleClearAllResultsWithUndo = useCallback(() => {
    if (!hasAnyOverlay) {
      showToast(lang === 'zh' ? '画布当前已干净，无结果可清空' : 'Canvas already clear');
      return;
    }
    pushUndoSnapshot();
    setRunResult(null);
    setResultsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }));
    setMeasurementsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }));
    setStrokesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }));
    setPromptsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }));
    roiBySpecimenRef.current = { ...roiBySpecimenRef.current, [activeSpecimen.id]: null };
    setRoiBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }));
    setSelectedObjectId(null);
    setSelectedObjectIds([]);
    setActiveCorrectionSegId(null);
    showToast(
      lang === 'zh'
        ? '已一键清空本图全部结果、测量与叠加层'
        : 'Cleared all results, measurements & overlays',
      { undoable: true }
    );
  }, [activeSpecimen.id, hasAnyOverlay, pushUndoSnapshot, lang, showToast]);

  const handleDeleteSelectedObjects = useCallback(() => {
    const ids =
      selectedObjectIds.length > 0
        ? selectedObjectIds
        : selectedObjectId !== null
        ? [selectedObjectId]
        : [];
    if (ids.length === 0 || !runResult) return;
    pushUndoSnapshot();
    const now = new Date().toISOString();
    const added: HumanCorrection[] = [];
    for (const oid of ids) {
      const obj = runResult.objects.find((o) => o.id === oid);
      if (!obj) continue;
      added.push({
        id: `corr_del_${oid}_${Date.now()}`,
        specimenId: activeSpecimen.id,
        objectId: oid,
        field: 'excluded',
        oldValue: obj.excluded,
        newValue: true,
        timestamp: now,
      });
    }
    if (added.length === 0) return;
    const nextCorrs = [...corrections, ...added];
    setCorrections(nextCorrs);
    setSelectedObjectId(null);
    setSelectedObjectIds([]);
    runWorkflow(activeSpecimen, activeRecipe, nextCorrs, localModels, `Exclude ${added.length} obj`);
    showToast(
      lang === 'zh'
        ? `已排除 ${added.length} 个高亮分割目标`
        : `Excluded ${added.length} highlighted object(s)`,
      { undoable: true }
    );
  }, [
    selectedObjectIds,
    selectedObjectId,
    runResult,
    pushUndoSnapshot,
    corrections,
    runWorkflow,
    activeSpecimen,
    activeRecipe,
    localModels,
    lang,
    showToast,
  ]);

  // 5-Step skippable 1-to-1 workflow navigation
  const handleSelectWorkflowStep = useCallback(
    (step: WorkflowStageId) => {
      setWorkflowStep(step);
      setSkippedSteps((prev) => {
        if (!prev.has(step)) return prev;
        const next = new Set(prev);
        next.delete(step);
        return next;
      });
      setView('workbench');
      if (step === 'measure') {
        if (toolMode === 'pan' || toolMode === 'calibrate_line') {
          setToolMode('smart_gt');
        }
      } else if (step === 'segment') {
        if (uiPrefs.wheelMode === 'threshold') setWheelThresholdMode(true);
      }
    },
    [toolMode, uiPrefs.wheelMode]
  );

  const handleSkipWorkflowStep = useCallback(() => {
    const nextStep = nextWorkflowStep(workflowStep);
    if (workflowStep !== 'import') {
      setSkippedSteps((prev) => {
        const next = new Set(prev);
        next.add(workflowStep);
        return next;
      });
    }
    if (nextStep) {
      handleSelectWorkflowStep(nextStep);
      showToast(lang === 'zh' ? '已跳过当前步骤' : 'Skipped current step');
    } else {
      showToast(lang === 'zh' ? '已跳过报告步骤' : 'Skipped report step');
    }
  }, [workflowStep, handleSelectWorkflowStep, lang, showToast]);

  const activeTrainingRois = trainingRoisBySpecimen[activeSpecimen.id] ?? [];

  const handleAddTrainingRoi = useCallback(
    (rect: RoiRect) => {
      const existingRois = trainingRoisBySpecimen[activeSpecimen.id] ?? [];
      const nextIdx = existingRois.length + 1;
      const newBox: TrainingRoiBox = {
        id: `troi_${Date.now()}_${nextIdx}`,
        label: `ROI #${nextIdx}`,
        rect,
      };
      setTrainingRoisBySpecimen((prev) => ({
        ...prev,
        [activeSpecimen.id]: [...(prev[activeSpecimen.id] ?? []), newBox],
      }));
      setActiveTrainingRoiId(newBox.id);

      // Human-in-the-loop delta editing: auto-import existing segmentation contours inside this ROI
      const existingShapes = runResult?.shapes ?? [];
      let importedCount = 0;
      if (existingShapes.length > 0) {
        const curStrokes = strokesBySpecimen[activeSpecimen.id] ?? [];
        const imported = importExistingShapesIntoRoiStrokes(newBox, existingShapes, curStrokes);
        importedCount = imported.length;
        if (imported.length > 0) {
          setStrokesBySpecimen((prev) => ({
            ...prev,
            [activeSpecimen.id]: [...(prev[activeSpecimen.id] ?? []), ...imported],
          }));
        }
      }

      setToolMode(importedCount > 0 ? 'erase_stroke' : 'smart_gt');
      showToast(
        importedCount > 0
          ? lang === 'zh'
            ? `已添加 ${newBox.label} 并导入 ${importedCount} 个现有轮廓：可点击删除误检，或切换 SAM/画笔补边界`
            : `Added ${newBox.label} with ${importedCount} imported contours — delete false positives or add via SAM/Brush`
          : lang === 'zh'
            ? `已添加 ${newBox.label}，请用 SAM 或画笔（闭合自动填充）标出区域内颗粒`
            : `Added ${newBox.label} — segment particles inside with SAM or Brush (auto-fill loop)`
      );
    },
    [activeSpecimen.id, trainingRoisBySpecimen, runResult, strokesBySpecimen, lang, showToast]
  );

  const handleReimportRoiContours = useCallback(() => {
    const rois = trainingRoisBySpecimen[activeSpecimen.id] ?? [];
    const shapes = runResult?.shapes ?? [];
    if (rois.length === 0 || shapes.length === 0) return;
    let totalAdded = 0;
    setStrokesBySpecimen((prev) => {
      let merged = [...(prev[activeSpecimen.id] ?? [])];
      for (const box of rois) {
        const imported = importExistingShapesIntoRoiStrokes(box, shapes, merged);
        totalAdded += imported.length;
        if (imported.length > 0) merged = [...merged, ...imported];
      }
      return { ...prev, [activeSpecimen.id]: merged };
    });
    showToast(
      lang === 'zh'
        ? `已从当前分割结果同步 ${totalAdded} 个颗粒轮廓至 ROI`
        : `Imported ${totalAdded} segmentation contours into ROIs`
    );
  }, [activeSpecimen.id, trainingRoisBySpecimen, runResult, lang, showToast]);

  const handleRemoveTrainingRoi = useCallback(
    (roiId: string) => {
      setTrainingRoisBySpecimen((prev) => ({
        ...prev,
        [activeSpecimen.id]: (prev[activeSpecimen.id] ?? []).filter((r) => r.id !== roiId),
      }));
      setStrokesBySpecimen((prev) => ({
        ...prev,
        [activeSpecimen.id]: (prev[activeSpecimen.id] ?? []).filter((s) => s.roiId !== roiId),
      }));
      setActiveTrainingRoiId((cur) => (cur === roiId ? null : cur));
    },
    [activeSpecimen.id]
  );

  const handleClearTrainingRois = useCallback(() => {
    setTrainingRoisBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }));
    setActiveTrainingRoiId(null);
  }, [activeSpecimen.id]);

  const handleToggleQuickPrep = useCallback(
    (op: string) => {
      const normalizedOp = op === 'sem.flatten_bg' ? 'sem.background' : op;
      const existing = activeRecipe.steps.find(
        (s) => s.op === normalizedOp || s.op === op
      );
      let nextSteps = activeRecipe.steps;
      let enabledNow = false;
      if (existing) {
        enabledNow = !existing.enabled;
        nextSteps = activeRecipe.steps.map((s) =>
          s.id === existing.id ? { ...s, enabled: enabledNow } : s
        );
      } else {
        const spec = OPERATOR_CATALOG.find((o) => o.op === normalizedOp);
        if (!spec) return;
        const defaults: Record<string, number | boolean | string> = {};
        for (const p of spec.params) defaults[p.key] = p.defaultValue;
        const newStep = {
          id: `prep_${normalizedOp.replace(/[^a-z0-9]/gi, '_')}_${Date.now()}`,
          op: spec.op,
          enabled: true,
          params: defaults,
        };
        enabledNow = true;
        const firstSegIdx = activeRecipe.steps.findIndex((s) => {
          const cat = OPERATOR_CATALOG.find((o) => o.op === s.op)?.category;
          return cat === 'segment' || cat === 'model' || cat === 'metrology';
        });
        if (firstSegIdx >= 0) {
          nextSteps = [
            ...activeRecipe.steps.slice(0, firstSegIdx),
            newStep,
            ...activeRecipe.steps.slice(firstSegIdx),
          ];
        } else {
          nextSteps = [newStep, ...activeRecipe.steps];
        }
      }
      const nextRec: UnifiedRecipe = { ...activeRecipe, steps: nextSteps };
      setActiveRecipe(nextRec);
      setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: nextRec }));
      if (segmentationActivatedRef.current[activeSpecimen.id]) {
        runWorkflow(activeSpecimen, nextRec, corrections, localModels, undefined, true);
      } else {
        runPreprocessPreview(activeSpecimen, nextRec);
      }
      const opSpec = OPERATOR_CATALOG.find((o) => o.op === normalizedOp);
      flashHud(
        `${lang === 'zh' ? opSpec?.labelZh ?? normalizedOp : opSpec?.labelEn ?? normalizedOp}: ${
          enabledNow ? (lang === 'zh' ? '开启' : 'ON') : lang === 'zh' ? '关闭' : 'OFF'
        }`
      );
    },
    [activeRecipe, activeSpecimen, corrections, localModels, runWorkflow, runPreprocessPreview, flashHud, lang]
  );

  const handleToggleSelectObject = useCallback(
    (id: number, multi: boolean) => {
      if (multi) {
        setSelectedObjectIds((prev) => {
          const exists = prev.includes(id);
          const next = exists ? prev.filter((x) => x !== id) : [...prev, id];
          setSelectedObjectId(next.length > 0 ? next[next.length - 1] : null);
          return next;
        });
      } else {
        setSelectedObjectIds((prev) => {
          if (prev.length === 1 && prev[0] === id) {
            setSelectedObjectId(null);
            return [];
          }
          setSelectedObjectId(id);
          return [id];
        });
      }
      setWorkflowStep('report');
      if (resultsSubTab === 'provenance') setResultsSubTab('review');
    },
    [resultsSubTab]
  );

  // Live mouse wheel threshold / strength tuning (Alt+Wheel or T-mode Wheel)
  const handleThresholdWheel = useCallback(
    (steps: number, fine: boolean) => {
      const priorityKeys = [
        'thresholdOffset',
        'threshold',
        'sensitivity',
        'fusionStrength',
        'contrastGain',
        'strength',
        'minAreaPx',
        'sigma',
      ];
      let targetStep = activeRecipe.steps.find((s) => {
        if (!s.enabled) return false;
        const spec = OPERATOR_CATALOG.find((o) => o.op === s.op);
        return (
          spec &&
          (spec.category === 'segment' || spec.category === 'model') &&
          spec.params.some((p) => p.type === 'number' && priorityKeys.includes(p.key))
        );
      });
      if (!targetStep) {
        targetStep = activeRecipe.steps.find((s) => {
          if (!s.enabled) return false;
          const spec = OPERATOR_CATALOG.find((o) => o.op === s.op);
          return spec && spec.params.some((p) => p.type === 'number');
        });
      }
      if (!targetStep) {
        flashHud(lang === 'zh' ? '当前流程无滚轮可调数值参数' : 'No tunable parameter in active recipe');
        return;
      }
      const spec = OPERATOR_CATALOG.find((o) => o.op === targetStep!.op);
      if (!spec) return;
      const paramSpec =
        priorityKeys
          .map((k) => spec.params.find((p) => p.key === k && p.type === 'number'))
          .find(Boolean) ?? spec.params.find((p) => p.type === 'number');
      if (!paramSpec) return;

      const curVal = Number(targetStep.params[paramSpec.key] ?? paramSpec.defaultValue);
      const baseStep = paramSpec.step ?? 1;
      const factor = WHEEL_SENSITIVITY_FACTOR[uiPrefs.wheelSensitivity] * (fine ? 0.25 : 1);
      const rawNext = curVal + steps * baseStep * factor;
      const minV = paramSpec.min ?? -1000;
      const maxV = paramSpec.max ?? 1000;
      const clamped = Math.max(minV, Math.min(maxV, rawNext));
      const decimals = baseStep < 0.1 ? 3 : baseStep < 1 ? 2 : fine ? 1 : 0;
      const rounded = Number(clamped.toFixed(decimals));

      const nextRec: UnifiedRecipe = {
        ...activeRecipe,
        steps: activeRecipe.steps.map((s) =>
          s.id === targetStep!.id ? { ...s, params: { ...s.params, [paramSpec.key]: rounded } } : s
        ),
      };
      setActiveRecipe(nextRec);
      setRecipesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: nextRec }));
      flashHud(
        `${lang === 'zh' ? paramSpec.labelZh : paramSpec.labelEn}: ${rounded}${
          fine ? ' (微调)' : ''
        }`
      );

      if (uiPrefs.livePreviewEnabled) {
        if (wheelDebounceRef.current !== null) window.clearTimeout(wheelDebounceRef.current);
        const delay = Math.max(0, uiPrefs.liveDebounceMs);
        if (delay === 0) {
          runWorkflow(activeSpecimen, nextRec, corrections, localModels, undefined, true);
        } else {
          wheelDebounceRef.current = window.setTimeout(() => {
            runWorkflow(activeSpecimen, nextRec, corrections, localModels, undefined, true);
            wheelDebounceRef.current = null;
          }, delay);
        }
      }
    },
    [
      activeRecipe,
      activeSpecimen,
      corrections,
      localModels,
      uiPrefs.wheelSensitivity,
      uiPrefs.livePreviewEnabled,
      uiPrefs.liveDebounceMs,
      runWorkflow,
      flashHud,
      lang,
    ]
  );

  const handleOpacityWheel = useCallback(
    (steps: number) => {
      setShowOverlay(true);
      setOverlayOpacity((prev) => {
        const next = Math.max(0.1, Math.min(1, Number((prev + steps * 0.05).toFixed(2))));
        flashHud(
          lang === 'zh'
            ? `叠加层透明度: ${Math.round(next * 100)}%`
            : `Overlay Opacity: ${Math.round(next * 100)}%`
        );
        return next;
      });
    },
    [flashHud, lang]
  );

  const handleSaveUiPrefs = useCallback(
    (next: UiPreferences) => {
      setUiPrefs(next);
      saveUiPreferences(next);
      setOverlayStyleMode(next.overlayStyle);
      setOverlayOpacity(next.overlayOpacity);
      setWheelThresholdMode(next.wheelMode === 'threshold');
      setPrefsOpen(false);
      showToast(lang === 'zh' ? '偏好设置与快捷键已保存' : 'Preferences & shortcuts saved');
    },
    [lang, showToast]
  );

  // Global keyboard shortcuts & Hold-\ raw original peek
  useEffect(() => {
    const resolved = resolveShortcuts(uiPrefs);
    const isEditable = (target: EventTarget | null): boolean => {
      if (!(target instanceof HTMLElement)) return false;
      const tag = target.tagName;
      return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === '\\' && !isEditable(e.target) && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (!peekOriginal) {
          setPeekOriginal(true);
          flashHud(lang === 'zh' ? '透视原图（松开 \\ 恢复）' : 'Peeking Raw Original');
        }
        return;
      }

      // Ctrl+K / Cmd+K toggles the collapsible floating AI command palette
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setAiCommandOpen((v) => !v);
        return;
      }

      if (e.key === 'Escape') {
        if (aiCommandOpen) {
          setAiCommandOpen(false);
          return;
        }
        if (prefsOpen) {
          setPrefsOpen(false);
          return;
        }
        if (shortcutsOpen) {
          setShortcutsOpen(false);
          return;
        }
        if (toolMode !== 'pan') {
          setToolMode('pan');
          flashHud(lang === 'zh' ? '已退出勾画模式 (Esc)' : 'Exited drawing mode (Esc)');
          return;
        }
        if (selectedObjectIds.length > 0 || selectedObjectId !== null) {
          setSelectedObjectIds([]);
          setSelectedObjectId(null);
          flashHud(lang === 'zh' ? '已取消高亮选中' : 'Cleared spotlight selection');
        }
        return;
      }

      if (isEditable(e.target)) {
        // Still allow Ctrl+, and F1 inside inputs
        if (matchesShortcutEvent(e, resolved.open_preferences)) {
          e.preventDefault();
          setPrefsOpen(true);
        } else if (matchesShortcutEvent(e, resolved.show_shortcuts)) {
          e.preventDefault();
          setShortcutsOpen((v) => !v);
        }
        return;
      }

      if (
        (e.key === 'Delete' || e.key === 'Backspace') &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        !e.shiftKey &&
        (selectedObjectIds.length > 0 || selectedObjectId !== null)
      ) {
        e.preventDefault();
        handleDeleteSelectedObjects();
        return;
      }

      const actions: Array<[string, () => void]> = [
        ['open_preferences', () => setPrefsOpen(true)],
        ['show_shortcuts', () => setShortcutsOpen((v) => !v)],
        ['clear_all', handleClearAllResultsWithUndo],
        ['clear_measurements', handleClearMeasurementsWithUndo],
        ['clear_analyses', handleClearAnalysesWithUndo],
        ['undo', handleUndoLastAction],
        ['step_import', () => handleSelectWorkflowStep('import')],
        ['step_preprocess', () => handleSelectWorkflowStep('preprocess')],
        ['step_measure', () => handleSelectWorkflowStep('measure')],
        ['step_segment', () => handleSelectWorkflowStep('segment')],
        ['step_report', () => handleSelectWorkflowStep('report')],
        ['skip_step', handleSkipWorkflowStep],
        [
          'prev_step',
          () => {
            const p = prevWorkflowStep(workflowStep);
            if (p) handleSelectWorkflowStep(p);
          },
        ],
        [
          'next_step',
          () => {
            const n = nextWorkflowStep(workflowStep);
            if (n) handleSelectWorkflowStep(n);
          },
        ],
        [
          'toggle_overlay',
          () =>
            setShowOverlay((v) => {
              const next = !v;
              flashHud(next ? (lang === 'zh' ? '叠加层已显示' : 'Overlays Visible') : lang === 'zh' ? '叠加层已隐藏' : 'Overlays Hidden');
              return next;
            }),
        ],
        [
          'toggle_split',
          () =>
            setSplitCompareOn((v) => {
              const next = !v;
              flashHud(next ? (lang === 'zh' ? '左右对比卷帘开启' : 'Split Compare ON') : lang === 'zh' ? '左右对比卷帘关闭' : 'Split Compare OFF');
              return next;
            }),
        ],
        [
          'cycle_style',
          () => {
            const order: OverlayStyleMode[] = ['outline', 'fill', 'pseudocolor'];
            const labels: Record<OverlayStyleMode, string> =
              lang === 'zh'
                ? { outline: '轮廓线模式', fill: '半透明填充模式', pseudocolor: '实例伪彩模式' }
                : { outline: 'Outline Mode', fill: 'Translucent Fill', pseudocolor: 'Instance Pseudocolor' };
            setOverlayStyleMode((cur) => {
              const next = order[(order.indexOf(cur) + 1) % order.length];
              flashHud(labels[next]);
              return next;
            });
          },
        ],
        [
          'toggle_wheel_mode',
          () =>
            setWheelThresholdMode((v) => {
              const next = !v;
              flashHud(
                next
                  ? lang === 'zh'
                    ? '单手滚轮调阈值模式：开启'
                    : 'Wheel-Threshold Mode: ON'
                  : lang === 'zh'
                  ? '滚轮恢复默认缩放'
                  : 'Wheel Mode: Zoom'
              );
              return next;
            }),
        ],
      ];

      for (const [id, fn] of actions) {
        const binding = resolved[id];
        if (binding && matchesShortcutEvent(e, binding)) {
          e.preventDefault();
          fn();
          return;
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === '\\') setPeekOriginal(false);
    };
    const onBlur = () => setPeekOriginal(false);

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, [
    uiPrefs,
    peekOriginal,
    aiCommandOpen,
    prefsOpen,
    shortcutsOpen,
    toolMode,
    selectedObjectIds,
    selectedObjectId,
    workflowStep,
    lang,
    flashHud,
    handleDeleteSelectedObjects,
    handleClearAllResultsWithUndo,
    handleClearMeasurementsWithUndo,
    handleClearAnalysesWithUndo,
    handleUndoLastAction,
    handleSelectWorkflowStep,
    handleSkipWorkflowStep,
  ]);

  const handleDismissLowConfSegment = (segId: string) => {
    setDismissedLowConfBySpecimen((prev) => {
      const cur = prev[activeSpecimen.id] ?? [];
      if (cur.includes(segId)) return prev;
      return { ...prev, [activeSpecimen.id]: [...cur, segId] };
    });
    setActiveCorrectionSegId((cur) => (cur === segId ? null : cur));
  };

  const handleTriggerLowConfCorrection = (seg: LowConfidenceSegment | null) => {
    if (!seg) {
      setActiveCorrectionSegId(null);
      return;
    }
    setActiveCorrectionSegId(seg.id);
    if (seg.objectId !== undefined) {
      setSelectedObjectId(seg.objectId);
    }
    setWorkflowStep('report');
    setResultsSubTab('review');
  };

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-slate-50 dark:bg-[#0B0E17] text-slate-900 dark:text-slate-100">
      {/* Hidden shared file input triggered from Import */}
      <input
        ref={uploadInputRef}
        type="file"
        accept={ACCEPTED_MICROSCOPY_EXTENSIONS}
        onChange={handleUploadSpecimen}
        className="hidden"
      />

      {/* Row 1: Strict 3-Zone Top Bar (Brand · 5 Primary Views · Compact System Utilities + Export) */}
      <TopBar
        lang={lang}
        view={view}
        onChangeView={setView}
        hasResult={Boolean(runResult)}
        onExportExcel={() => runResult && exportSingleExcel(activeSpecimen, runResult)}
        onExportCsv={() => runResult && exportObjectsCsv(activeSpecimen, runResult)}
        onExportSvg={() => runResult && exportAnnotatedSvg(activeSpecimen, runResult)}
        onExportHtml={() =>
          runResult && exportHtmlReport(activeSpecimen, runResult, canvasSnapshotRef.current())
        }
        onExportVexflow={() => runResult && exportVexflow(runResult)}
        onExportReproducePy={() => runResult && exportReproducePy(activeSpecimen, runResult)}
        rightUtilities={
          <div className="relative flex items-center gap-1 shrink-0">
            <button
              ref={engineTriggerRef}
              type="button"
              onClick={() => setEnginePopoverOpen((v) => !v)}
              title={lang === 'zh' ? '切换计算引擎与本地合规策略' : 'Execution engine & compliance policy'}
              className="h-7 px-2 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800/90 hover:border-blue-500 dark:hover:border-cyan-400 text-[11px] font-mono font-medium text-slate-800 dark:text-slate-200 flex items-center gap-1 whitespace-nowrap cursor-pointer transition-colors"
            >
              <Server className="w-3 h-3 text-blue-600 dark:text-cyan-400 shrink-0" />
              <span className="hidden lg:inline">
                {engineMode === 'python' ? t('engine_python', lang) : t('engine_web', lang)}
              </span>
            </button>

            <button
              type="button"
              onClick={() => setLang((l) => (l === 'zh' ? 'en' : 'zh'))}
              className="h-7 px-2 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800/90 hover:border-blue-500 dark:hover:border-cyan-400 text-[11px] font-mono font-medium text-slate-800 dark:text-slate-200 flex items-center gap-1 whitespace-nowrap cursor-pointer transition-colors"
              title={lang === 'zh' ? '切换语言 (Switch Language)' : 'Switch Language'}
            >
              <Globe className="w-3 h-3 shrink-0" />
              <span>{lang === 'zh' ? 'EN' : '中文'}</span>
            </button>

            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              className="h-7 w-7 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800/90 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-700 dark:text-slate-200 flex items-center justify-center shrink-0 cursor-pointer transition-colors"
              title={
                darkMode
                  ? lang === 'zh'
                    ? '切换到亮色界面'
                    : 'Switch to Light Mode'
                  : lang === 'zh'
                  ? '切换到暗色界面'
                  : 'Switch to Dark Mode'
              }
            >
              {darkMode ? (
                <Sun className="w-3.5 h-3.5 text-amber-400" />
              ) : (
                <Moon className="w-3.5 h-3.5 text-blue-600" />
              )}
            </button>

            <button
              type="button"
              onClick={() => setPrefsOpen(true)}
              title={lang === 'zh' ? '交互偏好与快捷键设置 (Ctrl+,)' : 'Preferences & Shortcuts (Ctrl+,)'}
              className="h-7 w-7 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800/90 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-700 dark:text-slate-200 flex items-center justify-center shrink-0 cursor-pointer transition-colors"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={() => setShortcutsOpen(true)}
              title={lang === 'zh' ? '快捷键速查表 (F1)' : 'Shortcut Cheat Sheet (F1)'}
              className="h-7 px-1.5 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800/90 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-600 dark:text-slate-300 text-[10.5px] font-mono flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
            >
              <Keyboard className="w-3.5 h-3.5" />
              <span className="hidden xl:inline">F1</span>
            </button>

            {/* Engine & Offline Policy Popover */}
            {enginePopoverOpen && (
              <div
                ref={enginePopoverRef}
                className="absolute right-0 top-9 w-80 p-3.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-[#111827] shadow-xl space-y-3 z-50 text-[12px]"
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-900 dark:text-slate-100">
                    {lang === 'zh' ? '执行引擎与合规策略' : 'Engine & Compliance Policy'}
                  </span>
                  <button
                    type="button"
                    onClick={() => setEnginePopoverOpen(false)}
                    className="text-slate-400 hover:text-slate-200 cursor-pointer"
                  >
                    ✕
                  </button>
                </div>

                <div className="space-y-1.5">
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="radio"
                      name="engineMode"
                      checked={engineMode === 'web'}
                      onChange={() => setEngineMode('web')}
                      className="accent-cyan-500"
                    />
                    <span>{t('engine_web', lang)} (TypeScript / Canvas2D)</span>
                  </label>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="radio"
                      name="engineMode"
                      checked={engineMode === 'python'}
                      onChange={() => setEngineMode('python')}
                      className="accent-cyan-500"
                    />
                    <span>{t('engine_python', lang)} (`vexel serve`)</span>
                  </label>
                </div>

                <div className="space-y-1.5 pt-1 border-t border-slate-200 dark:border-slate-800">
                  <div className="text-[11px] text-slate-500">
                    {lang === 'zh' ? '本地 Python 引擎地址 (uv run vexel serve)' : 'Local Python Engine URL'}
                  </div>
                  <div className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={pythonUrl}
                      onChange={(e) => setPythonUrl(e.target.value)}
                      className="flex-1 h-7 px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 font-mono text-[11px]"
                    />
                    <button
                      type="button"
                      onClick={checkPythonBridge}
                      className="h-7 px-2.5 rounded bg-blue-600 dark:bg-cyan-500 text-white dark:text-slate-950 text-[11px] font-medium cursor-pointer"
                    >
                      {pythonCheckState.status === 'checking'
                        ? '...'
                        : lang === 'zh'
                        ? '测试连接'
                        : 'Test'}
                    </button>
                  </div>
                  {pythonCheckState.status === 'ok' && (
                    <div className="text-[11px] text-emerald-500 flex items-center gap-1">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      <span>{pythonCheckState.message}</span>
                    </div>
                  )}
                  {pythonCheckState.status === 'error' && (
                    <div className="text-[11px] text-amber-500 flex items-center gap-1">
                      <XCircle className="w-3.5 h-3.5 shrink-0" />
                      <span className="truncate">{pythonCheckState.message}</span>
                    </div>
                  )}
                </div>

                <label className="pt-2 border-t border-slate-200 dark:border-slate-800 flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={offlinePolicy}
                    onChange={(e) => setOfflinePolicy(e.target.checked)}
                    className="accent-cyan-500"
                  />
                  <span className="text-[11.5px] text-slate-600 dark:text-slate-300">
                    {t('engine_offline', lang)} ({lang === 'zh' ? '禁止任何云端 AI 请求' : 'Block external AI calls'})
                  </span>
                </label>
              </div>
            )}
          </div>
        }
      />

      {/* Row 2 (Workbench only): Single-row QuPath Workflow Ribbon */}
      {view === 'workbench' && (
        <WorkflowStepperBar
          lang={lang}
          specimen={activeSpecimen}
          specimens={specimens}
          onSwitchSpecimen={handleSwitchSpecimen}
          onTriggerUpload={() => uploadInputRef.current?.click()}
          activeStep={workflowStep}
          skippedSteps={skippedSteps}
          doneSteps={doneWorkflowSteps}
          onSelectStep={handleSelectWorkflowStep}
          onSkipStep={handleSkipWorkflowStep}
          hasCompareableStages={Boolean(runResult && runResult.stepPreviews.length > 0)}
          compareStagesOn={compareStagesOn}
          onToggleCompareStages={() => setCompareStagesOn((v) => !v)}
          splitCompareOn={splitCompareOn}
          onToggleSplitCompare={() => setSplitCompareOn((v) => !v)}
          hasAnyOverlay={hasAnyOverlay}
          onClearAllResults={handleClearAllResultsWithUndo}
          onOpenAiCommand={() => setAiCommandOpen(true)}
        />
      )}

      {/* Scheme A: Zero-Resting-Height Ctrl+K Collapsible AI Command Palette */}
      <AgentCommandBar
        open={aiCommandOpen}
        onClose={() => setAiCommandOpen(false)}
        lang={lang}
        offlinePolicy={offlinePolicy}
        aiLoading={aiLoading}
        plan={planProposal}
        providers={providers}
        providerConfig={providerConfig}
        onChangeProviderConfig={setProviderConfig}
        onSubmitGoal={async (goal, sendImage) => {
          setView('workbench');
          await handleAiGoal(goal, sendImage);
          setWorkflowStep('segment');
        }}
      />

      {/* Main Workspace Area */}
      <main className="flex-1 min-h-0 flex overflow-hidden">
        {view === 'workbench' && (
          <>
            <ScientificCanvas
              specimen={activeSpecimen}
              result={runResult}
              lang={lang}
              darkMode={darkMode}
              activeRecipe={activeRecipe}
              importInspecting={importInspecting}
              pendingCropDraft={
                pendingCropDraftBySpecimen[activeSpecimen.id] ?? {
                  cropPx: activeSpecimen.importReport?.proposedCropBarPx ?? 0,
                  barPosition:
                    activeSpecimen.importReport?.barPosition &&
                    activeSpecimen.importReport.barPosition !== 'none'
                      ? activeSpecimen.importReport.barPosition
                      : 'bottom',
                }
              }
              manualCalLine={manualCalLineBySpecimen[activeSpecimen.id] ?? null}
              onSetManualCalLine={(line) => {
                setManualCalLineBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: line }));
                if (line) {
                  setWorkflowStep('preprocess');
                  showToast(
                    lang === 'zh'
                      ? `已描测比例尺线段：${line.lengthPx} px，请在右侧输入物理长度并应用`
                      : `Traced scale bar: ${line.lengthPx} px — enter physical length on the right`
                  );
                }
              }}
              onConfirmInfoBarCrop={handleConfirmInfoBarCrop}
              onConfirmCalibration={handleConfirmCalibration}
              onRunActiveWorkflow={() => handleRunActiveWorkflow()}
              selectedStepId={selectedStepId}
              selectedObjectId={selectedObjectId}
              onSelectObject={(id) => {
                setSelectedObjectId(id);
                if (id !== null) {
                  setWorkflowStep('report');
                  if (resultsSubTab === 'provenance') setResultsSubTab('review');
                }
              }}
              toolMode={toolMode}
              onChangeToolMode={setToolMode}
              roi={roiBySpecimen[activeSpecimen.id] ?? null}
              onChangeRoi={handleChangeRoi}
              trainingRois={activeTrainingRois}
              activeTrainingRoiId={activeTrainingRoiId}
              onAddTrainingRoi={handleAddTrainingRoi}
              showLowConfHighlight={showLowConfHighlight}
              onToggleLowConfHighlight={() => setShowLowConfHighlight((v) => !v)}
              lowConfThreshold={lowConfThreshold}
              occludedDisplayMode={occludedDisplayMode}
              onChangeOccludedDisplayMode={setOccludedDisplayMode}
              dismissedLowConfIds={activeDismissedLowConfIds}
              onDismissLowConfSegment={handleDismissLowConfSegment}
              activeCorrectionSegId={activeCorrectionSegId}
              onTriggerLowConfCorrection={handleTriggerLowConfCorrection}
              onAddCorrection={handleAddCorrection}
              onApplyRefinedBoundary={handleApplyRefinedBoundary}
              strokes={activeStrokes}
              onAddStroke={(st) =>
                setStrokesBySpecimen((prev) => ({
                  ...prev,
                  [activeSpecimen.id]: [...(prev[activeSpecimen.id] ?? []), st],
                }))
              }
              onDeleteStroke={handleDeleteStroke}
              onClearStrokes={() =>
                setStrokesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }))
              }
              brushClassId={brushClassId}
              onChangeBrushClassId={setBrushClassId}
              brushRadius={brushRadius}
              onChangeBrushRadius={setBrushRadius}
              prompts={activePrompts}
              onAddPrompt={(pt) =>
                setPromptsBySpecimen((prev) => ({
                  ...prev,
                  [activeSpecimen.id]: [...(prev[activeSpecimen.id] ?? []), pt],
                }))
              }
              onDeletePrompt={handleDeletePrompt}
              onClearPrompts={() =>
                setPromptsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }))
              }
              measurements={activeMeasurements}
              onAddMeasurement={(m) =>
                setMeasurementsBySpecimen((prev) => ({
                  ...prev,
                  [activeSpecimen.id]: [...(prev[activeSpecimen.id] ?? []), m],
                }))
              }
              onDeleteMeasurement={handleDeleteMeasurement}
              onClearMeasurements={handleClearMeasurementsWithUndo}
              onRegisterSnapshot={(fn) => {
                canvasSnapshotRef.current = fn;
              }}
              selectedObjectIds={selectedObjectIds}
              onToggleSelectObject={handleToggleSelectObject}
              overlayStyleMode={overlayStyleMode}
              classificationEnabled={classificationEnabled}
              wheelThresholdMode={wheelThresholdMode}
              onToggleWheelThresholdMode={() => setWheelThresholdMode((v) => !v)}
              onThresholdWheel={handleThresholdWheel}
              onOpacityWheel={handleOpacityWheel}
              splitCompareOn={splitCompareOn}
              peekOriginal={peekOriginal}
              externalShowOverlay={
                showOverlay &&
                workflowStep !== 'import' &&
                workflowStep !== 'measure' &&
                (workflowStep !== 'preprocess' ||
                  Boolean(segmentationActivatedBySpecimen[activeSpecimen.id]))
              }
              externalOverlayOpacity={overlayOpacity}
              hudMessage={hudMessage}
              compareStagesOn={compareStagesOn}
              onToggleCompareStages={() => setCompareStagesOn((v) => !v)}
              compareLeftStageId={compareLeftStageId}
              compareRightStageId={compareRightStageId}
              onChangeCompareLeftStageId={setCompareLeftStageId}
              onChangeCompareRightStageId={setCompareRightStageId}
            />

            <InspectorPanel
              activeStep={workflowStep}
              onSelectWorkflowStep={handleSelectWorkflowStep}
              expertMode={expertMode}
              onToggleExpertMode={() => setExpertMode((v) => !v)}
              specimen={activeSpecimen}
              specimens={specimens}
              onSwitchSpecimen={handleSwitchSpecimen}
              onTriggerUpload={() => uploadInputRef.current?.click()}
              onDropFile={(file) => {
                void processUploadedFile(file);
              }}
              autoRunOnImport={autoRunOnImport}
              onToggleAutoRunOnImport={() => setAutoRunOnImport((v) => !v)}
              pendingCropDraft={
                pendingCropDraftBySpecimen[activeSpecimen.id] ?? {
                  cropPx: activeSpecimen.importReport?.proposedCropBarPx ?? 0,
                  barPosition:
                    activeSpecimen.importReport?.barPosition &&
                    activeSpecimen.importReport.barPosition !== 'none'
                      ? activeSpecimen.importReport.barPosition
                      : 'bottom',
                }
              }
              manualCalLine={manualCalLineBySpecimen[activeSpecimen.id] ?? null}
              onClearManualCalLine={() =>
                setManualCalLineBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: null }))
              }
              onUpdatePendingCropDraft={handleUpdatePendingCropDraft}
              onConfirmInfoBarCrop={handleConfirmInfoBarCrop}
              onRevertInfoBarCrop={handleRevertInfoBarCrop}
              savedWorkflows={savedWorkflows}
              onSelectWorkflow={(wfId, runNow) => handleSelectWorkflow(wfId, { runNow })}
              onSaveCustomWorkflow={(name) => handleSaveCustomWorkflow(name)}
              onRunActiveWorkflow={() => handleRunActiveWorkflow()}
              recipe={activeRecipe}
              plan={planProposal}
              result={runResult}
              lang={lang}
              resultsSubTab={resultsSubTab}
              onChangeResultsSubTab={setResultsSubTab}
              selectedStepId={selectedStepId}
              onSelectStepId={setSelectedStepId}
              selectedObjectId={selectedObjectId}
              onSelectObject={setSelectedObjectId}
              onConfirmCalibration={handleConfirmCalibration}
              onUpdateCalibration={updateActiveCalibration}
              onCustomizeWorkflow={() => setView('workflow')}
              onTogglePreprocessOp={handleToggleQuickPrep}
              onUpdateStepParam={handleUpdateStepParam}
              onResetStepParams={handleResetStepParams}
              onToggleStepEnabled={handleToggleStepEnabled}
              onChangeModelRef={handleChangeModelRef}
              models={models}
              activeModelRef={
                activeRecipe.steps.find((s) => s.op === 'model.segment' && s.enabled)?.modelRef
              }
              onBindModel={handleBindModelFromHub}
              onUnbindModel={handleUnbindModel}
              onRefineRecipeWithTrainedModel={handleRefineRecipeWithTrainedModel}
              onRefineRecipeWithOnnxModel={handleRefineRecipeWithOnnxModel}
              pythonBridge={{
                baseUrl: pythonUrl,
                engineMode,
                connected: pythonCheckState.status === 'ok',
              }}
              toolMode={toolMode}
              onChangeToolMode={setToolMode}
              roi={roiBySpecimen[activeSpecimen.id] ?? null}
              onChangeRoi={handleChangeRoi}
              trainingRois={activeTrainingRois}
              activeTrainingRoiId={activeTrainingRoiId}
              onSelectTrainingRoi={setActiveTrainingRoiId}
              onRemoveTrainingRoi={handleRemoveTrainingRoi}
              onClearTrainingRois={handleClearTrainingRois}
              onReimportRoiContours={handleReimportRoiContours}
              brushClassId={brushClassId}
              onChangeBrushClassId={setBrushClassId}
              brushRadius={brushRadius}
              onChangeBrushRadius={setBrushRadius}
              corrections={corrections}
              onAddCorrection={handleAddCorrection}
              onClearCorrections={handleClearCorrections}
              onApplySuggestedFix={handleApplySuggestedFix}
              measurements={activeMeasurements}
              onDeleteMeasurement={handleDeleteMeasurement}
              onClearMeasurements={handleClearMeasurementsWithUndo}
              strokes={activeStrokes}
              onClearStrokes={() =>
                setStrokesBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }))
              }
              prompts={activePrompts}
              onClearPrompts={() =>
                setPromptsBySpecimen((prev) => ({ ...prev, [activeSpecimen.id]: [] }))
              }
              runHistory={runHistoryBySpecimen[activeSpecimen.id] ?? []}
              onGenerateComparisonBaseline={handleGenerateComparisonBaseline}
              onExportVexflow={() => runResult && exportVexflow(runResult)}
              onExportReproducePy={() => runResult && exportReproducePy(activeSpecimen, runResult)}
              onOpen3DStudio={() => setView('studio3d')}
              volumeAnalysis={sharedVolumeAnalysis}
              onCompareWorkflowStages={(leftId, rightId) => {
                setCompareLeftStageId(leftId);
                setCompareRightStageId(rightId);
                setCompareStagesOn(true);
              }}
              classificationEnabled={classificationEnabled}
              onToggleClassification={() => setClassificationEnabled((v) => !v)}
              onToggleAutoAdaptParams={handleToggleAutoAdaptParams}
            />
          </>
        )}

        {view === 'workflow' && (
          <WorkflowStudio
            lang={lang}
            recipe={activeRecipe}
            models={models}
            savedWorkflows={savedWorkflows}
            onChangeRecipe={(next) => applyRecipeChange(next, true)}
            onSaveCustomWorkflow={handleSaveCustomWorkflow}
            onDeleteCustomWorkflow={handleDeleteCustomWorkflow}
            onApplyAndRun={(next) => {
              setActiveRecipe(next);
              runWorkflow(activeSpecimen, next, corrections, localModels);
              setSelectedStepId(null);
              setView('workbench');
              showToast(lang === 'zh' ? '自定义工作流已执行完成' : 'Custom workflow executed');
            }}
            onExportVexflow={() => runResult && exportVexflow(runResult)}
            onAiEditWorkflow={(goal) => handleAiGoal(goal, false)}
            aiLoading={aiLoading}
          />
        )}

        {view === 'models' && (
          <ModelHub
            lang={lang}
            specimen={activeSpecimen}
            result={runResult}
            roi={roiBySpecimen[activeSpecimen.id] ?? null}
            onChangeRoi={handleChangeRoi}
            models={models}
            localModels={localModels}
            onnxModels={onnxModels}
            activeModelRef={activeModelRef}
            strokes={activeStrokes}
            corrections={corrections}
            onBindModel={handleBindModelFromHub}
            onPublishLocalModel={handlePublishLocalModel}
            onImportOnnxModel={handleImportOnnxModel}
            onImportOnnxBinary={handleImportOnnxBinary}
            onImportLocalModelJson={handleImportLocalModelJson}
            onDeletePersistedModel={handleDeletePersistedModel}
            onGoSmartGtOnCanvas={() => {
              setToolMode('smart_gt');
              setView('workbench');
            }}
            onGoBrushOnCanvas={() => {
              setToolMode('brush');
              setView('workbench');
            }}
            onGoRoiOnCanvas={() => {
              setToolMode('roi');
              setView('workbench');
            }}
          />
        )}

        {view === 'studio3d' && (
          <Studio3DView
            lang={lang}
            specimen={activeSpecimen}
            runResult={runResult}
            roi={roiBySpecimen[activeSpecimen.id] ?? null}
            selected2DObjectId={selectedObjectId}
            occludedDisplayMode={occludedDisplayMode}
            onAnalysisChange={setSharedVolumeAnalysis}
            onNotify={showToast}
          />
        )}

        {view === 'batch' && (
          <BatchCenter
            lang={lang}
            darkMode={darkMode}
            rows={batchRows}
            onChangeRows={handleChangeBatchRows}
            onRunBatch={handleRunBatch}
            onPauseBatch={handlePauseBatch}
            onResumeBatch={handleResumeBatch}
            onStopBatch={handleStopBatch}
            onRetryFailedBatch={handleRetryFailedBatch}
            running={batchRunning}
            phase={batchPhase}
            elapsedMs={batchElapsedMs}
            onInspectRowOnCanvas={handleInspectBatchRow}
          />
        )}
      </main>

      {/* Preferences & Shortcut Customization Modal (Ctrl+,) */}
      {prefsOpen && (
        <PreferencesModal
          lang={lang}
          prefs={uiPrefs}
          onSave={handleSaveUiPrefs}
          onClose={() => setPrefsOpen(false)}
        />
      )}

      {/* Keyboard Shortcuts & Canvas Gestures Cheat Sheet (F1) */}
      {shortcutsOpen && (
        <ShortcutSheetModal
          lang={lang}
          prefs={uiPrefs}
          onOpenPreferences={() => {
            setShortcutsOpen(false);
            setPrefsOpen(true);
          }}
          onClose={() => setShortcutsOpen(false)}
        />
      )}

      {/* Non-blocking inline toast (supports clickable Undo button) */}
      {toastState && (
        <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-md border border-slate-700 bg-slate-900/95 text-slate-100 text-[12.5px] shadow-lg flex items-center gap-3">
          <span>{toastState.message}</span>
          {toastState.undoable && (
            <button
              type="button"
              onClick={handleUndoLastAction}
              className="px-2 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/50 text-cyan-200 font-semibold text-[11.5px] cursor-pointer"
            >
              {lang === 'zh' ? '撤销 (Ctrl+Z)' : 'Undo (Ctrl+Z)'}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
