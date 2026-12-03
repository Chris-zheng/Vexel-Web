import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlignJustify,
  BookmarkPlus,
  Brain,
  Brush,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleDot,
  CircuitBoard,
  Cpu,
  Crop,
  Crosshair,
  Droplets,
  Eraser,
  Grid2x2,
  Layers,
  Loader2,
  Microscope,
  PenTool,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Star,
  Target,
  Trash2,
  Wand2,
  Waves,
  Wind,
  Wrench,
  X,
} from 'lucide-react';
import type {
  AnnotationStroke,
  HumanCorrection,
  Lang,
  ModelCard,
  PromptPoint,
  RoiRect,
  RunResult,
  Specimen,
  ToolMode,
  TrainingEpochPoint,
  TrainingRoiBox,
  UnifiedRecipe,
} from '../../types/vexel';
import {
  BUILTIN_RECIPES,
  OPERATOR_CATALOG,
  UNRECOGNIZED_MANUAL_RECIPE,
  UNRECOGNIZED_MANUAL_RECIPE_ID,
} from '../../engine/operators';
import {
  RECIPE_CATEGORIES,
  RECIPE_CATALOG_MAP,
  getRecipeDisplayMeta,
  type RecipeCategoryId,
  type RecipeIconKey,
} from '../../engine/recipeCatalog';
import {
  trainDeepFewShotModelAsync,
  type DeepTrainProgressEvent,
  type TrainedLocalModel,
} from '../../engine/mlRuntime';
import type { PersistedOnnxModel } from '../../engine/modelStore';
import { buildPersistedOnnxModel } from '../../engine/onnxRuntime';
import {
  cancelPythonRoiTrainJob,
  downloadPythonTrainedOnnx,
  fetchPythonDlCapabilities,
  getPythonRoiTrainJob,
  submitPythonRoiTrainJob,
  type PythonDlCapabilities,
  type PythonUnetArch,
} from '../../engine/pythonBridge';
import { buildMultiRoiTrainingBundle } from '../../engine/roiTraining';
import { summarizeObjectClasses } from '../../engine/instanceColors';
import { WorkflowPerformanceDashboard } from '../WorkflowPerformanceDashboard';
import { InfoPopover } from '../InfoPopover';

interface SegmentStepPanelProps {
  specimen: Specimen;
  recipe: UnifiedRecipe;
  savedWorkflows: UnifiedRecipe[];
  result: RunResult | null;
  lang: Lang;
  expertMode: boolean;
  models: ModelCard[];
  activeModelRef?: string;
  toolMode: ToolMode;
  onChangeToolMode: (mode: ToolMode) => void;
  roi: RoiRect | null;
  onChangeRoi: (roi: RoiRect | null) => void;
  trainingRois: TrainingRoiBox[];
  activeTrainingRoiId: string | null;
  onSelectTrainingRoi: (id: string | null) => void;
  onRemoveTrainingRoi: (id: string) => void;
  onClearTrainingRois: () => void;
  onReimportRoiContours: () => void;
  strokes: AnnotationStroke[];
  onClearStrokes: () => void;
  prompts: PromptPoint[];
  onClearPrompts: () => void;
  brushClassId: number;
  onChangeBrushClassId: (cid: number) => void;
  brushRadius: number;
  onChangeBrushRadius: (r: number) => void;
  corrections: HumanCorrection[];
  selectedStepId: string | null;
  onSelectStepId: (stepId: string | null) => void;
  onSelectWorkflow: (workflowId: string, runNow?: boolean) => void;
  onSaveCustomWorkflow: (name: string) => void;
  onRunActiveWorkflow: () => void;
  onCustomizeWorkflow: () => void;
  onToggleStepEnabled: (stepId: string) => void;
  onUpdateStepParam: (stepId: string, key: string, value: number | boolean | string) => void;
  onResetStepParams: (stepId: string) => void;
  onChangeModelRef: (stepId: string, modelRef: string) => void;
  onBindModel: (modelRef: string) => void;
  onUnbindModel: () => void;
  onRefineRecipeWithTrainedModel: (
    trained: TrainedLocalModel,
    saveMode: 'update' | 'save_as_new',
    newRecipeName?: string
  ) => void;
  onRefineRecipeWithOnnxModel?: (
    record: PersistedOnnxModel,
    saveMode: 'update' | 'save_as_new',
    newRecipeName?: string,
    metrics?: { meanIoU?: number; macroF1?: number; durationMs?: number }
  ) => void;
  pythonBridge?: { baseUrl: string; engineMode: 'web' | 'python'; connected: boolean };
  onCompareWorkflowStages?: (leftStageId: string, rightStageId: string) => void;
  classificationEnabled: boolean;
  onToggleClassification: () => void;
  onToggleAutoAdaptParams: () => void;
}

export function SegmentStepPanel({
  specimen,
  recipe,
  savedWorkflows,
  result,
  lang,
  expertMode,
  models,
  activeModelRef,
  toolMode,
  onChangeToolMode,
  roi,
  onChangeRoi,
  trainingRois,
  activeTrainingRoiId,
  onSelectTrainingRoi,
  onRemoveTrainingRoi,
  onClearTrainingRois,
  onReimportRoiContours,
  strokes,
  onClearStrokes,
  prompts,
  onClearPrompts,
  brushClassId,
  onChangeBrushClassId,
  brushRadius,
  onChangeBrushRadius,
  corrections,
  selectedStepId,
  onSelectStepId,
  onSelectWorkflow,
  onSaveCustomWorkflow,
  onRunActiveWorkflow,
  onCustomizeWorkflow,
  onToggleStepEnabled,
  onUpdateStepParam,
  onResetStepParams,
  onChangeModelRef,
  onBindModel,
  onUnbindModel,
  onRefineRecipeWithTrainedModel,
  onRefineRecipeWithOnnxModel,
  pythonBridge,
  onCompareWorkflowStages,
  classificationEnabled,
  onToggleClassification,
  onToggleAutoAdaptParams,
}: SegmentStepPanelProps) {
  const [saveOpen, setSaveOpen] = useState(false);
  const [recipePickerOpen, setRecipePickerOpen] = useState(true);
  const [adaptDetailsOpen, setAdaptDetailsOpen] = useState(false);
  const [recipeCategoryFilter, setRecipeCategoryFilter] = useState<'all' | RecipeCategoryId>('all');
  const [customName, setCustomName] = useState('');
  const [refineOpen, setRefineOpen] = useState(false);
  const [saveTargetMode, setSaveTargetMode] = useState<'update' | 'save_as_new'>('update');
  const [refinedRecipeName, setRefinedRecipeName] = useState('');
  const [epochs, setEpochs] = useState(28);
  const [trainBackend, setTrainBackend] = useState<'web_mlp' | 'python_unet'>(
    pythonBridge?.engineMode === 'python' && pythonBridge.connected ? 'python_unet' : 'web_mlp'
  );
  const [pyArch, setPyArch] = useState<PythonUnetArch>('unet_xs');
  const [pyFreezeLora, setPyFreezeLora] = useState(true);
  const [pyCaps, setPyCaps] = useState<PythonDlCapabilities | null>(null);
  const [pyCapsStatus, setPyCapsStatus] = useState<'idle' | 'checking' | 'ready' | 'offline'>('idle');
  const [training, setTraining] = useState(false);
  const [progress, setProgress] = useState<DeepTrainProgressEvent | null>(null);
  const [lastTrained, setLastTrained] = useState<TrainedLocalModel | null>(null);
  const [lastOnnxTrained, setLastOnnxTrained] = useState<{
    ref: string;
    meanIoU: number;
    f1: number;
    durationMs: number;
    device: string;
  } | null>(null);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [epochCurve, setEpochCurve] = useState<TrainingEpochPoint[]>([]);
  const [showPerf, setShowPerf] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const activePyJobIdRef = useRef<string | null>(null);

  useEffect(() => {
    if (!refineOpen || !pythonBridge?.baseUrl) return;
    let cancelled = false;
    setPyCapsStatus('checking');
    void fetchPythonDlCapabilities(pythonBridge.baseUrl).then((res) => {
      if (cancelled) return;
      if (res.ok && res.data) {
        setPyCaps(res.data);
        setPyCapsStatus('ready');
      } else {
        setPyCaps(null);
        setPyCapsStatus('offline');
      }
    });
    return () => {
      cancelled = true;
    };
  }, [refineOpen, pythonBridge?.baseUrl, pythonBridge?.connected]);

  const workingGray = result?.preModelGray ?? result?.processedGray ?? specimen.gray;

  const roiBundle = useMemo(
    () =>
      refineOpen || trainingRois.length > 0
        ? buildMultiRoiTrainingBundle(specimen, trainingRois, strokes, prompts, workingGray, {
            boundaryAware: true,
          })
        : null,
    [refineOpen, specimen, trainingRois, strokes, prompts, workingGray]
  );

  // Recipe pipeline composition summary (Pre-processing · Segmentation · Filter)
  const preprocessSteps = recipe.steps.filter((s) => {
    const spec = OPERATOR_CATALOG.find((o) => o.op === s.op);
    return spec?.category === 'preprocess';
  });
  const segAndFilterSteps = recipe.steps.filter((s) => {
    const spec = OPERATOR_CATALOG.find((o) => o.op === s.op);
    return !spec || spec.category !== 'preprocess';
  });
  const enabledPreCount = preprocessSteps.filter((s) => s.enabled).length;
  const enabledSegCount = segAndFilterSteps.filter((s) => s.enabled).length;

  const modelStep = recipe.steps.find((s) => s.op === 'model.segment');
  const activeBoundModel = modelStep?.enabled ? modelStep.modelRef ?? '' : (activeModelRef ?? '');
  const boundModelCard = models.find((m) => m.ref === activeBoundModel);

  const importedCount = strokes.filter((s) => s.source === 'imported_seg').length;
  const samCount =
    strokes.filter((s) => s.source === 'sam_click').length +
    prompts.filter((p) => p.positive).length;
  const brushCount = strokes.filter(
    (s) => s.source === 'brush' || s.source === 'brush_loop' || !s.source
  ).length;
  const isSamActive =
    toolMode === 'smart_gt' || toolMode === 'prompt_pos' || toolMode === 'prompt_neg';

  const handleSaveSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = customName.trim();
    if (!trimmed) return;
    onSaveCustomWorkflow(trimmed);
    setCustomName('');
    setSaveOpen(false);
  };

  const handleCancelTraining = () => {
    abortRef.current?.abort();
    const jobId = activePyJobIdRef.current;
    if (jobId && pythonBridge?.baseUrl) {
      void cancelPythonRoiTrainJob(pythonBridge.baseUrl, jobId).catch(() => {});
    }
  };

  const handleTrainAndRefineRecipe = async () => {
    if (!roiBundle || roiBundle.readyRoiCount === 0) {
      setTrainError(
        lang === 'zh'
          ? '请先框选至少 1 个 ROI，并在 ROI 内保留或标出目标颗粒（删掉误检、补齐漏检）。'
          : 'Draw at least 1 ROI and ensure target particles inside it are labeled.'
      );
      return;
    }

    setTraining(true);
    setTrainError(null);
    setProgress(null);
    setEpochCurve([]);
    const ac = new AbortController();
    abortRef.current = ac;
    activePyJobIdRef.current = null;

    try {
      const baseSlug = (recipe.isCustom ? recipe.name : recipe.id)
        .toLowerCase()
        .replace(/[^a-z0-9-_]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, 24) || 'recipe-ai';
      const cleanId = `${baseSlug}-dl`;
      const version = `1.${Math.floor(Date.now() / 1000) % 1000}`;
      const defaultNewName =
        refinedRecipeName.trim() ||
        `${lang === 'zh' ? recipe.nameZh : recipe.nameEn} (${lang === 'zh' ? 'AI精修' : 'AI Refined'})`;

      if (trainBackend === 'python_unet') {
        const baseUrl = pythonBridge?.baseUrl?.trim();
        if (!baseUrl || !onRefineRecipeWithOnnxModel) {
          throw new Error(
            lang === 'zh'
              ? '未配置 Python 深度引擎地址，请在顶部连接本地/远端 Python 服务。'
              : 'Python deep engine URL is not configured.'
          );
        }
        const submitted = await submitPythonRoiTrainJob(baseUrl, specimen, trainingRois, strokes, {
          workingGray,
          modelId: `${baseSlug}-${pyArch}`,
          version,
          arch: pyArch,
          epochs,
          freezeEncoder: pyFreezeLora,
          loraRank: pyFreezeLora ? 8 : 0,
          registerModel: true,
        });
        activePyJobIdRef.current = submitted.job_id;
        setProgress({
          phase: 'training',
          epoch: 0,
          totalEpochs: epochs,
          trainLoss: 0,
          valLoss: 0,
          valMeanIoU: 0,
          valMacroF1: 0,
          cacheHit: false,
        });

        let finalJob = submitted;
        while (finalJob.status === 'queued' || finalJob.status === 'running') {
          if (ac.signal.aborted) {
            await cancelPythonRoiTrainJob(baseUrl, submitted.job_id).catch(() => {});
            const err = new Error('Training cancelled');
            err.name = 'AbortError';
            throw err;
          }
          await new Promise((resolve) => setTimeout(resolve, 600));
          finalJob = await getPythonRoiTrainJob(baseUrl, submitted.job_id);
          if (finalJob.history.length > 0) {
            const mappedCurve: TrainingEpochPoint[] = finalJob.history.map((pt) => ({
              epoch: pt.epoch,
              trainLoss: pt.train_loss,
              valLoss: pt.val_loss,
              valMeanIoU: pt.val_mean_iou,
              valMacroF1: pt.val_f1,
            }));
            setEpochCurve(mappedCurve);
            const lastPt = mappedCurve[mappedCurve.length - 1];
            setProgress({
              phase: 'training',
              epoch: lastPt.epoch,
              totalEpochs: finalJob.config.epochs,
              trainLoss: lastPt.trainLoss,
              valLoss: lastPt.valLoss,
              valMeanIoU: lastPt.valMeanIoU,
              valMacroF1: lastPt.valMacroF1,
              cacheHit: false,
            });
          }
        }

        if (finalJob.status === 'cancelled') {
          const err = new Error('Training cancelled');
          err.name = 'AbortError';
          throw err;
        }
        if (finalJob.status !== 'completed') {
          throw new Error(finalJob.error || `Python training failed (${finalJob.status})`);
        }

        const { bytes } = await downloadPythonTrainedOnnx(baseUrl, finalJob.job_id);
        const persisted = await buildPersistedOnnxModel(
          `${baseSlug}-${pyArch}@${version}.onnx`,
          bytes,
          {
            modelId: `${baseSlug}-${pyArch}`,
            version,
            modality: specimen.modality,
            task: 'segment.instances',
            classes: ['foreground', 'boundary', 'centre'],
          }
        );
        const valIoU = Number(finalJob.result?.scores?.mean_iou ?? 0);
        const valF1 = Number(finalJob.result?.scores?.f1 ?? 0);
        const durMs = Math.round(Number(finalJob.result?.elapsed_sec ?? 0) * 1000);
        persisted.card.metrics = {
          meanIoU: valIoU,
          macroF1: valF1,
        };
        setLastOnnxTrained({
          ref: persisted.ref,
          meanIoU: valIoU,
          f1: valF1,
          durationMs: durMs,
          device: finalJob.result?.device || 'cpu',
        });
        setLastTrained(null);
        onRefineRecipeWithOnnxModel(persisted, saveTargetMode, defaultNewName, {
          meanIoU: valIoU,
          macroF1: valF1,
          durationMs: durMs,
        });
        onChangeToolMode('pan');
        return;
      }

      // Browser offline MLP path (Phase 1)
      const classes = roiBundle.boundaryAware
        ? ['particle', 'background', 'boundary']
        : ['particle', 'background'];

      const trained = await trainDeepFewShotModelAsync(
        cleanId,
        version,
        specimen,
        roiBundle.strokes,
        corrections,
        result?.objects ?? [],
        classes,
        {
          workingGray,
          roi: roiBundle.trainingCropRoi,
          config: { epochs, learningRate: 0.028, hardNegativeMining: true, bilateralSmooth: true },
          signal: ac.signal,
          onProgress: (ev) => {
            setProgress(ev);
            if (ev.phase === 'training' && ev.epoch > 0) {
              setEpochCurve((prev) => [
                ...prev,
                {
                  epoch: ev.epoch,
                  trainLoss: ev.trainLoss,
                  valLoss: ev.valLoss,
                  valMeanIoU: ev.valMeanIoU,
                  valMacroF1: ev.valMacroF1,
                },
              ]);
            }
          },
        }
      );

      setLastTrained(trained);
      setLastOnnxTrained(null);
      onRefineRecipeWithTrainedModel(trained, saveTargetMode, defaultNewName);
      onChangeToolMode('pan');
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setTrainError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setTraining(false);
      abortRef.current = null;
      activePyJobIdRef.current = null;
    }
  };

  const renderStepCard = (step: UnifiedRecipe['steps'][number]) => {
    const spec = OPERATOR_CATALOG.find((o) => o.op === step.op);
    if (!spec) return null;
    const isSelected = selectedStepId === step.id;
    return (
      <div
        key={step.id}
        className={`rounded border p-2 space-y-2 transition-colors ${
          isSelected
            ? 'border-blue-500 dark:border-cyan-500 bg-blue-50/40 dark:bg-cyan-500/8'
            : 'border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-950/40'
        }`}
      >
        <div className="flex items-center justify-between gap-1.5">
          <div className="flex items-center gap-2 min-w-0">
            <input
              type="checkbox"
              checked={step.enabled}
              onChange={() => onToggleStepEnabled(step.id)}
              className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-500 w-3.5 h-3.5 shrink-0 cursor-pointer"
            />
            <button
              type="button"
              onClick={() => onSelectStepId(isSelected ? null : step.id)}
              title={
                lang === 'zh'
                  ? '点击在画布预览该步骤输出'
                  : 'Click to preview this step output on canvas'
              }
              className="text-[11.5px] font-medium text-slate-800 dark:text-slate-100 hover:text-blue-600 dark:hover:text-cyan-300 truncate text-left cursor-pointer"
            >
              {lang === 'zh' ? spec.labelZh : spec.labelEn}
            </button>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <InfoPopover
              title={lang === 'zh' ? spec.labelZh : spec.labelEn}
              content={lang === 'zh' ? spec.descZh : spec.descEn}
            />
            {step.enabled && spec.params.length > 0 && (
              <button
                type="button"
                onClick={() => onResetStepParams(step.id)}
                className="p-0.5 text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 cursor-pointer"
                title={lang === 'zh' ? '重置参数' : 'Reset'}
              >
                <RotateCcw className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>

        {step.enabled && spec.params.length > 0 && (
          <div className="space-y-2 pt-2 border-t border-slate-200/70 dark:border-slate-800">
            {spec.params.map((p) => {
              const val = step.params[p.key] ?? p.defaultValue;
              if (p.type === 'boolean') {
                return (
                  <label
                    key={p.key}
                    className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-300 cursor-pointer"
                  >
                    <span>{lang === 'zh' ? p.labelZh : p.labelEn}</span>
                    <input
                      type="checkbox"
                      checked={Boolean(val)}
                      onChange={(e) => onUpdateStepParam(step.id, p.key, e.target.checked)}
                      className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-500 w-3.5 h-3.5 cursor-pointer"
                    />
                  </label>
                );
              }
              if (p.type === 'choice' && p.choices) {
                return (
                  <div key={p.key} className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="text-slate-600 dark:text-slate-300 truncate">
                      {lang === 'zh' ? p.labelZh : p.labelEn}
                    </span>
                    <select
                      value={String(val)}
                      onChange={(e) => onUpdateStepParam(step.id, p.key, e.target.value)}
                      className="rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-1.5 py-0.5 text-[11px] text-slate-900 dark:text-slate-100 cursor-pointer"
                    >
                      {p.choices.map((c) => (
                        <option key={c.value} value={c.value}>
                          {lang === 'zh' ? c.labelZh : c.labelEn}
                        </option>
                      ))}
                    </select>
                  </div>
                );
              }
              return (
                <div key={p.key} className="space-y-0.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-slate-600 dark:text-slate-300">
                      {lang === 'zh' ? p.labelZh : p.labelEn}
                    </span>
                    <span className="font-mono text-slate-800 dark:text-slate-200 tabular-nums">
                      {Number(val)}
                      {p.unit ? ` ${p.unit}` : ''}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={p.min ?? 0}
                    max={p.max ?? 100}
                    step={p.step ?? 1}
                    value={Number(val)}
                    onChange={(e) => onUpdateStepParam(step.id, p.key, Number(e.target.value))}
                    className="w-full accent-blue-600 dark:accent-cyan-500 cursor-pointer"
                  />
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-3">
      {/* 1. Unified Recipe Selector (Pre-processing + Segmentation + Filter) */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <SlidersHorizontal className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400 shrink-0" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100 truncate">
              {lang === 'zh' ? '1. 分割配方' : '1. Segmentation Recipe'}
            </span>
            <InfoPopover
              title={lang === 'zh' ? '配方包含什么？' : 'What is inside a Recipe?'}
              content={
                lang === 'zh'
                  ? '每个配方封装了「预处理 + 分割（经典算法或 AI 模型）+ 形态过滤」完整步骤。新手直接选配方运行即可；如需微调底层滑块，开启右上角「专家模式」。'
                  : 'Each recipe bundles Pre-processing, Segmentation (classical or AI model), and Filtering. Toggle Expert Mode in the header to tune low-level parameters.'
              }
            />
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setSaveOpen((v) => !v)}
              title={lang === 'zh' ? '另存为新配方' : 'Save as new recipe'}
              className="inline-flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-300 hover:text-blue-600 dark:hover:text-cyan-400 cursor-pointer"
            >
              <BookmarkPlus className="w-3 h-3" />
              <span>{lang === 'zh' ? '新建/另存' : 'Save New'}</span>
            </button>
          </div>
        </div>

        {!saveOpen ? (
          (() => {
            const renderRecipeIcon = (icon: RecipeIconKey, cls = 'w-3.5 h-3.5') => {
              switch (icon) {
                case 'saved':
                  return <Star className={`${cls} text-amber-500 dark:text-amber-400`} />;
                case 'particles':
                  return <CircleDot className={`${cls} text-blue-600 dark:text-cyan-400`} />;
                case 'stacked':
                  return <Layers className={`${cls} text-indigo-600 dark:text-indigo-400`} />;
                case 'layers':
                  return <AlignJustify className={`${cls} text-teal-600 dark:text-teal-400`} />;
                case 'curved_layers':
                  return <Waves className={`${cls} text-teal-600 dark:text-teal-400`} />;
                case 'fibres':
                  return <Wind className={`${cls} text-sky-600 dark:text-sky-400`} />;
                case 'lines':
                  return <AlignJustify className={`${cls} text-violet-600 dark:text-violet-400`} />;
                case 'holes':
                  return <Grid2x2 className={`${cls} text-violet-600 dark:text-violet-400`} />;
                case 'pcb':
                  return <CircuitBoard className={`${cls} text-emerald-600 dark:text-emerald-400`} />;
                case 'cells':
                  return <Microscope className={`${cls} text-rose-600 dark:text-rose-400`} />;
                case 'nested_cells':
                  return <Target className={`${cls} text-rose-600 dark:text-rose-400`} />;
                case 'droplet':
                  return <Droplets className={`${cls} text-cyan-600 dark:text-cyan-400`} />;
                case 'fluorescence':
                  return <Sparkles className={`${cls} text-emerald-600 dark:text-emerald-400`} />;
                case 'manual':
                  return <PenTool className={`${cls} text-slate-600 dark:text-slate-300`} />;
                default:
                  return <SlidersHorizontal className={`${cls} text-slate-600 dark:text-slate-300`} />;
              }
            };

            const activeMeta = getRecipeDisplayMeta(recipe, lang);

            // Build categorized list combining saved custom recipes + built-in recipes + manual mode
            const allSelectable: Array<{
              id: string;
              category: RecipeCategoryId;
              icon: RecipeIconKey;
              title: string;
              scope: string;
            }> = [
              ...savedWorkflows.map((wf) => ({
                id: wf.id,
                category: 'saved' as const,
                icon: 'saved' as const,
                title: wf.name,
                scope:
                  lang === 'zh' ? '已保存 / AI 精修配方' : 'Saved / AI-refined recipe',
              })),
              ...BUILTIN_RECIPES.map((r) => {
                const entry = RECIPE_CATALOG_MAP[r.id];
                return {
                  id: r.id,
                  category: entry?.category ?? ('general' as const),
                  icon: entry?.icon ?? ('threshold' as const),
                  title: entry
                    ? lang === 'zh'
                      ? entry.shortNameZh
                      : entry.shortNameEn
                    : lang === 'zh'
                    ? r.nameZh
                    : r.nameEn,
                  scope: entry
                    ? lang === 'zh'
                      ? entry.scopeZh
                      : entry.scopeEn
                    : lang === 'zh'
                    ? r.descriptionZh
                    : r.descriptionEn,
                };
              }),
              {
                id: UNRECOGNIZED_MANUAL_RECIPE_ID,
                category: 'general' as const,
                icon: 'manual' as const,
                title:
                  lang === 'zh'
                    ? RECIPE_CATALOG_MAP[UNRECOGNIZED_MANUAL_RECIPE_ID].shortNameZh
                    : RECIPE_CATALOG_MAP[UNRECOGNIZED_MANUAL_RECIPE_ID].shortNameEn,
                scope:
                  lang === 'zh'
                    ? RECIPE_CATALOG_MAP[UNRECOGNIZED_MANUAL_RECIPE_ID].scopeZh
                    : UNRECOGNIZED_MANUAL_RECIPE.descriptionEn,
              },
            ];

            const visibleCategories = RECIPE_CATEGORIES.filter(
              (c) => c.id !== 'saved' || savedWorkflows.length > 0
            );

            const categoriesToRender =
              recipeCategoryFilter === 'all'
                ? visibleCategories
                : visibleCategories.filter((c) => c.id === recipeCategoryFilter);

            return (
              <div className="space-y-2">
                {/* Active Recipe Trigger */}
                <button
                  type="button"
                  onClick={() => setRecipePickerOpen((v) => !v)}
                  aria-label={lang === 'zh' ? '选择分割配方' : 'Select workflow'}
                  aria-expanded={recipePickerOpen}
                  className={`w-full flex items-center gap-2 rounded border px-2.5 py-2 text-left transition-colors cursor-pointer ${
                    recipePickerOpen
                      ? 'border-blue-500 dark:border-cyan-500 bg-blue-50/40 dark:bg-cyan-500/10'
                      : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 hover:border-blue-400 dark:hover:border-cyan-500/60'
                  }`}
                >
                  <span className="w-6 h-6 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 flex items-center justify-center shrink-0">
                    {renderRecipeIcon(activeMeta.icon)}
                  </span>
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-semibold text-slate-900 dark:text-slate-100 truncate">
                      {activeMeta.title}
                    </div>
                    <div className="text-[10.5px] text-slate-500 dark:text-slate-400 truncate">
                      {activeMeta.categoryLabel} · {activeMeta.scope}
                    </div>
                  </div>
                  {recipePickerOpen ? (
                    <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                  )}
                </button>

                {/* Categorized Expandable Recipe Picker */}
                {recipePickerOpen && (
                  <div className="rounded border border-slate-200 dark:border-slate-700 bg-slate-50/90 dark:bg-slate-950/90 p-2 space-y-2">
                    <div className="flex flex-wrap items-center gap-1">
                      <button
                        type="button"
                        onClick={() => setRecipeCategoryFilter('all')}
                        className={`px-2 py-0.5 rounded border text-[10.5px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                          recipeCategoryFilter === 'all'
                            ? 'border-blue-600 dark:border-cyan-500 bg-blue-600 dark:bg-cyan-500 text-white dark:text-slate-950'
                            : 'border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600'
                        }`}
                      >
                        {lang === 'zh' ? '全部' : 'All'}
                      </button>
                      {visibleCategories.map((cat) => (
                        <button
                          key={cat.id}
                          type="button"
                          onClick={() => setRecipeCategoryFilter(cat.id)}
                          className={`px-2 py-0.5 rounded border text-[10.5px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                            recipeCategoryFilter === cat.id
                              ? 'border-blue-600 dark:border-cyan-500 bg-blue-600 dark:bg-cyan-500 text-white dark:text-slate-950'
                              : 'border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600'
                          }`}
                        >
                          {lang === 'zh' ? cat.shortLabelZh : cat.shortLabelEn}
                        </button>
                      ))}
                    </div>

                    <div className="max-h-60 overflow-y-auto space-y-2 pr-0.5">
                      {categoriesToRender.map((cat) => {
                        const items = allSelectable.filter((item) => item.category === cat.id);
                        if (items.length === 0) return null;
                        return (
                          <div key={cat.id} className="space-y-1">
                            <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-400 dark:text-slate-500 px-1">
                              {lang === 'zh' ? cat.labelZh : cat.labelEn}
                            </div>
                            <div className="space-y-1">
                              {items.map((item) => {
                                const isActive = recipe.id === item.id;
                                return (
                                  <button
                                    key={item.id}
                                    type="button"
                                    onClick={() => {
                                      onSelectWorkflow(item.id, true);
                                    }}
                                    className={`w-full flex items-center gap-2 rounded border px-2 py-1.5 text-left transition-colors cursor-pointer ${
                                      isActive
                                        ? 'border-blue-500 dark:border-cyan-500 bg-blue-50/70 dark:bg-cyan-500/15'
                                        : 'border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900/70 hover:border-blue-400/70 dark:hover:border-cyan-500/50'
                                    }`}
                                  >
                                    <span className="shrink-0">
                                      {renderRecipeIcon(item.icon, 'w-3.5 h-3.5')}
                                    </span>
                                    <div className="min-w-0 flex-1">
                                      <div className="text-[11.5px] font-medium text-slate-800 dark:text-slate-100 truncate">
                                        {item.title}
                                      </div>
                                      <div className="text-[10px] text-slate-500 dark:text-slate-400 truncate">
                                        {item.scope}
                                      </div>
                                    </div>
                                    {isActive && (
                                      <Check className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400 shrink-0" />
                                    )}
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            );
          })()
        ) : (
          <form onSubmit={handleSaveSubmit} className="flex items-center gap-1.5">
            <input
              type="text"
              autoFocus
              value={customName}
              onChange={(e) => setCustomName(e.target.value)}
              placeholder={lang === 'zh' ? '输入新配方名称…' : 'New recipe name…'}
              className="flex-1 min-w-0 rounded border border-blue-500 dark:border-cyan-400 bg-white dark:bg-slate-950 px-2 py-1 text-xs text-slate-900 dark:text-slate-100 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!customName.trim()}
              className="px-2 py-1 rounded bg-blue-600 dark:bg-cyan-500 text-white dark:text-slate-950 text-xs font-semibold disabled:opacity-45 cursor-pointer"
            >
              <Check className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setSaveOpen(false)}
              className="p-1 rounded border border-slate-200 dark:border-slate-700 text-slate-500 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </form>
        )}

        {/* Compact pipeline summary */}
        <div className="flex items-center justify-between text-[10.5px] font-mono text-slate-500 dark:text-slate-400">
          <span>
            {lang === 'zh'
              ? `预处理 ${enabledPreCount} · 分割与过滤 ${enabledSegCount}`
              : `Prep ${enabledPreCount} · Seg & Filter ${enabledSegCount}`}
          </span>
          {activeBoundModel ? (
            <span className="text-emerald-600 dark:text-emerald-400 truncate max-w-[140px]">
              AI: {boundModelCard?.isLocalTrained ? '★ ' : ''}
              {activeBoundModel}
            </span>
          ) : (
            <span>{lang === 'zh' ? '经典算法' : 'Classical'}</span>
          )}
        </div>

        {/* Primary Execute CTA */}
        <button
          type="button"
          onClick={onRunActiveWorkflow}
          className="w-full flex items-center justify-center gap-1.5 rounded bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 text-xs font-semibold py-2 transition-colors cursor-pointer"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          <span>{lang === 'zh' ? '执行分割' : 'Run Segmentation'}</span>
        </button>

        {/* Cross-Image Auto-Adaptive Parameter Tuning Toggle (keeps steps invariant) */}
        <div className="pt-2 border-t border-slate-100 dark:border-slate-800 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <label className="flex items-center gap-2 cursor-pointer select-none min-w-0">
              <input
                type="checkbox"
                checked={Boolean(recipe.autoAdaptParams)}
                onChange={onToggleAutoAdaptParams}
                className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-500 w-3.5 h-3.5 shrink-0 cursor-pointer"
              />
              <span className="text-[11.5px] font-medium text-slate-800 dark:text-slate-200 truncate">
                {lang === 'zh' ? '跨图参数自适应（亮暗 / 噪点）' : 'Auto-Adapt Params (Brightness / Noise)'}
              </span>
            </label>
            <InfoPopover
              title={lang === 'zh' ? '步骤不变 · 参数随图自适应' : 'Fixed Steps · Image-Adaptive Params'}
              content={
                lang === 'zh'
                  ? '保持工作流步骤与顺序完全不变，执行时自动检测当前图像的亮度、对比度、背底光照梯度与噪点 σ，相对保存基线动态微调去噪、校平、对比度与阈值/分水岭参数（单图与批量中心均生效）。'
                  : 'Keeps workflow steps and order identical while measuring each image’s brightness, contrast, background gradient, and shot-noise σ to smoothly adapt denoise, leveling, fusion, and segmentation parameters (works in both single-image and Batch Center).'
              }
            />
          </div>

          {recipe.autoAdaptParams && result?.adaptiveReport && (
            <div className="rounded border border-slate-200/80 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 px-2 py-1.5 text-[10.5px] space-y-1.5">
              <button
                type="button"
                onClick={() => setAdaptDetailsOpen((v) => !v)}
                className="w-full flex items-center justify-between gap-2 text-left cursor-pointer"
              >
                <span className="font-mono text-slate-600 dark:text-slate-300 truncate tabular-nums">
                  {lang === 'zh'
                    ? `亮度 ${result.adaptiveReport.targetProfile.meanBrightness} · 噪点 σ=${result.adaptiveReport.targetProfile.noiseSigma} · 微调 ${result.adaptiveReport.adjustments.length} 项`
                    : `Lum ${result.adaptiveReport.targetProfile.meanBrightness} · σ=${result.adaptiveReport.targetProfile.noiseSigma} · ${result.adaptiveReport.adjustments.length} tuned`}
                </span>
                {result.adaptiveReport.adjustments.length > 0 &&
                  (adaptDetailsOpen ? (
                    <ChevronDown className="w-3 h-3 text-slate-400 shrink-0" />
                  ) : (
                    <ChevronRight className="w-3 h-3 text-slate-400 shrink-0" />
                  ))}
              </button>
              {adaptDetailsOpen && result.adaptiveReport.adjustments.length > 0 && (
                <div className="space-y-1 pt-1 border-t border-slate-200/70 dark:border-slate-800">
                  {result.adaptiveReport.adjustments.map((adj, idx) => (
                    <div
                      key={`${adj.stepId}_${adj.paramKey}_${idx}`}
                      className="text-[10px] space-y-0.5"
                    >
                      <div className="flex items-center justify-between font-mono tabular-nums text-slate-800 dark:text-slate-200">
                        <span className="truncate">
                          {adj.op}.{adj.paramKey}
                        </span>
                        <span className="text-blue-600 dark:text-cyan-400 shrink-0 ml-1">
                          {String(adj.baseValue)} → {String(adj.adaptedValue)}
                        </span>
                      </div>
                      <div className="text-slate-500 dark:text-slate-400">
                        {lang === 'zh' ? adj.reasonZh : adj.reasonEn}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Opt-in Classification & Pass/Fail QC Toggle (OFF by default) */}
        <div className="pt-2 border-t border-slate-100 dark:border-slate-800 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <label className="flex items-center gap-2 cursor-pointer select-none min-w-0">
              <input
                type="checkbox"
                checked={classificationEnabled}
                onChange={onToggleClassification}
                className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-500 w-3.5 h-3.5 shrink-0 cursor-pointer"
              />
              <span className="text-[11.5px] font-medium text-slate-800 dark:text-slate-200 truncate">
                {lang === 'zh' ? '启用分类与合格/不合格检测' : 'Classification & Pass/Fail QC'}
              </span>
            </label>
            <InfoPopover
              title={lang === 'zh' ? '实例着色 vs 分类着色' : 'Instance vs. Class Coloring'}
              content={
                lang === 'zh'
                  ? '默认关闭：相邻颗粒自动使用高对比度不同颜色填充，不做合格/不合格判定。开启后：启用形态分类与质控判定，画布掩膜同步按分类颜色显示。'
                  : 'Off by default: adjacent particles use distinct instance colors with no pass/fail QC. When enabled, masks switch to semantic class colors and QC rules appear in Report.'
              }
            />
          </div>
          {classificationEnabled && result && result.objects.length > 0 && (() => {
            const breakdown = summarizeObjectClasses(result.objects);
            if (breakdown.length === 0) return null;
            return (
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 rounded border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 px-2 py-1.5 text-[10.5px]">
                {breakdown.map((item) => (
                  <span key={item.key} className="inline-flex items-center gap-1 whitespace-nowrap">
                    <span
                      className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                      style={{ backgroundColor: item.color }}
                    />
                    <span className="text-slate-700 dark:text-slate-200">
                      {lang === 'zh' ? item.labelZh : item.labelEn}
                    </span>
                    <span className="font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                      {item.count}
                    </span>
                  </span>
                ))}
              </div>
            );
          })()}
        </div>
      </section>

      {/* 2. Manual Refine & Deep Learning Recipe Upgrade (Incremental ROI Editing) */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <label className="flex items-center gap-2 cursor-pointer select-none min-w-0">
            <input
              type="checkbox"
              checked={refineOpen}
              onChange={(e) => {
                setRefineOpen(e.target.checked);
                if (!e.target.checked && (toolMode === 'train_roi' || toolMode === 'erase_stroke')) {
                  onChangeToolMode('pan');
                }
              }}
              className="rounded border-slate-300 dark:border-slate-600 accent-emerald-600 dark:accent-emerald-500 w-3.5 h-3.5 shrink-0 cursor-pointer"
            />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100 truncate">
              {lang === 'zh' ? '2. 手动完善并升级当前配方' : '2. Manual Refine & AI Upgrade'}
            </span>
          </label>
          <InfoPopover
            title={lang === 'zh' ? '多 ROI 增量完善流程' : 'Incremental Multi-ROI Refinement'}
            content={
              lang === 'zh'
                ? '1) 框选 2~4 个代表性 ROI，系统自动导入 ROI 内当前配方的分割边界；2) 点击删除误检，并用 SAM 一键添加或手动画笔（闭合自动填充）补齐漏检边界；3) 点击深度学习训练，自动升级上方配方并应用全图。'
                : '1) Draw 2–4 representative ROIs — existing segmentation contours inside each ROI are auto-imported. 2) Click to delete false positives, and add missed particles via SAM or Brush (closed loops auto-fill). 3) Train to upgrade the recipe above.'
            }
          />
        </div>

        {refineOpen && (
          <div className="space-y-3 pt-2 border-t border-slate-100 dark:border-slate-800">
            {/* Step A: Multi-ROI Selection (Auto-Imports Existing Results!) */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px] font-medium text-slate-700 dark:text-slate-300">
                <span>{lang === 'zh' ? '步骤 A：框选完善区域 (ROI)' : 'Step A: Select ROIs'}</span>
                {trainingRois.length > 0 && (
                  <div className="flex items-center gap-2">
                    {result && result.shapes.length > 0 && (
                      <button
                        type="button"
                        onClick={onReimportRoiContours}
                        title={
                          lang === 'zh'
                            ? '将当前分割结果重新导入到已框选的 ROI 中'
                            : 'Re-import current segmentation contours into ROIs'
                        }
                        className="inline-flex items-center gap-0.5 text-[10.5px] text-blue-600 dark:text-cyan-400 hover:underline cursor-pointer"
                      >
                        <RefreshCw className="w-2.5 h-2.5" />
                        <span>{lang === 'zh' ? '导入现有结果' : 'Import Seg'}</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={onClearTrainingRois}
                      className="text-[10.5px] text-rose-500 hover:underline cursor-pointer"
                    >
                      {lang === 'zh' ? '清空' : 'Clear'}
                    </button>
                  </div>
                )}
              </div>

              <button
                type="button"
                onClick={() => onChangeToolMode(toolMode === 'train_roi' ? 'pan' : 'train_roi')}
                className={`w-full flex items-center justify-center gap-1.5 rounded border py-1.5 px-2 text-xs font-medium transition-colors cursor-pointer ${
                  toolMode === 'train_roi'
                    ? 'border-amber-500 bg-amber-50 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300'
                    : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 hover:border-blue-500/60 dark:hover:border-cyan-500/60'
                }`}
              >
                {toolMode === 'train_roi' ? (
                  <>
                    <Square className="w-3.5 h-3.5" />
                    <span>{lang === 'zh' ? '在画布拖拽框选 ROI…' : 'Drag ROI on canvas…'}</span>
                  </>
                ) : (
                  <>
                    <Plus className="w-3.5 h-3.5" />
                    <span>{lang === 'zh' ? '框选 ROI（自动导入当前边界）' : 'Add ROI (Auto-Import Contours)'}</span>
                  </>
                )}
              </button>

              {trainingRois.length > 0 && (
                <div className="space-y-1 max-h-32 overflow-y-auto">
                  {roiBundle?.roiCoverages.map((cov) => {
                    const isActive = activeTrainingRoiId === cov.roiId;
                    return (
                      <div
                        key={cov.roiId}
                        onClick={() => onSelectTrainingRoi(isActive ? null : cov.roiId)}
                        className={`flex items-center justify-between gap-2 rounded border px-2 py-1 text-[11px] cursor-pointer transition-colors ${
                          isActive
                            ? 'border-amber-500 bg-amber-50/70 dark:bg-amber-500/10'
                            : 'border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 hover:border-slate-300 dark:hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <Crosshair
                            className={`w-3 h-3 shrink-0 ${
                              cov.ready ? 'text-emerald-500' : 'text-amber-500'
                            }`}
                          />
                          <span className="font-mono font-semibold text-slate-800 dark:text-slate-100">
                            {cov.label}
                          </span>
                          <span className="text-[10px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                            {cov.rect.width}×{cov.rect.height}
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <span
                            className={`font-mono text-[10px] tabular-nums ${
                              cov.ready
                                ? 'text-emerald-600 dark:text-emerald-400'
                                : 'text-amber-600 dark:text-amber-400'
                            }`}
                          >
                            {cov.ready
                              ? `${cov.particleCount} ${lang === 'zh' ? '颗粒' : 'obj'} ✓`
                              : lang === 'zh'
                                ? '待标注'
                                : 'Empty'}
                          </span>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onRemoveTrainingRoi(cov.roiId);
                            }}
                            className="text-slate-400 hover:text-rose-500 cursor-pointer"
                            aria-label={`Remove ${cov.label}`}
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Step B: Delete False Positives + Add via SAM or Auto-Fill Brush */}
            <div className="space-y-2 pt-2 border-t border-slate-100 dark:border-slate-800">
              <div className="flex items-center justify-between text-[11px] font-medium text-slate-700 dark:text-slate-300">
                <span>{lang === 'zh' ? '步骤 B：删误检 / 补边界' : 'Step B: Edit Boundaries'}</span>
                {(strokes.length > 0 || prompts.length > 0) && (
                  <button
                    type="button"
                    onClick={() => {
                      onClearStrokes();
                      onClearPrompts();
                    }}
                    className="text-[10.5px] text-rose-500 hover:underline cursor-pointer"
                  >
                    {lang === 'zh' ? '清空标注' : 'Clear'}
                  </button>
                )}
              </div>

              <div className="grid grid-cols-3 gap-1">
                <button
                  type="button"
                  onClick={() =>
                    onChangeToolMode(toolMode === 'erase_stroke' ? 'pan' : 'erase_stroke')
                  }
                  className={`flex flex-col items-center justify-center gap-1 rounded border py-1.5 text-[10.5px] font-medium transition-colors cursor-pointer ${
                    toolMode === 'erase_stroke'
                      ? 'border-rose-500 bg-rose-50 dark:bg-rose-500/15 text-rose-700 dark:text-rose-300'
                      : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 hover:border-rose-500/60'
                  }`}
                >
                  <Eraser className="w-3.5 h-3.5" />
                  <span>{lang === 'zh' ? '删除边界' : 'Delete'}</span>
                </button>

                <button
                  type="button"
                  onClick={() => onChangeToolMode(isSamActive ? 'pan' : 'smart_gt')}
                  className={`flex flex-col items-center justify-center gap-1 rounded border py-1.5 text-[10.5px] font-medium transition-colors cursor-pointer ${
                    isSamActive
                      ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                      : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 hover:border-blue-500/60 dark:hover:border-cyan-500/60'
                  }`}
                >
                  <Wand2 className="w-3.5 h-3.5" />
                  <span>{lang === 'zh' ? 'SAM 添加' : 'SAM Add'}</span>
                </button>

                <button
                  type="button"
                  onClick={() => onChangeToolMode(toolMode === 'brush' ? 'pan' : 'brush')}
                  className={`flex flex-col items-center justify-center gap-1 rounded border py-1.5 text-[10.5px] font-medium transition-colors cursor-pointer ${
                    toolMode === 'brush'
                      ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                      : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 hover:border-blue-500/60 dark:hover:border-cyan-500/60'
                  }`}
                >
                  <Brush className="w-3.5 h-3.5" />
                  <span>{lang === 'zh' ? '画笔圈选' : 'Brush Loop'}</span>
                </button>
              </div>

              {isSamActive && (
                <div className="grid grid-cols-3 gap-1">
                  {[
                    { id: 'smart_gt' as ToolMode, zh: '一键扣颗粒', en: '1-Click' },
                    { id: 'prompt_pos' as ToolMode, zh: '+ 正提示点', en: '+ Pos' },
                    { id: 'prompt_neg' as ToolMode, zh: '- 负提示点', en: '- Neg' },
                  ].map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => onChangeToolMode(m.id)}
                      className={`rounded border py-1 text-[10px] font-medium cursor-pointer ${
                        toolMode === m.id
                          ? 'border-blue-600 dark:border-cyan-500 bg-blue-600 dark:bg-cyan-500 text-white dark:text-slate-950 font-semibold'
                          : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      {lang === 'zh' ? m.zh : m.en}
                    </button>
                  ))}
                </div>
              )}

              {toolMode === 'brush' && (
                <div className="space-y-1.5 pt-1">
                  <div className="grid grid-cols-2 gap-1">
                    {[
                      { id: 1, color: '#06B6D4', zh: '目标颗粒（闭合填充）', en: 'Particle (Auto-Fill)' },
                      { id: 2, color: '#F43F5E', zh: '背景基体', en: 'Background' },
                    ].map((cls) => (
                      <button
                        key={cls.id}
                        type="button"
                        onClick={() => onChangeBrushClassId(cls.id)}
                        className={`flex items-center justify-center gap-1 rounded border py-1 text-[10px] font-medium cursor-pointer ${
                          brushClassId === cls.id
                            ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-slate-900 dark:text-white'
                            : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ backgroundColor: cls.color }}
                        />
                        <span className="truncate">{lang === 'zh' ? cls.zh : cls.en}</span>
                      </button>
                    ))}
                  </div>
                  <div className="flex items-center gap-2 text-[11px]">
                    <span className="text-slate-500 dark:text-slate-400 shrink-0">
                      {lang === 'zh' ? '笔刷半径' : 'Radius'}
                    </span>
                    <input
                      type="range"
                      min={2}
                      max={28}
                      step={1}
                      value={brushRadius}
                      onChange={(e) => onChangeBrushRadius(Number(e.target.value))}
                      className="flex-1 accent-blue-600 dark:accent-cyan-500 cursor-pointer"
                    />
                    <span className="font-mono text-slate-800 dark:text-slate-200 w-9 text-right tabular-nums">
                      {brushRadius}px
                    </span>
                  </div>
                </div>
              )}

              <div className="flex items-center justify-between text-[10.5px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                <span>
                  {lang === 'zh' ? '导入' : 'Imp'}: {importedCount} · SAM: {samCount} ·{' '}
                  {lang === 'zh' ? '画笔' : 'Brush'}: {brushCount}
                </span>
                {roiBundle?.boundaryAware && (
                  <span className="text-emerald-600 dark:text-emerald-400">
                    {lang === 'zh' ? '3类边界感知' : '3-Class Edge'}
                  </span>
                )}
              </div>
            </div>

            {/* Step C: Deep Learning Training -> Upgrade Top Recipe */}
            <div className="space-y-2 pt-2 border-t border-slate-100 dark:border-slate-800">
              <div className="flex items-center justify-between text-[11px] font-medium text-slate-700 dark:text-slate-300">
                <span>{lang === 'zh' ? '步骤 C：深度学习完善配方' : 'Step C: Train & Upgrade Recipe'}</span>
                {expertMode && (
                  <select
                    value={epochs}
                    onChange={(e) => setEpochs(Number(e.target.value))}
                    className="rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-1.5 py-0.5 text-[10.5px] font-mono text-slate-800 dark:text-slate-200 cursor-pointer"
                    title="Epochs"
                  >
                    <option value={18}>18 ep</option>
                    <option value={28}>28 ep</option>
                    <option value={45}>45 ep</option>
                  </select>
                )}
              </div>

              {/* Training Backend Switch: Browser Offline MLP vs Python Phase-2 Deep U-Net */}
              <div className="grid grid-cols-2 gap-1 text-[10.5px]">
                <button
                  type="button"
                  onClick={() => setTrainBackend('web_mlp')}
                  className={`rounded border py-1 font-medium cursor-pointer transition-colors ${
                    trainBackend === 'web_mlp'
                      ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                      : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {lang === 'zh' ? '浏览器轻量 (MLP)' : 'Browser MLP'}
                </button>
                <button
                  type="button"
                  onClick={() => setTrainBackend('python_unet')}
                  className={`flex items-center justify-center gap-1 rounded border py-1 font-medium cursor-pointer transition-colors ${
                    trainBackend === 'python_unet'
                      ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                      : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                  }`}
                >
                  <Cpu className="w-3 h-3 shrink-0" />
                  <span className="truncate">
                    {lang === 'zh' ? 'Python 深度 (U-Net)' : 'Python U-Net'}
                  </span>
                </button>
              </div>

              {trainBackend === 'python_unet' && (
                <div className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 px-2 py-1.5 space-y-1.5 text-[10.5px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-500 dark:text-slate-400">
                      {lang === 'zh' ? '远端/本地算力' : 'Compute'}
                    </span>
                    <span
                      className={`font-mono truncate ${
                        pyCapsStatus === 'ready' && pyCaps?.can_train_roi
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : 'text-amber-600 dark:text-amber-400'
                      }`}
                    >
                      {pyCapsStatus === 'checking'
                        ? lang === 'zh'
                          ? '检测中...'
                          : 'Probing...'
                        : pyCapsStatus === 'ready' && pyCaps
                          ? pyCaps.environment.cuda_available
                            ? `CUDA · ${pyCaps.environment.gpu_name ?? 'GPU'}`
                            : pyCaps.environment.mps_available
                              ? 'Apple MPS'
                              : pyCaps.can_train_roi
                                ? 'PyTorch CPU'
                                : lang === 'zh'
                                  ? '未安装 PyTorch'
                                  : 'PyTorch Missing'
                          : lang === 'zh'
                            ? '未连接 Python 服务'
                            : 'Python Offline'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <select
                      value={pyArch}
                      onChange={(e) => setPyArch(e.target.value as PythonUnetArch)}
                      className="rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-1.5 py-0.5 text-[10.5px] font-mono text-slate-800 dark:text-slate-200 cursor-pointer"
                    >
                      <option value="unet_xs">unet_xs (1.1M)</option>
                      <option value="unet_s">unet_s (2.0M)</option>
                      <option value="unet_m">unet_m (7.8M)</option>
                    </select>
                    <label className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={pyFreezeLora}
                        onChange={(e) => setPyFreezeLora(e.target.checked)}
                        className="accent-blue-600 dark:accent-cyan-500 cursor-pointer"
                      />
                      <span>{lang === 'zh' ? '冻结+LoRA' : 'Freeze+LoRA'}</span>
                    </label>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-2 gap-1 text-[10.5px]">
                <button
                  type="button"
                  onClick={() => setSaveTargetMode('update')}
                  className={`rounded border py-1 font-medium cursor-pointer transition-colors ${
                    saveTargetMode === 'update'
                      ? 'border-emerald-600 bg-emerald-50 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                      : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {lang === 'zh' ? '更新当前配方' : 'Update Recipe'}
                </button>
                <button
                  type="button"
                  onClick={() => setSaveTargetMode('save_as_new')}
                  className={`rounded border py-1 font-medium cursor-pointer transition-colors ${
                    saveTargetMode === 'save_as_new'
                      ? 'border-emerald-600 bg-emerald-50 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                      : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {lang === 'zh' ? '另存为新配方' : 'Save New Recipe'}
                </button>
              </div>

              {saveTargetMode === 'save_as_new' && (
                <input
                  type="text"
                  value={refinedRecipeName}
                  onChange={(e) => setRefinedRecipeName(e.target.value)}
                  placeholder={
                    lang === 'zh'
                      ? `${recipe.nameZh} (AI精修)`
                      : `${recipe.nameEn} (AI Refined)`
                  }
                  className="w-full rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1 text-[11px] text-slate-900 dark:text-slate-100"
                />
              )}

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={training || !roiBundle || roiBundle.readyRoiCount === 0}
                  onClick={() => void handleTrainAndRefineRecipe()}
                  className="flex-1 flex items-center justify-center gap-1.5 rounded bg-emerald-600 hover:bg-emerald-500 disabled:opacity-45 disabled:cursor-not-allowed text-white text-xs font-semibold py-2 transition-colors cursor-pointer"
                >
                  {training ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      <span>
                        {lang === 'zh' ? '深度学习训练中' : 'Training'}{' '}
                        {progress
                          ? `${Math.min(100, Math.round((progress.epoch / Math.max(1, progress.totalEpochs)) * 100))}%`
                          : ''}
                      </span>
                    </>
                  ) : (
                    <>
                      <Brain className="w-3.5 h-3.5" />
                      <span>
                        {lang === 'zh'
                          ? `深度学习完善配方 (${roiBundle?.readyRoiCount ?? 0}/${trainingRois.length} ROI)`
                          : `Train & Upgrade Recipe (${roiBundle?.readyRoiCount ?? 0}/${trainingRois.length} ROIs)`}
                      </span>
                    </>
                  )}
                </button>
                {training && (
                  <button
                    type="button"
                    onClick={handleCancelTraining}
                    className="h-9 px-2.5 rounded border border-rose-500/40 bg-rose-500/10 hover:bg-rose-500/20 text-rose-600 dark:text-rose-300 text-xs font-medium cursor-pointer shrink-0"
                  >
                    {lang === 'zh' ? '取消' : 'Stop'}
                  </button>
                )}
              </div>

              {training && progress && (
                <div className="space-y-1">
                  <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                    <div
                      className="h-full bg-emerald-500 transition-all"
                      style={{
                        width: `${Math.min(100, Math.round((progress.epoch / Math.max(1, progress.totalEpochs)) * 100))}%`,
                      }}
                    />
                  </div>
                  {epochCurve.length > 0 && (
                    <div className="flex justify-between text-[10px] font-mono text-slate-500 tabular-nums">
                      <span>Epoch {epochCurve[epochCurve.length - 1].epoch}</span>
                      <span>
                        mIoU {(epochCurve[epochCurve.length - 1].valMeanIoU * 100).toFixed(1)}%
                      </span>
                    </div>
                  )}
                </div>
              )}

              {trainError && (
                <div className="rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1.5 text-[11px] text-rose-600 dark:text-rose-300">
                  {trainError}
                </div>
              )}

              {lastTrained && !training && (
                <div className="space-y-1 rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-1.5 text-[11px] text-emerald-700 dark:text-emerald-300">
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1 truncate font-mono">
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                      <span className="truncate">{lastTrained.card.ref}</span>
                    </span>
                    <span className="font-mono shrink-0 tabular-nums">
                      mIoU {(lastTrained.metrics.meanIoU * 100).toFixed(1)}% · {lastTrained.metrics.durationMs ?? 0}ms
                    </span>
                  </div>
                  <div className="text-[10.5px] font-medium text-emerald-800 dark:text-emerald-200">
                    {lang === 'zh'
                      ? `✓ 新配方已生效并完成全图分割：当前共检出 ${result?.objects.length ?? 0} 个目标`
                      : `✓ Upgraded recipe active on full image: ${result?.objects.length ?? 0} objects segmented`}
                  </div>
                </div>
              )}

              {lastOnnxTrained && !training && (
                <div className="space-y-1 rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-1.5 text-[11px] text-emerald-700 dark:text-emerald-300">
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1 truncate font-mono">
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                      <span className="truncate">{lastOnnxTrained.ref}</span>
                    </span>
                    <span className="font-mono shrink-0 tabular-nums">
                      {lastOnnxTrained.device.toUpperCase()} · F1 {(lastOnnxTrained.f1 * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="text-[10.5px] font-medium text-emerald-800 dark:text-emerald-200">
                    {lang === 'zh'
                      ? `✓ U-Net 配方已生效并执行全图推理：当前共检出 ${result?.objects.length ?? 0} 个目标`
                      : `✓ U-Net recipe active on full image: ${result?.objects.length ?? 0} objects segmented`}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </section>

      {/* 3. Expert Mode / Advanced Settings (Hidden by default for non-expert users!) */}
      {expertMode && (
        <>
          {/* Scope + Studio + Model Engine Binding */}
          <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <Brain className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
                <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                  {lang === 'zh' ? '高级引擎与区域' : 'Engine & Scope (Expert)'}
                </span>
              </div>
              <button
                type="button"
                onClick={onCustomizeWorkflow}
                className="inline-flex items-center gap-1 text-[11px] text-blue-600 dark:text-cyan-400 hover:underline cursor-pointer"
              >
                <Wrench className="w-3 h-3" />
                <span>{lang === 'zh' ? '工作流编排' : 'Studio'}</span>
              </button>
            </div>

            <div className="space-y-1">
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {lang === 'zh' ? '分割引擎（经典算法 / 已训练 AI / 导入 ONNX）' : 'Segmentation Engine'}
              </div>
              <select
                value={activeBoundModel}
                onChange={(e) => {
                  const ref = e.target.value;
                  if (!ref) {
                    onUnbindModel();
                    return;
                  }
                  if (modelStep) {
                    onChangeModelRef(modelStep.id, ref);
                  } else {
                    onBindModel(ref);
                  }
                }}
                aria-label={lang === 'zh' ? '选择分割引擎' : 'Select segmentation engine'}
                className="w-full rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:border-blue-500 dark:focus:border-cyan-500 cursor-pointer"
              >
                <option value="">
                  {lang === 'zh' ? '— 经典算法（不使用 AI 模型）—' : '— Classical pipeline (no AI model) —'}
                </option>
                {models.map((m) => (
                  <option key={m.ref} value={m.ref}>
                    {m.isLocalTrained ? '★ [DL] ' : ''}
                    {lang === 'zh' ? m.nameZh : m.nameEn} ({m.ref})
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-1.5 pt-1">
              <button
                type="button"
                onClick={() => onChangeToolMode(toolMode === 'roi' ? 'pan' : 'roi')}
                className={`flex-1 inline-flex items-center justify-center gap-1.5 rounded border px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  toolMode === 'roi' || roi
                    ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                    : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                }`}
              >
                <Crop className="w-3.5 h-3.5" />
                <span>
                  {roi
                    ? `ROI ${roi.width}×${roi.height}`
                    : lang === 'zh'
                      ? '限定分析 ROI'
                      : 'Scope Analysis ROI'}
                </span>
              </button>
              {roi && (
                <button
                  type="button"
                  onClick={() => onChangeRoi(null)}
                  className="p-1 rounded border border-slate-200 dark:border-slate-700 text-slate-400 hover:text-rose-500 cursor-pointer"
                  title={lang === 'zh' ? '清除 ROI' : 'Clear ROI'}
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </section>

          {/* Full Recipe Step Parameters: Pre-processing + Segmentation + Filter */}
          <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                {lang === 'zh' ? '配方全流程参数' : 'Recipe Parameters (Expert)'}
              </span>
              {selectedStepId && (
                <button
                  type="button"
                  onClick={() => onSelectStepId(null)}
                  className="text-[10.5px] text-blue-600 dark:text-cyan-400 hover:underline cursor-pointer"
                >
                  {lang === 'zh' ? '回到最终结果' : 'Show Final'}
                </button>
              )}
            </div>

            {recipe.steps.length === 0 ? (
              <div className="text-[11px] text-slate-500 dark:text-slate-400 py-1">
                {lang === 'zh'
                  ? '当前为纯手工模式，请从上方选择一个配方。'
                  : 'Manual mode active — pick a recipe above.'}
              </div>
            ) : (
              <div className="space-y-3">
                {preprocessSteps.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      {lang === 'zh' ? '预处理 · Pre-processing' : 'Pre-processing'}
                    </div>
                    {preprocessSteps.map(renderStepCard)}
                  </div>
                )}

                {segAndFilterSteps.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      {lang === 'zh' ? '分割与过滤 · Segmentation & Filter' : 'Segmentation & Filter'}
                    </div>
                    {segAndFilterSteps.map(renderStepCard)}
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Performance Telemetry */}
          {result && result.stepPreviews.length > 0 && (
            <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 overflow-hidden">
              <button
                type="button"
                onClick={() => setShowPerf((v) => !v)}
                className="w-full flex items-center justify-between px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800/50 cursor-pointer"
              >
                <span className="flex items-center gap-1.5">
                  {showPerf ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                  <span>{lang === 'zh' ? '各步骤耗时分布' : 'Step Performance'}</span>
                </span>
                <span className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400 tabular-nums">
                  {result.durationMs.toFixed(0)} ms
                </span>
              </button>
              {showPerf && (
                <div className="px-3 pb-3 border-t border-slate-100 dark:border-slate-800 pt-2">
                  <WorkflowPerformanceDashboard
                    result={result}
                    lang={lang}
                    selectedStepId={selectedStepId}
                    onSelectStepId={onSelectStepId}
                    onCompareStages={onCompareWorkflowStages}
                  />
                </div>
              )}
            </section>
          )}
        </>
      )}
    </div>
  );
}
