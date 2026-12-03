import { ArrowLeft, ArrowRight, SlidersHorizontal } from 'lucide-react';
import type {
  AnnotationStroke, Calibration, HumanCorrection, Lang, ManualMeasurement, ModelCard,
  PlanProposal, PromptPoint, RoiRect, RunResult, RunVersionSnapshot, Specimen,
  ToolMode, TrainingRoiBox, UnifiedRecipe, VolumeAnalysisResult,
} from '../types/vexel';
import type { TrainedLocalModel } from '../engine/mlRuntime';
import type { PersistedOnnxModel } from '../engine/modelStore';
import { nextWorkflowStep, prevWorkflowStep, type WorkflowStageId } from '../engine/uiPreferences';
import {
  suggestCorrectionsFromAnomalies, type CorrectionSuggestion, type SuggestedParamFix,
} from '../engine/anomalySuggestions';
import { ImportStepPanel } from './inspector/ImportStepPanel';
import { PreprocessStepPanel } from './inspector/PreprocessStepPanel';
import { MeasureStepPanel } from './inspector/MeasureStepPanel';
import { SegmentStepPanel } from './inspector/SegmentStepPanel';
import { ReportStepPanel, type ResultsSubTab } from './inspector/ReportStepPanel';

export type WorkbenchStage = 'import' | 'workflow' | 'model' | 'results';
export type { ResultsSubTab, CorrectionSuggestion, SuggestedParamFix };
export { suggestCorrectionsFromAnomalies };

const STEP_META: Record<WorkflowStageId, { num: string; zh: string; en: string }> = {
  import: { num: '01', zh: '导入', en: 'Import' },
  preprocess: { num: '02', zh: '预处理', en: 'Preprocess' },
  measure: { num: '03', zh: '测量', en: 'Measure' },
  segment: { num: '04', zh: '分割', en: 'Segment' },
  report: { num: '05', zh: '报告', en: 'Report' },
};

export interface InspectorPanelProps {
  activeStep: WorkflowStageId;
  onSelectWorkflowStep: (step: WorkflowStageId) => void;
  expertMode: boolean;
  onToggleExpertMode: () => void;
  specimen: Specimen;
  specimens: Specimen[];
  onSwitchSpecimen: (id: string) => void;
  onTriggerUpload: () => void;
  onDropFile: (file: File) => void;
  autoRunOnImport: boolean;
  onToggleAutoRunOnImport: () => void;
  pendingCropDraft: { cropPx: number; barPosition: 'bottom' | 'top' | 'none' };
  manualCalLine?: { p1: [number, number]; p2: [number, number]; lengthPx: number; snapped?: boolean } | null;
  onClearManualCalLine?: () => void;
  onUpdatePendingCropDraft: (draft: { cropPx: number; barPosition: 'bottom' | 'top' | 'none' }) => void;
  onConfirmInfoBarCrop: (cropPx: number, barPosition: 'bottom' | 'top' | 'none') => void;
  onRevertInfoBarCrop: () => void;
  savedWorkflows: UnifiedRecipe[];
  onSelectWorkflow: (workflowId: string, runNow?: boolean) => void;
  onSaveCustomWorkflow: (name: string) => void;
  onRunActiveWorkflow: () => void;
  recipe: UnifiedRecipe;
  plan?: PlanProposal | null;
  result: RunResult | null;
  lang: Lang;
  resultsSubTab: ResultsSubTab;
  onChangeResultsSubTab: (sub: ResultsSubTab) => void;
  selectedStepId: string | null;
  onSelectStepId: (stepId: string | null) => void;
  selectedObjectId: number | null;
  onSelectObject: (id: number | null) => void;
  onConfirmCalibration: () => void;
  onUpdateCalibration: (cal: Calibration) => void;
  onCustomizeWorkflow: () => void;
  onTogglePreprocessOp: (op: string) => void;
  onUpdateStepParam: (stepId: string, key: string, value: number | boolean | string) => void;
  onResetStepParams: (stepId: string) => void;
  onToggleStepEnabled: (stepId: string) => void;
  onChangeModelRef: (stepId: string, modelRef: string) => void;
  models: ModelCard[];
  activeModelRef?: string;
  onBindModel: (modelRef: string) => void;
  onUnbindModel: () => void;
  onRefineRecipeWithTrainedModel: (trained: TrainedLocalModel, saveMode: 'update' | 'save_as_new', newRecipeName?: string) => void;
  onRefineRecipeWithOnnxModel?: (record: PersistedOnnxModel, saveMode: 'update' | 'save_as_new', newRecipeName?: string, metrics?: { meanIoU?: number; macroF1?: number; durationMs?: number }) => void;
  pythonBridge?: { baseUrl: string; engineMode: 'web' | 'python'; connected: boolean };
  classificationEnabled: boolean;
  onToggleClassification: () => void;
  onToggleAutoAdaptParams: () => void;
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
  brushClassId: number;
  onChangeBrushClassId: (cid: number) => void;
  brushRadius: number;
  onChangeBrushRadius: (r: number) => void;
  corrections: HumanCorrection[];
  onAddCorrection: (corr: Omit<HumanCorrection, 'id' | 'timestamp'>) => void;
  onClearCorrections: () => void;
  onApplySuggestedFix?: (suggestions: CorrectionSuggestion[]) => void;
  measurements: ManualMeasurement[];
  onDeleteMeasurement: (id: string) => void;
  onClearMeasurements: () => void;
  strokes: AnnotationStroke[];
  onClearStrokes: () => void;
  prompts: PromptPoint[];
  onClearPrompts: () => void;
  runHistory: RunVersionSnapshot[];
  onGenerateComparisonBaseline: () => void;
  onExportVexflow: () => void;
  onExportReproducePy: () => void;
  onOpen3DStudio?: () => void;
  volumeAnalysis?: VolumeAnalysisResult | null;
  onCompareWorkflowStages?: (leftStageId: string, rightStageId: string) => void;
}

/**
 * QuPath / Napari-inspired 1-to-1 Right-Side Workflow Inspector.
 * Features a persistent Expert Mode switch in the header so novice users stay uncluttered
 * while advanced users can expose all Pre-processing / Segmentation / Filter parameters.
 */
export function InspectorPanel(props: InspectorPanelProps) {
  const { activeStep, onSelectWorkflowStep, expertMode, onToggleExpertMode, specimen, lang } = props;
  const meta = STEP_META[activeStep];
  const prevStep = prevWorkflowStep(activeStep);
  const nextStep = nextWorkflowStep(activeStep);
  const showExpertToggle = activeStep === 'preprocess' || activeStep === 'segment';

  return (
    <aside className="w-[336px] lg:w-[368px] shrink-0 border-l border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-[#0D1320] flex flex-col min-h-0">
      {/* Compact Single-Line Step Header + Global Expert Mode Switch */}
      <div className="shrink-0 h-9 px-3 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0B0E17] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-mono text-[11px] font-semibold text-blue-600 dark:text-cyan-400 tabular-nums">
            {meta.num}
          </span>
          <h2 className="text-xs font-semibold text-slate-900 dark:text-slate-100 truncate">
            {lang === 'zh' ? meta.zh : meta.en}
          </h2>
        </div>

        {showExpertToggle ? (
          <button
            type="button"
            onClick={onToggleExpertMode}
            title={
              lang === 'zh'
                ? '开启后可手动调节所有底层算子参数；关闭时隐藏技术滑块'
                : 'Show or hide low-level operator parameter sliders'
            }
            className={`h-6 px-2 rounded border text-[10.5px] font-medium flex items-center gap-1 transition-colors cursor-pointer shrink-0 ${
              expertMode
                ? 'border-blue-600 dark:border-cyan-400 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 text-slate-600 dark:text-slate-400 hover:border-blue-500/50 dark:hover:border-cyan-500/50'
            }`}
          >
            <SlidersHorizontal className="w-3 h-3" />
            <span>{lang === 'zh' ? '专家模式' : 'Expert'}</span>
          </button>
        ) : (
          <span
            className={`text-[10.5px] font-mono tabular-nums truncate ${
              specimen.calibration.confirmed
                ? 'text-emerald-600 dark:text-emerald-400'
                : 'text-amber-600 dark:text-amber-400'
            }`}
          >
            {specimen.calibration.confirmed
              ? `${specimen.calibration.pixelSize < 0.01 ? specimen.calibration.pixelSize.toExponential(1) : specimen.calibration.pixelSize.toFixed(3)} ${specimen.calibration.spaceUnit}/px`
              : lang === 'zh'
                ? '未标定 (px)'
                : 'Uncalibrated'}
          </span>
        )}
      </div>

      {/* Dedicated 1-to-1 Step Content */}
      <div className="flex-1 overflow-y-auto p-3">
        {activeStep === 'import' && (
          <ImportStepPanel
            specimen={specimen}
            specimens={props.specimens}
            lang={lang}
            autoRunOnImport={props.autoRunOnImport}
            onToggleAutoRunOnImport={props.onToggleAutoRunOnImport}
            onSwitchSpecimen={props.onSwitchSpecimen}
            onTriggerUpload={props.onTriggerUpload}
            onDropFile={props.onDropFile}
          />
        )}

        {activeStep === 'preprocess' && (
          <PreprocessStepPanel
            specimen={specimen}
            recipe={props.recipe}
            lang={lang}
            expertMode={expertMode}
            toolMode={props.toolMode}
            onChangeToolMode={props.onChangeToolMode}
            manualCalLine={props.manualCalLine}
            onClearManualCalLine={props.onClearManualCalLine}
            onConfirmCalibration={props.onConfirmCalibration}
            onUpdateCalibration={props.onUpdateCalibration}
            pendingCropDraft={props.pendingCropDraft}
            onUpdatePendingCropDraft={props.onUpdatePendingCropDraft}
            onConfirmInfoBarCrop={props.onConfirmInfoBarCrop}
            onRevertInfoBarCrop={props.onRevertInfoBarCrop}
            onTogglePreprocessOp={props.onTogglePreprocessOp}
            onToggleStepEnabled={props.onToggleStepEnabled}
            onUpdateStepParam={props.onUpdateStepParam}
            onResetStepParams={props.onResetStepParams}
          />
        )}

        {activeStep === 'measure' && (
          <MeasureStepPanel
            lang={lang}
            toolMode={props.toolMode}
            onChangeToolMode={props.onChangeToolMode}
            measurements={props.measurements}
            onDeleteMeasurement={props.onDeleteMeasurement}
            onClearMeasurements={props.onClearMeasurements}
            strokes={props.strokes}
            onClearStrokes={props.onClearStrokes}
            prompts={props.prompts}
            onClearPrompts={props.onClearPrompts}
            brushClassId={props.brushClassId}
            onChangeBrushClassId={props.onChangeBrushClassId}
            brushRadius={props.brushRadius}
            onChangeBrushRadius={props.onChangeBrushRadius}
          />
        )}

        {activeStep === 'segment' && (
          <SegmentStepPanel
            specimen={specimen}
            recipe={props.recipe}
            savedWorkflows={props.savedWorkflows}
            result={props.result}
            lang={lang}
            expertMode={expertMode}
            models={props.models}
            activeModelRef={props.activeModelRef}
            toolMode={props.toolMode}
            onChangeToolMode={props.onChangeToolMode}
            roi={props.roi}
            onChangeRoi={props.onChangeRoi}
            trainingRois={props.trainingRois}
            activeTrainingRoiId={props.activeTrainingRoiId}
            onSelectTrainingRoi={props.onSelectTrainingRoi}
            onRemoveTrainingRoi={props.onRemoveTrainingRoi}
            onClearTrainingRois={props.onClearTrainingRois}
            onReimportRoiContours={props.onReimportRoiContours}
            strokes={props.strokes}
            onClearStrokes={props.onClearStrokes}
            prompts={props.prompts}
            onClearPrompts={props.onClearPrompts}
            brushClassId={props.brushClassId}
            onChangeBrushClassId={props.onChangeBrushClassId}
            brushRadius={props.brushRadius}
            onChangeBrushRadius={props.onChangeBrushRadius}
            corrections={props.corrections}
            selectedStepId={props.selectedStepId}
            onSelectStepId={props.onSelectStepId}
            onSelectWorkflow={props.onSelectWorkflow}
            onSaveCustomWorkflow={props.onSaveCustomWorkflow}
            onRunActiveWorkflow={props.onRunActiveWorkflow}
            onCustomizeWorkflow={props.onCustomizeWorkflow}
            onToggleStepEnabled={props.onToggleStepEnabled}
            onUpdateStepParam={props.onUpdateStepParam}
            onResetStepParams={props.onResetStepParams}
            onChangeModelRef={props.onChangeModelRef}
            onBindModel={props.onBindModel}
            onUnbindModel={props.onUnbindModel}
            onRefineRecipeWithTrainedModel={props.onRefineRecipeWithTrainedModel}
            onRefineRecipeWithOnnxModel={props.onRefineRecipeWithOnnxModel}
            pythonBridge={props.pythonBridge}
            onCompareWorkflowStages={props.onCompareWorkflowStages}
            classificationEnabled={props.classificationEnabled}
            onToggleClassification={props.onToggleClassification}
            onToggleAutoAdaptParams={props.onToggleAutoAdaptParams}
          />
        )}

        {activeStep === 'report' && (
          <ReportStepPanel
            specimen={specimen}
            recipe={props.recipe}
            result={props.result}
            lang={lang}
            resultsSubTab={props.resultsSubTab}
            onChangeResultsSubTab={props.onChangeResultsSubTab}
            selectedObjectId={props.selectedObjectId}
            onSelectObject={props.onSelectObject}
            corrections={props.corrections}
            onAddCorrection={props.onAddCorrection}
            onClearCorrections={props.onClearCorrections}
            onApplySuggestedFix={props.onApplySuggestedFix}
            runHistory={props.runHistory}
            onGenerateComparisonBaseline={props.onGenerateComparisonBaseline}
            onRunActiveWorkflow={props.onRunActiveWorkflow}
            onExportVexflow={props.onExportVexflow}
            onExportReproducePy={props.onExportReproducePy}
            onOpen3DStudio={props.onOpen3DStudio}
            volumeAnalysis={props.volumeAnalysis}
            classificationEnabled={props.classificationEnabled}
            onToggleClassification={props.onToggleClassification}
          />
        )}
      </div>

      {/* Persistent Step-by-Step Navigation Footer */}
      <div className="shrink-0 px-3 py-2 border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0B0E17] flex items-center justify-between gap-2">
        {prevStep ? (
          <button
            type="button"
            onClick={() => onSelectWorkflowStep(prevStep)}
            className="h-8 px-2.5 rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-700 dark:text-slate-200 text-xs font-medium flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors"
          >
            <ArrowLeft className="w-3.5 h-3.5 shrink-0" />
            <span>{lang === 'zh' ? STEP_META[prevStep].zh : STEP_META[prevStep].en}</span>
          </button>
        ) : (
          <span />
        )}

        {nextStep ? (
          <button
            type="button"
            onClick={() => onSelectWorkflowStep(nextStep)}
            className="h-8 px-3 rounded bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors"
          >
            <span>
              {lang === 'zh'
                ? `下一步：${STEP_META[nextStep].zh}`
                : `Next: ${STEP_META[nextStep].en}`}
            </span>
            <ArrowRight className="w-3.5 h-3.5 shrink-0" />
          </button>
        ) : (
          <span className="text-[11px] font-mono text-emerald-600 dark:text-emerald-400">
            ✓ {lang === 'zh' ? '流程已完成' : 'Workflow complete'}
          </span>
        )}
      </div>
    </aside>
  );
}
