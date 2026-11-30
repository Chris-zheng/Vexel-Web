import { useState } from 'react';
import {
  BookmarkPlus,
  Check,
  Columns2,
  FastForward,
  Microscope,
  Sparkles,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import type { Lang, UnifiedRecipe } from '../types/vexel';
import {
  BUILTIN_RECIPES,
  UNRECOGNIZED_MANUAL_RECIPE_ID,
} from '../engine/operators';
import {
  SKIPPABLE_WORKFLOW_STEPS,
  WORKFLOW_STEPS,
  type PrepSubTabId,
  type WorkflowStageId,
} from '../engine/uiPreferences';

interface WorkflowStepperBarProps {
  lang: Lang;
  specimenName: string;
  specimenDims: string;
  onClickSpecimen: () => void;
  activeStep: WorkflowStageId;
  skippedSteps: ReadonlySet<WorkflowStageId>;
  doneSteps: ReadonlySet<WorkflowStageId>;
  prepSubTab: PrepSubTabId;
  onSelectStep: (step: WorkflowStageId) => void;
  onSkipStep: () => void;
  onSelectPrepSubTab: (sub: PrepSubTabId) => void;
  activePrepOps: ReadonlySet<string>;
  onToggleQuickPrep: (op: string) => void;
  activeRecipe: UnifiedRecipe;
  savedWorkflows: UnifiedRecipe[];
  onSelectWorkflow: (wfId: string) => void;
  onSaveCustomWorkflow: (name: string) => void;
  hasCompareableStages: boolean;
  compareStagesOn: boolean;
  onToggleCompareStages: () => void;
  splitCompareOn: boolean;
  onToggleSplitCompare: () => void;
  livePreviewOn: boolean;
  onToggleLivePreview: () => void;
  hasAnyOverlay: boolean;
  onClearAllResults: () => void;
  onOpenAiCommand: () => void;
}

const PREP_SUBTABS: Array<{ id: PrepSubTabId; zh: string; en: string }> = [
  { id: 'calibration', zh: '校准', en: 'Calibration' },
  { id: 'databar', zh: '信息栏裁切', en: 'Data Bar' },
  { id: 'enhance', zh: '图像增强', en: 'Enhancement' },
];

const QUICK_PREP_ITEMS: Array<{ op: string; zh: string; en: string; tipZh: string; tipEn: string }> = [
  {
    op: 'sem.destripe',
    zh: '去条纹',
    en: 'Destripe',
    tipZh: '抑制扫描线水平条纹伪影',
    tipEn: 'Suppress horizontal scan-line striping artifacts',
  },
  {
    op: 'sem.flatten_bg',
    zh: '均一化',
    en: 'Flatten BG',
    tipZh: '扣除低频光照与背景漂移',
    tipEn: 'Remove low-frequency illumination drift',
  },
  {
    op: 'sem.denoise',
    zh: '降噪',
    en: 'Denoise',
    tipZh: '抑制散粒噪声同时保留主要边缘',
    tipEn: 'Suppress shot noise while preserving edges',
  },
  {
    op: 'preprocess.multiscale_fusion',
    zh: '多尺度融合',
    en: 'Multi-Scale',
    tipZh: '多尺度自适应对比度融合，改善低对比度样本分割',
    tipEn: 'Adaptive multi-scale contrast fusion for low-contrast specimens',
  },
];

export function WorkflowStepperBar({
  lang,
  specimenName,
  specimenDims,
  onClickSpecimen,
  activeStep,
  skippedSteps,
  doneSteps,
  prepSubTab,
  onSelectStep,
  onSkipStep,
  onSelectPrepSubTab,
  activePrepOps,
  onToggleQuickPrep,
  activeRecipe,
  savedWorkflows,
  onSelectWorkflow,
  onSaveCustomWorkflow,
  hasCompareableStages,
  compareStagesOn,
  onToggleCompareStages,
  splitCompareOn,
  onToggleSplitCompare,
  livePreviewOn,
  onToggleLivePreview,
  hasAnyOverlay,
  onClearAllResults,
  onOpenAiCommand,
}: WorkflowStepperBarProps) {
  const canSkip = SKIPPABLE_WORKFLOW_STEPS.has(activeStep);
  const [saveOpen, setSaveOpen] = useState(false);
  const [customName, setCustomName] = useState('');

  const submitSave = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = customName.trim();
    if (!trimmed) return;
    onSaveCustomWorkflow(trimmed);
    setCustomName('');
    setSaveOpen(false);
  };

  return (
    <div className="shrink-0 border-b border-slate-200 dark:border-slate-800 bg-slate-50/90 dark:bg-[#0D1320] select-none z-20">
      {/* Single Unified Workbench Control Row: Specimen | 5-Step Flow | Recipe + Compare + AI */}
      <div className="px-3 py-1.5 flex items-center justify-between gap-2 overflow-x-auto">
        {/* Left: Compact Active Specimen Switcher */}
        <button
          type="button"
          onClick={onClickSpecimen}
          title={
            lang === 'zh'
              ? '点击切换样本或导入新图像'
              : 'Click to switch specimen or import a new image'
          }
          className="h-7 max-w-[190px] xl:max-w-[230px] px-2 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-left flex items-center gap-1.5 min-w-0 shrink-0 cursor-pointer transition-colors"
        >
          <Microscope className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400 shrink-0" />
          <span className="font-mono text-[11px] font-semibold text-slate-900 dark:text-slate-100 truncate">
            {specimenName}
          </span>
          <span className="hidden 2xl:inline font-mono text-[10px] text-slate-400 shrink-0 tabular-nums">
            {specimenDims}
          </span>
        </button>

        {/* Center: Single Source of Truth 5-Step Skippable Workflow */}
        <div className="flex items-center gap-0.5 shrink-0">
          {WORKFLOW_STEPS.map((step, idx) => {
            const isActive = activeStep === step.id;
            const isDone = doneSteps.has(step.id);
            const isSkipped = !isDone && skippedSteps.has(step.id);
            return (
              <div key={step.id} className="flex items-center gap-0.5 shrink-0">
                {idx > 0 && (
                  <span className="text-[10.5px] text-slate-400 dark:text-slate-600 px-0.5" aria-hidden="true">
                    →
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => onSelectStep(step.id)}
                  title={lang === 'zh' ? step.tipZh : step.tipEn}
                  className={`h-7 px-2 rounded-md text-[11.5px] font-medium whitespace-nowrap shrink-0 flex items-center gap-1 transition-colors cursor-pointer ${
                    isActive
                      ? 'bg-blue-600 text-white dark:bg-cyan-500 dark:text-slate-950 font-semibold'
                      : isDone
                      ? 'text-emerald-700 dark:text-emerald-300 bg-emerald-50/80 dark:bg-emerald-950/40 hover:bg-emerald-100/80 dark:hover:bg-emerald-950/70'
                      : isSkipped
                      ? 'text-slate-400 dark:text-slate-500 hover:text-slate-700 dark:hover:text-slate-300'
                      : 'text-slate-700 dark:text-slate-300 hover:bg-slate-200/70 dark:hover:bg-slate-800'
                  }`}
                >
                  <span>{lang === 'zh' ? step.labelZh : step.labelEn}</span>
                  {isDone && !isActive && <Check className="w-3 h-3 shrink-0" />}
                  {isSkipped && !isActive && (
                    <span className="text-[10.5px] font-mono opacity-80" aria-label="skipped">
                      ↷
                    </span>
                  )}
                </button>
              </div>
            );
          })}

          {canSkip && (
            <button
              type="button"
              onClick={onSkipStep}
              title={lang === 'zh' ? '跳过当前步骤（Alt+S）' : 'Skip current step (Alt+S)'}
              className="ml-1 h-7 px-2 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-[11px] font-medium text-slate-600 dark:text-slate-300 flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
            >
              <FastForward className="w-3 h-3" />
              <span className="hidden xl:inline">{lang === 'zh' ? '跳过' : 'Skip'}</span>
            </button>
          )}
        </div>

        {/* Right: Workflow Recipe + Compare Stages + Live + Clear + Ctrl+K AI */}
        <div className="flex items-center gap-1.5 shrink-0">
          {!saveOpen ? (
            <div className="flex items-center gap-1">
              <select
                aria-label={lang === 'zh' ? '选择图像处理工作流' : 'Select image processing workflow'}
                value={activeRecipe.id}
                onChange={(e) => onSelectWorkflow(e.target.value)}
                className="h-7 max-w-[175px] xl:max-w-[210px] px-2 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-[11.5px] font-medium text-slate-900 dark:text-slate-100 truncate cursor-pointer focus:outline-none hover:border-blue-500 dark:hover:border-cyan-400"
              >
                <optgroup label={lang === 'zh' ? '内置工作流' : 'Built-in Workflows'}>
                  {BUILTIN_RECIPES.map((r) => (
                    <option key={r.id} value={r.id}>
                      {lang === 'zh' ? r.nameZh : r.nameEn}
                    </option>
                  ))}
                  <option value={UNRECOGNIZED_MANUAL_RECIPE_ID}>
                    {lang === 'zh' ? '纯手工测量 / 标注' : 'Manual Measure / Annotate'}
                  </option>
                </optgroup>
                {savedWorkflows.length > 0 && (
                  <optgroup label={lang === 'zh' ? '已保存工作流' : 'Saved Workflows'}>
                    {savedWorkflows.map((w) => (
                      <option key={w.id} value={w.id}>
                        ★ {w.name}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
              <button
                type="button"
                onClick={() => setSaveOpen(true)}
                title={lang === 'zh' ? '另存为自定义工作流' : 'Save as custom workflow'}
                className="h-7 w-7 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-600 dark:text-slate-300 flex items-center justify-center shrink-0 cursor-pointer"
              >
                <BookmarkPlus className="w-3.5 h-3.5" />
              </button>
            </div>
          ) : (
            <form onSubmit={submitSave} className="flex items-center gap-1">
              <input
                type="text"
                autoFocus
                value={customName}
                onChange={(e) => setCustomName(e.target.value)}
                placeholder={lang === 'zh' ? '工作流名称…' : 'Workflow name…'}
                className="h-7 w-32 px-2 rounded-md border border-blue-500 dark:border-cyan-400 bg-white dark:bg-slate-950 text-[11.5px] text-slate-900 dark:text-slate-100 focus:outline-none"
              />
              <button
                type="submit"
                disabled={!customName.trim()}
                className="h-7 px-2 rounded-md bg-blue-600 dark:bg-cyan-500 text-white dark:text-slate-950 text-[11px] font-semibold disabled:opacity-45 cursor-pointer"
              >
                <Check className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setSaveOpen(false)}
                className="h-7 w-7 rounded-md border border-slate-300 dark:border-slate-700 text-slate-500 flex items-center justify-center cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </form>
          )}

          {hasCompareableStages && (
            <button
              type="button"
              onClick={onToggleCompareStages}
              aria-pressed={compareStagesOn}
              title={
                lang === 'zh'
                  ? '并排对比工作流任意两个阶段的中间输出图像'
                  : 'Compare any two workflow stages side by side'
              }
              className={`h-7 px-2 rounded-md border text-[11.5px] font-medium flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                compareStagesOn
                  ? 'border-blue-600 dark:border-cyan-400 bg-blue-600/15 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-200 font-semibold'
                  : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200 hover:border-blue-500 dark:hover:border-cyan-400'
              }`}
            >
              <Columns2 className="w-3.5 h-3.5 shrink-0" />
              <span>{lang === 'zh' ? '对比阶段' : 'Compare Stages'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={onToggleLivePreview}
            title={
              lang === 'zh'
                ? '修改参数或滚轮调阈值时实时更新图像'
                : 'Update preview live when tuning parameters'
            }
            className={`h-7 px-2 rounded-md border text-[11.5px] font-medium flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
              livePreviewOn
                ? 'border-blue-600/50 dark:border-cyan-400/50 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-500 dark:text-slate-400'
            }`}
          >
            <Zap className="w-3 h-3" />
            <span className="hidden 2xl:inline">{lang === 'zh' ? '实时' : 'Live'}</span>
          </button>

          {hasAnyOverlay && (
            <button
              type="button"
              onClick={onClearAllResults}
              title={
                lang === 'zh'
                  ? '清空当前图片全部结果与叠加层（Ctrl+Shift+Delete，可撤销）'
                  : 'Clear all results & overlays (Ctrl+Shift+Delete, undoable)'
              }
              className="h-7 px-2 rounded-md border border-rose-300/80 dark:border-rose-500/40 bg-rose-50/70 dark:bg-rose-950/35 hover:bg-rose-100 dark:hover:bg-rose-950/60 text-[11.5px] font-medium text-rose-700 dark:text-rose-300 flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
            >
              <Trash2 className="w-3 h-3" />
              <span className="hidden xl:inline">{lang === 'zh' ? '清空' : 'Clear'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={onOpenAiCommand}
            title={lang === 'zh' ? '打开 AI 自然语言指令面板（Ctrl+K）' : 'Open AI command palette (Ctrl+K)'}
            className="h-7 px-2.5 rounded-md border border-blue-500/60 dark:border-cyan-400/60 bg-blue-50/80 dark:bg-cyan-500/15 hover:bg-blue-100/80 dark:hover:bg-cyan-500/25 text-blue-700 dark:text-cyan-200 text-[11.5px] font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            <span>AI</span>
            <kbd className="hidden xl:inline font-mono text-[10px] opacity-75">Ctrl+K</kbd>
          </button>
        </div>
      </div>

      {/* Contextual Preprocess Sub-Bar (shown only when Step 2 Preprocess is active) */}
      {activeStep === 'preprocess' && (
        <div className="px-3 py-1.5 border-t border-slate-200/80 dark:border-slate-800/80 bg-white/70 dark:bg-[#0B0E17]/80 flex items-center justify-between gap-3 overflow-x-auto text-[11.5px]">
          <div className="flex items-center gap-3 shrink-0">
            <div className="flex items-center gap-1.5 text-slate-500 dark:text-slate-400">
              {PREP_SUBTABS.map((sub, i) => {
                const active = prepSubTab === sub.id;
                return (
                  <div key={sub.id} className="flex items-center gap-1.5">
                    {i > 0 && <span aria-hidden="true">·</span>}
                    <button
                      type="button"
                      onClick={() => onSelectPrepSubTab(sub.id)}
                      className={`whitespace-nowrap cursor-pointer transition-colors ${
                        active
                          ? 'text-blue-600 dark:text-cyan-400 font-semibold underline underline-offset-4'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      {lang === 'zh' ? sub.zh : sub.en}
                    </button>
                  </div>
                );
              })}
            </div>

            <span className="h-3.5 w-px bg-slate-200 dark:bg-slate-800" aria-hidden="true" />

            <div className="flex items-center gap-1.5">
              {QUICK_PREP_ITEMS.map((item) => {
                const on = activePrepOps.has(item.op);
                return (
                  <button
                    key={item.op}
                    type="button"
                    onClick={() => onToggleQuickPrep(item.op)}
                    title={lang === 'zh' ? item.tipZh : item.tipEn}
                    className={`h-6 px-2 rounded border text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                      on
                        ? 'border-blue-600/60 dark:border-cyan-400/60 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-200 font-semibold'
                        : 'border-slate-200 dark:border-slate-700/80 bg-transparent text-slate-600 dark:text-slate-300 hover:border-slate-400 dark:hover:border-slate-500'
                    }`}
                  >
                    {on ? '✓ ' : ''}
                    {lang === 'zh' ? item.zh : item.en}
                  </button>
                );
              })}
            </div>
          </div>

          <button
            type="button"
            onClick={onToggleSplitCompare}
            title={
              lang === 'zh'
                ? '开启原图与处理结果左右分屏卷帘（Shift+B）'
                : 'Toggle draggable Before/After split curtain (Shift+B)'
            }
            className={`h-6 px-2 rounded border text-[11px] font-medium flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
              splitCompareOn
                ? 'border-amber-500/60 bg-amber-50 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300'
                : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-slate-400'
            }`}
          >
            <Columns2 className="w-3 h-3" />
            <span>{lang === 'zh' ? '对比卷帘 (Shift+B)' : 'Split Curtain (Shift+B)'}</span>
          </button>
        </div>
      )}
    </div>
  );
}
