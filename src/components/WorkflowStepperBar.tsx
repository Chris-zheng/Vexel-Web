import {
  Check,
  Columns2,
  FastForward,
  Microscope,
  Sparkles,
  SplitSquareHorizontal,
  Trash2,
  Upload,
} from 'lucide-react';
import type { Lang, Specimen } from '../types/vexel';
import {
  SKIPPABLE_WORKFLOW_STEPS,
  WORKFLOW_STEPS,
  type WorkflowStageId,
} from '../engine/uiPreferences';

interface WorkflowStepperBarProps {
  lang: Lang;
  specimen: Specimen;
  specimens: Specimen[];
  onSwitchSpecimen: (id: string) => void;
  onTriggerUpload: () => void;
  activeStep: WorkflowStageId;
  skippedSteps: ReadonlySet<WorkflowStageId>;
  doneSteps: ReadonlySet<WorkflowStageId>;
  onSelectStep: (step: WorkflowStageId) => void;
  onSkipStep: () => void;
  hasCompareableStages: boolean;
  compareStagesOn: boolean;
  onToggleCompareStages: () => void;
  splitCompareOn: boolean;
  onToggleSplitCompare: () => void;
  hasAnyOverlay: boolean;
  onClearAllResults: () => void;
  onOpenAiCommand: () => void;
}

/**
 * Single-Row QuPath-style Workflow Ribbon.
 * Left: Specimen quick-switcher + upload.
 * Center: 5-step guided pipeline (1 Import -> 2 Preprocess -> 3 Measure -> 4 Segment -> 5 Report).
 * Right: Global viewport compare actions + Clear + Ctrl+K AI palette.
 * Zero duplicate recipe dropdowns, zero redundant 2nd-row sub-bars.
 */
export function WorkflowStepperBar({
  lang,
  specimen,
  specimens,
  onSwitchSpecimen,
  onTriggerUpload,
  activeStep,
  skippedSteps,
  doneSteps,
  onSelectStep,
  onSkipStep,
  hasCompareableStages,
  compareStagesOn,
  onToggleCompareStages,
  splitCompareOn,
  onToggleSplitCompare,
  hasAnyOverlay,
  onClearAllResults,
  onOpenAiCommand,
}: WorkflowStepperBarProps) {
  const canSkip = SKIPPABLE_WORKFLOW_STEPS.has(activeStep);

  return (
    <div className="h-10 shrink-0 border-b border-slate-200 dark:border-slate-800 bg-slate-50/95 dark:bg-[#0D1320] px-3 flex items-center justify-between gap-3 select-none z-20 overflow-x-auto">
      {/* Left: QuPath-style Specimen Quick-Switcher */}
      <div className="flex items-center gap-1 shrink-0">
        <div className="flex items-center h-7 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-2 gap-1.5 max-w-[215px]">
          <Microscope className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400 shrink-0" />
          <select
            aria-label={lang === 'zh' ? '切换当前样本' : 'Switch active specimen'}
            value={specimen.id}
            onChange={(e) => onSwitchSpecimen(e.target.value)}
            className="bg-transparent text-[11.5px] font-mono font-medium text-slate-900 dark:text-slate-100 truncate focus:outline-none cursor-pointer max-w-[165px]"
          >
            {specimens.map((sp) => (
              <option
                key={sp.id}
                value={sp.id}
                className="bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100"
              >
                {sp.name} ({sp.width}×{sp.height})
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          onClick={onTriggerUpload}
          title={lang === 'zh' ? '导入本地图像' : 'Import local image'}
          className="h-7 w-7 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-600 dark:text-slate-300 hover:text-blue-600 dark:hover:text-cyan-300 flex items-center justify-center shrink-0 cursor-pointer transition-colors"
        >
          <Upload className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Center: 5-Step Guided Pipeline */}
      <nav aria-label={lang === 'zh' ? '分析步骤' : 'Workflow steps'} className="flex items-center gap-0.5 shrink-0">
        {WORKFLOW_STEPS.map((step, idx) => {
          const isActive = activeStep === step.id;
          const isDone = doneSteps.has(step.id);
          const isSkipped = !isDone && skippedSteps.has(step.id);
          return (
            <div key={step.id} className="flex items-center gap-0.5 shrink-0">
              {idx > 0 && (
                <span className="text-[10px] text-slate-400 dark:text-slate-600 px-0.5" aria-hidden="true">
                  ›
                </span>
              )}
              <button
                type="button"
                onClick={() => onSelectStep(step.id)}
                title={lang === 'zh' ? step.tipZh : step.tipEn}
                className={`h-7 px-2.5 rounded-md text-[11.5px] font-medium whitespace-nowrap shrink-0 flex items-center gap-1.5 transition-colors cursor-pointer ${
                  isActive
                    ? 'bg-blue-600 text-white dark:bg-cyan-500 dark:text-slate-950 font-semibold shadow-2xs'
                    : isDone
                    ? 'text-emerald-700 dark:text-emerald-300 bg-emerald-50/80 dark:bg-emerald-950/40 hover:bg-emerald-100/80 dark:hover:bg-emerald-950/70'
                    : isSkipped
                    ? 'text-slate-400 dark:text-slate-500 hover:text-slate-700 dark:hover:text-slate-300'
                    : 'text-slate-700 dark:text-slate-300 hover:bg-slate-200/70 dark:hover:bg-slate-800'
                }`}
              >
                <span
                  className={`font-mono text-[10px] tabular-nums ${
                    isActive ? 'opacity-90' : 'opacity-65'
                  }`}
                >
                  {idx + 1}
                </span>
                <span>{lang === 'zh' ? step.labelZh.replace(/^\d+\.\s*/, '') : step.labelEn.replace(/^\d+\.\s*/, '')}</span>
                {isDone && !isActive && <Check className="w-3 h-3 shrink-0" />}
                {isSkipped && !isActive && (
                  <span className="text-[10px] font-mono opacity-80" aria-label="skipped">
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
            title={lang === 'zh' ? '跳过当前步骤 (Alt+S)' : 'Skip current step (Alt+S)'}
            className="ml-1.5 h-7 px-2 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-[11px] font-medium text-slate-600 dark:text-slate-300 flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
          >
            <FastForward className="w-3 h-3" />
            <span className="hidden xl:inline">{lang === 'zh' ? '跳过' : 'Skip'}</span>
          </button>
        )}
      </nav>

      {/* Right: Viewport Compare + Clear + Ctrl+K AI */}
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={onToggleSplitCompare}
          aria-pressed={splitCompareOn}
          title={
            lang === 'zh'
              ? '原图与结果左右卷帘对比 (Shift+B)'
              : 'Before/After split curtain (Shift+B)'
          }
          className={`h-7 px-2 rounded-md border text-[11px] font-medium flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
            splitCompareOn
              ? 'border-amber-500/70 bg-amber-50 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300 font-semibold'
              : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200 hover:border-blue-500 dark:hover:border-cyan-400'
          }`}
        >
          <SplitSquareHorizontal className="w-3.5 h-3.5 shrink-0" />
          <span className="hidden xl:inline">{lang === 'zh' ? '卷帘对比' : 'Split'}</span>
        </button>

        {hasCompareableStages && (
          <button
            type="button"
            onClick={onToggleCompareStages}
            aria-pressed={compareStagesOn}
            title={
              lang === 'zh'
                ? '并排对比任意两个流程阶段的输出图像'
                : 'Compare any two workflow stages side by side'
            }
            className={`h-7 px-2 rounded-md border text-[11px] font-medium flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
              compareStagesOn
                ? 'border-blue-600 dark:border-cyan-400 bg-blue-600/15 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-200 font-semibold'
                : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200 hover:border-blue-500 dark:hover:border-cyan-400'
            }`}
          >
            <Columns2 className="w-3.5 h-3.5 shrink-0" />
            <span>{lang === 'zh' ? '阶段对比' : 'Compare'}</span>
          </button>
        )}

        {hasAnyOverlay && (
          <button
            type="button"
            onClick={onClearAllResults}
            title={
              lang === 'zh'
                ? '清空当前图像全部叠加层与结果 (Ctrl+Shift+Delete，可撤销)'
                : 'Clear all results & overlays (Ctrl+Shift+Delete, undoable)'
            }
            className="h-7 px-2 rounded-md border border-rose-300/80 dark:border-rose-500/40 bg-rose-50/70 dark:bg-rose-950/35 hover:bg-rose-100 dark:hover:bg-rose-950/60 text-[11px] font-medium text-rose-700 dark:text-rose-300 flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
          >
            <Trash2 className="w-3 h-3" />
            <span className="hidden 2xl:inline">{lang === 'zh' ? '清空' : 'Clear'}</span>
          </button>
        )}

        <button
          type="button"
          onClick={onOpenAiCommand}
          title={lang === 'zh' ? '打开 AI 指令面板 (Ctrl+K)' : 'Open AI command palette (Ctrl+K)'}
          className="h-7 px-2.5 rounded-md border border-blue-500/60 dark:border-cyan-400/60 bg-blue-50/80 dark:bg-cyan-500/15 hover:bg-blue-100/80 dark:hover:bg-cyan-500/25 text-blue-700 dark:text-cyan-200 text-[11px] font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
        >
          <Sparkles className="w-3.5 h-3.5 shrink-0" />
          <span>AI</span>
          <kbd className="hidden xl:inline font-mono text-[10px] opacity-75">Ctrl+K</kbd>
        </button>
      </div>
    </div>
  );
}
