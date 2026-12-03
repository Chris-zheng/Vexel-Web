import {
  Activity,
  Brush,
  Eraser,
  MousePointer2,
  Ruler,
  ScanSearch,
  Trash2,
  Wand2,
} from 'lucide-react';
import type {
  AnnotationStroke,
  Lang,
  ManualMeasurement,
  PromptPoint,
  ToolMode,
} from '../../types/vexel';
import { InfoPopover } from '../InfoPopover';

interface MeasureStepPanelProps {
  lang: Lang;
  toolMode: ToolMode;
  onChangeToolMode: (mode: ToolMode) => void;
  measurements: ManualMeasurement[];
  onDeleteMeasurement: (id: string) => void;
  onClearMeasurements: () => void;
  strokes: AnnotationStroke[];
  onClearStrokes: () => void;
  prompts: PromptPoint[];
  onClearPrompts: () => void;
  brushClassId: number;
  onChangeBrushClassId: (cid: number) => void;
  brushRadius: number;
  onChangeBrushRadius: (r: number) => void;
}

export function MeasureStepPanel({
  lang,
  toolMode,
  onChangeToolMode,
  measurements,
  onDeleteMeasurement,
  onClearMeasurements,
  strokes,
  onClearStrokes,
  prompts,
  onClearPrompts,
  brushClassId,
  onChangeBrushClassId,
  brushRadius,
  onChangeBrushRadius,
}: MeasureStepPanelProps) {
  const samClickCount = strokes.filter((s) => s.source === 'sam_click').length;
  const brushStrokeCount = strokes.filter(
    (s) => s.source === 'brush' || s.source === 'brush_loop' || !s.source
  ).length;
  const promptPosCount = prompts.filter((p) => p.positive).length;
  const isSamActive =
    toolMode === 'smart_gt' || toolMode === 'prompt_pos' || toolMode === 'prompt_neg';

  return (
    <div className="space-y-3">
      {/* 1. Manual Metrology */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Ruler className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'zh' ? '1. 手动量测' : '1. Manual Metrology'}
            </span>
            <InfoPopover
              title={lang === 'zh' ? '手动测量工具' : 'Metrology Tools'}
              content={
                lang === 'zh'
                  ? '在画布上拖动测量两点物理距离、提取截面灰度曲线，或点击单个目标自动测算长宽与等效直径。'
                  : 'Measure point-to-point distance, extract intensity line profiles, or click a single particle to measure its diameter and area.'
              }
            />
          </div>
          {measurements.length > 0 && (
            <button
              type="button"
              onClick={onClearMeasurements}
              className="text-[10.5px] text-rose-500 hover:underline cursor-pointer"
            >
              {lang === 'zh' ? '清空' : 'Clear'}
            </button>
          )}
        </div>

        <div className="grid grid-cols-4 gap-1">
          {[
            { id: 'pan' as ToolMode, icon: MousePointer2, zh: '浏览', en: 'Pan' },
            { id: 'measure_line' as ToolMode, icon: Ruler, zh: '测距', en: 'Ruler' },
            { id: 'measure_profile' as ToolMode, icon: Activity, zh: '截面', en: 'Profile' },
            { id: 'measure_object' as ToolMode, icon: ScanSearch, zh: '单颗粒', en: 'Object' },
          ].map((tool) => {
            const Icon = tool.icon;
            const active = toolMode === tool.id;
            return (
              <button
                key={tool.id}
                type="button"
                onClick={() => onChangeToolMode(tool.id)}
                className={`flex flex-col items-center justify-center gap-1 rounded border py-1.5 text-[10.5px] font-medium transition-colors cursor-pointer ${
                  active
                    ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                    : 'border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300 hover:border-blue-500/50 dark:hover:border-cyan-500/50'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{lang === 'zh' ? tool.zh : tool.en}</span>
              </button>
            );
          })}
        </div>

        {measurements.length > 0 && (
          <div className="max-h-36 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800 rounded border border-slate-100 dark:border-slate-800">
            {measurements.map((m, idx) => (
              <div
                key={m.id}
                className="flex items-center justify-between px-2 py-1 text-[11px] bg-slate-50/50 dark:bg-slate-950/40"
              >
                <span className="text-slate-700 dark:text-slate-300 font-mono tabular-nums">
                  #{idx + 1}{' '}
                  {m.kind === 'line'
                    ? `${m.lengthPhys.toFixed(2)} ${m.unit}`
                    : m.kind === 'profile'
                      ? `Profile (${m.lengthPhys.toFixed(1)} ${m.unit})`
                      : `D=${(m.objectMetrics?.equivDiameterPhys ?? 0).toFixed(2)} ${m.unit}`}
                </span>
                <button
                  type="button"
                  onClick={() => onDeleteMeasurement(m.id)}
                  className="text-slate-400 hover:text-rose-500 cursor-pointer"
                  aria-label="Delete measurement"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 2. Interactive Single-Target Outlining (SAM & Auto-Fill Brush) */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Wand2 className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'zh' ? '2. 手工勾画（SAM / 画笔）' : '2. Manual Outlining'}
            </span>
            <InfoPopover
              title={lang === 'zh' ? '交互式手工勾画' : 'Interactive Outlining'}
              content={
                lang === 'zh'
                  ? '使用 SAM 单击快速扣出颗粒，或用手动画笔圈出闭合边界自动填充。如需基于手工标注训练深度学习配方，请前往下一步「4. 分割 → 手动完善」。'
                  : 'Extract contours via SAM click or draw closed loops with the Brush for auto-fill. To train a Deep Learning recipe from annotations, use Step 4 (Segment -> Manual Refine).'
              }
            />
          </div>
          {(strokes.length > 0 || prompts.length > 0) && (
            <button
              type="button"
              onClick={() => {
                onClearStrokes();
                onClearPrompts();
              }}
              className="text-[10.5px] text-rose-500 hover:underline cursor-pointer"
            >
              {lang === 'zh' ? '清空' : 'Clear'}
            </button>
          )}
        </div>

        <div className="grid grid-cols-3 gap-1">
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
            <span>{lang === 'zh' ? 'SAM 扣图' : 'SAM'}</span>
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
            <span>{lang === 'zh' ? '画笔圈选' : 'Brush'}</span>
          </button>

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
            <span>{lang === 'zh' ? '删除标注' : 'Erase'}</span>
          </button>
        </div>

        {isSamActive && (
          <div className="grid grid-cols-3 gap-1 pt-0.5">
            {[
              { id: 'smart_gt' as ToolMode, zh: '一键扣颗粒', en: '1-Click' },
              { id: 'prompt_pos' as ToolMode, zh: '+ 正提示点', en: '+ Pos' },
              { id: 'prompt_neg' as ToolMode, zh: '- 负提示点', en: '- Neg' },
            ].map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onChangeToolMode(m.id)}
                className={`rounded border py-1 text-[10.5px] font-medium transition-colors cursor-pointer ${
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

        {(toolMode === 'brush' || isSamActive) && (
          <div className="space-y-2 pt-1.5 border-t border-slate-100 dark:border-slate-800">
            <div className="grid grid-cols-3 gap-1">
              {[
                { id: 1, color: '#06B6D4', zh: '颗粒前景', en: 'Particle' },
                { id: 2, color: '#F43F5E', zh: '背景基体', en: 'Background' },
                { id: 3, color: '#F59E0B', zh: '缺陷/异物', en: 'Defect' },
              ].map((cls) => (
                <button
                  key={cls.id}
                  type="button"
                  onClick={() => onChangeBrushClassId(cls.id)}
                  className={`flex items-center justify-center gap-1 rounded border py-1 text-[10.5px] font-medium cursor-pointer ${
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

            {toolMode === 'brush' && (
              <div className="flex items-center gap-2 text-[11px]">
                <span className="text-slate-500 dark:text-slate-400 shrink-0">
                  {lang === 'zh' ? '笔刷半径' : 'Radius'}
                </span>
                <input
                  type="range"
                  min={2}
                  max={32}
                  step={1}
                  value={brushRadius}
                  onChange={(e) => onChangeBrushRadius(Number(e.target.value))}
                  className="flex-1 accent-blue-600 dark:accent-cyan-500 cursor-pointer"
                />
                <span className="font-mono text-slate-800 dark:text-slate-200 w-9 text-right tabular-nums">
                  {brushRadius}px
                </span>
              </div>
            )}
          </div>
        )}

        <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 pt-1.5 border-t border-slate-100 dark:border-slate-800 font-mono tabular-nums">
          <span>SAM: {samClickCount + promptPosCount}</span>
          <span>
            {lang === 'zh' ? '画笔' : 'Brush'}: {brushStrokeCount}
          </span>
        </div>
      </section>
    </div>
  );
}
