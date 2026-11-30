import { useMemo, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Columns2,
  Gauge,
} from 'lucide-react';
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { Lang, RunResult } from '../types/vexel';
import {
  buildWorkflowPerformanceMetrics,
  type StepPerformancePoint,
} from '../engine/workflowPerformance';
import { RAW_SOURCE_STEP_ID } from '../engine/operators';

interface WorkflowPerformanceDashboardProps {
  result: RunResult | null;
  lang: Lang;
  selectedStepId: string | null;
  onSelectStepId: (stepId: string | null) => void;
  onCompareStages?: (leftStageId: string, rightStageId: string) => void;
}

type ChartMode = 'per_step' | 'latency_curve';

interface PerfTooltipProps {
  active?: boolean;
  payload?: Array<{ payload: StepPerformancePoint }>;
  lang: Lang;
}

function PerformanceTooltip({ active, payload, lang }: PerfTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  const item = payload[0].payload;
  return (
    <div className="rounded border border-slate-300 dark:border-slate-700 bg-white/95 dark:bg-[#0B0E17]/95 px-2.5 py-2 shadow-lg text-[11px] font-mono tabular-nums text-slate-900 dark:text-slate-100 max-w-[240px]">
      <div className="font-sans font-semibold text-[11.5px] text-slate-900 dark:text-slate-100 mb-1 truncate">
        {item.index}. {item.fullName}
      </div>
      <div className="space-y-0.5 text-slate-600 dark:text-slate-300">
        <div className="flex items-center justify-between gap-3">
          <span>{lang === 'zh' ? '单步耗时' : 'Step Time'}</span>
          <span
            className={
              item.isBottleneck
                ? 'font-bold text-amber-600 dark:text-amber-400'
                : 'font-semibold text-blue-600 dark:text-cyan-400'
            }
          >
            {item.durationMs.toFixed(1)} ms ({item.sharePct.toFixed(1)}%)
          </span>
        </div>
        <div className="flex items-center justify-between gap-3">
          <span>{lang === 'zh' ? '累计延迟' : 'Cumulative'}</span>
          <span>{item.cumulativeMs.toFixed(1)} ms</span>
        </div>
        {item.qcSummary && (
          <div className="pt-1 mt-1 border-t border-slate-200 dark:border-slate-800 text-[10px] text-slate-500 dark:text-slate-400 truncate">
            {item.qcSummary}
          </div>
        )}
      </div>
    </div>
  );
}

export function WorkflowPerformanceDashboard({
  result,
  lang,
  selectedStepId,
  onSelectStepId,
  onCompareStages,
}: WorkflowPerformanceDashboardProps) {
  const [expanded, setExpanded] = useState(true);
  const [chartMode, setChartMode] = useState<ChartMode>('per_step');

  const report = useMemo(
    () => buildWorkflowPerformanceMetrics(result, lang),
    [result, lang]
  );

  const bottleneckComparePair = useMemo(() => {
    if (!report.bottleneckStep || report.steps.length === 0) return null;
    const idx = report.steps.findIndex((s) => s.stepId === report.bottleneckStep!.stepId);
    if (idx < 0) return null;
    const prevId = idx > 0 ? report.steps[idx - 1].stepId : RAW_SOURCE_STEP_ID;
    return { leftId: prevId, rightId: report.bottleneckStep.stepId };
  }, [report]);

  const barChartHeight = Math.max(124, Math.min(240, report.steps.length * 32 + 28));

  return (
    <section
      aria-label={lang === 'zh' ? '工作流性能仪表盘' : 'Workflow Performance Dashboard'}
      className="rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0B0F1A] overflow-hidden"
    >
      {/* Header Row */}
      <div className="px-2.5 py-2 flex items-center justify-between gap-2 border-b border-slate-200/80 dark:border-slate-800/80">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-1.5 text-left min-w-0 cursor-pointer"
        >
          {expanded ? (
            <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-slate-400 shrink-0" />
          )}
          <Gauge className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400 shrink-0" />
          <span className="text-[11.5px] font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
            {lang === 'zh' ? '性能仪表盘' : 'Performance Dashboard'}
          </span>
        </button>

        <div className="flex items-center gap-2 shrink-0">
          {report.stepCount > 0 && (
            <span className="font-mono text-[10.5px] tabular-nums text-slate-500 dark:text-slate-400 whitespace-nowrap">
              {report.totalDurationMs.toFixed(1)} ms · {report.stepCount}{' '}
              {lang === 'zh' ? '步' : 'steps'}
            </span>
          )}
          {expanded && report.stepCount > 0 && (
            <div className="flex items-center rounded border border-slate-300 dark:border-slate-700 overflow-hidden text-[10px]">
              <button
                type="button"
                onClick={() => setChartMode('per_step')}
                className={`px-1.5 py-0.5 whitespace-nowrap cursor-pointer transition-colors ${
                  chartMode === 'per_step'
                    ? 'bg-blue-600/15 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-300 font-semibold'
                    : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                }`}
              >
                {lang === 'zh' ? '耗时分布' : 'Per-Step'}
              </button>
              <button
                type="button"
                onClick={() => setChartMode('latency_curve')}
                className={`px-1.5 py-0.5 border-l border-slate-300 dark:border-slate-700 whitespace-nowrap cursor-pointer transition-colors ${
                  chartMode === 'latency_curve'
                    ? 'bg-blue-600/15 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-300 font-semibold'
                    : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                }`}
              >
                {lang === 'zh' ? '延迟曲线' : 'Latency'}
              </button>
            </div>
          )}
        </div>
      </div>

      {expanded && (
        <div className="p-2.5 space-y-2.5">
          {report.stepCount === 0 ? (
            <div className="py-5 text-center space-y-1 text-[11.5px] text-slate-500 dark:text-slate-400">
              <Activity className="w-4 h-4 mx-auto text-slate-400 dark:text-slate-500" />
              <div>
                {lang === 'zh'
                  ? '执行工作流后将展示各步骤耗时与性能瓶颈分析'
                  : 'Run the workflow to profile per-step execution latency and bottlenecks'}
              </div>
            </div>
          ) : (
            <>
              {/* Unboxed Precision KPI Strip */}
              <div className="grid grid-cols-3 divide-x divide-slate-200 dark:divide-slate-800 py-1 border-b border-slate-200/80 dark:border-slate-800/80">
                <div className="pr-2">
                  <div className="text-[10px] text-slate-500 dark:text-slate-400">
                    {lang === 'zh' ? '总处理延迟' : 'Total Latency'}
                  </div>
                  <div className="font-mono text-[13.5px] font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                    {report.totalDurationMs.toFixed(1)}
                    <span className="text-[10px] font-normal text-slate-400 ml-1">ms</span>
                  </div>
                </div>
                <div className="px-2 min-w-0">
                  <div className="text-[10px] text-slate-500 dark:text-slate-400 flex items-center gap-1">
                    <span>{lang === 'zh' ? '主要瓶颈' : 'Bottleneck'}</span>
                    {report.bottleneckStep && (
                      <span className="text-amber-600 dark:text-amber-400 font-mono">
                        ▲ {report.bottleneckStep.sharePct.toFixed(0)}%
                      </span>
                    )}
                  </div>
                  <div
                    className="text-[11.5px] font-semibold text-amber-700 dark:text-amber-300 truncate"
                    title={report.bottleneckStep?.fullName}
                  >
                    {report.bottleneckStep ? report.bottleneckStep.fullName : '—'}
                  </div>
                </div>
                <div className="pl-2">
                  <div className="text-[10px] text-slate-500 dark:text-slate-400">
                    {lang === 'zh' ? '单步均值' : 'Mean / Step'}
                  </div>
                  <div className="font-mono text-[13.5px] font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                    {report.avgStepMs.toFixed(1)}
                    <span className="text-[10px] font-normal text-slate-400 ml-1">ms</span>
                  </div>
                </div>
              </div>

              {/* Recharts Visualization Viewport */}
              <div className="w-full" style={{ height: chartMode === 'per_step' ? barChartHeight : 156 }}>
                <ResponsiveContainer width="100%" height="100%">
                  {chartMode === 'per_step' ? (
                    <BarChart
                      data={report.steps}
                      layout="vertical"
                      margin={{ top: 4, right: 16, left: 4, bottom: 2 }}
                    >
                      <CartesianGrid
                        strokeDasharray="3 3"
                        horizontal={false}
                        stroke="rgba(148, 163, 184, 0.2)"
                      />
                      <XAxis
                        type="number"
                        tick={{ fontSize: 10, fill: '#94A3B8', fontFamily: 'monospace' }}
                        tickFormatter={(v) => `${v}ms`}
                        axisLine={{ stroke: 'rgba(148, 163, 184, 0.25)' }}
                        tickLine={false}
                      />
                      <YAxis
                        type="category"
                        dataKey="shortName"
                        width={96}
                        tick={{ fontSize: 10, fill: '#94A3B8' }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        cursor={{ fill: 'rgba(6, 182, 212, 0.08)' }}
                        content={<PerformanceTooltip lang={lang} />}
                      />
                      <Bar
                        dataKey="durationMs"
                        radius={[0, 3, 3, 0]}
                        maxBarSize={18}
                        onClick={(entry) => {
                          const stepId = (entry as unknown as StepPerformancePoint)?.stepId;
                          if (stepId) {
                            onSelectStepId(selectedStepId === stepId ? null : stepId);
                          }
                        }}
                        className="cursor-pointer"
                      >
                        {report.steps.map((s) => (
                          <Cell
                            key={s.stepId}
                            fill={
                              s.isBottleneck
                                ? '#F59E0B'
                                : selectedStepId === s.stepId
                                ? '#2563EB'
                                : '#06B6D4'
                            }
                            fillOpacity={
                              selectedStepId && selectedStepId !== s.stepId ? 0.55 : 0.92
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  ) : (
                    <ComposedChart
                      data={report.steps}
                      margin={{ top: 6, right: 12, left: -12, bottom: 2 }}
                    >
                      <CartesianGrid
                        strokeDasharray="3 3"
                        vertical={false}
                        stroke="rgba(148, 163, 184, 0.2)"
                      />
                      <XAxis
                        dataKey="index"
                        tick={{ fontSize: 10, fill: '#94A3B8', fontFamily: 'monospace' }}
                        tickFormatter={(v) => `#${v}`}
                        axisLine={{ stroke: 'rgba(148, 163, 184, 0.25)' }}
                        tickLine={false}
                      />
                      <YAxis
                        tick={{ fontSize: 10, fill: '#94A3B8', fontFamily: 'monospace' }}
                        tickFormatter={(v) => `${v}`}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip content={<PerformanceTooltip lang={lang} />} />
                      <Area
                        type="monotone"
                        dataKey="cumulativeMs"
                        name={lang === 'zh' ? '累计延迟' : 'Cumulative Latency'}
                        stroke="#06B6D4"
                        strokeWidth={2}
                        fill="#06B6D4"
                        fillOpacity={0.14}
                      />
                      <Bar
                        dataKey="durationMs"
                        name={lang === 'zh' ? '单步耗时' : 'Step Latency'}
                        barSize={14}
                        radius={[2, 2, 0, 0]}
                      >
                        {report.steps.map((s) => (
                          <Cell
                            key={s.stepId}
                            fill={s.isBottleneck ? '#F59E0B' : '#3B82F6'}
                            fillOpacity={0.85}
                          />
                        ))}
                      </Bar>
                    </ComposedChart>
                  )}
                </ResponsiveContainer>
              </div>

              {/* Compact Tabular Step Latency Breakdown */}
              <div className="divide-y divide-slate-200/70 dark:divide-slate-800/70 border-t border-slate-200/80 dark:border-slate-800/80 pt-1 text-[10.5px] font-mono tabular-nums">
                {report.steps.map((s) => {
                  const isSel = selectedStepId === s.stepId;
                  return (
                    <button
                      key={s.stepId}
                      type="button"
                      onClick={() => onSelectStepId(isSel ? null : s.stepId)}
                      className={`w-full py-1 px-1 flex items-center justify-between gap-2 text-left rounded-xs transition-colors cursor-pointer ${
                        isSel
                          ? 'bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-200'
                          : 'hover:bg-slate-100/80 dark:hover:bg-slate-800/60 text-slate-700 dark:text-slate-300'
                      }`}
                    >
                      <span className="font-sans truncate min-w-0">
                        {s.index}. {s.fullName}
                        {s.isBottleneck && (
                          <span className="ml-1.5 text-[10px] font-mono text-amber-600 dark:text-amber-400">
                            ▲ {lang === 'zh' ? '瓶颈' : 'Slowest'}
                          </span>
                        )}
                      </span>
                      <span className="shrink-0 text-slate-500 dark:text-slate-400">
                        <strong
                          className={
                            s.isBottleneck
                              ? 'text-amber-600 dark:text-amber-400'
                              : 'text-slate-800 dark:text-slate-200'
                          }
                        >
                          {s.durationMs.toFixed(1)} ms
                        </strong>{' '}
                        · {s.sharePct.toFixed(0)}%
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Direct Bridge to Side-by-Side Stage Comparison */}
              {onCompareStages && bottleneckComparePair && (
                <div className="pt-1 flex items-center justify-between gap-2">
                  <span className="text-[10px] text-slate-500 dark:text-slate-400 truncate">
                    {lang === 'zh'
                      ? '点击柱条可定位该步骤图像输出'
                      : 'Click any bar to preview its output on canvas'}
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      onCompareStages(bottleneckComparePair.leftId, bottleneckComparePair.rightId)
                    }
                    className="h-6 px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-[10.5px] font-medium text-slate-700 dark:text-slate-200 flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Columns2 className="w-3 h-3 text-blue-600 dark:text-cyan-400 shrink-0" />
                    <span>{lang === 'zh' ? '对比瓶颈前后' : 'Compare Bottleneck'}</span>
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}
