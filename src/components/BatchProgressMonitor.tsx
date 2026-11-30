import { useEffect, useMemo, useRef, useState } from 'react';
import * as d3 from 'd3';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Pause,
  Play,
  RotateCcw,
  Square,
  XCircle,
} from 'lucide-react';
import type { BatchRow, Lang } from '../types/vexel';
import {
  buildBatchD3Segments,
  computeBatchProgressSummary,
  type BatchD3Segment,
  type BatchRunPhase,
} from '../engine/batchRunner';

interface BatchProgressMonitorProps {
  lang: Lang;
  darkMode?: boolean;
  rows: BatchRow[];
  phase: BatchRunPhase;
  elapsedMs: number;
  onStartAll: () => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onRetryFailed?: () => void;
  onInspectRow: (row: BatchRow) => void;
  selectedRowId?: string | null;
  onHoverRow?: (rowId: string | null) => void;
}

interface TooltipState {
  row: BatchRow;
  index: number;
  x: number;
  y: number;
}

const SEGMENT_COLORS_LIGHT: Record<BatchD3Segment['key'], string> = {
  completed: '#10B981', // emerald-500
  warning: '#F59E0B', // amber-500
  failed: '#F43F5E', // rose-500
  running: '#0284C7', // sky-600
  pending: '#E2E8F0', // slate-200
};

const SEGMENT_COLORS_DARK: Record<BatchD3Segment['key'], string> = {
  completed: '#10B981', // emerald-500
  warning: '#F59E0B', // amber-500
  failed: '#FB7185', // rose-400
  running: '#06B6D4', // cyan-500
  pending: '#1E293B', // slate-800
};

function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return '0.0s';
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const sec = ms / 1000;
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const rem = Math.round(sec % 60);
  return `${m}m ${rem.toString().padStart(2, '0')}s`;
}

export function BatchProgressMonitor({
  lang,
  darkMode = true,
  rows,
  phase,
  elapsedMs,
  onStartAll,
  onPause,
  onResume,
  onStop,
  onRetryFailed,
  onInspectRow,
  selectedRowId = null,
  onHoverRow,
}: BatchProgressMonitorProps) {
  const barContainerRef = useRef<HTMLDivElement>(null);
  const barSvgRef = useRef<SVGSVGElement>(null);
  const matrixSvgRef = useRef<SVGSVGElement>(null);
  const donutSvgRef = useRef<SVGSVGElement>(null);

  const [barWidth, setBarWidth] = useState(640);
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);

  const summary = useMemo(() => computeBatchProgressSummary(rows), [rows]);
  const segments = useMemo(() => buildBatchD3Segments(summary), [summary]);
  const palette = darkMode ? SEGMENT_COLORS_DARK : SEGMENT_COLORS_LIGHT;

  // Observe container width for crisp D3 SVG redraws
  useEffect(() => {
    const el = barContainerRef.current;
    if (!el) return;
    const updateWidth = () => {
      const next = Math.max(280, Math.floor(el.getBoundingClientRect().width));
      setBarWidth((prev) => (prev === next ? prev : next));
    };
    updateWidth();
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(updateWidth);
      ro.observe(el);
      return () => ro.disconnect();
    }
    window.addEventListener('resize', updateWidth);
    return () => window.removeEventListener('resize', updateWidth);
  }, []);

  // 1. D3 Proportional Stacked Progress Bar + Precision Scale Ticks
  useEffect(() => {
    const svgEl = barSvgRef.current;
    if (!svgEl) return;

    const svg = d3.select(svgEl);
    const width = barWidth;
    const barY = 4;
    const barH = 18;
    const axisY = barY + barH + 14;
    const height = axisY + 6;

    svg.attr('viewBox', `0 0 ${width} ${height}`).attr('width', width).attr('height', height);

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const dur = prefersReducedMotion ? 0 : 180;

    // Ensure defs (rounded clip + diagonal active hatch pattern) exist
    let defs = svg.select<SVGDefsElement>('defs');
    if (defs.empty()) {
      defs = svg.append('defs');
    }

    let clip = defs.select<SVGClipPathElement>('#batch-progress-clip');
    if (clip.empty()) {
      clip = defs.append('clipPath').attr('id', 'batch-progress-clip');
      clip.append('rect');
    }
    clip
      .select('rect')
      .attr('x', 0)
      .attr('y', barY)
      .attr('width', width)
      .attr('height', barH)
      .attr('rx', 4)
      .attr('ry', 4);

    let pattern = defs.select<SVGPatternElement>('#batch-running-hatch');
    if (pattern.empty()) {
      pattern = defs
        .append('pattern')
        .attr('id', 'batch-running-hatch')
        .attr('width', 8)
        .attr('height', 8)
        .attr('patternUnits', 'userSpaceOnUse')
        .attr('patternTransform', 'rotate(45)');
      pattern.append('rect').attr('class', 'hatch-bg').attr('width', 8).attr('height', 8);
      pattern.append('line').attr('class', 'hatch-stripe').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', 8).attr('stroke-width', 3);
    }
    pattern.select('.hatch-bg').attr('fill', palette.running);
    pattern
      .select('.hatch-stripe')
      .attr('stroke', darkMode ? 'rgba(255,255,255,0.28)' : 'rgba(255,255,255,0.38)');

    const xScale = d3.scaleLinear().domain([0, 1]).range([0, width]);

    // Track backdrop
    let trackGroup = svg.select<SVGGElement>('g.track-group');
    if (trackGroup.empty()) {
      trackGroup = svg.append('g').attr('class', 'track-group');
      trackGroup.append('rect').attr('class', 'track-bg');
    }
    trackGroup
      .select('rect.track-bg')
      .attr('x', 0)
      .attr('y', barY)
      .attr('width', width)
      .attr('height', barH)
      .attr('rx', 4)
      .attr('ry', 4)
      .attr('fill', palette.pending);

    // Stacked status segments
    let segGroup = svg.select<SVGGElement>('g.segments-group');
    if (segGroup.empty()) {
      segGroup = svg
        .append('g')
        .attr('class', 'segments-group')
        .attr('clip-path', 'url(#batch-progress-clip)');
    }

    const visibleSegments = segments.filter((s) => s.key !== 'pending' && s.count > 0);

    segGroup
      .selectAll<SVGRectElement, BatchD3Segment>('rect.progress-seg')
      .data(visibleSegments, (d) => d.key)
      .join(
        (enter) =>
          enter
            .append('rect')
            .attr('class', 'progress-seg')
            .attr('y', barY)
            .attr('height', barH)
            .attr('x', (d) => xScale(d.startFraction))
            .attr('width', 0)
            .attr('fill', (d) =>
              d.key === 'running' ? 'url(#batch-running-hatch)' : palette[d.key]
            )
            .call((sel) =>
              sel
                .transition()
                .duration(dur)
                .ease(d3.easeCubicOut)
                .attr('width', (d) => Math.max(2, xScale(d.endFraction) - xScale(d.startFraction)))
            ),
        (update) =>
          update
            .attr('fill', (d) =>
              d.key === 'running' ? 'url(#batch-running-hatch)' : palette[d.key]
            )
            .call((sel) =>
              sel
                .transition()
                .duration(dur)
                .ease(d3.easeCubicOut)
                .attr('x', (d) => xScale(d.startFraction))
                .attr('width', (d) => Math.max(2, xScale(d.endFraction) - xScale(d.startFraction)))
            ),
        (exit) =>
          exit
            .transition()
            .duration(dur)
            .attr('width', 0)
            .remove()
      );

    // Hairline scale ticks (0%, 25%, 50%, 75%, 100%)
    const tickValues = [0, 0.25, 0.5, 0.75, 1];
    let axisGroup = svg.select<SVGGElement>('g.scale-ticks');
    if (axisGroup.empty()) {
      axisGroup = svg.append('g').attr('class', 'scale-ticks');
    }

    const tickColor = darkMode ? '#475569' : '#94A3B8';
    const labelColor = darkMode ? '#64748B' : '#64748B';

    const ticks = axisGroup
      .selectAll<SVGGElement, number>('g.tick-mark')
      .data(tickValues)
      .join('g')
      .attr('class', 'tick-mark');

    ticks.selectAll('*').remove();

    ticks
      .append('line')
      .attr('x1', (d) => Math.min(width - 0.5, Math.max(0.5, xScale(d))))
      .attr('x2', (d) => Math.min(width - 0.5, Math.max(0.5, xScale(d))))
      .attr('y1', barY + barH + 2)
      .attr('y2', barY + barH + 5)
      .attr('stroke', tickColor)
      .attr('stroke-width', 1);

    ticks
      .append('text')
      .attr('x', (d) => (d === 0 ? 0 : d === 1 ? width : xScale(d)))
      .attr('y', axisY + 3)
      .attr('text-anchor', (d) => (d === 0 ? 'start' : d === 1 ? 'end' : 'middle'))
      .attr('fill', labelColor)
      .attr('font-size', '10px')
      .attr('font-family', 'ui-monospace, SFMono-Regular, Menlo, monospace')
      .text((d) => `${Math.round(d * 100)}%`);
  }, [barWidth, darkMode, palette, segments]);

  // 2. D3 Per-Specimen Status Strip (Interactive d3.scaleBand matrix)
  useEffect(() => {
    const svgEl = matrixSvgRef.current;
    if (!svgEl) return;

    const svg = d3.select(svgEl);
    const width = barWidth;
    const height = 22;
    svg.attr('viewBox', `0 0 ${width} ${height}`).attr('width', width).attr('height', height);

    const indices = rows.map((_, i) => i);
    const xBand = d3
      .scaleBand<number>()
      .domain(indices)
      .range([0, width])
      .paddingInner(rows.length > 40 ? 0.08 : 0.14)
      .paddingOuter(0);

    const cellY = 3;
    const cellH = 16;

    const cells = svg
      .selectAll<SVGRectElement, BatchRow>('rect.specimen-cell')
      .data(rows, (d) => d.id)
      .join('rect')
      .attr('class', 'specimen-cell')
      .attr('x', (_, i) => xBand(i) ?? 0)
      .attr('y', cellY)
      .attr('width', Math.max(3, xBand.bandwidth()))
      .attr('height', cellH)
      .attr('rx', rows.length > 30 ? 1.5 : 3)
      .attr('ry', rows.length > 30 ? 1.5 : 3)
      .attr('fill', (d) => palette[d.status])
      .attr('stroke', (d) => {
        if (d.id === selectedRowId) return darkMode ? '#F8FAFC' : '#0F172A';
        if (d.status === 'running') return darkMode ? '#67E8F9' : '#0369A1';
        return 'transparent';
      })
      .attr('stroke-width', (d) => (d.id === selectedRowId || d.status === 'running' ? 1.5 : 0))
      .style('cursor', 'pointer')
      .on('mouseenter', function (event: MouseEvent, d) {
        const idx = rows.findIndex((r) => r.id === d.id);
        const containerRect = barContainerRef.current?.getBoundingClientRect();
        const x = containerRect ? event.clientX - containerRect.left : 0;
        const y = containerRect ? event.clientY - containerRect.top : 0;
        setTooltip({ row: d, index: idx, x, y });
        onHoverRow?.(d.id);
        d3.select(this).attr('opacity', 0.85);
      })
      .on('mousemove', function (event: MouseEvent, d) {
        const idx = rows.findIndex((r) => r.id === d.id);
        const containerRect = barContainerRef.current?.getBoundingClientRect();
        const x = containerRect ? event.clientX - containerRect.left : 0;
        const y = containerRect ? event.clientY - containerRect.top : 0;
        setTooltip({ row: d, index: idx, x, y });
      })
      .on('mouseleave', function () {
        setTooltip(null);
        onHoverRow?.(null);
        d3.select(this).attr('opacity', 1);
      })
      .on('click', (_, d) => {
        onInspectRow(d);
      });

    // Clean ARIA / browser fallback title inside SVG
    cells.selectAll('title').remove();
    cells.append('title').text((d, i) => `#${i + 1} ${d.specimen.name} · ${d.status}`);
  }, [barWidth, darkMode, onHoverRow, onInspectRow, palette, rows, selectedRowId]);

  // 3. D3 Radial Status Donut Ring (d3.pie + d3.arc)
  useEffect(() => {
    const svgEl = donutSvgRef.current;
    if (!svgEl) return;

    const size = 76;
    const radius = size / 2;
    const innerR = radius - 10;
    const outerR = radius - 2;

    const svg = d3.select(svgEl);
    svg.attr('viewBox', `0 0 ${size} ${size}`).attr('width', size).attr('height', size);

    let g = svg.select<SVGGElement>('g.donut-center');
    if (g.empty()) {
      g = svg.append('g').attr('class', 'donut-center').attr('transform', `translate(${radius},${radius})`);
    }

    const pieData =
      summary.total > 0
        ? segments.filter((s) => s.count > 0)
        : [
            {
              key: 'pending' as const,
              count: 1,
              fraction: 1,
              startFraction: 0,
              endFraction: 1,
              labelZh: '等待中',
              labelEn: 'Pending',
            },
          ];

    const pieGen = d3
      .pie<BatchD3Segment>()
      .value((d) => d.count)
      .sort(null)
      .padAngle(pieData.length > 1 ? 0.03 : 0);

    const arcGen = d3
      .arc<d3.PieArcDatum<BatchD3Segment>>()
      .innerRadius(innerR)
      .outerRadius(outerR)
      .cornerRadius(2);

    g.selectAll<SVGPathElement, d3.PieArcDatum<BatchD3Segment>>('path.donut-arc')
      .data(pieGen(pieData), (d) => d.data.key)
      .join('path')
      .attr('class', 'donut-arc')
      .attr('fill', (d) => palette[d.data.key])
      .attr('d', (d) => arcGen(d) ?? '');

    let pctText = g.select<SVGTextElement>('text.donut-pct');
    if (pctText.empty()) {
      pctText = g
        .append('text')
        .attr('class', 'donut-pct')
        .attr('text-anchor', 'middle')
        .attr('dominant-baseline', 'central')
        .attr('y', -3)
        .attr('font-family', 'ui-monospace, SFMono-Regular, Menlo, monospace')
        .attr('font-weight', '700')
        .attr('font-size', '14px');
    }
    pctText.attr('fill', darkMode ? '#F1F5F9' : '#0F172A').text(`${summary.percent}%`);

    let subText = g.select<SVGTextElement>('text.donut-sub');
    if (subText.empty()) {
      subText = g
        .append('text')
        .attr('class', 'donut-sub')
        .attr('text-anchor', 'middle')
        .attr('dominant-baseline', 'central')
        .attr('y', 12)
        .attr('font-family', 'ui-monospace, SFMono-Regular, Menlo, monospace')
        .attr('font-size', '9px');
    }
    subText
      .attr('fill', darkMode ? '#94A3B8' : '#64748B')
      .text(`${summary.processed}/${summary.total}`);
  }, [darkMode, palette, segments, summary.percent, summary.processed, summary.total]);

  const phaseMeta: Record<
    BatchRunPhase,
    { zh: string; en: string; colorClass: string; showLiveDot: boolean }
  > = {
    idle: {
      zh: '就绪',
      en: 'Ready',
      colorClass: 'text-slate-600 dark:text-slate-400',
      showLiveDot: false,
    },
    running: {
      zh: '执行中',
      en: 'Running',
      colorClass: 'text-blue-600 dark:text-cyan-400',
      showLiveDot: true,
    },
    paused: {
      zh: '已暂停',
      en: 'Paused',
      colorClass: 'text-amber-600 dark:text-amber-400',
      showLiveDot: false,
    },
    stopped: {
      zh: '已停止',
      en: 'Stopped',
      colorClass: 'text-rose-600 dark:text-rose-400',
      showLiveDot: false,
    },
    completed: {
      zh: '已完成',
      en: 'Completed',
      colorClass: 'text-emerald-600 dark:text-emerald-400',
      showLiveDot: false,
    },
  };

  const activeMeta = phaseMeta[phase];
  const hasPending = summary.pending > 0;
  const hasFailed = summary.failed > 0;

  return (
    <section
      aria-label={lang === 'zh' ? '批量执行实时进度监控' : 'Real-Time Batch Progress Monitor'}
      className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-[#0E1320] p-4 space-y-3"
    >
      {/* Top Status & Mid-Flow Control Row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center flex-wrap gap-x-3 gap-y-1 min-w-0">
          {/* Non-Hue-Only Explicit State Label */}
          <div className={`inline-flex items-center gap-1.5 text-[13px] font-semibold ${activeMeta.colorClass}`}>
            {activeMeta.showLiveDot && (
              <span
                className="w-2 h-2 rounded-full bg-blue-600 dark:bg-cyan-400 shrink-0"
                aria-hidden="true"
              />
            )}
            {phase === 'paused' && <Pause className="w-3.5 h-3.5 shrink-0" />}
            {phase === 'stopped' && <Square className="w-3.5 h-3.5 shrink-0" />}
            {phase === 'completed' && <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />}
            {phase === 'idle' && <Clock className="w-3.5 h-3.5 shrink-0" />}
            <span>{lang === 'zh' ? activeMeta.zh : activeMeta.en}</span>
          </div>

          <span className="text-slate-300 dark:text-slate-700" aria-hidden="true">
            ·
          </span>

          {/* Active Specimen / Summary Prose */}
          <div className="text-[12px] font-mono tabular-nums text-slate-600 dark:text-slate-300 truncate">
            {summary.currentRow ? (
              <>
                {lang === 'zh' ? '正在分析' : 'Processing'}{' '}
                <strong className="text-slate-900 dark:text-slate-100">
                  {summary.currentRow.specimen.name}
                </strong>{' '}
                ({summary.currentIndex + 1}/{summary.total})
              </>
            ) : phase === 'paused' ? (
              lang === 'zh'
                ? `已暂停 · 剩余 ${summary.pending} 个样本待继续`
                : `Paused · ${summary.pending} specimen(s) remaining`
            ) : phase === 'stopped' ? (
              lang === 'zh'
                ? `执行已中止 · 已完成 ${summary.processed}/${summary.total}，保留现有结果`
                : `Stopped · ${summary.processed}/${summary.total} processed, partial results kept`
            ) : phase === 'completed' ? (
              lang === 'zh'
                ? `全部队列完成 · 用时 ${formatDuration(elapsedMs)}`
                : `Queue finished in ${formatDuration(elapsedMs)}`
            ) : rows.length === 0 ? (
              lang === 'zh' ? '队列为空，请先加载演示组或上传样本' : 'Queue empty — load a cohort or upload images'
            ) : (
              lang === 'zh'
                ? `共 ${summary.total} 个样本待执行`
                : `${summary.total} specimen(s) queued`
            )}
          </div>
        </div>

        {/* Mid-Flow Execution Controls (Pause / Resume / Stop / Retry) */}
        <div className="flex items-center gap-2 shrink-0">
          {phase === 'running' && (
            <>
              <button
                type="button"
                onClick={onPause}
                className="h-8 px-3 rounded-md border border-amber-500/60 bg-amber-500/10 hover:bg-amber-500/20 text-amber-700 dark:text-amber-300 text-[12px] font-medium inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
              >
                <Pause className="w-3.5 h-3.5" />
                <span>{lang === 'zh' ? '暂停' : 'Pause'}</span>
              </button>
              <button
                type="button"
                onClick={onStop}
                className="h-8 px-3 rounded-md border border-rose-500/60 bg-rose-500/10 hover:bg-rose-500/20 text-rose-700 dark:text-rose-300 text-[12px] font-medium inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                <span>{lang === 'zh' ? '停止' : 'Stop'}</span>
              </button>
            </>
          )}

          {phase === 'paused' && (
            <>
              <button
                type="button"
                onClick={onResume}
                className="h-8 px-3.5 rounded-md bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 text-[12px] font-semibold inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>{lang === 'zh' ? '继续执行' : 'Resume'}</span>
              </button>
              <button
                type="button"
                onClick={onStop}
                className="h-8 px-3 rounded-md border border-rose-500/60 bg-rose-500/10 hover:bg-rose-500/20 text-rose-700 dark:text-rose-300 text-[12px] font-medium inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                <span>{lang === 'zh' ? '停止' : 'Stop'}</span>
              </button>
            </>
          )}

          {phase === 'stopped' && hasPending && (
            <>
              <button
                type="button"
                onClick={onResume}
                className="h-8 px-3.5 rounded-md bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 text-[12px] font-semibold inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>{lang === 'zh' ? '继续剩余样本' : 'Resume Pending'}</span>
              </button>
              <button
                type="button"
                onClick={onStartAll}
                className="h-8 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200 text-[12px] font-medium inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>{lang === 'zh' ? '全部重跑' : 'Restart All'}</span>
              </button>
            </>
          )}

          {(phase === 'idle' || phase === 'completed' || (phase === 'stopped' && !hasPending)) && (
            <>
              {hasFailed && onRetryFailed && (
                <button
                  type="button"
                  onClick={onRetryFailed}
                  className="h-8 px-3 rounded-md border border-rose-500/50 bg-rose-500/10 hover:bg-rose-500/20 text-rose-700 dark:text-rose-300 text-[12px] font-medium inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>
                    {lang === 'zh' ? `重试失败 (${summary.failed})` : `Retry Failed (${summary.failed})`}
                  </span>
                </button>
              )}
              <button
                type="button"
                disabled={rows.length === 0}
                onClick={onStartAll}
                className="h-8 px-3.5 rounded-md bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 text-[12px] font-semibold inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 disabled:opacity-45 cursor-pointer transition-colors"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>
                  {phase === 'completed'
                    ? lang === 'zh'
                      ? '重新运行全部'
                      : 'Re-run All'
                    : lang === 'zh'
                    ? '运行全部样本'
                    : 'Run Batch'}
                </span>
              </button>
            </>
          )}
        </div>
      </div>

      {/* Main D3 Visualization Row: Radial Donut Ring + Stacked Progress Bar + Per-Specimen Strip */}
      <div className="flex items-center gap-4 pt-1">
        {/* D3 Donut Ring */}
        <div className="shrink-0 flex items-center justify-center">
          <svg
            ref={donutSvgRef}
            role="img"
            aria-label={
              lang === 'zh'
                ? `批处理完成率 ${summary.percent}%，已处理 ${summary.processed}/${summary.total}`
                : `Batch completion ${summary.percent}%, processed ${summary.processed} of ${summary.total}`
            }
            className="block"
          />
        </div>

        {/* D3 Stacked Progress Bar + Per-Specimen Band Matrix */}
        <div ref={barContainerRef} className="relative flex-1 min-w-0 space-y-1.5">
          {/* Proportional Stacked Progress Bar */}
          <svg
            ref={barSvgRef}
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={summary.percent}
            aria-label={lang === 'zh' ? '批量处理进度条' : 'Batch execution progress bar'}
            className="block w-full overflow-visible"
          />

          {/* Per-Specimen D3 Band Strip */}
          {rows.length > 0 && (
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[10.5px] font-mono text-slate-500 dark:text-slate-400">
                <span>
                  {lang === 'zh'
                    ? '逐样本状态分布（点击色块跳转画布查看）'
                    : 'Per-specimen status strip (click cell to inspect)'}
                </span>
                <span className="tabular-nums">
                  {elapsedMs > 0 && (
                    <>
                      {lang === 'zh' ? '已耗时' : 'Elapsed'} {formatDuration(elapsedMs)}
                    </>
                  )}
                  {phase === 'running' && summary.etaMs !== null && (
                    <>
                      {' · '}
                      {lang === 'zh' ? '预计剩余' : 'ETA'} ~{formatDuration(summary.etaMs)}
                    </>
                  )}
                </span>
              </div>
              <svg
                ref={matrixSvgRef}
                role="img"
                aria-label={lang === 'zh' ? '逐样本执行状态矩阵' : 'Per-specimen execution status strip'}
                className="block w-full"
              />
            </div>
          )}

          {/* Monospace Hover HUD Tooltip for Per-Specimen D3 Strip */}
          {tooltip && (
            <div
              className="pointer-events-none absolute z-30 px-2.5 py-1.5 rounded-md border border-slate-300 dark:border-slate-700 bg-white/95 dark:bg-slate-950/95 shadow-lg text-[11px] font-mono text-slate-800 dark:text-slate-100 whitespace-nowrap"
              style={{
                left: Math.min(Math.max(8, tooltip.x - 70), Math.max(8, barWidth - 210)),
                top: Math.max(0, tooltip.y - 54),
              }}
            >
              <div className="font-semibold">
                #{tooltip.index + 1} {tooltip.row.specimen.name}
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {tooltip.row.group} / {tooltip.row.replicate} · {tooltip.row.status.toUpperCase()}
                {typeof tooltip.row.durationMs === 'number'
                  ? ` · ${tooltip.row.durationMs.toFixed(0)}ms`
                  : ''}
              </div>
              {tooltip.row.error && (
                <div className="text-[10px] text-rose-500 max-w-[240px] truncate">
                  {tooltip.row.error}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Unboxed Clean Telemetry Legend (Zero-Pill, Non-Hue-Only) */}
      <div className="pt-2 border-t border-slate-200/80 dark:border-slate-800/80 flex flex-wrap items-center justify-between gap-3 text-[11.5px] font-mono tabular-nums">
        <div className="flex items-center flex-wrap gap-x-4 gap-y-1 text-slate-600 dark:text-slate-300">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 rounded-[2px] shrink-0"
              style={{ backgroundColor: palette.completed }}
              aria-hidden="true"
            />
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0" />
            <span>
              {lang === 'zh' ? '成功' : 'Succeeded'}:{' '}
              <strong className="text-slate-900 dark:text-slate-100">{summary.succeeded}</strong>
              {summary.warning > 0 && (
                <span className="text-amber-600 dark:text-amber-400 ml-1">
                  ({summary.warning} QC)
                </span>
              )}
            </span>
          </span>

          {summary.warning > 0 && (
            <span className="inline-flex items-center gap-1.5">
              <span
                className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                style={{ backgroundColor: palette.warning }}
                aria-hidden="true"
              />
              <AlertTriangle className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0" />
              <span>
                {lang === 'zh' ? '质控预警' : 'QC Warning'}:{' '}
                <strong className="text-slate-900 dark:text-slate-100">{summary.warning}</strong>
              </span>
            </span>
          )}

          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 rounded-[2px] shrink-0"
              style={{ backgroundColor: palette.failed }}
              aria-hidden="true"
            />
            <XCircle className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400 shrink-0" />
            <span>
              {lang === 'zh' ? '失败' : 'Failed'}:{' '}
              <strong className="text-slate-900 dark:text-slate-100">{summary.failed}</strong>
            </span>
          </span>

          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 rounded-[2px] shrink-0"
              style={{ backgroundColor: palette.pending }}
              aria-hidden="true"
            />
            <Clock className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            <span>
              {lang === 'zh' ? '等待中' : 'Pending'}:{' '}
              <strong className="text-slate-900 dark:text-slate-100">{summary.pending}</strong>
            </span>
          </span>
        </div>

        {summary.avgDurationMs > 0 && (
          <span className="text-[11px] text-slate-500 dark:text-slate-400">
            {lang === 'zh' ? '平均耗时' : 'Avg'}: {summary.avgDurationMs.toFixed(0)} ms/
            {lang === 'zh' ? '样本' : 'specimen'}
          </span>
        )}
      </div>
    </section>
  );
}
