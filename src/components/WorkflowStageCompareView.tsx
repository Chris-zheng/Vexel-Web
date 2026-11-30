import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeftRight, Columns2, Eye, EyeOff, Maximize2, X } from 'lucide-react';
import type { Lang, OverlayShape, RunResult, Specimen } from '../types/vexel';
import {
  buildComparableStageOptions,
  resolveDefaultCompareStages,
  type ComparableStageOption,
} from '../engine/workflowPerformance';

interface WorkflowStageCompareViewProps {
  specimen: Specimen;
  result: RunResult | null;
  lang: Lang;
  darkMode: boolean;
  contrast: number;
  brightness: number;
  leftStageId: string;
  rightStageId: string;
  onChangeLeftStageId: (id: string) => void;
  onChangeRightStageId: (id: string) => void;
  onClose: () => void;
}

function buildStageOffscreenCanvas(
  specimen: Specimen,
  stage: ComparableStageOption,
  viewWidth: number,
  viewHeight: number,
  contrast: number,
  brightness: number
): HTMLCanvasElement {
  const off = document.createElement('canvas');
  off.width = viewWidth;
  off.height = viewHeight;
  const ctx = off.getContext('2d')!;
  const out = ctx.createImageData(viewWidth, viewHeight);
  const dst = out.data;

  const useRawUpload =
    stage.isRawSource &&
    Boolean(specimen.rawRgba && specimen.rawWidth === viewWidth && specimen.rawHeight === viewHeight);
  const srcRgba = useRawUpload ? specimen.rawRgba! : specimen.rgba;
  const previewGray = !stage.isRawSource && !stage.isCropOnly ? stage.gray : undefined;
  const probMap = !stage.isRawSource && !stage.isCropOnly ? stage.probMap : undefined;

  const n = viewWidth * viewHeight;
  for (let i = 0; i < n; i++) {
    let r: number;
    let g: number;
    let b: number;
    if (previewGray && i < previewGray.length) {
      const v = previewGray[i];
      r = v;
      g = v;
      b = v;
    } else {
      const baseIdx = i * 4;
      r = srcRgba[baseIdx] ?? 0;
      g = srcRgba[baseIdx + 1] ?? 0;
      b = srcRgba[baseIdx + 2] ?? 0;
    }

    r = (r - 128) * contrast + 128 + brightness;
    g = (g - 128) * contrast + 128 + brightness;
    b = (b - 128) * contrast + 128 + brightness;

    if (probMap && i < probMap.length) {
      const p = probMap[i];
      if (p > 0.15) {
        const alpha = Math.min(0.68, (p - 0.15) * 0.85);
        const hr = p > 0.65 ? 245 : 6;
        const hg = p > 0.65 ? 158 : 182;
        const hb = p > 0.65 ? 11 : 212;
        r = r * (1 - alpha) + hr * alpha;
        g = g * (1 - alpha) + hg * alpha;
        b = b * (1 - alpha) + hb * alpha;
      }
    }

    dst[i * 4] = r < 0 ? 0 : r > 255 ? 255 : r;
    dst[i * 4 + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
    dst[i * 4 + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
    dst[i * 4 + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
  return off;
}

function drawOverlayShapes(
  ctx: CanvasRenderingContext2D,
  shapes: OverlayShape[],
  zoom: number
) {
  ctx.save();
  ctx.lineWidth = Math.max(1, 1.5 / zoom);
  for (const s of shapes) {
    if (s.layer === 'roi') continue;
    ctx.strokeStyle = s.color || '#06B6D4';
    ctx.fillStyle = s.fill || 'rgba(6, 182, 212, 0.16)';
    ctx.setLineDash(s.dashed ? [5 / zoom, 3 / zoom] : []);

    if (s.kind === 'polygon' && s.points.length >= 3) {
      ctx.beginPath();
      ctx.moveTo(s.points[0][0], s.points[0][1]);
      for (let i = 1; i < s.points.length; i++) {
        ctx.lineTo(s.points[i][0], s.points[i][1]);
      }
      ctx.closePath();
      if (s.fill) ctx.fill();
      ctx.stroke();
    } else if (s.kind === 'polyline' && s.points.length >= 2) {
      ctx.beginPath();
      ctx.moveTo(s.points[0][0], s.points[0][1]);
      for (let i = 1; i < s.points.length; i++) {
        ctx.lineTo(s.points[i][0], s.points[i][1]);
      }
      ctx.stroke();
    } else if (s.kind === 'circle' && s.points.length >= 2) {
      const [cx, cy] = s.points[0];
      const [rx, ry] = s.points[1];
      ctx.beginPath();
      ctx.ellipse(cx, cy, Math.max(0.5, rx), Math.max(0.5, ry), 0, 0, Math.PI * 2);
      if (s.fill) ctx.fill();
      ctx.stroke();
    } else if (s.kind === 'box' && s.points.length >= 2) {
      const [x1, y1] = s.points[0];
      const [x2, y2] = s.points[1];
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
  }
  ctx.setLineDash([]);
  ctx.restore();
}

function sampleStageIntensity(
  specimen: Specimen,
  stage: ComparableStageOption,
  x: number,
  y: number,
  viewWidth: number,
  viewHeight: number
): number | null {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  if (ix < 0 || iy < 0 || ix >= viewWidth || iy >= viewHeight) return null;
  const idx = iy * viewWidth + ix;
  if (!stage.isRawSource && !stage.isCropOnly && stage.gray && idx < stage.gray.length) {
    return Math.round(stage.gray[idx]);
  }
  const base = idx * 4;
  if (base + 2 >= specimen.rgba.length) return null;
  return Math.round(
    0.299 * specimen.rgba[base] + 0.587 * specimen.rgba[base + 1] + 0.114 * specimen.rgba[base + 2]
  );
}

export function WorkflowStageCompareView({
  specimen,
  result,
  lang,
  darkMode,
  contrast,
  brightness,
  leftStageId,
  rightStageId,
  onChangeLeftStageId,
  onChangeRightStageId,
  onClose,
}: WorkflowStageCompareViewProps) {
  const options = useMemo(
    () => buildComparableStageOptions(specimen, result, lang),
    [specimen, result, lang]
  );

  const resolvedIds = useMemo(
    () => resolveDefaultCompareStages(options, leftStageId, rightStageId),
    [options, leftStageId, rightStageId]
  );

  useEffect(() => {
    if (resolvedIds.leftId !== leftStageId) onChangeLeftStageId(resolvedIds.leftId);
    if (resolvedIds.rightId !== rightStageId) onChangeRightStageId(resolvedIds.rightId);
  }, [resolvedIds.leftId, resolvedIds.rightId, leftStageId, rightStageId, onChangeLeftStageId, onChangeRightStageId]);

  const leftStage = useMemo(
    () => options.find((o) => o.id === resolvedIds.leftId) ?? options[0],
    [options, resolvedIds.leftId]
  );
  const rightStage = useMemo(
    () => options.find((o) => o.id === resolvedIds.rightId) ?? options[options.length - 1],
    [options, resolvedIds.rightId]
  );

  const viewWidth = specimen.width;
  const viewHeight =
    specimen.calibration.cropRows && specimen.calibration.cropRows < specimen.height
      ? specimen.calibration.cropRows
      : specimen.height;

  const [showOverlaysOnSeg, setShowOverlaysOnSeg] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [hoverPt, setHoverPt] = useState<{ x: number; y: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const dragOriginRef = useRef<{ x: number; y: number; px: number; py: number } | null>(null);

  const leftPaneRef = useRef<HTMLDivElement>(null);
  const rightPaneRef = useRef<HTMLDivElement>(null);
  const leftCanvasRef = useRef<HTMLCanvasElement>(null);
  const rightCanvasRef = useRef<HTMLCanvasElement>(null);

  const leftOffscreen = useMemo(
    () =>
      leftStage
        ? buildStageOffscreenCanvas(specimen, leftStage, viewWidth, viewHeight, contrast, brightness)
        : null,
    [specimen, leftStage, viewWidth, viewHeight, contrast, brightness]
  );

  const rightOffscreen = useMemo(
    () =>
      rightStage
        ? buildStageOffscreenCanvas(specimen, rightStage, viewWidth, viewHeight, contrast, brightness)
        : null,
    [specimen, rightStage, viewWidth, viewHeight, contrast, brightness]
  );

  const fitToPane = useCallback(() => {
    const pane = leftPaneRef.current;
    if (!pane) return;
    const rect = pane.getBoundingClientRect();
    const pad = 24;
    const zx = (rect.width - pad * 2) / viewWidth;
    const zy = (rect.height - pad * 2) / viewHeight;
    const z = Math.max(0.2, Math.min(4, Math.min(zx, zy)));
    setZoom(Number(z.toFixed(3)));
    setPan({ x: 0, y: 0 });
  }, [viewWidth, viewHeight]);

  useEffect(() => {
    const id = window.requestAnimationFrame(() => fitToPane());
    return () => window.cancelAnimationFrame(id);
  }, [fitToPane, specimen.id]);

  // Draw synchronized dual panes
  useEffect(() => {
    const drawPane = (
      canvas: HTMLCanvasElement | null,
      pane: HTMLDivElement | null,
      offscreen: HTMLCanvasElement | null,
      stage: ComparableStageOption | undefined
    ) => {
      if (!canvas || !pane || !offscreen || !stage) return;
      const rect = pane.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.max(1, Math.floor(rect.width));
      const ch = Math.max(1, Math.floor(rect.height));
      if (canvas.width !== cw * dpr || canvas.height !== ch * dpr) {
        canvas.width = cw * dpr;
        canvas.height = ch * dpr;
      }
      const ctx = canvas.getContext('2d')!;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      ctx.fillStyle = darkMode ? '#070A12' : '#EEF2F6';
      ctx.fillRect(0, 0, cw, ch);

      const originX = cw / 2 + pan.x - (viewWidth * zoom) / 2;
      const originY = ch / 2 + pan.y - (viewHeight * zoom) / 2;

      ctx.save();
      ctx.translate(originX, originY);
      ctx.scale(zoom, zoom);
      ctx.imageSmoothingEnabled = zoom < 2;
      ctx.drawImage(offscreen, 0, 0);

      // Draw segmentation overlays when toggled on a segmentation/final stage
      if (showOverlaysOnSeg && stage.showFinalOverlays && result && result.shapes.length > 0) {
        drawOverlayShapes(ctx, result.shapes, zoom);
      }

      // Frame border
      ctx.strokeStyle = darkMode ? 'rgba(148, 163, 184, 0.3)' : 'rgba(15, 23, 42, 0.22)';
      ctx.lineWidth = 1 / zoom;
      ctx.strokeRect(0, 0, viewWidth, viewHeight);

      // Synchronized crosshair probe across both panes
      if (hoverPt && hoverPt.x >= 0 && hoverPt.y >= 0 && hoverPt.x <= viewWidth && hoverPt.y <= viewHeight) {
        ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)';
        ctx.lineWidth = 1 / zoom;
        ctx.setLineDash([4 / zoom, 3 / zoom]);
        ctx.beginPath();
        ctx.moveTo(hoverPt.x, 0);
        ctx.lineTo(hoverPt.x, viewHeight);
        ctx.moveTo(0, hoverPt.y);
        ctx.lineTo(viewWidth, hoverPt.y);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.restore();
    };

    drawPane(leftCanvasRef.current, leftPaneRef.current, leftOffscreen, leftStage);
    drawPane(rightCanvasRef.current, rightPaneRef.current, rightOffscreen, rightStage);
  }, [
    leftOffscreen,
    rightOffscreen,
    leftStage,
    rightStage,
    darkMode,
    zoom,
    pan,
    hoverPt,
    viewWidth,
    viewHeight,
    showOverlaysOnSeg,
    result,
  ]);

  const toImageCoords = (e: React.MouseEvent<HTMLDivElement>, pane: HTMLDivElement | null) => {
    if (!pane) return null;
    const rect = pane.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    const originX = rect.width / 2 + pan.x - (viewWidth * zoom) / 2;
    const originY = rect.height / 2 + pan.y - (viewHeight * zoom) / 2;
    return { x: (cx - originX) / zoom, y: (cy - originY) / zoom };
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
    setZoom((z) => Number(Math.max(0.2, Math.min(8, z * factor)).toFixed(3)));
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    setDragging(true);
    dragOriginRef.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>, pane: HTMLDivElement | null) => {
    if (dragging && dragOriginRef.current) {
      const dx = e.clientX - dragOriginRef.current.x;
      const dy = e.clientY - dragOriginRef.current.y;
      setPan({ x: dragOriginRef.current.px + dx, y: dragOriginRef.current.py + dy });
    }
    const pt = toImageCoords(e, pane);
    if (pt && pt.x >= 0 && pt.y >= 0 && pt.x < viewWidth && pt.y < viewHeight) {
      setHoverPt(pt);
    } else {
      setHoverPt(null);
    }
  };

  const handleMouseUp = () => {
    setDragging(false);
    dragOriginRef.current = null;
  };

  const probeStats = useMemo(() => {
    if (!hoverPt || !leftStage || !rightStage) return null;
    const valA = sampleStageIntensity(specimen, leftStage, hoverPt.x, hoverPt.y, viewWidth, viewHeight);
    const valB = sampleStageIntensity(specimen, rightStage, hoverPt.x, hoverPt.y, viewWidth, viewHeight);
    if (valA === null || valB === null) return null;
    return {
      x: Math.floor(hoverPt.x),
      y: Math.floor(hoverPt.y),
      valA,
      valB,
      delta: valB - valA,
    };
  }, [hoverPt, leftStage, rightStage, specimen, viewWidth, viewHeight]);

  return (
    <div
      className="flex-1 min-h-0 w-full flex flex-col bg-slate-100 dark:bg-[#070A12] select-none"
      data-testid="workflow-stage-compare-view"
    >
      {/* Synchronized Comparison Control Strip */}
      <div className="shrink-0 px-3 py-2 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0E1320] flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
        <div className="flex items-center gap-2 min-w-0 flex-wrap">
          <span className="flex items-center gap-1.5 font-semibold text-blue-700 dark:text-cyan-300 whitespace-nowrap shrink-0">
            <Columns2 className="w-3.5 h-3.5 shrink-0" />
            <span>{lang === 'zh' ? '工作流阶段对比' : 'Compare Workflow Stages'}</span>
          </span>

          <span className="text-slate-300 dark:text-slate-700" aria-hidden="true">
            |
          </span>

          {/* Stage A (Left) Selector */}
          <label className="flex items-center gap-1.5 whitespace-nowrap">
            <span className="font-mono text-[10.5px] font-semibold text-slate-500 dark:text-slate-400">
              A
            </span>
            <select
              aria-label={lang === 'zh' ? '选择左侧对比阶段' : 'Select left workflow stage'}
              value={resolvedIds.leftId}
              onChange={(e) => onChangeLeftStageId(e.target.value)}
              className="h-7 max-w-[190px] px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-[11.5px] font-mono text-slate-900 dark:text-slate-100 truncate cursor-pointer"
            >
              {options.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>

          {/* Swap A <-> B */}
          <button
            type="button"
            onClick={() => {
              const prevLeft = resolvedIds.leftId;
              const prevRight = resolvedIds.rightId;
              onChangeLeftStageId(prevRight);
              onChangeRightStageId(prevLeft);
            }}
            title={lang === 'zh' ? '互换左右阶段' : 'Swap left and right stages'}
            className="h-7 px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-600 dark:text-slate-300 flex items-center cursor-pointer"
          >
            <ArrowLeftRight className="w-3.5 h-3.5" />
          </button>

          {/* Stage B (Right) Selector */}
          <label className="flex items-center gap-1.5 whitespace-nowrap">
            <span className="font-mono text-[10.5px] font-semibold text-slate-500 dark:text-slate-400">
              B
            </span>
            <select
              aria-label={lang === 'zh' ? '选择右侧对比阶段' : 'Select right workflow stage'}
              value={resolvedIds.rightId}
              onChange={(e) => onChangeRightStageId(e.target.value)}
              className="h-7 max-w-[190px] px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-[11.5px] font-mono text-slate-900 dark:text-slate-100 truncate cursor-pointer"
            >
              {options.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        {/* Right Utilities: Synced Probe Readout, Overlay Toggle, Fit, Exit */}
        <div className="flex items-center gap-2 shrink-0">
          {probeStats && (
            <div className="hidden xl:flex items-center gap-2 font-mono text-[11px] tabular-nums text-slate-600 dark:text-slate-300 pr-2 border-r border-slate-200 dark:border-slate-800">
              <span>
                ({probeStats.x}, {probeStats.y})
              </span>
              <span aria-hidden="true">·</span>
              <span>
                I: {probeStats.valA} → {probeStats.valB}
              </span>
              <span
                className={
                  probeStats.delta > 0
                    ? 'text-emerald-600 dark:text-emerald-400 font-semibold'
                    : probeStats.delta < 0
                    ? 'text-amber-600 dark:text-amber-400 font-semibold'
                    : 'text-slate-400'
                }
              >
                (Δ{probeStats.delta >= 0 ? `+${probeStats.delta}` : probeStats.delta})
              </span>
            </div>
          )}

          <button
            type="button"
            onClick={() => setShowOverlaysOnSeg((v) => !v)}
            title={
              lang === 'zh'
                ? '在分割阶段上显示或隐藏检测轮廓叠加'
                : 'Toggle segmentation overlays on segmentation stages'
            }
            className={`h-7 px-2 rounded border text-[11px] flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
              showOverlaysOnSeg
                ? 'border-blue-500/60 dark:border-cyan-400/60 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-200 font-medium'
                : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400'
            }`}
          >
            {showOverlaysOnSeg ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span>{lang === 'zh' ? '叠加层' : 'Overlays'}</span>
          </button>

          <button
            type="button"
            onClick={fitToPane}
            title={lang === 'zh' ? '同步适应窗口并重置缩放' : 'Fit both panes to viewport'}
            className="h-7 px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-700 dark:text-slate-200 font-mono text-[11px] tabular-nums flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Maximize2 className="w-3 h-3" />
            <span>{Math.round(zoom * 100)}%</span>
          </button>

          <button
            type="button"
            onClick={onClose}
            className="h-7 px-2.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-rose-500/60 hover:text-rose-600 dark:hover:text-rose-400 text-slate-700 dark:text-slate-200 text-[11px] font-medium flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
            <span>{lang === 'zh' ? '退出对比' : 'Exit Compare'}</span>
          </button>
        </div>
      </div>

      {/* Side-by-Side Synchronized Dual Canvas Viewports */}
      <div className="flex-1 min-h-0 grid grid-cols-2 divide-x divide-slate-200 dark:divide-slate-800">
        {/* Left Pane (Stage A) */}
        <div className="relative flex flex-col min-w-0 min-h-0">
          <div className="shrink-0 px-3 py-1.5 border-b border-slate-200 dark:border-slate-800 bg-slate-50/90 dark:bg-[#0B0F1A] flex items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-1.5 min-w-0 truncate">
              <span className="font-mono font-bold text-blue-600 dark:text-cyan-400 shrink-0">A</span>
              <span className="font-medium text-slate-900 dark:text-slate-100 truncate">
                {leftStage?.label}
              </span>
            </div>
            <div className="flex items-center gap-1.5 font-mono text-[10.5px] text-slate-500 dark:text-slate-400 tabular-nums shrink-0">
              {leftStage && leftStage.durationMs > 0 && <span>{leftStage.durationMs} ms</span>}
              {leftStage?.qcSummary && (
                <>
                  {leftStage.durationMs > 0 && <span aria-hidden="true">·</span>}
                  <span className="max-w-[160px] truncate">{leftStage.qcSummary}</span>
                </>
              )}
            </div>
          </div>
          <div
            ref={leftPaneRef}
            className={`relative flex-1 min-h-0 overflow-hidden ${
              dragging ? 'cursor-grabbing' : 'cursor-crosshair'
            }`}
            onWheel={handleWheel}
            onMouseDown={handleMouseDown}
            onMouseMove={(e) => handleMouseMove(e, leftPaneRef.current)}
            onMouseUp={handleMouseUp}
            onMouseLeave={() => {
              handleMouseUp();
              setHoverPt(null);
            }}
          >
            <canvas ref={leftCanvasRef} className="block w-full h-full" />
          </div>
        </div>

        {/* Right Pane (Stage B) */}
        <div className="relative flex flex-col min-w-0 min-h-0">
          <div className="shrink-0 px-3 py-1.5 border-b border-slate-200 dark:border-slate-800 bg-slate-50/90 dark:bg-[#0B0F1A] flex items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-1.5 min-w-0 truncate">
              <span className="font-mono font-bold text-amber-600 dark:text-amber-400 shrink-0">B</span>
              <span className="font-medium text-slate-900 dark:text-slate-100 truncate">
                {rightStage?.label}
              </span>
            </div>
            <div className="flex items-center gap-1.5 font-mono text-[10.5px] text-slate-500 dark:text-slate-400 tabular-nums shrink-0">
              {rightStage && rightStage.durationMs > 0 && <span>{rightStage.durationMs} ms</span>}
              {rightStage?.qcSummary && (
                <>
                  {rightStage.durationMs > 0 && <span aria-hidden="true">·</span>}
                  <span className="max-w-[160px] truncate">{rightStage.qcSummary}</span>
                </>
              )}
            </div>
          </div>
          <div
            ref={rightPaneRef}
            className={`relative flex-1 min-h-0 overflow-hidden ${
              dragging ? 'cursor-grabbing' : 'cursor-crosshair'
            }`}
            onWheel={handleWheel}
            onMouseDown={handleMouseDown}
            onMouseMove={(e) => handleMouseMove(e, rightPaneRef.current)}
            onMouseUp={handleMouseUp}
            onMouseLeave={() => {
              handleMouseUp();
              setHoverPt(null);
            }}
          >
            <canvas ref={rightCanvasRef} className="block w-full h-full" />
          </div>
        </div>
      </div>

      {/* Compact Synchronized Bottom Hint Strip */}
      <div className="shrink-0 px-3 py-1 border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0E1320] flex items-center justify-between gap-2 text-[10.5px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
        <span>
          {lang === 'zh'
            ? '左键拖拽同步平移 · 滚轮同步缩放 · 十字准星实时对比两阶段像素灰度差'
            : 'Drag to pan in sync · Wheel to zoom in sync · Crosshair compares pixel intensity delta'}
        </span>
        {probeStats ? (
          <span>
            ({probeStats.x}, {probeStats.y}) · A={probeStats.valA} · B={probeStats.valB} · ΔI=
            {probeStats.delta >= 0 ? `+${probeStats.delta}` : probeStats.delta}
          </span>
        ) : (
          <span>
            {viewWidth}×{viewHeight} px
          </span>
        )}
      </div>
    </div>
  );
}
