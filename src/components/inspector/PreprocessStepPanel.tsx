import { useEffect, useState } from 'react';
import {
  Check,
  Crop,
  MoveHorizontal,
  RotateCcw,
  SlidersHorizontal,
} from 'lucide-react';
import type {
  Calibration,
  Lang,
  Specimen,
  ToolMode,
  UnifiedRecipe,
} from '../../types/vexel';
import { OPERATOR_CATALOG } from '../../engine/operators';
import { assessLowContrastScore } from '../../engine/multiscaleFusion';
import { InfoPopover } from '../InfoPopover';

const CORE_PREPROCESS_OPS = [
  'sem.destripe',
  'sem.flatten_bg',
  'sem.denoise',
  'sem.multiscale_fusion',
] as const;

const resolveCatalogOp = (op: string): string =>
  op === 'sem.flatten_bg' ? 'sem.background' : op;

interface PreprocessStepPanelProps {
  specimen: Specimen;
  recipe: UnifiedRecipe;
  lang: Lang;
  toolMode: ToolMode;
  onChangeToolMode: (mode: ToolMode) => void;
  manualCalLine?: { p1: [number, number]; p2: [number, number]; lengthPx: number; snapped?: boolean } | null;
  onClearManualCalLine?: () => void;
  onConfirmCalibration: () => void;
  onUpdateCalibration: (cal: Calibration) => void;
  pendingCropDraft: { cropPx: number; barPosition: 'bottom' | 'top' | 'none' };
  onUpdatePendingCropDraft: (draft: { cropPx: number; barPosition: 'bottom' | 'top' | 'none' }) => void;
  onConfirmInfoBarCrop: (cropPx: number, barPosition: 'bottom' | 'top' | 'none') => void;
  onRevertInfoBarCrop: () => void;
  onTogglePreprocessOp: (op: string) => void;
  onToggleStepEnabled: (stepId: string) => void;
  onUpdateStepParam: (stepId: string, key: string, value: number | boolean | string) => void;
  onResetStepParams: (stepId: string) => void;
  expertMode?: boolean;
}

export function PreprocessStepPanel({
  specimen,
  recipe,
  lang,
  toolMode,
  onChangeToolMode,
  manualCalLine = null,
  onClearManualCalLine,
  onConfirmCalibration,
  onUpdateCalibration,
  pendingCropDraft,
  onUpdatePendingCropDraft,
  onConfirmInfoBarCrop,
  onRevertInfoBarCrop,
  onTogglePreprocessOp,
  onToggleStepEnabled,
  onUpdateStepParam,
  onResetStepParams,
  expertMode = false,
}: PreprocessStepPanelProps) {
  const [pxSizeInput, setPxSizeInput] = useState(String(specimen.calibration.pixelSize));
  const [unitInput, setUnitInput] = useState<Calibration['spaceUnit']>(specimen.calibration.spaceUnit);
  const [scaleBarVal, setScaleBarVal] = useState(
    specimen.importReport?.scaleBarValue ? String(specimen.importReport.scaleBarValue) : '10'
  );
  const [scaleBarUnit, setScaleBarUnit] = useState<Calibration['spaceUnit']>(
    specimen.importReport?.scaleBarUnit ?? specimen.calibration.spaceUnit
  );

  useEffect(() => {
    setPxSizeInput(String(specimen.calibration.pixelSize));
    setUnitInput(specimen.calibration.spaceUnit);
    if (specimen.importReport?.scaleBarValue) {
      setScaleBarVal(String(specimen.importReport.scaleBarValue));
    }
    if (specimen.importReport?.scaleBarUnit) {
      setScaleBarUnit(specimen.importReport.scaleBarUnit);
    }
  }, [specimen.id, specimen.calibration.pixelSize, specimen.calibration.spaceUnit, specimen.importReport]);

  const lowContrast = assessLowContrastScore(
    specimen.gray,
    specimen.width,
    specimen.calibration.cropRows ?? specimen.height
  );

  const coreResolvedOps = new Set<string>(CORE_PREPROCESS_OPS.map(resolveCatalogOp));
  const extraPreprocessSteps = recipe.steps.filter((step) => {
    const resolved = resolveCatalogOp(step.op);
    const spec = OPERATOR_CATALOG.find((o) => o.op === resolved);
    return (
      spec?.category === 'preprocess' &&
      !coreResolvedOps.has(resolved)
    );
  });

  const rawBarCropped = Boolean(specimen.rawRgba && (specimen.rawCroppedBarPx ?? 0) > 0);
  const maxCropPx = Math.max(40, Math.round((specimen.rawHeight ?? specimen.height) * 0.35));

  const applyScaleBarLine = () => {
    if (!manualCalLine || manualCalLine.lengthPx <= 0) return;
    const phys = Number(scaleBarVal);
    if (!Number.isFinite(phys) || phys <= 0) return;
    const computedPxSize = phys / manualCalLine.lengthPx;
    onUpdateCalibration({
      ...specimen.calibration,
      pixelSize: Number(computedPxSize.toPrecision(5)),
      spaceUnit: scaleBarUnit,
      source: 'manual',
      confirmed: true,
    });
    onClearManualCalLine?.();
    onChangeToolMode('pan');
  };

  const applyDirectCalibration = () => {
    const val = Number(pxSizeInput);
    if (!Number.isFinite(val) || val <= 0) return;
    onUpdateCalibration({
      ...specimen.calibration,
      pixelSize: val,
      spaceUnit: unitInput,
      source: 'manual',
      confirmed: true,
    });
  };

  const renderParamControls = (stepId: string, op: string, params: Record<string, number | boolean | string>) => {
    const spec = OPERATOR_CATALOG.find((o) => o.op === resolveCatalogOp(op));
    if (!spec || spec.params.length === 0) return null;
    return (
      <div className="space-y-2 pt-2 border-t border-slate-200/70 dark:border-slate-800">
        {spec.params.map((p) => {
          const val = params[p.key] ?? p.defaultValue;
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
                  onChange={(e) => onUpdateStepParam(stepId, p.key, e.target.checked)}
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
                  onChange={(e) => onUpdateStepParam(stepId, p.key, e.target.value)}
                  className="rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-1.5 py-0.5 text-[11px] text-slate-800 dark:text-slate-100 cursor-pointer"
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
                onChange={(e) => onUpdateStepParam(stepId, p.key, Number(e.target.value))}
                className="w-full accent-blue-600 dark:accent-cyan-500 cursor-pointer"
              />
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className="space-y-3">
      {/* 1. Scale Calibration */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <MoveHorizontal className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'zh' ? '1. 比例尺标定' : '1. Scale Calibration'}
            </span>
            <InfoPopover
              title={lang === 'zh' ? '标定方法' : 'Calibration'}
              content={
                lang === 'zh'
                  ? '点击「描线标定比例尺」，悬停比例尺起点即可自动吸附端点，拖动至终点自动双端亚像素锁定（按住 Alt 可自由手绘）；输入物理长度并应用后，比例尺自动固定于图像右下角。'
                  : 'Click Trace Scale Bar, hover the start edge to lock it magnetically, and drag to the opposite end for symmetric dual-endpoint sub-pixel snapping (hold Alt for freehand). Confirmed scale bars stay anchored in the bottom-right corner.'
              }
            />
          </div>
          {specimen.calibration.confirmed ? (
            <span className="text-[10.5px] font-mono text-emerald-600 dark:text-emerald-400">
              ✓ {lang === 'zh' ? '已标定' : 'Calibrated'}
            </span>
          ) : (
            <button
              type="button"
              onClick={onConfirmCalibration}
              className="text-[11px] font-medium text-blue-600 dark:text-cyan-400 hover:underline cursor-pointer"
            >
              {lang === 'zh' ? '直接确认' : 'Confirm'}
            </button>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() =>
              onChangeToolMode(toolMode === 'calibrate_line' ? 'pan' : 'calibrate_line')
            }
            className={`flex-1 flex items-center justify-center gap-1.5 rounded border px-2.5 py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
              toolMode === 'calibrate_line'
                ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300'
                : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 hover:border-blue-500/60 dark:hover:border-cyan-500/60'
            }`}
          >
            <MoveHorizontal className="w-3.5 h-3.5" />
            <span>
              {toolMode === 'calibrate_line'
                ? lang === 'zh'
                  ? '正在描线（拖动比例尺）'
                  : 'Tracing scale bar…'
                : lang === 'zh'
                  ? '描线标定比例尺 (C)'
                  : 'Trace Scale Bar (C)'}
            </span>
          </button>
          {manualCalLine && (
            <button
              type="button"
              onClick={onClearManualCalLine}
              className="p-1.5 rounded border border-slate-200 dark:border-slate-700 text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 cursor-pointer"
              title={lang === 'zh' ? '清除标定线' : 'Clear line'}
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        {manualCalLine && (
          <div className="rounded bg-blue-50/80 dark:bg-cyan-500/10 border border-blue-200 dark:border-cyan-500/30 p-2 space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-slate-600 dark:text-slate-300">
                {lang === 'zh' ? '实测像素长度' : 'Measured length'}
              </span>
              <span className="font-mono font-semibold text-blue-700 dark:text-cyan-300 tabular-nums">
                {manualCalLine.lengthPx.toFixed(1)} px
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              <input
                type="number"
                step="any"
                value={scaleBarVal}
                onChange={(e) => setScaleBarVal(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') applyScaleBarLine();
                }}
                className="w-20 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-2 py-1 text-xs font-mono text-slate-900 dark:text-slate-100"
                placeholder="10"
              />
              <select
                value={scaleBarUnit}
                onChange={(e) => setScaleBarUnit(e.target.value as Calibration['spaceUnit'])}
                className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-1.5 py-1 text-xs font-mono text-slate-900 dark:text-slate-100 cursor-pointer"
              >
                <option value="nm">nm</option>
                <option value="µm">µm</option>
                <option value="mm">mm</option>
              </select>
              <button
                type="button"
                onClick={applyScaleBarLine}
                className="flex-1 rounded bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 text-[11px] font-semibold py-1 px-2 cursor-pointer"
              >
                {lang === 'zh' ? '应用标定' : 'Apply'}
              </button>
            </div>
          </div>
        )}

        <div className="flex items-center gap-1.5">
          <span className="text-[11px] text-slate-500 dark:text-slate-400 shrink-0">
            {lang === 'zh' ? '像素当量' : 'Pixel size'}
          </span>
          <input
            type="number"
            step="any"
            value={pxSizeInput}
            onChange={(e) => setPxSizeInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') applyDirectCalibration();
            }}
            className="flex-1 min-w-0 rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1 text-xs font-mono text-slate-900 dark:text-slate-100"
          />
          <select
            value={unitInput}
            onChange={(e) => setUnitInput(e.target.value as Calibration['spaceUnit'])}
            className="rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-1.5 py-1 text-xs font-mono text-slate-900 dark:text-slate-100 cursor-pointer"
          >
            <option value="nm">nm/px</option>
            <option value="µm">µm/px</option>
            <option value="mm">mm/px</option>
            <option value="px">px</option>
          </select>
          <button
            type="button"
            onClick={applyDirectCalibration}
            className="inline-flex items-center justify-center rounded border border-blue-500/40 dark:border-cyan-500/40 bg-blue-50 dark:bg-cyan-500/10 hover:bg-blue-100 dark:hover:bg-cyan-500/20 text-blue-700 dark:text-cyan-300 px-2 py-1 text-[11px] cursor-pointer"
            title={lang === 'zh' ? '保存像素当量' : 'Save pixel size'}
          >
            <Check className="w-3.5 h-3.5" />
          </button>
        </div>
      </section>

      {/* 2. Info Bar Crop */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Crop className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'zh' ? '2. 信息栏裁剪' : '2. Info Bar Crop'}
            </span>
            <InfoPopover
              title={lang === 'zh' ? '底栏 / 顶栏裁剪' : 'Data Bar Removal'}
              content={
                lang === 'zh'
                  ? '切除 SEM 底部或顶部文字信息栏，避免文字干扰背景校平与颗粒分割；裁剪可随时还原。'
                  : 'Trims embedded SEM text banners at the top or bottom so text does not interfere with segmentation. Fully reversible.'
              }
            />
          </div>
          {rawBarCropped && (
            <button
              type="button"
              onClick={onRevertInfoBarCrop}
              className="text-[11px] text-amber-600 dark:text-amber-400 hover:underline cursor-pointer"
            >
              {lang === 'zh' ? '还原原图' : 'Revert'}
            </button>
          )}
        </div>

        <div className="grid grid-cols-3 gap-1">
          {(['bottom', 'top', 'none'] as const).map((pos) => (
            <button
              key={pos}
              type="button"
              onClick={() =>
                onUpdatePendingCropDraft({
                  ...pendingCropDraft,
                  barPosition: pos,
                  cropPx: pos === 'none' ? 0 : Math.max(24, pendingCropDraft.cropPx || 48),
                })
              }
              className={`rounded border py-1 text-[11px] transition-colors cursor-pointer ${
                pendingCropDraft.barPosition === pos
                  ? 'border-blue-600 dark:border-cyan-500 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-300 font-medium'
                  : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:border-slate-300 dark:hover:border-slate-600'
              }`}
            >
              {pos === 'bottom'
                ? lang === 'zh'
                  ? '底部'
                  : 'Bottom'
                : pos === 'top'
                  ? lang === 'zh'
                    ? '顶部'
                    : 'Top'
                  : lang === 'zh'
                    ? '不裁剪'
                    : 'None'}
            </button>
          ))}
        </div>

        {pendingCropDraft.barPosition !== 'none' && (
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <input
                type="range"
                min={0}
                max={maxCropPx}
                step={2}
                value={pendingCropDraft.cropPx}
                onChange={(e) =>
                  onUpdatePendingCropDraft({
                    ...pendingCropDraft,
                    cropPx: Number(e.target.value),
                  })
                }
                className="flex-1 accent-blue-600 dark:accent-cyan-500 cursor-pointer"
              />
              <span className="w-12 text-right font-mono text-[11px] text-slate-800 dark:text-slate-200 tabular-nums">
                {pendingCropDraft.cropPx} px
              </span>
            </div>
            <button
              type="button"
              onClick={() =>
                onConfirmInfoBarCrop(pendingCropDraft.cropPx, pendingCropDraft.barPosition)
              }
              className="w-full rounded border border-blue-500/40 dark:border-cyan-500/40 bg-blue-50 dark:bg-cyan-500/10 hover:bg-blue-100 dark:hover:bg-cyan-500/20 text-blue-700 dark:text-cyan-300 text-[11px] font-medium py-1 transition-colors cursor-pointer"
            >
              {lang === 'zh' ? '应用裁剪' : 'Apply Crop'}
            </button>
          </div>
        )}
      </section>

      {/* 3. Image Enhancement & Filtering Operators (all 4 core ops always accessible) */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <SlidersHorizontal className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'zh' ? '3. 图像增强与滤波' : '3. Enhancement & Filters'}
            </span>
            <InfoPopover
              title={lang === 'zh' ? '预处理算子' : 'Preprocessing Operators'}
              content={
                lang === 'zh'
                  ? '勾选即可实时启用对应预处理算子并展开参数滑块；按需开关，调整后画布即时更新。'
                  : 'Toggle any preprocessing operator to enable it immediately and adjust its live parameters.'
              }
            />
          </div>
          {lowContrast.isLowContrast && (
            <span className="text-[10px] font-mono text-amber-600 dark:text-amber-400">
              {lang === 'zh' ? '低对比度' : 'Low contrast'}
            </span>
          )}
        </div>

        <div className="space-y-2">
          {CORE_PREPROCESS_OPS.map((op) => {
            const catalogOp = resolveCatalogOp(op);
            const spec = OPERATOR_CATALOG.find((o) => o.op === catalogOp);
            if (!spec) return null;
            const step = recipe.steps.find(
              (s) => s.op === catalogOp || s.op === op
            );
            const isEnabled = Boolean(step?.enabled);
            return (
              <div
                key={op}
                className={`rounded border p-2 space-y-1.5 transition-colors ${
                  isEnabled
                    ? 'border-blue-500/40 dark:border-cyan-500/40 bg-blue-50/40 dark:bg-cyan-500/5'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-950/40'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <label className="flex items-center gap-2 cursor-pointer min-w-0">
                    <input
                      type="checkbox"
                      checked={isEnabled}
                      onChange={() => onTogglePreprocessOp(catalogOp)}
                      className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-500 w-3.5 h-3.5 shrink-0 cursor-pointer"
                    />
                    <span className="text-[11.5px] font-medium text-slate-800 dark:text-slate-100 truncate">
                      {lang === 'zh' ? spec.labelZh : spec.labelEn}
                    </span>
                  </label>
                  <div className="flex items-center gap-1 shrink-0">
                    <InfoPopover
                      title={lang === 'zh' ? spec.labelZh : spec.labelEn}
                      content={lang === 'zh' ? spec.descZh : spec.descEn}
                    />
                    {expertMode && step && isEnabled && spec.params.length > 0 && (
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
                {expertMode && step && isEnabled && renderParamControls(step.id, step.op, step.params)}
              </div>
            );
          })}

          {extraPreprocessSteps.map((step) => {
            const spec = OPERATOR_CATALOG.find((o) => o.op === step.op);
            if (!spec) return null;
            return (
              <div
                key={step.id}
                className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-950/40 p-2 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <label className="flex items-center gap-2 cursor-pointer min-w-0">
                    <input
                      type="checkbox"
                      checked={step.enabled}
                      onChange={() => onToggleStepEnabled(step.id)}
                      className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-500 w-3.5 h-3.5 shrink-0 cursor-pointer"
                    />
                    <span className="text-[11.5px] font-medium text-slate-800 dark:text-slate-100 truncate">
                      {lang === 'zh' ? spec.labelZh : spec.labelEn}
                    </span>
                  </label>
                  <div className="flex items-center gap-1 shrink-0">
                    <InfoPopover
                      title={lang === 'zh' ? spec.labelZh : spec.labelEn}
                      content={lang === 'zh' ? spec.descZh : spec.descEn}
                    />
                    {expertMode && step.enabled && spec.params.length > 0 && (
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
                {expertMode && step.enabled && renderParamControls(step.id, step.op, step.params)}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
