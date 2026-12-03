import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Box,
  Check,
  Copy,
  EyeOff,
  FileCode2,
  FileJson,
  GitCompareArrows,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type {
  HumanCorrection,
  Lang,
  RunResult,
  RunVersionSnapshot,
  Specimen,
  UnifiedRecipe,
  VolumeAnalysisResult,
} from '../../types/vexel';
import {
  suggestCorrectionsFromAnomalies,
  type CorrectionSuggestion,
} from '../../engine/anomalySuggestions';
import { buildMethodsParagraphs } from '../../engine/exporters';
import {
  DistributionHistogram,
  IntensityProfileChart,
  PoissonComparisonChart,
} from '../ScientificCharts';
import { NcRatioHistogramPanel } from '../NcRatioHistogramPanel';
import { InfoPopover } from '../InfoPopover';
import {
  getObjectClassMeta,
  isClassificationMetricKey,
  summarizeObjectClasses,
} from '../../engine/instanceColors';

export type ResultsSubTab = 'metrics' | 'review' | 'provenance';

interface ReportStepPanelProps {
  specimen: Specimen;
  recipe: UnifiedRecipe;
  result: RunResult | null;
  lang: Lang;
  resultsSubTab: ResultsSubTab;
  onChangeResultsSubTab: (sub: ResultsSubTab) => void;
  selectedObjectId: number | null;
  onSelectObject: (id: number | null) => void;
  corrections: HumanCorrection[];
  onAddCorrection: (corr: Omit<HumanCorrection, 'id' | 'timestamp'>) => void;
  onClearCorrections: () => void;
  onApplySuggestedFix?: (suggestions: CorrectionSuggestion[]) => void;
  runHistory: RunVersionSnapshot[];
  onGenerateComparisonBaseline: () => void;
  onRunActiveWorkflow: () => void;
  onExportVexflow: () => void;
  onExportReproducePy: () => void;
  onOpen3DStudio?: () => void;
  volumeAnalysis?: VolumeAnalysisResult | null;
  classificationEnabled: boolean;
  onToggleClassification: () => void;
}

export function ReportStepPanel({
  specimen,
  recipe,
  result,
  lang,
  resultsSubTab,
  onChangeResultsSubTab,
  selectedObjectId,
  onSelectObject,
  corrections,
  onAddCorrection,
  onClearCorrections,
  onApplySuggestedFix,
  runHistory,
  onGenerateComparisonBaseline,
  onRunActiveWorkflow,
  onExportVexflow,
  onExportReproducePy,
  onOpen3DStudio,
  volumeAnalysis,
  classificationEnabled,
  onToggleClassification,
}: ReportStepPanelProps) {
  const [copiedMethods, setCopiedMethods] = useState(false);

  const suggestions = useMemo(() => {
    if (!result) return [];
    return suggestCorrectionsFromAnomalies(specimen, recipe, result);
  }, [specimen, recipe, result]);

  const methodsText = useMemo(() => {
    if (!result) return '';
    const m = buildMethodsParagraphs(specimen, result);
    return lang === 'zh' ? m.zh : m.en;
  }, [specimen, result, lang]);

  const handleCopyMethods = async () => {
    if (!methodsText) return;
    try {
      await navigator.clipboard.writeText(methodsText);
      setCopiedMethods(true);
      setTimeout(() => setCopiedMethods(false), 1800);
    } catch {
      // Clipboard blocked in sandboxed iframe
    }
  };

  if (!result) {
    return (
      <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-4 text-center space-y-2.5">
        <div className="text-xs text-slate-500 dark:text-slate-400">
          {lang === 'zh' ? '尚未生成分割统计结果。' : 'No analysis result yet.'}
        </div>
        <button
          type="button"
          onClick={onRunActiveWorkflow}
          className="inline-flex items-center gap-1.5 rounded-md bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium px-3 py-1.5"
        >
          <Play className="w-3.5 h-3.5" />
          <span>{lang === 'zh' ? '运行当前配方' : 'Run Active Recipe'}</span>
        </button>
      </div>
    );
  }

  const activeObjects = result.objects.filter((o) => !o.excluded);
  const excludedCount = result.objects.length - activeObjects.length;
  const visibleSummary = classificationEnabled
    ? result.summary.slice(0, 6)
    : result.summary.filter((m) => !isClassificationMetricKey(m.key)).slice(0, 6);
  const classBreakdown = classificationEnabled ? summarizeObjectClasses(result.objects) : [];
  const passCount = classBreakdown.filter((c) => c.isPass).reduce((acc, c) => acc + c.count, 0);
  const failCount = classBreakdown.filter((c) => !c.isPass).reduce((acc, c) => acc + c.count, 0);

  return (
    <div className="space-y-3">
      {/* Opt-in Classification & Pass/Fail QC Switch */}
      <div className="flex items-center justify-between gap-2 rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 px-2.5 py-1.5">
        <label className="flex items-center gap-2 cursor-pointer select-none min-w-0">
          <input
            type="checkbox"
            checked={classificationEnabled}
            onChange={onToggleClassification}
            className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-500 w-3.5 h-3.5 shrink-0 cursor-pointer"
          />
          <span className="text-[11px] font-medium text-slate-700 dark:text-slate-200 truncate">
            {lang === 'zh' ? '分类与合格/不合格判定' : 'Classification & Pass/Fail QC'}
          </span>
        </label>
        <InfoPopover
          content={
            lang === 'zh'
              ? '默认关闭，仅输出纯几何测量统计。开启后显示形态分类分布、合格/不合格判定，并将画布掩膜切换为按分类着色。'
              : 'Disabled by default for pure metrology. Enable to view class breakdowns, pass/fail QC alerts, and class-colored canvas masks.'
          }
        />
      </div>

      {/* Compact Report Sub-Navigation */}
      <div className="grid grid-cols-3 gap-1 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-100/80 dark:bg-slate-950 p-0.5 text-[11px]">
        {[
          { id: 'metrics' as ResultsSubTab, zh: '统计图表', en: 'Metrics' },
          { id: 'review' as ResultsSubTab, zh: `目标 (${activeObjects.length})`, en: `Objects (${activeObjects.length})` },
          { id: 'provenance' as ResultsSubTab, zh: '导出溯源', en: 'Export' },
        ].map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => onChangeResultsSubTab(tab.id)}
            className={`rounded py-1 font-medium transition-colors ${
              resultsSubTab === tab.id
                ? 'bg-white dark:bg-slate-800 text-cyan-700 dark:text-cyan-300 shadow-xs'
                : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
            }`}
          >
            {lang === 'zh' ? tab.zh : tab.en}
          </button>
        ))}
      </div>

      {/* SUB-TAB 1: METRICS & CHARTS */}
      {resultsSubTab === 'metrics' && (
        <div className="space-y-3">
          {/* KPI Summary Grid */}
          <div className="grid grid-cols-2 gap-1.5">
            {visibleSummary.map((m) => (
              <div
                key={m.key}
                className={`rounded-md border px-2.5 py-2 ${
                  m.highlight
                    ? 'border-cyan-500/40 bg-cyan-500/5'
                    : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10px] text-slate-500 dark:text-slate-400 truncate">
                    {lang === 'zh' ? m.labelZh : m.labelEn}
                  </span>
                  {classificationEnabled && (m.detailZh || m.detailEn) && (
                    <InfoPopover
                      content={lang === 'zh' ? m.detailZh : m.detailEn}
                    />
                  )}
                </div>
                <div className="text-sm font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums mt-0.5 truncate">
                  {m.value === null ? '—' : m.value}
                  {m.unit ? <span className="text-[10px] font-normal text-slate-400 ml-1">{m.unit}</span> : null}
                </div>
              </div>
            ))}
          </div>

          {/* Classification & Pass/Fail Breakdown (only when explicitly enabled) */}
          {classificationEnabled && classBreakdown.length > 0 && (
            <div className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-2.5 space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-semibold text-slate-800 dark:text-slate-100">
                  {lang === 'zh' ? '分类与合格率分布' : 'Class & Pass/Fail Breakdown'}
                </span>
                <span className="font-mono text-[10.5px] tabular-nums text-emerald-600 dark:text-emerald-400">
                  {lang === 'zh'
                    ? `合格 ${passCount} / 异常 ${failCount}`
                    : `Pass ${passCount} / Fail ${failCount}`}
                </span>
              </div>
              <div className="space-y-1">
                {classBreakdown.map((item) => (
                  <div
                    key={item.key}
                    className="flex items-center justify-between text-[11px] gap-2"
                  >
                    <span className="flex items-center gap-1.5 min-w-0">
                      <span
                        className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                        style={{ backgroundColor: item.color }}
                      />
                      <span className="text-slate-700 dark:text-slate-200 truncate">
                        {lang === 'zh' ? item.labelZh : item.labelEn}
                      </span>
                    </span>
                    <span className="font-mono text-slate-600 dark:text-slate-300 tabular-nums shrink-0">
                      {item.count} ({item.pct.toFixed(1)}%)
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* QC Warnings (only shown when Classification & Pass/Fail QC is enabled) */}
          {classificationEnabled && result.warnings.length > 0 && (
            <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2.5 space-y-1">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-amber-700 dark:text-amber-300">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>{lang === 'zh' ? `质控提示 (${result.warnings.length})` : `QC Alerts (${result.warnings.length})`}</span>
              </div>
              <ul className="space-y-0.5 text-[11px] text-amber-800 dark:text-amber-200/90">
                {result.warnings.slice(0, 3).map((w, i) => (
                  <li key={i} className="truncate">• {w}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Quantitative Charts (D3) */}
          {result.histogram && result.histogram.values.length > 0 && (
            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-2.5">
              <DistributionHistogram data={result.histogram} lang={lang} />
            </div>
          )}

          {result.poissonChart && (
            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-2.5">
              <PoissonComparisonChart data={result.poissonChart} lang={lang} />
            </div>
          )}

          {result.profileChart && (
            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-2.5">
              <IntensityProfileChart
                positions={result.profileChart.positions}
                intensities={result.profileChart.intensities}
                edges={result.profileChart.edges}
                unit={result.profileChart.unit}
                title={lang === 'zh' ? '强度剖面分布' : 'Intensity Profile'}
              />
            </div>
          )}

          {result.objects.some((o) => o.subAreaRatioPct !== undefined) && (
            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-2.5">
              <NcRatioHistogramPanel
                objects={result.objects}
                dimension="2d"
                selectedObjectId={selectedObjectId}
                onSelectObject={onSelectObject}
                spaceUnit={specimen.calibration.spaceUnit}
                lang={lang}
              />
            </div>
          )}

          {/* Optional 3D Z-Stack volumetric summary link (NO 2.5D surface preview) */}
          {volumeAnalysis && onOpen3DStudio && (
            <button
              type="button"
              onClick={onOpen3DStudio}
              className="w-full flex items-center justify-between rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 px-3 py-2 text-xs hover:border-cyan-500/60 transition-colors"
            >
              <span className="flex items-center gap-1.5 font-medium text-slate-700 dark:text-slate-200">
                <Box className="w-3.5 h-3.5 text-cyan-500" />
                <span>{lang === 'zh' ? '3D Z-Stack 体积统计' : '3D Z-Stack Metrics'}</span>
              </span>
              <span className="font-mono text-[11px] text-cyan-600 dark:text-cyan-400">
                {volumeAnalysis.objects.filter((o) => o.kind === 'cell_3d').length}{' '}
                {lang === 'zh' ? '细胞' : 'cells'} →
              </span>
            </button>
          )}
        </div>
      )}

      {/* SUB-TAB 2: OBJECTS & ANOMALY REVIEW */}
      {resultsSubTab === 'review' && (
        <div className="space-y-3">
          {/* Anomaly Quick-Fixes (shown only when Classification & QC is enabled) */}
          {classificationEnabled && suggestions.length > 0 && onApplySuggestedFix && (
            <div className="rounded-lg border border-amber-500/35 bg-amber-500/5 p-2.5 space-y-2">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs font-semibold text-amber-700 dark:text-amber-300">
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>{lang === 'zh' ? '异常一键修正' : 'Anomaly Quick-Fixes'}</span>
                </span>
                <button
                  type="button"
                  onClick={() => onApplySuggestedFix(suggestions)}
                  className="rounded bg-amber-600 hover:bg-amber-500 text-white text-[10px] font-medium px-2 py-0.5"
                >
                  {lang === 'zh' ? '全部应用' : 'Apply All'}
                </button>
              </div>
              <div className="space-y-1.5">
                {suggestions.map((s) => (
                  <div
                    key={s.id}
                    className="flex items-center justify-between gap-2 rounded border border-amber-500/20 bg-white/80 dark:bg-slate-900/70 px-2 py-1.5 text-[11px]"
                  >
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="truncate text-slate-800 dark:text-slate-100">
                        {lang === 'zh' ? s.titleZh : s.titleEn}
                      </span>
                      <InfoPopover
                        title={lang === 'zh' ? s.anomalyZh : s.anomalyEn}
                        content={lang === 'zh' ? s.detailZh : s.detailEn}
                      />
                    </div>
                    <button
                      type="button"
                      onClick={() => onApplySuggestedFix([s])}
                      className="shrink-0 rounded border border-amber-500/40 px-1.5 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-300 hover:bg-amber-500/15"
                    >
                      {lang === 'zh' ? '应用' : 'Fix'}
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Object Table */}
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 overflow-hidden">
            <div className="flex items-center justify-between px-2.5 py-2 border-b border-slate-100 dark:border-slate-800 text-[11px]">
              <span className="font-semibold text-slate-700 dark:text-slate-200">
                {lang === 'zh' ? '目标明细' : 'Detections'} ({activeObjects.length}
                {excludedCount > 0 ? ` / -${excludedCount}` : ''})
              </span>
              {corrections.length > 0 && (
                <button
                  type="button"
                  onClick={onClearCorrections}
                  className="text-[10px] text-rose-500 hover:underline flex items-center gap-0.5"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>{lang === 'zh' ? '撤销修正' : 'Reset'}</span>
                </button>
              )}
            </div>
            <div className="max-h-72 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800">
              {result.objects.slice(0, 120).map((obj) => {
                const isSelected = selectedObjectId === obj.id;
                const mainMetric =
                  obj.diameter !== undefined
                    ? `D=${obj.diameter.toFixed(2)}`
                    : obj.width !== undefined
                      ? `W=${obj.width.toFixed(2)}`
                      : obj.thickness !== undefined
                        ? `T=${obj.thickness.toFixed(2)}`
                        : obj.area !== undefined
                          ? `A=${obj.area.toFixed(1)}`
                          : '';
                return (
                  <div
                    key={obj.id}
                    onClick={() => onSelectObject(isSelected ? null : obj.id)}
                    className={`flex items-center justify-between px-2.5 py-1.5 text-[11px] cursor-pointer transition-colors ${
                      obj.excluded
                        ? 'opacity-45 line-through bg-slate-50 dark:bg-slate-950'
                        : isSelected
                          ? 'bg-cyan-500/15 text-cyan-800 dark:text-cyan-200'
                          : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                    }`}
                  >
                    <div className="flex items-center gap-2 font-mono tabular-nums min-w-0">
                      <span className="font-semibold text-slate-800 dark:text-slate-100">
                        #{obj.id}
                      </span>
                      <span className="text-slate-600 dark:text-slate-300 truncate">
                        {mainMetric} {specimen.calibration.spaceUnit}
                      </span>
                      {classificationEnabled && !obj.excluded && (() => {
                        const clsMeta = getObjectClassMeta(obj);
                        return (
                          <span className="inline-flex items-center gap-1 text-[10px] font-sans text-slate-600 dark:text-slate-300 shrink-0">
                            <span
                              className="w-2 h-2 rounded-[2px] shrink-0"
                              style={{ backgroundColor: clsMeta.color }}
                            />
                            <span>{lang === 'zh' ? clsMeta.labelZh : clsMeta.labelEn}</span>
                          </span>
                        );
                      })()}
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onAddCorrection({
                          specimenId: specimen.id,
                          objectId: obj.id,
                          field: 'excluded',
                          oldValue: Boolean(obj.excluded),
                          newValue: !obj.excluded,
                        });
                      }}
                      className="p-1 rounded text-slate-400 hover:text-rose-500"
                      title={obj.excluded ? (lang === 'zh' ? '恢复' : 'Restore') : (lang === 'zh' ? '排除' : 'Exclude')}
                    >
                      <EyeOff className="w-3 h-3" />
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 3: EXPORT & PROVENANCE */}
      {resultsSubTab === 'provenance' && (
        <div className="space-y-3">
          {/* Export Buttons */}
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-xs font-semibold text-slate-800 dark:text-slate-100">
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" />
                <span>{lang === 'zh' ? '可复现导出' : 'Reproducible Export'}</span>
              </span>
              <InfoPopover
                title={lang === 'zh' ? '溯源哈希与复现' : 'Provenance'}
                content={
                  <div className="font-mono text-[10px] space-y-1">
                    <div>Recipe: {result.recipeDigest.slice(0, 12)}</div>
                    <div>Result: {result.resultDigest.slice(0, 12)}</div>
                    <div>Input: {result.provenance.inputSha256.slice(0, 12)}</div>
                  </div>
                }
              />
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={onExportVexflow}
                className="flex items-center justify-center gap-1.5 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 hover:border-cyan-500/60 py-2 text-[11px] font-medium text-slate-700 dark:text-slate-200"
              >
                <FileJson className="w-3.5 h-3.5 text-cyan-500" />
                <span>.vexflow.json</span>
              </button>
              <button
                type="button"
                onClick={onExportReproducePy}
                className="flex items-center justify-center gap-1.5 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 hover:border-cyan-500/60 py-2 text-[11px] font-medium text-slate-700 dark:text-slate-200"
              >
                <FileCode2 className="w-3.5 h-3.5 text-emerald-500" />
                <span>reproduce.py</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => void handleCopyMethods()}
              className="w-full flex items-center justify-center gap-1.5 rounded-md border border-slate-200 dark:border-slate-700 hover:border-cyan-500/60 py-1.5 text-[11px] font-medium text-slate-700 dark:text-slate-200"
            >
              {copiedMethods ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-500" />
                  <span>{lang === 'zh' ? '已复制论文方法段' : 'Copied Methods'}</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  <span>{lang === 'zh' ? '复制 Methods 论文描述' : 'Copy Methods Paragraph'}</span>
                </>
              )}
            </button>
          </div>

          {/* Version History Comparison */}
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-xs font-semibold text-slate-800 dark:text-slate-100">
                <GitCompareArrows className="w-3.5 h-3.5 text-cyan-500" />
                <span>{lang === 'zh' ? '版本对照' : 'Run Versions'}</span>
              </span>
              <button
                type="button"
                onClick={onGenerateComparisonBaseline}
                className="text-[11px] text-cyan-600 dark:text-cyan-400 hover:underline"
              >
                {lang === 'zh' ? '+ 生成基线对照' : '+ Baseline'}
              </button>
            </div>
            {runHistory.length === 0 ? (
              <div className="text-[11px] text-slate-400">
                {lang === 'zh' ? '暂无历史运行快照' : 'No run snapshots yet'}
              </div>
            ) : (
              <div className="space-y-1 max-h-36 overflow-y-auto">
                {runHistory.slice(0, 6).map((snap) => (
                  <div
                    key={snap.id}
                    className="flex items-center justify-between rounded border border-slate-100 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40 px-2 py-1 text-[11px] font-mono tabular-nums"
                  >
                    <span className="truncate text-slate-700 dark:text-slate-200">
                      v{snap.version} · {snap.label}
                    </span>
                    <span className="text-slate-400 shrink-0 ml-2">
                      {snap.result.objects.filter((o) => !o.excluded).length} obj
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
