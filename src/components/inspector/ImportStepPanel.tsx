import { useState } from 'react';
import {
  CheckCircle2,
  FileImage,
  Microscope,
  Upload,
} from 'lucide-react';
import type { Lang, Specimen } from '../../types/vexel';
import { MICROSCOPY_FORMAT_REGISTRY } from '../../engine/microscopyDecoder';
import { InfoPopover } from '../InfoPopover';

interface ImportStepPanelProps {
  specimen: Specimen;
  specimens: Specimen[];
  lang: Lang;
  autoRunOnImport: boolean;
  onToggleAutoRunOnImport: () => void;
  onSwitchSpecimen: (id: string) => void;
  onTriggerUpload: () => void;
  onDropFile: (file: File) => void;
}

export function ImportStepPanel({
  specimen,
  specimens,
  lang,
  autoRunOnImport,
  onToggleAutoRunOnImport,
  onSwitchSpecimen,
  onTriggerUpload,
  onDropFile,
}: ImportStepPanelProps) {
  const [isDragOver, setIsDragOver] = useState(false);

  const report = specimen.importReport;
  const cal = specimen.calibration;

  return (
    <div className="space-y-3">
      {/* 1. Upload Dropzone */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Upload className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'zh' ? '导入图像' : 'Import Image'}
            </span>
            <InfoPopover
              title={lang === 'zh' ? '支持的科研图像格式' : 'Supported Formats'}
              content={
                <div className="space-y-1.5">
                  <p>
                    {lang === 'zh'
                      ? '支持拖拽或选择单张显微图像，自动解析厂商元标尺与信息栏。'
                      : 'Drag or pick a microscopy image; vendor scale metadata and info bars are parsed automatically.'}
                  </p>
                  <div className="flex flex-wrap gap-1 pt-0.5 font-mono text-[10px] text-slate-600 dark:text-slate-300">
                    {MICROSCOPY_FORMAT_REGISTRY.slice(0, 10)
                      .map((f) => f.extensions[0])
                      .join(' · ')}
                  </div>
                </div>
              }
            />
          </div>
          <label className="inline-flex items-center gap-1.5 cursor-pointer select-none text-[11px] text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={autoRunOnImport}
              onChange={onToggleAutoRunOnImport}
              className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-500 w-3.5 h-3.5 cursor-pointer"
            />
            <span>{lang === 'zh' ? '自动分析' : 'Auto-run'}</span>
          </label>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragOver(true);
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragOver(false);
            const file = e.dataTransfer.files?.[0];
            if (file) onDropFile(file);
          }}
          onClick={onTriggerUpload}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') onTriggerUpload();
          }}
          className={`rounded border border-dashed p-3.5 text-center cursor-pointer transition-colors ${
            isDragOver
              ? 'border-blue-500 dark:border-cyan-400 bg-blue-50/70 dark:bg-cyan-500/10'
              : 'border-slate-300 dark:border-slate-700 hover:border-blue-500/70 dark:hover:border-cyan-500/70 hover:bg-slate-50 dark:hover:bg-slate-800/50'
          }`}
        >
          <FileImage className="w-5 h-5 mx-auto text-blue-600 dark:text-cyan-400 mb-1" />
          <div className="text-xs font-medium text-slate-700 dark:text-slate-200">
            {lang === 'zh' ? '点击选择或拖拽图像文件' : 'Click or drop image file'}
          </div>
          <div className="text-[10px] text-slate-500 dark:text-slate-400 mt-0.5 font-mono">
            TIFF · PNG · JPG · DM3 · CZI · ND2
          </div>
        </div>
      </section>

      {/* 2. QuPath-Style Project Specimen List */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 overflow-hidden">
        <div className="flex items-center justify-between px-3 py-2 border-b border-slate-100 dark:border-slate-800">
          <div className="flex items-center gap-1.5">
            <Microscope className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'zh' ? '项目样本列表' : 'Project Specimens'}
            </span>
          </div>
          <span className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
            {specimens.length}
          </span>
        </div>

        <div className="max-h-44 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800/80">
          {specimens.map((sp) => {
            const active = sp.id === specimen.id;
            return (
              <button
                key={sp.id}
                type="button"
                onClick={() => onSwitchSpecimen(sp.id)}
                className={`w-full text-left px-3 py-2 flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                  active
                    ? 'bg-blue-50/90 dark:bg-cyan-500/12 text-blue-800 dark:text-cyan-200'
                    : 'hover:bg-slate-50 dark:hover:bg-slate-800/50 text-slate-700 dark:text-slate-300'
                }`}
              >
                <div className="min-w-0">
                  <div className="text-[11.5px] font-medium truncate">
                    {sp.name}
                  </div>
                  <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                    {sp.width}×{sp.height} px · {sp.modality === 'sem' ? 'SEM' : 'Optical'}
                  </div>
                </div>
                <span
                  className={`text-[10px] font-mono shrink-0 tabular-nums ${
                    sp.calibration.confirmed
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-amber-600 dark:text-amber-400'
                  }`}
                >
                  {sp.calibration.confirmed ? '✓ cal' : 'px'}
                </span>
              </button>
            );
          })}
        </div>
      </section>

      {/* 3. Active Specimen Metadata Summary */}
      <section className="rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3">
        <div className="grid grid-cols-2 gap-2 text-[11px]">
          <div>
            <div className="text-[10px] text-slate-500 dark:text-slate-400">
              {lang === 'zh' ? '像素尺寸' : 'Dimensions'}
            </div>
            <div className="font-mono text-slate-900 dark:text-slate-100 tabular-nums mt-0.5">
              {specimen.width} × {specimen.height} px
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500 dark:text-slate-400">
              {lang === 'zh' ? '物理标定' : 'Calibration'}
            </div>
            <div className="font-mono text-slate-900 dark:text-slate-100 tabular-nums flex items-center gap-1 mt-0.5">
              {cal.confirmed ? (
                <>
                  <CheckCircle2 className="w-3 h-3 text-emerald-500 shrink-0" />
                  <span className="truncate">
                    {cal.pixelSize < 0.01 ? cal.pixelSize.toExponential(2) : cal.pixelSize.toFixed(3)} {cal.spaceUnit}/px
                  </span>
                </>
              ) : (
                <span className="text-amber-600 dark:text-amber-400">
                  {lang === 'zh' ? '待标定 (px)' : 'Unconfirmed'}
                </span>
              )}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500 dark:text-slate-400">
              {lang === 'zh' ? '成像模态' : 'Modality'}
            </div>
            <div className="text-slate-900 dark:text-slate-100 truncate mt-0.5">
              {specimen.modality === 'sem'
                ? 'SEM'
                : lang === 'zh'
                  ? '光学 / 微流控'
                  : 'Optical / Microfluidics'}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500 dark:text-slate-400">
              {lang === 'zh' ? '识别场景' : 'Scene'}
            </div>
            <div className="text-slate-900 dark:text-slate-100 truncate mt-0.5">
              {report
                ? lang === 'zh'
                  ? report.sceneLabelZh
                  : report.sceneLabelEn
                : specimen.subType}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
