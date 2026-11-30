import { useMemo, useState } from 'react';
import { AlertTriangle, RotateCcw, X } from 'lucide-react';
import type { Lang } from '../types/vexel';
import {
  DEFAULT_UI_PREFS,
  SHORTCUT_CATALOG,
  detectShortcutConflicts,
  formatKeyboardEventToShortcut,
  resolveShortcuts,
  type OverlayStyleMode,
  type ShortcutPresetId,
  type UiPreferences,
  type WheelMode,
  type WheelSensitivity,
} from '../engine/uiPreferences';

interface PreferencesModalProps {
  lang: Lang;
  prefs: UiPreferences;
  onSave: (next: UiPreferences) => void;
  onClose: () => void;
}

export function PreferencesModal({ lang, prefs, onSave, onClose }: PreferencesModalProps) {
  const [draft, setDraft] = useState<UiPreferences>(() => ({
    ...prefs,
    shortcutOverrides: { ...prefs.shortcutOverrides },
  }));
  const [recordingId, setRecordingId] = useState<string | null>(null);

  const resolved = useMemo(() => resolveShortcuts(draft), [draft]);
  const conflicts = useMemo(() => detectShortcutConflicts(resolved), [resolved]);
  const hasConflicts = Object.keys(conflicts).length > 0;

  const setOverride = (id: string, key: string) => {
    setDraft((prev) => ({
      ...prev,
      shortcutOverrides: { ...prev.shortcutOverrides, [id]: key },
    }));
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/60 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label={lang === 'zh' ? '偏好设置与快捷键' : 'Preferences & Shortcuts'}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-2xl max-h-[86vh] flex flex-col rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0F172A] shadow-2xl overflow-hidden text-slate-900 dark:text-slate-100">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <h2 className="text-[15px] font-semibold tracking-tight">
            {lang === 'zh' ? '偏好设置与快捷键自定义' : 'Preferences & Shortcut Customization'}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5 text-[13px]">
          {/* Section 1: Wheel & Live Preview */}
          <section className="space-y-3">
            <h3 className="text-[13px] font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'zh' ? '画布滚轮与实时响应' : 'Canvas Wheel & Live Responsiveness'}
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-[12px] text-slate-500 dark:text-slate-400">
                  {lang === 'zh' ? '默认滚轮行为' : 'Default Wheel Behavior'}
                </span>
                <select
                  value={draft.wheelMode}
                  onChange={(e) => setDraft((p) => ({ ...p, wheelMode: e.target.value as WheelMode }))}
                  className="w-full h-8 px-2.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-[12.5px]"
                >
                  <option value="zoom">
                    {lang === 'zh' ? '默认缩放画布（Alt+滚轮调阈值）' : 'Zoom canvas (Alt+Wheel adjusts threshold)'}
                  </option>
                  <option value="threshold">
                    {lang === 'zh' ? '分割页默认调阈值（Ctrl+滚轮缩放）' : 'Adjust threshold on Segment (Ctrl+Wheel zooms)'}
                  </option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-[12px] text-slate-500 dark:text-slate-400">
                  {lang === 'zh' ? '滚轮阈值灵敏度' : 'Wheel Threshold Sensitivity'}
                </span>
                <select
                  value={draft.wheelSensitivity}
                  onChange={(e) =>
                    setDraft((p) => ({ ...p, wheelSensitivity: e.target.value as WheelSensitivity }))
                  }
                  className="w-full h-8 px-2.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-[12.5px]"
                >
                  <option value="low">{lang === 'zh' ? '精细 (0.5× 步长)' : 'Fine (0.5× step)'}</option>
                  <option value="medium">{lang === 'zh' ? '标准 (1.0× 步长)' : 'Standard (1.0× step)'}</option>
                  <option value="high">{lang === 'zh' ? '快速 (2.0× 步长)' : 'Fast (2.0× step)'}</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-[12px] text-slate-500 dark:text-slate-400">
                  {lang === 'zh' ? '实时预览防抖延迟 (ms)' : 'Live Preview Debounce (ms)'}
                </span>
                <div className="flex items-center gap-2">
                  <input
                    type="range"
                    min={0}
                    max={400}
                    step={20}
                    value={draft.liveDebounceMs}
                    onChange={(e) => setDraft((p) => ({ ...p, liveDebounceMs: Number(e.target.value) }))}
                    className="flex-1 accent-blue-600 dark:accent-cyan-400"
                  />
                  <span className="w-12 text-right font-mono tabular-nums text-[12px]">
                    {draft.liveDebounceMs}ms
                  </span>
                </div>
              </label>

              <label className="space-y-1">
                <span className="text-[12px] text-slate-500 dark:text-slate-400">
                  {lang === 'zh' ? '默认分割叠加样式 (Shift+C)' : 'Default Overlay Style (Shift+C)'}
                </span>
                <select
                  value={draft.overlayStyle}
                  onChange={(e) =>
                    setDraft((p) => ({ ...p, overlayStyle: e.target.value as OverlayStyleMode }))
                  }
                  className="w-full h-8 px-2.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-[12.5px]"
                >
                  <option value="outline">{lang === 'zh' ? '仅轮廓线' : 'Outline Only'}</option>
                  <option value="fill">{lang === 'zh' ? '半透明填充' : 'Translucent Fill'}</option>
                  <option value="pseudocolor">
                    {lang === 'zh' ? '随机实例伪彩（便于分辨相邻目标）' : 'Random Instance Pseudocolor'}
                  </option>
                </select>
              </label>
            </div>
          </section>

          {/* Section 2: Shortcut Preset & Custom Bindings */}
          <section className="space-y-2.5 pt-3 border-t border-slate-200 dark:border-slate-800">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-[13px] font-semibold">
                {lang === 'zh' ? '快捷键方案与自定义键位' : 'Shortcut Presets & Custom Keybindings'}
              </h3>
              <div className="flex items-center gap-2">
                <select
                  value={draft.shortcutPreset}
                  onChange={(e) =>
                    setDraft((p) => ({
                      ...p,
                      shortcutPreset: e.target.value as ShortcutPresetId,
                      shortcutOverrides: {},
                    }))
                  }
                  className="h-7 px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-[12px]"
                >
                  <option value="vexel">Vexel ({lang === 'zh' ? '默认' : 'Default'})</option>
                  <option value="imagej">ImageJ / Fiji {lang === 'zh' ? '风格' : 'Style'}</option>
                </select>
                <button
                  type="button"
                  onClick={() => setDraft({ ...DEFAULT_UI_PREFS, shortcutOverrides: {} })}
                  className="h-7 px-2 rounded border border-slate-300 dark:border-slate-700 text-[11.5px] flex items-center gap-1 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>{lang === 'zh' ? '恢复默认' : 'Reset'}</span>
                </button>
              </div>
            </div>

            {hasConflicts && (
              <div className="px-3 py-2 rounded border border-amber-400/60 bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 text-[12px] flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>
                  {lang === 'zh'
                    ? '检测到快捷键冲突，请调整标红的重复按键后再保存。'
                    : 'Shortcut conflict detected. Resolve highlighted duplicates before saving.'}
                </span>
              </div>
            )}

            <div className="border border-slate-200 dark:border-slate-800 rounded-md divide-y divide-slate-200/80 dark:divide-slate-800/80">
              {SHORTCUT_CATALOG.map((item) => {
                const key = resolved[item.id] ?? '';
                const isConflict = Boolean(key && conflicts[key.toLowerCase()]);
                const isRecording = recordingId === item.id;
                return (
                  <div
                    key={item.id}
                    className={`px-3 py-1.5 flex items-center justify-between gap-3 text-[12px] ${
                      isConflict ? 'bg-rose-50/70 dark:bg-rose-950/30' : ''
                    }`}
                  >
                    <div className="min-w-0">
                      <span className="text-slate-400 dark:text-slate-500 mr-2">
                        {lang === 'zh' ? item.groupZh : item.groupEn}
                      </span>
                      <span className="font-medium text-slate-800 dark:text-slate-200">
                        {lang === 'zh' ? item.labelZh : item.labelEn}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setRecordingId(isRecording ? null : item.id)}
                      onKeyDown={(e) => {
                        if (!isRecording) return;
                        e.preventDefault();
                        e.stopPropagation();
                        if (e.key === 'Escape') {
                          setRecordingId(null);
                          return;
                        }
                        const seq = formatKeyboardEventToShortcut(e.nativeEvent);
                        if (seq) {
                          setOverride(item.id, seq);
                          setRecordingId(null);
                        }
                      }}
                      className={`h-6 min-w-[118px] px-2 rounded border font-mono text-[11px] text-center cursor-pointer transition-colors ${
                        isRecording
                          ? 'border-blue-500 dark:border-cyan-400 bg-blue-50 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-200'
                          : isConflict
                          ? 'border-rose-500 text-rose-700 dark:text-rose-300'
                          : 'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 text-slate-700 dark:text-slate-300'
                      }`}
                    >
                      {isRecording
                        ? lang === 'zh'
                          ? '请按下组合键…'
                          : 'Press keys…'
                        : key || (lang === 'zh' ? '未绑定' : 'Unbound')}
                    </button>
                  </div>
                );
              })}
            </div>
          </section>
        </div>

        {/* Footer */}
        <div className="px-5 py-3 border-t border-slate-200 dark:border-slate-800 flex items-center justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="h-8 px-3.5 rounded-md border border-slate-300 dark:border-slate-700 text-[12.5px] font-medium hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
          >
            {lang === 'zh' ? '取消' : 'Cancel'}
          </button>
          <button
            type="button"
            disabled={hasConflicts}
            onClick={() => {
              onSave(draft);
              onClose();
            }}
            className="h-8 px-4 rounded-md bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 text-[12.5px] font-semibold disabled:opacity-40 cursor-pointer"
          >
            {lang === 'zh' ? '保存并应用' : 'Save & Apply'}
          </button>
        </div>
      </div>
    </div>
  );
}

interface ShortcutSheetModalProps {
  lang: Lang;
  prefs: UiPreferences;
  onClose: () => void;
  onOpenPreferences: () => void;
}

export function ShortcutSheetModal({
  lang,
  prefs,
  onClose,
  onOpenPreferences,
}: ShortcutSheetModalProps) {
  const resolved = useMemo(() => resolveShortcuts(prefs), [prefs]);
  const mouseGestures = [
    {
      label: lang === 'zh' ? '增减分割阈值 / 增强强度' : 'Adjust segmentation threshold / strength',
      key: 'Alt + Wheel',
    },
    {
      label: lang === 'zh' ? '精细微调阈值 (0.25×)' : 'Fine threshold step (0.25×)',
      key: 'Alt + Shift + Wheel',
    },
    {
      label: lang === 'zh' ? '调节标注叠加透明度' : 'Adjust overlay opacity',
      key: 'Shift + Wheel',
    },
    {
      label: lang === 'zh' ? '按住瞬时透视纯原图（隐藏标注）' : 'Hold to peek raw original image',
      key: '\\ (Hold)',
    },
    {
      label: lang === 'zh' ? '点击分割目标聚光灯高亮（压暗其他）' : 'Click object to spotlight (dims others)',
      key: 'Click / Shift+Click',
    },
    {
      label: lang === 'zh' ? '排除 / 删除当前高亮目标' : 'Delete / exclude highlighted object(s)',
      key: 'Delete / Esc',
    },
  ];

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/60 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label={lang === 'zh' ? '快捷键速查表' : 'Shortcut Cheat Sheet'}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-xl max-h-[82vh] flex flex-col rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0F172A] shadow-2xl overflow-hidden text-slate-900 dark:text-slate-100">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <h2 className="text-[15px] font-semibold">
            {lang === 'zh' ? '快捷键与画布手势速查' : 'Keyboard Shortcuts & Canvas Gestures'}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4 text-[12.5px]">
          <div className="space-y-1.5">
            <h3 className="font-semibold text-slate-800 dark:text-slate-200">
              {lang === 'zh' ? '鼠标滚轮与画布直觉手势' : 'Mouse Wheel & Canvas Gestures'}
            </h3>
            <div className="divide-y divide-slate-200/70 dark:divide-slate-800/80 border border-slate-200 dark:border-slate-800 rounded-md">
              {mouseGestures.map((g) => (
                <div key={g.key} className="px-3 py-1.5 flex items-center justify-between gap-2">
                  <span>{g.label}</span>
                  <kbd className="px-2 py-0.5 rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 font-mono text-[11px]">
                    {g.key}
                  </kbd>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <h3 className="font-semibold text-slate-800 dark:text-slate-200">
              {lang === 'zh' ? '全局快捷键' : 'Global Shortcuts'}
            </h3>
            <div className="divide-y divide-slate-200/70 dark:divide-slate-800/80 border border-slate-200 dark:border-slate-800 rounded-md">
              {SHORTCUT_CATALOG.map((item) => (
                <div key={item.id} className="px-3 py-1.5 flex items-center justify-between gap-2">
                  <span>
                    <span className="text-slate-400 mr-2">
                      {lang === 'zh' ? item.groupZh : item.groupEn}
                    </span>
                    {lang === 'zh' ? item.labelZh : item.labelEn}
                  </span>
                  <kbd className="px-2 py-0.5 rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 font-mono text-[11px]">
                    {resolved[item.id] || '—'}
                  </kbd>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="px-5 py-3 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <button
            type="button"
            onClick={() => {
              onClose();
              onOpenPreferences();
            }}
            className="text-[12px] text-blue-600 dark:text-cyan-400 hover:underline cursor-pointer"
          >
            {lang === 'zh' ? '自定义快捷键与滚轮灵敏度 →' : 'Customize shortcuts & wheel sensitivity →'}
          </button>
          <button
            type="button"
            onClick={onClose}
            className="h-8 px-4 rounded-md bg-blue-600 dark:bg-cyan-500 text-white dark:text-slate-950 text-[12.5px] font-semibold cursor-pointer"
          >
            {lang === 'zh' ? '关闭' : 'Close'}
          </button>
        </div>
      </div>
    </div>
  );
}
