import type { Lang } from '../types/vexel';

export type WorkflowStageId = 'import' | 'preprocess' | 'measure' | 'segment' | 'report';
export type PrepSubTabId = 'calibration' | 'databar' | 'enhance';
export type OverlayStyleMode = 'outline' | 'fill' | 'pseudocolor';
export type WheelMode = 'zoom' | 'threshold';
export type WheelSensitivity = 'low' | 'medium' | 'high';
export type ShortcutPresetId = 'vexel' | 'imagej';

export interface WorkflowStepDef {
  id: WorkflowStageId;
  order: number;
  labelZh: string;
  labelEn: string;
  tipZh: string;
  tipEn: string;
  skippable: boolean;
}

export const WORKFLOW_STEPS: readonly WorkflowStepDef[] = [
  {
    id: 'import',
    order: 1,
    labelZh: '① 导入',
    labelEn: '1. Import',
    tipZh: '导入或切换显微图像样本（1）',
    tipEn: 'Import or switch microscopy specimen (1)',
    skippable: false,
  },
  {
    id: 'preprocess',
    order: 2,
    labelZh: '② 预处理',
    labelEn: '2. Preprocess',
    tipZh: '校准、信息栏裁切、去条纹、平滑降噪、均一化与多尺度融合，可跳过（2）',
    tipEn: 'Calibration, databar crop, destripe, denoise, flatten, multiscale fusion — skippable (2)',
    skippable: true,
  },
  {
    id: 'measure',
    order: 3,
    labelZh: '③ 测量',
    labelEn: '3. Measure',
    tipZh: '手动长度、轮廓、剖面测量，可跳过（3）',
    tipEn: 'Manual line, profile and object measurements — skippable (3)',
    skippable: true,
  },
  {
    id: 'segment',
    order: 4,
    labelZh: '④ 分割',
    labelEn: '4. Segment',
    tipZh: '自动分割、阈值调节、结果核对与纠错，可跳过（4）',
    tipEn: 'Automatic segmentation, live threshold tuning & review — skippable (4)',
    skippable: true,
  },
  {
    id: 'report',
    order: 5,
    labelZh: '⑤ 报告',
    labelEn: '5. Report',
    tipZh: '按已完成步骤导出 Excel / CSV / SVG / HTML 报告与溯源脚本，可跳过（5）',
    tipEn: 'Export reports and reproducibility scripts for completed steps — skippable (5)',
    skippable: true,
  },
] as const;

export const SKIPPABLE_WORKFLOW_STEPS: ReadonlySet<WorkflowStageId> = new Set<WorkflowStageId>([
  'preprocess',
  'measure',
  'segment',
  'report',
]);

export function nextWorkflowStep(step: WorkflowStageId): WorkflowStageId | null {
  const idx = WORKFLOW_STEPS.findIndex((s) => s.id === step);
  return idx >= 0 && idx + 1 < WORKFLOW_STEPS.length ? WORKFLOW_STEPS[idx + 1].id : null;
}

export function prevWorkflowStep(step: WorkflowStageId): WorkflowStageId | null {
  const idx = WORKFLOW_STEPS.findIndex((s) => s.id === step);
  return idx > 0 ? WORKFLOW_STEPS[idx - 1].id : null;
}

export interface ShortcutItem {
  id: string;
  groupZh: string;
  groupEn: string;
  labelZh: string;
  labelEn: string;
  vexel: string;
  imagej: string;
}

export const SHORTCUT_CATALOG: readonly ShortcutItem[] = [
  { id: 'step_import', groupZh: '工作流', groupEn: 'Workflow', labelZh: '跳到 ① 导入', labelEn: 'Go to 1. Import', vexel: '1', imagej: '1' },
  { id: 'step_preprocess', groupZh: '工作流', groupEn: 'Workflow', labelZh: '跳到 ② 预处理', labelEn: 'Go to 2. Preprocess', vexel: '2', imagej: '2' },
  { id: 'step_measure', groupZh: '工作流', groupEn: 'Workflow', labelZh: '跳到 ③ 测量', labelEn: 'Go to 3. Measure', vexel: '3', imagej: '3' },
  { id: 'step_segment', groupZh: '工作流', groupEn: 'Workflow', labelZh: '跳到 ④ 分割', labelEn: 'Go to 4. Segment', vexel: '4', imagej: '4' },
  { id: 'step_report', groupZh: '工作流', groupEn: 'Workflow', labelZh: '跳到 ⑤ 报告', labelEn: 'Go to 5. Report', vexel: '5', imagej: '5' },
  { id: 'skip_step', groupZh: '工作流', groupEn: 'Workflow', labelZh: '跳过当前步骤', labelEn: 'Skip current step', vexel: 'Alt+S', imagej: 'Alt+S' },
  { id: 'prev_step', groupZh: '工作流', groupEn: 'Workflow', labelZh: '上一步', labelEn: 'Previous step', vexel: 'Alt+ArrowLeft', imagej: 'Alt+ArrowLeft' },
  { id: 'next_step', groupZh: '工作流', groupEn: 'Workflow', labelZh: '下一步', labelEn: 'Next step', vexel: 'Alt+ArrowRight', imagej: 'Alt+ArrowRight' },
  { id: 'toggle_overlay', groupZh: '画布与显示', groupEn: 'Canvas & Display', labelZh: '显示 / 隐藏全部标注', labelEn: 'Toggle all overlays', vexel: 'H', imagej: 'Ctrl+Shift+O' },
  { id: 'toggle_split', groupZh: '画布与显示', groupEn: 'Canvas & Display', labelZh: '左右对比卷帘', labelEn: 'Before / After split curtain', vexel: 'Shift+B', imagej: 'Shift+B' },
  { id: 'cycle_style', groupZh: '画布与显示', groupEn: 'Canvas & Display', labelZh: '切换分割样式（轮廓/填充/伪彩）', labelEn: 'Cycle style (outline/fill/pseudocolor)', vexel: 'Shift+C', imagej: 'Shift+C' },
  { id: 'toggle_wheel_mode', groupZh: '画布与显示', groupEn: 'Canvas & Display', labelZh: '切换单手滚轮调阈值模式', labelEn: 'Toggle wheel-threshold mode', vexel: 'T', imagej: 'Ctrl+Shift+T' },
  { id: 'clear_measurements', groupZh: '清除与撤销', groupEn: 'Clear & Undo', labelZh: '一键删除全部手动测量', labelEn: 'Clear all manual measurements', vexel: 'Ctrl+Shift+M', imagej: 'Ctrl+Shift+M' },
  { id: 'clear_analyses', groupZh: '清除与撤销', groupEn: 'Clear & Undo', labelZh: '一键清空全部分割结果', labelEn: 'Clear all segmentation results', vexel: 'Ctrl+Shift+S', imagej: 'Ctrl+Shift+S' },
  { id: 'clear_all', groupZh: '清除与撤销', groupEn: 'Clear & Undo', labelZh: '一键清空本图全部结果与标注', labelEn: 'Clear all results & overlays', vexel: 'Ctrl+Shift+Delete', imagej: 'Ctrl+Shift+Delete' },
  { id: 'undo', groupZh: '清除与撤销', groupEn: 'Clear & Undo', labelZh: '撤销上一步清除 / 编辑', labelEn: 'Undo last clear / edit', vexel: 'Ctrl+Z', imagej: 'Ctrl+Z' },
  { id: 'open_preferences', groupZh: '设置与帮助', groupEn: 'Settings & Help', labelZh: '打开偏好设置与快捷键', labelEn: 'Open preferences & shortcuts', vexel: 'Ctrl+,', imagej: 'Ctrl+,' },
  { id: 'show_shortcuts', groupZh: '设置与帮助', groupEn: 'Settings & Help', labelZh: '打开快捷键速查表', labelEn: 'Open shortcut cheat sheet', vexel: 'F1', imagej: 'F1' },
] as const;

export interface UiPreferences {
  wheelMode: WheelMode;
  wheelSensitivity: WheelSensitivity;
  livePreviewEnabled: boolean;
  liveDebounceMs: number;
  overlayStyle: OverlayStyleMode;
  overlayOpacity: number;
  shortcutPreset: ShortcutPresetId;
  shortcutOverrides: Record<string, string>;
}

export const DEFAULT_UI_PREFS: UiPreferences = {
  wheelMode: 'zoom',
  wheelSensitivity: 'medium',
  livePreviewEnabled: true,
  liveDebounceMs: 120,
  overlayStyle: 'outline',
  overlayOpacity: 0.85,
  shortcutPreset: 'vexel',
  shortcutOverrides: {},
};

export const WHEEL_SENSITIVITY_FACTOR: Record<WheelSensitivity, number> = {
  low: 0.5,
  medium: 1.0,
  high: 2.0,
};

const STORAGE_KEY = 'vexel_ui_prefs_v1';

export function loadUiPreferences(): UiPreferences {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_UI_PREFS, shortcutOverrides: {} };
    const parsed = JSON.parse(raw) as Partial<UiPreferences>;
    return {
      wheelMode: parsed.wheelMode === 'threshold' ? 'threshold' : 'zoom',
      wheelSensitivity:
        parsed.wheelSensitivity === 'low' || parsed.wheelSensitivity === 'high'
          ? parsed.wheelSensitivity
          : 'medium',
      livePreviewEnabled: parsed.livePreviewEnabled !== false,
      liveDebounceMs: Math.max(0, Math.min(500, Number(parsed.liveDebounceMs ?? 120) || 120)),
      overlayStyle:
        parsed.overlayStyle === 'fill' || parsed.overlayStyle === 'pseudocolor'
          ? parsed.overlayStyle
          : 'outline',
      overlayOpacity: Math.max(0.1, Math.min(1, Number(parsed.overlayOpacity ?? 0.85) || 0.85)),
      shortcutPreset: parsed.shortcutPreset === 'imagej' ? 'imagej' : 'vexel',
      shortcutOverrides:
        parsed.shortcutOverrides && typeof parsed.shortcutOverrides === 'object'
          ? { ...parsed.shortcutOverrides }
          : {},
    };
  } catch {
    return { ...DEFAULT_UI_PREFS, shortcutOverrides: {} };
  }
}

export function saveUiPreferences(prefs: UiPreferences): UiPreferences {
  const clean: UiPreferences = {
    ...DEFAULT_UI_PREFS,
    ...prefs,
    liveDebounceMs: Math.max(0, Math.min(500, Math.round(prefs.liveDebounceMs))),
    overlayOpacity: Math.max(0.1, Math.min(1, Number(prefs.overlayOpacity.toFixed(2)))),
    shortcutOverrides: { ...(prefs.shortcutOverrides ?? {}) },
  };
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(clean));
  } catch {
    // ignore storage quota errors
  }
  return clean;
}

export function normalizeShortcutString(seq: string): string {
  if (!seq || !seq.trim()) return '';
  const parts = seq
    .split('+')
    .map((p) => p.trim())
    .filter(Boolean);
  const mods: string[] = [];
  let key = '';
  for (const part of parts) {
    const lower = part.toLowerCase();
    if (lower === 'ctrl' || lower === 'control' || lower === 'cmd' || lower === 'meta') {
      if (!mods.includes('Ctrl')) mods.push('Ctrl');
    } else if (lower === 'alt' || lower === 'option') {
      if (!mods.includes('Alt')) mods.push('Alt');
    } else if (lower === 'shift') {
      if (!mods.includes('Shift')) mods.push('Shift');
    } else if (lower === 'del' || lower === 'delete') {
      key = 'Delete';
    } else if (lower === 'backspace') {
      key = 'Backspace';
    } else if (lower === 'left' || lower === 'arrowleft') {
      key = 'ArrowLeft';
    } else if (lower === 'right' || lower === 'arrowright') {
      key = 'ArrowRight';
    } else if (/^f\d+$/i.test(part)) {
      key = part.toUpperCase();
    } else if (part.length === 1) {
      key = part.toUpperCase();
    } else {
      key = part;
    }
  }
  return key ? [...mods, key].join('+') : '';
}

export function resolveShortcuts(prefs: UiPreferences): Record<string, string> {
  const out: Record<string, string> = {};
  for (const item of SHORTCUT_CATALOG) {
    const base = prefs.shortcutPreset === 'imagej' ? item.imagej : item.vexel;
    const override = prefs.shortcutOverrides?.[item.id];
    out[item.id] = normalizeShortcutString(override !== undefined ? override : base);
  }
  return out;
}

export function detectShortcutConflicts(bindings: Record<string, string>): Record<string, string[]> {
  const byKey = new Map<string, string[]>();
  for (const [id, seq] of Object.entries(bindings)) {
    const norm = normalizeShortcutString(seq).toLowerCase();
    if (!norm) continue;
    const list = byKey.get(norm) ?? [];
    list.push(id);
    byKey.set(norm, list);
  }
  const conflicts: Record<string, string[]> = {};
  for (const [k, ids] of byKey.entries()) {
    if (ids.length > 1) conflicts[k] = ids;
  }
  return conflicts;
}

export function formatKeyboardEventToShortcut(e: KeyboardEvent): string {
  const mods: string[] = [];
  if (e.ctrlKey || e.metaKey) mods.push('Ctrl');
  if (e.altKey) mods.push('Alt');
  if (e.shiftKey) mods.push('Shift');
  const rawKey = e.key;
  if (rawKey === 'Control' || rawKey === 'Shift' || rawKey === 'Alt' || rawKey === 'Meta') {
    return '';
  }
  let key = rawKey;
  if (key === ' ') key = 'Space';
  else if (key === 'Del') key = 'Delete';
  else if (key.length === 1) key = key.toUpperCase();
  return normalizeShortcutString([...mods, key].join('+'));
}

export function matchesShortcutEvent(e: KeyboardEvent, shortcut: string): boolean {
  const norm = normalizeShortcutString(shortcut);
  if (!norm) return false;
  const pressed = formatKeyboardEventToShortcut(e);
  if (pressed === norm) return true;
  // Support Ctrl+Shift+Backspace as macOS equivalent of Ctrl+Shift+Delete
  if (norm === 'Ctrl+Shift+Delete' && pressed === 'Ctrl+Shift+Backspace') return true;
  return false;
}

export function deterministicInstanceColor(index: number): string {
  const hue = (index * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, 82%, 56%)`;
}

export function labelOfStep(step: WorkflowStepDef, lang: Lang): string {
  return lang === 'zh' ? step.labelZh : step.labelEn;
}
