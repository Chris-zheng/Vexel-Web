"""User preferences, shortcut registry, conflict detection and cheat-sheet dialog.

Preferences persist to Vexel's standard config JSON (``_config_path()``) under the ``sem_prefs``
key so wheel behavior, live preview responsiveness, overlay defaults, workflow preferences and
custom shortcuts survive restarts.
"""

from __future__ import annotations

import json
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QKeySequenceEdit,
    QLabel,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import _config_path, tr
from vexel.ui.theme import set_tone
from vexel.ui.widgets import add_choice
from vexel.ui.visual_tokens import (
    DEFAULT_MASK_FILL_OPACITY,
    DEFAULT_OVERLAY_OPACITY,
    DEFAULT_OVERLAY_STYLE,
)

DEFAULT_PREFS: dict[str, Any] = {
    "wheel_mode": "zoom",  # "zoom" (Alt+Wheel = threshold) | "threshold" (Wheel = threshold on segment)
    "wheel_sensitivity": "medium",  # "coarse" | "medium" | "fine"
    "live_preview_mode": "realtime",  # "realtime" | "release" | "manual"
    "live_debounce_ms": 120,
    "overlay_style": DEFAULT_OVERLAY_STYLE,  # "outline" | "fill" | "pseudocolor" (default: neighbor-distinct 60% fill + outlines)
    "overlay_opacity": DEFAULT_OVERLAY_OPACITY,
    "mask_fill_opacity": DEFAULT_MASK_FILL_OPACITY,  # independent mask fill opacity (0.0..0.95, default 0.60)
    "open_default_step": "preprocess",  # "preprocess" (标定 page) | "segment" (③ 分析); an old "auto" reads as "preprocess", an old "measure" as "segment"
    "shortcut_preset": "vexel",  # "vexel" | "imagej"
    "custom_shortcuts": {},
}

SENSITIVITY_FACTOR: dict[str, float] = {
    "coarse": 2.0,
    "medium": 1.0,
    "fine": 0.35,
}

# (action_id, group, label, default_vexel, default_imagej)
SHORTCUT_CATALOG: tuple[tuple[str, str, str, str, str], ...] = (
    ("step_import", "工作流", "切换到 ① 导入", "1", "1"),
    ("step_preprocess", "工作流", "切换到 ② 预处理", "2", "2"),
    ("step_measure", "工作流", "切换到 ③ 分析", "3", "3"),  # ids kept from before the steps were renamed
    ("step_segment", "工作流", "切换到 ④ 结果", "4", "4"),
    ("step_report", "工作流", "切换到 ⑤ 报告", "5", "5"),
    ("skip_step", "工作流", "跳过当前步骤", "Alt+S", "Alt+S"),
    ("next_step", "工作流", "下一步", "Alt+Right", "Alt+Right"),
    ("prev_step", "工作流", "上一步", "Alt+Left", "Alt+Left"),
    ("toggle_overlay", "视图与对比", "显示 / 隐藏全部标注", "H", "H"),
    ("toggle_split", "视图与对比", "开启 / 关闭左右对比卷帘", "Shift+B", "Shift+B"),
    ("cycle_style", "视图与对比", "切换分割样式：轮廓 / 填充 / 随机伪彩", "Shift+C", "Shift+C"),
    ("toggle_wheel_mode", "视图与对比", "切换滚轮模式：缩放 ↔ 调阈值", "T", "T"),
    ("fit_window", "视图与对比", "适应窗口大小", "Ctrl+0", "Ctrl+4"),
    ("clear_measurements", "清除与编辑", "一键删除全部手动测量", "Ctrl+Shift+M", "Ctrl+Shift+M"),
    ("clear_analyses", "清除与编辑", "一键清空全部分割结果", "Ctrl+Shift+S", "Ctrl+Shift+S"),
    ("clear_all", "清除与编辑", "一键清空本图全部结果与标注", "Ctrl+Shift+Delete", "Ctrl+Shift+Delete"),
    ("merge_selected", "清除与编辑", "合并多选的分割个体", "M", "M"),
    ("open_preferences", "系统", "打开偏好设置", "Ctrl+,", "Ctrl+,"),
    ("show_shortcuts", "系统", "打开快捷键速查", "F1", "F1"),
)

FIXED_HINTS: tuple[tuple[str, str], ...] = (
    ("Alt + 滚轮", "快速增加 / 减少当前阈值或预处理强度"),
    ("Alt + Shift + 滚轮", "精细微调当前阈值（1/4 步长）"),
    ("Shift + 滚轮", "调节标注与掩膜透明度（10% – 100%）"),
    ("按住 \\（反斜杠）", "瞬时查看纯原图（松开立即恢复标注）"),
    ("单击分割目标", "聚光灯高亮该个体并压暗其余目标，右侧表同步定位"),
    ("Shift + 单击目标", "多选多个分割个体（配合 M 合并或 Delete 批量删除）"),
    ("Delete / Backspace", "删除当前选中的测量或高亮的误检分割个体"),
    ("Esc", "取消当前绘制 / 退出分割高亮"),
)


def _read_config() -> dict[str, Any]:
    try:
        return json.loads(_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_config(cfg: dict[str, Any]) -> None:
    p = _config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def load_prefs() -> dict[str, Any]:
    """Load persisted SEM UI preferences merged with safe defaults."""
    raw = _read_config().get("sem_prefs")
    out = dict(DEFAULT_PREFS)
    out["custom_shortcuts"] = {}
    if isinstance(raw, dict):
        for k, default in DEFAULT_PREFS.items():
            if k == "custom_shortcuts":
                if isinstance(raw.get(k), dict):
                    out[k] = {str(ak): str(av) for ak, av in raw[k].items() if av is not None}
            elif k in raw:
                out[k] = raw[k]
    out["live_debounce_ms"] = max(40, min(1500, int(out.get("live_debounce_ms", 120))))
    out["overlay_opacity"] = max(0.1, min(1.0, float(out.get("overlay_opacity", DEFAULT_OVERLAY_OPACITY))))
    out["mask_fill_opacity"] = max(0.0, min(0.95, float(out.get("mask_fill_opacity", DEFAULT_MASK_FILL_OPACITY))))
    if out.get("wheel_sensitivity") not in SENSITIVITY_FACTOR:
        out["wheel_sensitivity"] = "medium"
    if out.get("overlay_style") not in ("outline", "fill", "pseudocolor"):
        out["overlay_style"] = DEFAULT_OVERLAY_STYLE
    return out


def save_prefs(prefs: dict[str, Any]) -> dict[str, Any]:
    """Persist preferences to disk and return the sanitized copy."""
    clean = dict(DEFAULT_PREFS)
    clean.update(prefs)
    clean["live_debounce_ms"] = max(40, min(1500, int(clean["live_debounce_ms"])))
    clean["overlay_opacity"] = max(0.1, min(1.0, float(clean["overlay_opacity"])))
    clean["mask_fill_opacity"] = max(0.0, min(0.95, float(clean.get("mask_fill_opacity", DEFAULT_MASK_FILL_OPACITY))))
    clean["custom_shortcuts"] = dict(clean.get("custom_shortcuts") or {})
    cfg = _read_config()
    cfg["sem_prefs"] = clean
    _write_config(cfg)
    return clean


def resolved_shortcuts(prefs: dict[str, Any]) -> dict[str, str]:
    """Return effective action_id -> shortcut string from preset + custom overrides."""
    preset = prefs.get("shortcut_preset", "vexel")
    custom = prefs.get("custom_shortcuts") or {}
    out: dict[str, str] = {}
    for action_id, _grp, _label, v_key, ij_key in SHORTCUT_CATALOG:
        base = ij_key if preset == "imagej" else v_key
        out[action_id] = str(custom.get(action_id, base)).strip()
    return out


def detect_shortcut_conflicts(mapping: dict[str, str]) -> dict[str, list[str]]:
    """Return {normalized_key: [action_id, ...]} for any non-empty key bound more than once. Keys are
    compared and returned in lower case: "H" and "h" are the same key."""
    by_key: dict[str, list[str]] = {}
    for action_id, key in mapping.items():
        norm = QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText).strip().lower() if key else ""
        if not norm:
            continue
        by_key.setdefault(norm, []).append(action_id)
    return {k: ids for k, ids in by_key.items() if len(ids) > 1}


class PreferencesDialog(QDialog):
    """User preferences dialog for wheel behavior, live preview, the opening step and shortcuts
    (display style and opacities are set in the 图层 panel)."""

    applied = Signal(dict)

    def __init__(self, prefs: dict[str, Any], parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("偏好设置与快捷键"))
        self.resize(560, 460)
        self._prefs = dict(prefs)
        self._prefs["custom_shortcuts"] = dict(prefs.get("custom_shortcuts") or {})

        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        lay.addWidget(tabs, 1)

        # Tab 1: Interaction & Live Preview
        t_inter = QWidget()
        f1 = QFormLayout(t_inter)
        self.wheel_mode = QComboBox()
        add_choice(self.wheel_mode, tr("滚轮缩放（Alt+滚轮调阈值）"), "zoom")
        add_choice(self.wheel_mode, tr("分割页滚轮调阈值（Ctrl+滚轮缩放）"), "threshold")
        self.wheel_sens = QComboBox()
        self.wheel_sens.addItem(tr("粗调 2×"), "coarse")
        self.wheel_sens.addItem(tr("标准 1×"), "medium")
        self.wheel_sens.addItem(tr("精细 0.35×"), "fine")
        self.live_mode = QComboBox()
        add_choice(self.live_mode, tr("实时更新（修改参数自动刷新）"), "realtime")
        self.live_mode.addItem(tr("松手后更新"), "release")
        self.live_mode.addItem(tr("仅手动运行"), "manual")
        self.debounce = QSpinBox()
        self.debounce.setRange(40, 1500)
        self.debounce.setSingleStep(20)
        self.debounce.setSuffix(" ms")
        f1.addRow(tr("鼠标滚轮行为"), self.wheel_mode)
        f1.addRow(tr("滚轮调阈值灵敏度"), self.wheel_sens)
        f1.addRow(tr("参数实时预览模式"), self.live_mode)
        f1.addRow(tr("实时刷新防抖延迟"), self.debounce)
        tabs.addTab(t_inter, tr("交互与实时预览"))

        # Tab 2: Display & Workflow
        t_disp = QWidget()
        f2 = QFormLayout(t_disp)
        self.overlay_style = QComboBox()
        self.overlay_style.addItem(tr("仅轮廓线"), "outline")
        self.overlay_style.addItem(tr("半透明填充 + 轮廓"), "fill")
        add_choice(self.overlay_style, tr("随机实例伪彩（防粘连混淆）"), "pseudocolor")
        self.overlay_opacity = QDoubleSpinBox()
        self.overlay_opacity.setRange(0.1, 1.0)
        self.overlay_opacity.setSingleStep(0.05)
        self.overlay_opacity.setDecimals(2)
        self.mask_fill_opacity = QDoubleSpinBox()
        self.mask_fill_opacity.setRange(0.0, 0.95)
        self.mask_fill_opacity.setSingleStep(0.05)
        self.mask_fill_opacity.setDecimals(2)
        self.open_step = QComboBox()
        self.open_step.addItem(tr("② 预处理 · 标定 · 默认"), "preprocess")
        self.open_step.addItem(tr("跳过预处理，直接进入 ③ 分析"), "segment")
        # the result's drawing style and opacities: 视图 → 图层面板 (kept from there), not a second copy here
        for wdg in (self.overlay_style, self.overlay_opacity, self.mask_fill_opacity):
            wdg.setParent(t_disp)
            wdg.hide()
        f2.addRow(tr("导入图片后默认步骤"), self.open_step)
        self.log_suggestions = QCheckBox(tr("在本机记录工作流建议和最终的选择（不含图像和文件路径），用于统计建议准不准"))
        f2.addRow(tr("建议记录"), self.log_suggestions)
        tabs.addTab(t_disp, tr("工作流"))

        # Tab 3: Shortcuts
        t_keys = QWidget()
        kv = QVBoxLayout(t_keys)
        prow = QHBoxLayout()
        prow.addWidget(QLabel(tr("快捷键预设：")))
        self.preset_box = QComboBox()
        self.preset_box.addItem(tr("Vexel 默认"), "vexel")
        self.preset_box.addItem(tr("ImageJ / Fiji 习惯"), "imagej")
        self.preset_box.currentIndexChanged.connect(self._preset_changed)
        prow.addWidget(self.preset_box, 1)
        kv.addLayout(prow)

        self.key_table = QTableWidget(len(SHORTCUT_CATALOG), 3)
        self.key_table.setHorizontalHeaderLabels([tr("分组"), tr("操作"), tr("快捷键")])
        self.key_table.verticalHeader().setVisible(False)
        self.key_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.key_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.key_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._key_edits: dict[str, QKeySequenceEdit] = {}
        for row, (action_id, grp, label, _vk, _ik) in enumerate(SHORTCUT_CATALOG):
            it0 = QTableWidgetItem(tr(grp))
            it1 = QTableWidgetItem(tr(label))
            it0.setFlags(it0.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it1.setFlags(it1.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.key_table.setItem(row, 0, it0)
            self.key_table.setItem(row, 1, it1)
            ed = QKeySequenceEdit()
            ed.keySequenceChanged.connect(self._check_conflicts)
            self.key_table.setCellWidget(row, 2, ed)
            self._key_edits[action_id] = ed
        kv.addWidget(self.key_table, 1)
        self.conflict_label = QLabel("")
        self.conflict_label.setStyleSheet("font-weight: 600;")
        set_tone(self.conflict_label, "bad")
        self.conflict_label.setWordWrap(True)
        self.conflict_label.hide()
        kv.addWidget(self.conflict_label)
        tabs.addTab(t_keys, tr("快捷键"))

        # Dialog buttons
        brow = QHBoxLayout()
        self.reset_btn = QPushButton(tr("恢复默认"))
        self.reset_btn.clicked.connect(self._reset_defaults)
        self.box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.box.accepted.connect(self._accept)
        self.box.rejected.connect(self.reject)
        brow.addWidget(self.reset_btn)
        brow.addStretch(1)
        brow.addWidget(self.box)
        lay.addLayout(brow)

        self._load_values(self._prefs)

    def _load_values(self, prefs: dict[str, Any]) -> None:
        self.wheel_mode.setCurrentIndex(max(0, self.wheel_mode.findData(prefs.get("wheel_mode", "zoom"))))
        self.wheel_sens.setCurrentIndex(max(0, self.wheel_sens.findData(prefs.get("wheel_sensitivity", "medium"))))
        self.live_mode.setCurrentIndex(max(0, self.live_mode.findData(prefs.get("live_preview_mode", "realtime"))))
        self.debounce.setValue(int(prefs.get("live_debounce_ms", 120)))
        self.overlay_style.setCurrentIndex(max(0, self.overlay_style.findData(prefs.get("overlay_style", DEFAULT_OVERLAY_STYLE))))
        self.overlay_opacity.setValue(float(prefs.get("overlay_opacity", DEFAULT_OVERLAY_OPACITY)))
        self.mask_fill_opacity.setValue(float(prefs.get("mask_fill_opacity", DEFAULT_MASK_FILL_OPACITY)))
        self.open_step.setCurrentIndex(max(0, self.open_step.findData({"measure": "segment"}.get(prefs.get("open_default_step", "preprocess"), prefs.get("open_default_step", "preprocess")))))
        from vexel.core import suggestion_log

        self.log_suggestions.setChecked(bool(prefs.get("suggestion_log", suggestion_log.enabled())))
        self.preset_box.blockSignals(True)
        self.preset_box.setCurrentIndex(max(0, self.preset_box.findData(prefs.get("shortcut_preset", "vexel"))))
        self.preset_box.blockSignals(False)
        keys = resolved_shortcuts(prefs)
        for aid, ed in self._key_edits.items():
            ed.blockSignals(True)
            ed.setKeySequence(QKeySequence(keys.get(aid, "")))
            ed.blockSignals(False)
        self._check_conflicts()

    def _preset_changed(self) -> None:
        preset = self.preset_box.currentData()
        keys = resolved_shortcuts({"shortcut_preset": preset, "custom_shortcuts": {}})
        for aid, ed in self._key_edits.items():
            ed.blockSignals(True)
            ed.setKeySequence(QKeySequence(keys.get(aid, "")))
            ed.blockSignals(False)
        self._check_conflicts()

    def _current_mapping(self) -> dict[str, str]:
        return {
            aid: ed.keySequence().toString(QKeySequence.SequenceFormat.PortableText).strip()
            for aid, ed in self._key_edits.items()
        }

    def _check_conflicts(self) -> bool:
        conflicts = detect_shortcut_conflicts(self._current_mapping())
        ok_btn = self.box.button(QDialogButtonBox.StandardButton.Ok)
        if conflicts:
            labels = {aid: tr(lab) for aid, _g, lab, _v, _i in SHORTCUT_CATALOG}
            parts = [f"{k}（{' / '.join(labels.get(a, a) for a in ids)}）" for k, ids in conflicts.items()]
            self.conflict_label.setText(tr("快捷键冲突：") + "；".join(parts))
            self.conflict_label.show()
            if ok_btn is not None:
                ok_btn.setEnabled(False)
            return True
        self.conflict_label.hide()
        if ok_btn is not None:
            ok_btn.setEnabled(True)
        return False

    def _reset_defaults(self) -> None:
        self._load_values(dict(DEFAULT_PREFS))

    def result_prefs(self) -> dict[str, Any]:
        preset = self.preset_box.currentData()
        base = resolved_shortcuts({"shortcut_preset": preset, "custom_shortcuts": {}})
        cur = self._current_mapping()
        custom = {aid: key for aid, key in cur.items() if key != base.get(aid, "")}
        return {
            "wheel_mode": self.wheel_mode.currentData(),
            "wheel_sensitivity": self.wheel_sens.currentData(),
            "live_preview_mode": self.live_mode.currentData(),
            "live_debounce_ms": int(self.debounce.value()),
            "overlay_style": self.overlay_style.currentData(),
            "overlay_opacity": float(self.overlay_opacity.value()),
            "mask_fill_opacity": float(self.mask_fill_opacity.value()),
            "open_default_step": self.open_step.currentData(),
            "shortcut_preset": preset,
            "custom_shortcuts": custom,
        }

    def _accept(self) -> None:
        if self._check_conflicts():
            return
        from vexel.core import suggestion_log
        from vexel.core.config import set_config

        set_config(suggestion_log.CONFIG_KEY, self.log_suggestions.isChecked())  # a top-level key: shared code reads it
        saved = save_prefs(self.result_prefs())
        self.applied.emit(saved)
        self.accept()


class ShortcutCheatSheetDialog(QDialog):
    """Two-column quick-reference overlay for all workflow, mouse and canvas shortcuts."""

    def __init__(self, prefs: dict[str, Any], parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("快捷键与鼠标交互速查"))
        self.resize(620, 480)
        lay = QVBoxLayout(self)
        keys = resolved_shortcuts(prefs)

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        row = 0
        last_grp = None
        for aid, grp, label, _vk, _ik in SHORTCUT_CATALOG:
            if grp != last_grp:
                h = QLabel(f"<b>{tr(grp)}</b>")
                grid.addWidget(h, row, 0, 1, 2)
                row += 1
                last_grp = grp
            k = QLabel(f"<code>{keys.get(aid, '–')}</code>")
            grid.addWidget(k, row, 0)
            grid.addWidget(QLabel(tr(label)), row, 1)
            row += 1

        h_mouse = QLabel(f"<b>{tr('画布鼠标与滚轮快捷')}</b>")
        grid.addWidget(h_mouse, 0, 2, 1, 2)
        for i, (combo, desc) in enumerate(FIXED_HINTS, start=1):
            grid.addWidget(QLabel(f"<code>{tr(combo)}</code>"), i, 2)
            lbl = QLabel(tr(desc))
            lbl.setWordWrap(True)
            grid.addWidget(lbl, i, 3)

        lay.addLayout(grid)
        lay.addStretch(1)
        btn = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btn.rejected.connect(self.reject)
        lay.addWidget(btn)


__all__ = [
    "DEFAULT_PREFS",
    "FIXED_HINTS",
    "PreferencesDialog",
    "SENSITIVITY_FACTOR",
    "SHORTCUT_CATALOG",
    "ShortcutCheatSheetDialog",
    "detect_shortcut_conflicts",
    "load_prefs",
    "resolved_shortcuts",
    "save_prefs",
]
