"""The SEM module window: the desktop app's SEM workflow (导入 → 预处理 → 测量 → 分割 → 报告).

Slimmed coordinator shell (P2 M2.1): panel layouts, calibration, image processing, manual
measurements, automatic segmentation, training, batch processing, tilt 3D, and export live in
focused mixins under ``vexel.ui.sem``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import Qt, QThread, QTimer
from qtpy.QtGui import QAction, QKeySequence
from qtpy.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.sem.state import SEM_FIELDS
from vexel.ui.shared.session import bind_session
from vexel.ui.info import with_info
from vexel.ui.widgets import heading
from vexel.ui.preferences import (
    SENSITIVITY_FACTOR,
    PreferencesDialog,
    ShortcutCheatSheetDialog,
    load_prefs,
    resolved_shortcuts,
)
from vexel.ui.quick_prep import PreprocessSummaryBar
from vexel.ui.sem import (
    SemAutoMeasureMixin,
    SemBatchMixin,
    SemCalibrationMixin,
    SemExportMixin,
    SemManualMeasureMixin,
    SemPanelBuildersMixin,
    SemProcessMixin,
    SemSessionState,
    SemTilt3DMixin,
    SemTrainMixin,
)
from vexel.ui.sem.common import (
    BACKGROUND_PIXELS,
    BRUSH_STEP,
    CORE_TOOLS,
    EDGE_METHODS,
    EXTRA_STEPS,
    FIX_TOOLS,
    PREVIEW_RECIPES,
    ROI_OTHER,
    ROI_SELECTED,
    SAM_STEP,
    SLOW,
    SOURCES,
    STATE_COLOURS,
    STEPS,
    SYNTHETIC_ONLY,
    TOOLS,
    VENDORS,
    WAND_STEP,
    _area,
    _AutoJob,
    _config,
    _framed,
    _hide_when_empty,
    _inside,
    _PanelScroll,
    _param_value,
    _param_widget,
    _PlanJob,
    _PreviewJob,
    _set_config,
    _slow,
    _spec_name,
    plan_preview,
)
from vexel.ui.sem_canvas import BRUSH_TOOLS, TOOL_HINTS, ImageView
from vexel.ui.sem.consensus_panel import SemConsensusMixin
from vexel.ui.sem.suggest_panel import SemSuggestMixin
from vexel.ui.shared.audit_mixin import AuditQcMixin
from vexel.ui.toast import WheelGuardFilter
from vexel.ui.shell.window import ShellMixin
from vexel.ui.workflow import (
    PREP_SUBTABS,
    SKIPPABLE_STEPS,
    TAB_3D,
    TAB_AUTO,
    TAB_CALIBRATION,
    TAB_DATABAR,
    TAB_MEASURE,
    TAB_PROCESSING,
    TAB_REPORT,
    WorkflowState,
    WorkflowStep,
    tab_to_workflow,
)


@bind_session(SEM_FIELDS)
class SemWindow(
    AuditQcMixin,
    SemPanelBuildersMixin,
    SemCalibrationMixin,
    SemTrainMixin,
    SemProcessMixin,
    SemManualMeasureMixin,
    SemAutoMeasureMixin,
    SemConsensusMixin,
    SemSuggestMixin,
    SemExportMixin,
    SemBatchMixin,
    SemTilt3DMixin,
    ShellMixin,
    QMainWindow,
):
    SHELL_MODULE = "sem"  # 示例数据
    _last_step_at = 0.0
    _brush_size: float | None = None
    seg_page_name = "segment"
    _finetune_source: int | None = None
    _ai_generate = False
    _filling = False
    _preview_thread: QThread | None = None
    _preview_job: Any = None
    _preview_again = False
    _preview_shapes: list[Any] = []
    live_result: Any = None
    _plan_thread: QThread | None = None
    _plan_job: _PlanJob | None = None
    last_plan: Any = None
    _plan_accept: bool | None = None
    plan_preview: Any = None

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(tr("Vexel · SEM"))
        self.resize(1400, 880)
        from vexel.ui.sem.state import SemSession

        self.session = SemSession()  # path, image, cal, ms, result ... (the window's names read and write it)
        self._undo: list[str] = self._cmd_stack.undo_stack
        self._redo: list[str] = self._cmd_stack.redo_stack
        self._sync = False  # tests and scripts: process on this thread
        self._auto_widgets: dict[str, Any] = {}
        self._box_first: list[float] | None = None
        self._prefs: dict[str, Any] = load_prefs()
        self.workflow = WorkflowState()
        self._hover_row: int | None = None
        self._preview_rev = 0
        self._wheel_guard = WheelGuardFilter(self)
        self._param_widgets: dict[str, Any] = {}
        self._param_timer = QTimer(self)
        self._param_timer.setSingleShot(True)
        self._param_timer.setInterval(int(self._prefs.get("live_debounce_ms", 120)))
        self._param_timer.timeout.connect(self._apply_params)

        from vexel.ui.sem_overlay_controls import apply_display_prefs

        self.view = ImageView()
        apply_display_prefs(self.view, self._prefs)
        self.view.shape_done.connect(self._shape_done)
        self.view.point_moved.connect(self._point_moved)
        self.view.item_clicked.connect(self._select)
        self.view.hovered.connect(self._hover)
        self.view.pointer_left.connect(lambda: self.show_pointer(None, clear=True))
        self.view.prompt_click.connect(self.prompt_click)
        self.view.prompt_key.connect(self._prompt_key)
        self.view.prompt_wheel.connect(self.prompt_wheel)
        self.view.brush_paint.connect(self.brush_paint)
        self.view.threshold_wheel.connect(self.adjust_threshold_by_wheel)
        self.view.opacity_wheel.connect(self.adjust_overlay_opacity)
        self.view.fill_opacity_changed.connect(self._on_fill_opacity_changed)
        self.view.escape_pressed.connect(self._on_canvas_escape)
        self.view.delete_pressed.connect(self._on_canvas_delete)
        self.view.split_moved.connect(self._on_split_moved)
        self._build_toolbar()

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)  # the image meets the step panel's border: no strip of window between them
        from vexel.ui.task_bar import TaskBar

        canvas = QWidget()  # the image (what is being computed is shown in the panel, under the current step)
        cv = QVBoxLayout(canvas)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)
        from qtpy.QtWidgets import QStackedWidget

        from vexel.ui.surface_view import SurfaceView

        self.image_stack = QStackedWidget()  # the micrograph, or the height map in 3D (三维 page)
        self.image_stack.addWidget(self.view)
        self.surface_view = SurfaceView()
        self.image_stack.addWidget(self.surface_view)
        from vexel.ui.sem_charts import DistributionChart

        self.auto_chart = DistributionChart(wide=True)  # 图表 in the image area (UI8); the selected measurement's objects
        pages = self._shell_pages(self.image_stack, self.auto_chart, empty="先在 ③ 分析 运行一次自动测量",
                                  image_tip="SEM 图像和图上的标注", chart_tip="对象的分布：直方图或两个量的散点图")  # fmt: skip
        cv.addWidget(self._shell_image_area(pages, tr("SEM 图像：TIFF、PNG、JPEG、BMP（标定从仪器元数据或信息栏的比例尺自动读出）")), 1)
        self.task_bar = TaskBar(compact=True)
        self.task_bar.changed.connect(lambda: self._update_steps() if hasattr(self, "workflow_bar") else None)  # lock / unlock the steps
        root.addWidget(canvas, 1)
        self.tabs = QTabWidget()
        from vexel.ui.sem_cards import CalibrationBanner
        from vexel.ui.shared.side_panel import INSET, page_layout, side_panel

        side = side_panel()  # one surface, one border where it meets the image (the width every module uses)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(0)
        self.banner = CalibrationBanner()
        self.banner.confirm.connect(self._confirm)
        self.banner.open_calibration.connect(lambda: self.tabs.setCurrentIndex(TAB_CALIBRATION))
        sv.addWidget(self.banner)
        self.sat_badge = QLabel("")  # "⚠ 过曝 0.42%": a click shows the pixels in red
        self.sat_badge.setObjectName("notes")
        self.sat_badge.setToolTip(tr("过曝（饱和）像素的比例：那里的信息已经丢失，魔棒和线剖面不使用这些像素。点击在图上用红色显示"))
        self.sat_badge.linkActivated.connect(lambda _l: self.sat_show.setChecked(True))
        self.sat_badge.hide()
        self.sat_row = QWidget()  # the badge starts where the text under it starts (shown with it)
        badge_row = QHBoxLayout(self.sat_row)
        badge_row.setContentsMargins(INSET, 6, INSET, 6)
        badge_row.addWidget(self.sat_badge, 0, Qt.AlignmentFlag.AlignLeft)
        self.sat_row.hide()
        sv.addWidget(self.sat_row)
        self.step_bar = self._build_steps()  # the accordion: one row per step, the current step's page under its row
        sv.addWidget(self.step_bar, 1)
        for title, build in ((tr("标定"), self._build_calibration), (tr("信息栏"), self._build_databar), (tr("图像增强"), self._build_processing),
                             (tr("结果"), self._build_measurements), (tr("分析"), self._build_auto), (tr("报告"), self._build_report),
                             (tr("三维"), self._build_3d)):  # fmt: skip
            scroll = _PanelScroll(side)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            panel = QFrame()
            panel.setObjectName("sidebar")
            scroll.setWidget(panel)
            v = page_layout(panel)  # the inset every module's pages use
            build(v)
            v.addStretch(1)
            self.tabs.addTab(scroll, title)
        self.tabs.tabBar().hide()  # the step rows choose the page
        self.workflow_bar.set_body(self.tabs)
        self.workflow_bar.set_footer(self.task_bar)
        self.nav_bar = self._build_nav()
        sv.addWidget(self.nav_bar)
        self.tabs.currentChanged.connect(self._step_shown)
        self.overlay_act = QAction(tr("显示标注"), self)
        self.overlay_act.setCheckable(True)
        self.overlay_act.setChecked(True)
        self.overlay_act.setShortcut(QKeySequence("H"))
        self.overlay_act.toggled.connect(self.view.set_overlays_visible)
        self.view.overlay_btn.toggled.connect(self.overlay_act.setChecked)
        self.view.overlay_state.connect(self._overlay_state)
        self._overlay_state(self.view.overlay_btn.text())
        from vexel.ui.icons import icon as _icon

        self.overlay_act.setIcon(_icon("outline"))
        self.overlay_act.setIconText(tr("标注"))
        self.main_toolbar.insertAction(self.split_act, self.overlay_act)  # 适应窗口 · 标注 (H) · 卷帘, as in every module
        self.view_menu.insertAction(self.processing_act, self.overlay_act)  # each kind of annotation: the 图层 panel
        self.addAction(self.overlay_act)
        self._shell_overlay_control(self.view, self.overlay_act, self._set_overlay_opacity, self.view.overlay_opacity)  # 叠加层 on the image
        self._build_layer_dock()
        self.view_menu.addSeparator()
        self.view_menu.addAction(self.live_toolbar_act)  # 实时预览 (the 分割 panel has the same switch)
        self.autoplan_act = self.view_menu.addAction(tr("打开图片时自动规划"))
        self.autoplan_act.setCheckable(True)
        self.autoplan_act.setVisible(False)  # opening always recommends a method now (offline); there is no planning to switch
        self.autoplan_act.setChecked(self.autoplan_on.isChecked())
        self.autoplan_act.toggled.connect(self.autoplan_on.setChecked)
        self.autoplan_on.toggled.connect(self.autoplan_act.setChecked)
        from vexel.ui import info

        self.inline_help_act = self.view_menu.addAction(tr("显示说明文字"))
        self.inline_help_act.setCheckable(True)
        self.inline_help_act.setChecked(info.inline())
        self.inline_help_act.setToolTip(tr("把每个 ⓘ 的说明直接显示在界面里（学习时用）；关掉后只在鼠标移到 ⓘ 上时显示"))
        self.inline_help_act.toggled.connect(lambda on: info.set_inline(on))
        self.advanced_act = self.view_menu.addAction(tr("专家模式"))
        self.advanced_act.setCheckable(True)
        self.advanced_act.setChecked(self._advanced())
        self.advanced_act.setToolTip(tr("显示每一步预处理和分割的全部参数，可以逐项修改；关掉时用训练好的模型或按图像自动调整的工作流，再手动修正结果"))
        self.advanced_act.toggled.connect(lambda on: (_set_config("sem_advanced", bool(on)), self._apply_advanced()))
        self.adapt_act = self.view_menu.addAction(tr("按图像自动调整工作流参数"))
        self.adapt_act.setCheckable(True)
        self.adapt_act.setChecked(self._auto_adapt())
        self.adapt_act.setToolTip(tr("选择方法时，按这张图的亮暗、对比度和噪声调整工作流各步的参数（步骤和顺序不变）"))
        self.adapt_act.toggled.connect(lambda on: (_set_config("sem_auto_adapt", bool(on)), self._adapt_cache.clear(), self._show_recipe()))
        self._add_consensus_action(self.view_menu)  # 比较全部颗粒方法 (sem/consensus_panel)
        self._apply_advanced()
        self._update_tabs()
        for box in self.tabs.findChildren(QComboBox):  # long choices must not widen the panel
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(6)
        self._install_wheel_guards(side)
        self._bind_phase3_shortcuts()
        self._apply_preferences(self._prefs, save=False)
        from vexel.ui.shell.window import order_view_menu

        order_view_menu(self.view_menu)  # the shared order
        root.addWidget(side)
        self.setCentralWidget(central)
        self._set_buttons()
        self.say(tr("打开一张 SEM 图片开始"))
        self._shell_keys(steps=False)  # Ctrl+Enter 运行; SEM's step keys are in 偏好设置 (Alt+S, Alt+← / →)
        self._shell_pointer(self.view)
    def _overlay_state(self, text: str) -> None:
        """The 标注 ▾ tooltip says whether some layers are hidden (the old button on the image did)."""
        state = text.lstrip("○◐◉ ")
        self.overlay_act.setToolTip(tr("显示或隐藏全部标注（H）；箭头：图层面板，逐层显示、样式与不透明度") + "\n" + state)

    def _image_layer_note(self) -> None:
        """Under 图像 in the layer list: the file, its size and its scale."""
        if not hasattr(self, "layer_dock") or "image" not in self.layer_dock.rows:
            return
        if self.image is None:
            self.layer_dock.rows["image"].set_note(tr("尚未打开图片"))
            return
        h, w = self.image.shape[:2]
        px = getattr(getattr(self.ms, "scale", None), "pixel_size", None) if self.ms is not None else None
        scale = f" · {px * 1e9:.3g} nm" if px else ""
        self.layer_dock.rows["image"].set_note(f"{Path(self.path).name if self.path else ''}\n{w} × {h}{scale}")
    def _apply_display_lut(self, lo: float, hi: float, gamma: float) -> None:
        """Display-only Window/Level + Gamma LUT stretch on the canvas (never alters analysis pixels)."""
        from vexel.ui.shared.histogram_lut import apply_window_lut

        self._display_lut = (float(lo), float(hi), float(gamma))
        base = self.result.display if self.result is not None else self.image
        if base is None:
            return
        mapped = np.clip(apply_window_lut(base, lo, hi, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
        orig = self.result.original if self.result is not None else self.image
        self.view.set_picture(mapped, orig)
    def _refresh_histogram(self, img: np.ndarray | None, *, saturation: float | None = None) -> None:
        hist = getattr(self, "hist_lut", None)
        if hist is not None and img is not None:
            hist.set_image(img, saturation=saturation, auto=True)
            self._display_lut = None
    def _audit_identity(self) -> tuple[str, str, str] | None:
        sha = (self.ms.image.get("sha256") if self.ms is not None else None) or (self.cal.sha256 if self.cal is not None else None)
        if not sha:
            return None
        target = Path(self.path).name if self.path else (self.ms.image.get("file", "image") if self.ms is not None else "image")
        return ("sem", str(sha), target)

    def _active_sem_labels(self) -> np.ndarray | None:
        """Build a 2D integer instance label image from the active SEM segmentation result for interop export."""
        if self.image is None or not self.analyses:
            return None
        an = self._shown_result() if hasattr(self, "_shown_result") else None
        if an is None:
            an = next((a for a in reversed(self.analyses) if not getattr(a, "error", None)), None)
        if an is None:
            return None
        if isinstance(getattr(an, "extra", None), dict) and an.extra.get("labels") is not None:
            return np.asarray(an.extra["labels"], dtype=np.int32)
        h, w = self.image.shape[:2]
        lab = np.zeros((h, w), dtype=np.int32)
        from skimage.draw import polygon as fill_poly

        idx = 1
        for sh in getattr(an, "shapes", []) or []:
            kind = sh[0]
            if kind in ("polygon", "classed") and len(sh) >= 2 and len(sh[1]) >= 3:
                pts = np.asarray(sh[1], dtype=np.float64)
                rr, cc = fill_poly(pts[:, 1], pts[:, 0], shape=(h, w))
                if rr.size:
                    lab[rr, cc] = idx
                    idx += 1
        return lab if idx > 1 else None
    def _sync_layer_rows(self) -> None:
        """The eyes follow the layers however they were changed (H, the button on the image, menus)."""
        for key, on in self.view.layers.items():
            self.layer_dock.set_visible(key, on and self.view.overlays_on)
    def _set_auto_style(self, style: str) -> None:
        """How the result is drawn: one setting, changed in the 图层 panel or with Shift+C, kept."""
        from vexel.ui.preferences import save_prefs

        self.view.set_auto_style(style)
        box = getattr(self, "layer_style", None)
        if box is not None and box.currentData() != style:
            box.blockSignals(True)
            box.setCurrentIndex(max(0, box.findData(style)))
            box.blockSignals(False)
        self._prefs["overlay_style"] = style
        save_prefs(self._prefs)
    def _set_overlay_opacity(self, alpha: float) -> None:
        from vexel.ui.preferences import save_prefs

        alpha = round(max(0.1, min(1.0, float(alpha))), 2)
        self.view.set_overlay_opacity(alpha)
        if getattr(self, "overlay_control", None) is not None:
            self.overlay_control.set_opacity(alpha)
        s = getattr(self, "layer_opacity", None)
        if s is not None and s.value() != int(round(alpha * 100)):
            s.blockSignals(True)
            s.setValue(int(round(alpha * 100)))
            s.blockSignals(False)
            s.show_value(s.value())
        self._prefs["overlay_opacity"] = alpha
        save_prefs(self._prefs)
    def _sync_layer_fill(self, opacity: float) -> None:
        s = self.layer_fill
        s.blockSignals(True)
        s.setValue(int(round(opacity * 100)))
        s.blockSignals(False)
        s.show_value(s.value())
    def open_models(self) -> None:
        from vexel.ui.models_dialog import ModelsDialog

        dlg = ModelsDialog(self)
        dlg.changed.connect(self._models_changed)
        dlg.exec()
    def _models_changed(self) -> None:
        """Offer the newly imported (or no longer removed) models in the settings, keeping the rest."""
        self._sam = None  # Segment Anything may have been imported or removed
        self._pmodel = False
        if hasattr(self, "model_run_btn"):
            self._set_buttons()
        if not getattr(self, "_auto_widgets", None):
            return
        params = self._recipe_params()
        prep = self._prep_steps()
        self._show_recipe()
        self._load_params(params, prep=prep)
    def open_ai_service(self) -> None:
        from vexel.ui.ai_service import AiServiceDialog

        self.ai_dialog = AiServiceDialog(self)
        self.ai_dialog.show()
    def _open_prep_subtab(self, tab: int) -> None:
        if tab == TAB_PROCESSING and not self.tabs.isTabVisible(TAB_PROCESSING):
            self.processing_act.setChecked(True)
        self.workflow.clear_skipped(WorkflowStep.PREPROCESS)
        self.tabs.setCurrentIndex(tab)
    BLOCKING_TASKS = {"train": "训练", "auto": "分割", "process": "图像处理"}  # task bar keys: the steps wait for these

    def busy(self) -> str:
        """What is running that the other steps wait for ("" when nothing): training, segmenting
        or processing the image. While it runs, the steps, 上一步 / 下一步 and opening another
        image are locked (12-21: 下一步 could be clicked in the middle of training)."""
        run = self.task_bar.running() if hasattr(self, "task_bar") else []
        if getattr(self, "_train_thread", None) is not None and "train" not in run:
            run = [*run, "train"]
        return next((tr(name) for key, name in self.BLOCKING_TASKS.items() if key in run), "")

    def _refuse_while_busy(self) -> bool:
        b = self.busy()
        if b:
            self.say(tr(f"{b}还在进行：完成或取消后再继续"))
        return bool(b)

    def _next_blocked(self) -> str:
        """Why 下一步 cannot be clicked on this page ("" when it can)."""
        if self.busy():
            return tr(f"{self.busy()}还在进行：完成或取消后再继续")
        if self.tabs.currentIndex() == TAB_AUTO and getattr(self, "seg_page_name", "") == "train":
            return tr("先完成训练，训练完会回到“分割”看新模型的结果；不训练就点“分割”回去")
        if self._pending_here() == "choose":
            return tr("先选择一种分割方法；不需要分割时点“跳过此步”")
        if self._pending_here() == "segment":
            return tr("先点“运行”；不需要分割时点“跳过此步”")
        return ""

    def jump_workflow(self, step: WorkflowStep) -> None:
        """Jump directly to any of the 5 workflow steps (not while training or segmenting)."""
        if self._refuse_while_busy():
            return
        if step == WorkflowStep.IMPORT:
            self._choose()
            return
        if self.path is None:
            return
        self.workflow.clear_skipped(step)
        if step == WorkflowStep.PREPROCESS:
            cal = self.cal
            if cal is not None and (not cal.ok or cal.needs_confirmation):
                target = TAB_CALIBRATION
            elif cal is not None and not cal.crop_confirmed:
                target = TAB_DATABAR
            else:
                if not self.tabs.isTabVisible(TAB_PROCESSING):
                    self.processing_act.setChecked(True)
                target = TAB_PROCESSING
            self.tabs.setCurrentIndex(target)
        elif step == WorkflowStep.MEASURE:
            self.tabs.setCurrentIndex(TAB_MEASURE)
        elif step == WorkflowStep.SEGMENT:
            self.tabs.setCurrentIndex(TAB_AUTO)
        elif step == WorkflowStep.REPORT:
            self.tabs.setCurrentIndex(TAB_REPORT)
        self._update_steps()
    def skip_step(self) -> WorkflowStep | None:
        """Skip the current workflow step without forcing confirmation and advance to the next."""
        if self.path is None or self._refuse_while_busy():
            return None
        if self.tabs.currentIndex() == TAB_AUTO and getattr(self, "seg_page_name", "") == "train":
            self.say(self._next_blocked())
            return None
        cur = tab_to_workflow(self.tabs.currentIndex())
        if cur not in SKIPPABLE_STEPS:
            return None
        self.workflow.mark_skipped(cur)
        nxt = WorkflowState.next_step(cur)
        if nxt is not None:
            self.jump_workflow(nxt)
            self.view.toast.show_message(
                tr(f"已跳过“{self._workflow_name(cur)}”，随时可点击顶栏返回"),
                duration_ms=2600,
            )
            return nxt
        self._update_steps()
        self.view.toast.show_message(tr("已跳过报告导出，测量与分割记录已自动保存"), duration_ms=2600)
        return None
    @staticmethod
    def _workflow_name(step: WorkflowStep) -> str:
        from vexel.ui.shell.steps import step_name
        from vexel.ui.workflow import STEP_KEY

        return step_name(STEP_KEY[WorkflowStep(step)])
    def _step_order(self) -> list[int]:
        """The pages in workflow order: 预处理 (image enhancement when shown), 分析 (三维 when shown),
        结果, 报告."""
        order = [TAB_CALIBRATION, TAB_DATABAR, TAB_PROCESSING, TAB_AUTO, TAB_3D, TAB_MEASURE, TAB_REPORT]
        return [t for t in order if self.tabs.isTabVisible(t)]
    def _pending_here(self) -> str | None:
        """What 下一步 does first on the page shown: "calibration" or "databar" (confirm),
        "choose" (segmentation page, no method picked) or "segment" (picked, not yet run)."""
        cal, tab = self.cal, self.tabs.currentIndex()
        if tab == TAB_AUTO and self.ms is not None and not self.workflow.is_skipped(WorkflowStep.SEGMENT):
            if not self._method_chosen:
                return None if self.ms.analyses else "choose"
            return None if self._results_of(self.recipe.currentData()) else "segment"
        if cal is None:
            return None
        if tab == TAB_CALIBRATION and (cal.needs_confirmation or self._bar_edited()):
            return "calibration"
        if tab == TAB_DATABAR and not cal.crop_confirmed:
            return "databar"
        return None
    _last_step_at = 0.0

    def _step_clicked(self, delta: int) -> None:
        """上一步 / 下一步 clicked: a second click within the double-click interval is ignored
        (Qt turns a double-click into two clicks, which used to move two pages: 测量 → 报告)."""
        import time

        from qtpy.QtWidgets import QApplication

        now = time.monotonic()
        if (now - self._last_step_at) * 1000 < QApplication.doubleClickInterval():
            return
        self._last_step_at = now
        self.go_step(delta)
    def go_step(self, delta: int) -> None:
        """The previous (-1) or next (+1) step, one page at a time.

        Going on first finishes the page: confirms the calibration or data bar; on the
        segmentation page runs the chosen method and stays so its result can be checked (with
        no method chosen it stays and says so - 跳过此步 leaves without segmenting)."""
        order = self._step_order()
        tab = self.tabs.currentIndex()
        if tab not in order or self._refuse_while_busy():
            return
        if delta > 0:
            why = self._next_blocked()
            if why:
                self.say(why)
                return
            pending = self._pending_here()
            if pending == "choose":
                self.say(tr("先选择一种分割方法；不需要分割时点“跳过此步”"))
                return
            if pending == "calibration":
                self._confirm()
            elif pending == "databar":
                self.confirm_databar()
            if pending and self._pending_here() == pending:
                return  # not confirmed (e.g. no length typed): stay
        i = order.index(tab) + delta
        if 0 <= i < len(order):
            self.tabs.setCurrentIndex(order[i])
    def _update_nav(self) -> None:
        order = self._step_order()
        tab = self.tabs.currentIndex()
        i = order.index(tab) if tab in order else -1
        self.nav_bar.setVisible(self.path is not None)
        busy = self.busy()
        why = self._next_blocked()
        self.prev_btn.setEnabled(i > 0 and not busy)
        self.prev_btn.setToolTip(why if busy else "")
        self.next_btn.setEnabled(0 <= i < len(order) - 1 and not why)
        self.next_btn.setToolTip(why)
        pending = self._pending_here()
        self.next_btn.setText(tr("确认，下一步 ›") if pending in ("calibration", "databar") else tr("下一步 ›"))
        cur = tab_to_workflow(tab)
        training_page = tab == TAB_AUTO and getattr(self, "seg_page_name", "") == "train"
        self.skip_btn.setVisible(self.path is not None and cur in SKIPPABLE_STEPS)
        self.skip_btn.setEnabled(not busy and not training_page)
        self.skip_btn.setToolTip(why if busy or training_page else tr("跳过当前步骤直接进入下一步，不强制确认（Alt+S）"))
        self.skip_btn.setText(tr("跳过报告 ↷") if cur == WorkflowStep.REPORT else tr("跳过此步 ↷"))
        # the steps above: only the current one while something runs
        from vexel.ui.workflow import STEP_KEY, WORKFLOW_ORDER

        no_image = tr("先打开一张图像") if self.path is None else ""
        for step in WORKFLOW_ORDER:  # greyed out, the reason on hover; the open step stays usable
            locked = why if busy else ("" if step == WorkflowStep.IMPORT else no_image)
            self.workflow_bar.set_locked(STEP_KEY[step], locked)
        for b in (getattr(self, "seg_page_btn", None), getattr(self, "train_page_btn", None)):
            if b is not None:
                b.setEnabled(not busy)
    def _step_shown(self, tab: int) -> None:
        if hasattr(self, "image_stack"):  # the 3D picture belongs to the 三维 page
            self._sync_image_stack()
        b = self.step_buttons.get(tab)
        if b is not None and not b.isChecked():
            b.setChecked(True)
        if self.view.tool == "crop" and tab != TAB_DATABAR:
            self.set_tool("pan")
        self._sync_crop_view()
        self._set_buttons()
        self._update_prep_summary()
        if tab == TAB_AUTO:
            if self._prefs.get("wheel_mode") == "threshold":
                self.view.set_wheel_threshold_mode(True)
            self._want_preview()
        else:
            if self._prefs.get("wheel_mode") == "threshold":
                self.view.set_wheel_threshold_mode(False)
            self.pause_live_preview()  # the preview stays on the picture after ③ (not recomputed)
    def _update_steps(self) -> None:
        """Refresh the 5-step workflow bar (done / auto-ready / skipped) and Preprocess sub-bar."""
        cal, ms = self.cal, self.ms
        cal_done = bool(cal is not None and cal.ok and not cal.needs_confirmation)
        bar_done = bool(cal is not None and cal.crop_confirmed)
        proc_done = bool(ms is not None and bool(ms.processing.active()))
        meas_done = bool(ms is not None and ms.items)
        seg_done = bool(ms is not None and ms.analyses)

        self.workflow.done[WorkflowStep.IMPORT] = self.path is not None
        self.workflow.done[WorkflowStep.PREPROCESS] = cal_done and bar_done
        self.workflow.auto_ready[WorkflowStep.PREPROCESS] = bool(cal is not None and (cal.ok or cal.crop_rows is not None or proc_done))
        self.workflow.done[WorkflowStep.ANALYZE] = seg_done
        self.workflow.done[WorkflowStep.RESULTS] = meas_done or seg_done
        self.workflow.done[WorkflowStep.REPORT] = self._reported
        if meas_done or seg_done:
            self.workflow.clear_skipped(WorkflowStep.RESULTS)
        if seg_done:
            self.workflow.clear_skipped(WorkflowStep.ANALYZE)
        if self._reported:
            self.workflow.clear_skipped(WorkflowStep.REPORT)

        sub_done = {TAB_CALIBRATION: cal_done, TAB_DATABAR: bar_done, TAB_PROCESSING: proc_done}
        self.workflow_bar.sync(self.workflow, self.tabs.currentIndex(), sub_done, has_image=self.path is not None)
        for step, text in self._step_summaries().items():
            self.workflow_bar.set_summary(step, text)
        self.step_buttons[TAB_3D].setVisible(self.tabs.isTabVisible(TAB_3D))
        self.step_bar.setVisible(True)  # the five rows show before an image too, as in every module
        if hasattr(self, "nav_bar"):
            self._update_nav()
        self._update_prep_summary()

    def _step_summaries(self) -> dict[WorkflowStep, str]:
        """One line per step for its folded row: what it did (counts), or nothing yet."""
        out = {step: "" for step in WorkflowStep}
        if self.path is None:
            return out
        img = self.image
        size = f" · {img.shape[1]} × {img.shape[0]} " + tr("像素") if img is not None else ""
        out[WorkflowStep.IMPORT] = f"{self.path.name}{size}"
        cal, ms = self.cal, self.ms
        prep: list[str] = []
        if cal is not None:
            if cal.ok:
                from vexel.packs.sem.calibrate import format_length

                prep.append(f"{format_length(cal.pixel_size, 3)}/" + tr("像素") + ("" if not cal.needs_confirmation else tr("（待确认）")))
            else:
                prep.append(tr("未标定"))
            if cal.crop_rows is not None:
                prep.append(tr("信息栏已确认") if cal.crop_confirmed else tr("信息栏待确认"))
        if ms is not None and ms.processing.active():
            prep.append(tr(f"{len(ms.processing.active())} 项增强"))
        out[WorkflowStep.PREPROCESS] = " · ".join(prep)
        done = [a for a in self.analyses if not getattr(a, "error", None)] if ms is not None else []
        if done:
            out[WorkflowStep.ANALYZE] = self._analysis_count(done[-1]) + (" · " + tr(f"共 {len(done)} 次") if len(done) > 1 else "")
        res = [tr(f"{len(done)} 项分割结果")] if done else []
        if ms is not None and ms.items:
            res.append(tr(f"{len(ms.items)} 项测量"))
        out[WorkflowStep.RESULTS] = " · ".join(res)
        if self._reported:
            out[WorkflowStep.REPORT] = tr("已导出")
        return out

    @staticmethod
    def _analysis_count(an: Any) -> str:
        """"检测到 22 个 · 21 个完整 · 1 个被边缘截断" for objects; otherwise the first count."""
        vals = {k: v for k, _label, v, _kind in an.summary}
        counts = [(label, v) for k, label, v, kind in an.summary if kind == "count" and k != "at_border" and v is not None]
        if "at_border" in vals and counts:
            n, cut = int(counts[0][1] or 0), int(vals["at_border"] or 0)
            if cut:
                return tr(f"检测到 {n + cut} 个 · {n} 个完整 · {cut} 个被边缘截断")
            return tr(f"检测到 {n} 个，都完整")
        if counts:
            return f"{tr(counts[0][0])} {counts[0][1]}"
        return tr("已完成")

    def session_state(self) -> SemSessionState:
        """Return a structured read-only snapshot of the current SEM session."""
        return SemSessionState.from_window(self)

    def open_pyramid(self, source_or_path: Any, *, tile_size: int = 512, max_tiles: int = 64) -> Any:
        """Open a multi-resolution OME-Zarr, pyramidal TIFF, or PyramidImageSource lazily in viewport mode."""
        from vexel.ui.shared.pyramid_canvas import PyramidImageSource, PyramidViewportController

        if isinstance(source_or_path, PyramidImageSource):
            src = source_or_path
        else:
            p = Path(source_or_path)
            if p.is_dir():
                src = PyramidImageSource.from_ome_zarr(p)
            else:
                src = PyramidImageSource.from_tiff(p)
            self.path = p

        self._pyramid = src
        if getattr(self, "_pyramid_ctrl", None) is not None:
            self._pyramid_ctrl.clear_cache()
        ctrl = PyramidViewportController(self.view.scene(), src, tile_size=tile_size, max_tiles=max_tiles)
        self._pyramid_ctrl = ctrl
        ov = src.overview(max_side=1024)
        self._refresh_histogram(ov)
        stats = ctrl.sync_from_view(self.view)
        self._audit(
            "open_pyramid",
            after={"base_shape": list(src.base_shape), "levels": src.n_levels, "active_level": stats.active_level},
        )
        return ctrl

    def extract_pyramid_roi(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Extract exact level-0 pixel ROI from the active pyramid without loading the full image."""
        src = getattr(self, "_pyramid", None)
        if src is None:
            raise RuntimeError("No active pyramid loaded")
        return src.read_roi(y0, y1, x0, x1)

    def open_sync_compare(self, *, show: bool = False) -> Any:
        """Open a side-by-side raw vs processed comparison dialog linked by CanvasSyncGroup."""
        from qtpy.QtWidgets import QDialog, QGraphicsScene, QGraphicsView

        from vexel.ui.shared.pyramid_canvas import _array_to_pixmap
        from vexel.ui.shared.sync_canvas import CanvasSyncGroup

        raw = self.image
        proc = self.result.display if self.result is not None else self.image
        if raw is None:
            return None
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("并排对比"))
        dlg.resize(900, 480)
        lay = QHBoxLayout(dlg)
        v_raw, v_proc = QGraphicsView(dlg), QGraphicsView(dlg)
        for v, arr in ((v_raw, raw), (v_proc, proc if proc is not None else raw)):
            sc = QGraphicsScene(v)
            sc.addPixmap(_array_to_pixmap(arr))
            v.setScene(sc)
            lay.addWidget(v, 1)
        group = CanvasSyncGroup()
        group.add(v_raw)
        group.add(v_proc)
        dlg._sync_group = group  # type: ignore[attr-defined]
        dlg._views = (v_raw, v_proc)  # type: ignore[attr-defined]
        self._sync_compare_dialog = dlg
        if show:
            dlg.show()
            dlg.raise_()
        return dlg


