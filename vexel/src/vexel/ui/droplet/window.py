"""The droplet window (UI4): choose a recording, check its calibration, choose what to measure, run,
read and review the results — in the same window shell as the SEM and fluorescence windows.

- menus, toolbar, the empty image area, dropping a file, 帮助: ``vexel.ui.shell.window``;
- 图层 on the left: the frame, the droplet outlines, the flagged droplets, the counting line;
- the image area: the recording frame by frame (``frames.FrameView``), 图表 (the results
  dashboard, ``dashboard``) and 复核 (the review page, once there is a saved run);
- the five steps on the right (``steps``): ② 预处理 calibration and channel, ③ 分析 the workflow
  tiles, 液滴识别, 高级设置 and 预览 / 运行 (``settings``, ``run``), ④ 结果, ⑤ 报告.

The window is a thin layer over the engine: it builds the same recipe the CLI would and calls
``run_recipe`` in a worker thread. With default settings a window run and ``vexel run -r <that
recipe>`` produce the same recipe digest.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from qtpy.QtCore import QSettings, Qt, QThread, QUrl, Signal
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.droplet.annotate import DropletAnnotateMixin
from vexel.ui.droplet.common import ADVANCED, AUTO_KEYS, PREVIEW_FRAMES, RECIPE_FLUO_CELLS, RECIPES, WORKFLOWS, number_edit, recipe_defaults
from vexel.ui.droplet.dashboard import DashboardMixin
from vexel.ui.droplet.frames import FrameBar, FrameView
from vexel.ui.droplet.run import RunMixin
from vexel.ui.droplet.settings import SettingsMixin
from vexel.ui.droplet.steps import DropletStepsMixin
from vexel.ui.droplet.suggest import DropletSuggestMixin
from vexel.ui.info import with_info
from vexel.ui.shared.audit_mixin import AuditQcMixin
from vexel.ui.shell.window import REDO_KEYS, ShellMixin
from vexel.ui.widgets import add_choice, heading, muted
from vexel.ui.worker import RunWorker

KINDS = "液滴录像：TIFF / OME-TIFF、AVI / MP4 / MOV、图像序列文件夹、OME-Zarr"
PAGE_KEYS = ("image", "charts", "review")


class DropletWindow(DashboardMixin, SettingsMixin, RunMixin, DropletSuggestMixin, DropletAnnotateMixin, DropletStepsMixin, AuditQcMixin, ShellMixin, QMainWindow):
    SHELL_MODULE = "droplet"
    brush_trained = Signal(str, str, int)  # training file, SHA-256, painted frames (用于分析)

    def _audit_identity(self) -> tuple[str, str, str] | None:
        if self.path is None:
            return None
        from vexel.engine.provenance import content_sha256

        sha = content_sha256(self.path)
        if sha is None:  # not a file (a camera or stream): it has no contents to hash
            import hashlib

            sha = hashlib.sha256(str(self.path).encode("utf-8")).hexdigest()
        return ("droplet", sha[:16], self.path.name)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(tr("Vexel · 液滴分析"))
        self.resize(1360, 860)
        self.settings = QSettings()
        self.recipe_defaults = {name: recipe_defaults(name) for name in RECIPES}
        self.defaults = self.recipe_defaults[RECIPE_FLUO_CELLS]  # superset: used to initialise the controls
        self.path: Path | None = None
        self.volume: Any = None
        self.run_dir: Path | None = None
        self._thread: QThread | None = None
        self._worker: RunWorker | None = None
        self._preview = False
        self._preview_dirs: list[Path] = []
        self._previewed = self._has_results = self._reported = self._workflow_chosen = False
        self._skipped: set[str] = set()
        self.brush: tuple[str, str] | None = None  # training file, SHA-256
        self.plan_extra: dict[str, Any] = {}  # planned settings that have no control in this window
        # what the tiles choose (kept as two options, as the recipes and plans name them)
        self.cells_check = QCheckBox(tr("统计每个液滴里的细胞数"), self)
        self.fluo_check = QCheckBox(tr("判读阴阳性 · 预览"), self)
        for c in (self.cells_check, self.fluo_check):
            c.hide()
            c.toggled.connect(lambda _on: self._sync_tiles())

        self.toolbar = self._shell_toolbar(self._choose_file)
        self._build_layer_dock()
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._shell_image_area(self._build_image_column(), tr(KINDS)), 1)
        side, pages = self._build_steps()
        self._build_prep(pages["prep"])
        self._build_analysis(self._build_analysis_pages(pages["analysis"]))
        self._build_results_page(pages["results"])
        self._build_report(pages["report"])
        for page in pages.values():
            page.addStretch(1)
        lay.addWidget(side)
        self.setCentralWidget(central)
        self._build_menus()
        self._build_tools()
        from vexel.ui.shell.window import order_view_menu

        order_view_menu(self.view_menu)
        self.reset_advanced()
        self._fill_channels(1, None)
        self._sync_tiles()
        self._set_ready(False)
        self.open_step("prep")
        self.statusBar().showMessage(tr("打开一段液滴录像（TIFF / OME-TIFF、AVI / MP4 / MOV、图像序列）"))  # as in every module
        self._shell_keys()
        self._shell_pointer(self.frame_view)
        self._shell_annotate_button(self.outline_act)
        self._shell_overlay_control(self.frame_view, self.outline_act, self.frame_view.set_overlay_opacity)  # 叠加层 on the image
        self.frame_view.pointer_moved.connect(self._pointer_at)

    def _pointer_at(self, x: float, y: float) -> None:
        """x, y · 灰度 · zoom in the status bar (the frame shown, the droplet channel)."""
        plane = self.frame_view.plane
        if plane is None or not (0 <= x < plane.shape[1] and 0 <= y < plane.shape[0]):
            self.show_pointer(None, clear=True)
            return
        g = float(plane[int(y), int(x)])
        self.show_pointer((x, y), tr(f"灰度 {g:.0f}" if g == int(g) or abs(g) >= 100 else f"灰度 {g:.3g}"))

    # -- menus and toolbar -------------------------------------------------------------------------

    def _build_menus(self) -> None:
        from vexel.ui.launcher import preview_enabled
        from vexel.ui.theme import add_appearance_menu

        mb = self.menuBar()
        fm = mb.addMenu(tr("文件"))
        fm.addAction(self.open_act)
        self._shell_recent_menu(fm)
        self.folder_act = fm.addAction(tr("图像序列文件夹…"), self._choose_folder)
        self.results_act = fm.addAction(tr("载入记录…"), self._choose_results)  # the same name in every module (UI7)
        self.results_act.setToolTip(tr("以前运行的结果文件夹（里面有 summary.json）"))
        fm.insertAction(self.folder_act, self.results_act)  # 打开 · 最近打开 · 载入记录 · module items
        fm.addSeparator()
        fm.addAction(tr("在线监控…"), self.open_live)
        fm.addSeparator()
        self.export_any_act = fm.addAction(tr("导出…"), self._export_any)
        self.export_any_act.setEnabled(False)
        fm.addAction(tr("批量分析…"), self.open_batch)
        self.models_act = fm.addAction(tr("模型…"), self.open_models)
        fm.addSeparator()
        fm.addAction(tr("关闭窗口")).triggered.connect(self.close)
        em = mb.addMenu(tr("编辑"))
        self.undo_act = em.addAction(tr("撤销"))
        self.undo_act.setShortcut("Ctrl+Z")
        self.redo_act = em.addAction(tr("重做"))
        self.redo_act.setShortcuts(list(REDO_KEYS))
        for a in (self.undo_act, self.redo_act):
            a.setEnabled(False)  # brush strokes on 标注与训练 (UI unification); settings are changed back, 复核 has its own
            a.setToolTip(tr("液滴分析的设置直接改回即可；复核里的修改在复核页撤销"))
        self.undo_act.triggered.connect(lambda: self.brush_undo())
        self.redo_act.triggered.connect(lambda: self.brush_undo(redo=True))
        em.addSeparator()
        self.prefs_act = em.addAction(tr("偏好设置与快捷键…"))
        self.prefs_act.triggered.connect(self.open_preferences)
        vm = self.view_menu = mb.addMenu(tr("视图"))
        vm.addAction(self.layer_dock.toggle_action)
        self.fit_act = vm.addAction(tr("适应窗口"))
        self.fit_act.setShortcut("Ctrl+0")
        self.fit_act.triggered.connect(lambda: (self.show_page("image"), self.frame_view.fit()))
        from vexel.ui.view_extras import add_scale_bar_action

        self.scale_bar_act = add_scale_bar_action(vm, self, lambda: [self.frame_view])
        add_appearance_menu(vm, self)  # the same 外观 choice as the SEM and 荧光 windows
        vm.addSeparator()
        self.page_acts = {}
        for key, text, keys in (("image", "图像", "Ctrl+1"), ("charts", "图表", "Ctrl+2"), ("review", "复核", "Ctrl+3")):
            act = vm.addAction(tr(text))
            act.setShortcut(keys)
            act.triggered.connect(lambda _c=False, k=key: self.show_page(k))
            self.page_acts[key] = act
        vm.addSeparator()
        self.qc_audit_act = vm.addAction(tr("质控与审计（SPC / MSA / Audit）…"), lambda: self.open_qc_audit(show=True))
        hm = self._shell_help_menu()
        if preview_enabled():  # 0.8: hosted models through the Vexel AI service; the old self-keyed settings are a preview
            from qtpy.QtGui import QAction

            act = QAction(tr("规划模型设置…"), self)
            act.triggered.connect(self.open_model_settings)
            hm.insertAction(self.bug_act, act)

    def _build_tools(self) -> None:
        """打开 | 选择 (V) · 量液滴 (C) · 标记帧 (M) | 适应窗口 · 标注 (H): the droplet tools on the toolbar (UI9, plan §3.6)."""
        from qtpy.QtGui import QAction, QActionGroup

        from vexel.ui.icons import icon

        bar = self.toolbar
        bar.addSeparator()
        group = QActionGroup(self)
        self.select_act = QAction(icon("pan"), tr("选择"), self)
        self.select_act.setToolTip(tr("选择、平移和缩放图像（V）"))
        self.select_act.setShortcut("V")
        self.measure_act = QAction(icon("circle"), tr("量液滴"), self)
        self.measure_act.setToolTip(tr("在一个液滴上从一边拖到另一边，量它的直径（C）；Esc 清除"))
        self.measure_act.setShortcut("C")
        for act, tool in ((self.select_act, "select"), (self.measure_act, "measure")):
            act.setCheckable(True)
            group.addAction(act)
            act.triggered.connect(lambda _c=False, t=tool: self.frame_view.set_tool(t))
            bar.addAction(act)
        self.select_act.setChecked(True)
        self.mark_act = QAction(icon("flag"), tr("标记帧"), self)
        self.mark_act.setCheckable(True)
        self.mark_act.setShortcut("M")
        self.mark_act.setToolTip(tr("标记或取消标记现在这一帧（M），以后在图层面板的“标记的帧”里跳回来"))
        self.mark_act.triggered.connect(lambda on: self.frame_view.set_marked(self.frame_view.frame, on))
        bar.addAction(self.mark_act)
        self.frame_view.measured.connect(self._measured)
        self.frame_view.marks_changed.connect(self._marks_changed)
        self.frame_view.frame_changed.connect(lambda t: self.mark_act.setChecked(t in self.frame_view.marked))
        bar.addSeparator()
        self.fit_act.setIcon(icon("fit"))
        bar.addAction(self.fit_act)
        self.outline_act = QAction(icon("outline"), tr("标注"), self)
        self.outline_act.setCheckable(True)
        self.outline_act.setChecked(True)
        self.outline_act.setShortcut("H")
        self.outline_act.setToolTip(tr("显示或隐藏液滴轮廓（H）；逐层在图层面板"))
        self.outline_act.toggled.connect(lambda on: (self.layer_dock.set_visible("outlines", on), self._sync_layers()))  # the eye shows it, the frames follow
        bar.addAction(self.outline_act)
        self.addAction(self.outline_act)

    def _build_layer_dock(self) -> None:
        from vexel.ui.layer_panel import LayerDock

        dock = self.layer_dock = LayerDock(self, "droplet")
        dock.add("outlines", tr("液滴轮廓"), on_visible=lambda _on: self._sync_layers(), note=tr("运行或预览后显示"))
        dock.add("cells", tr("细胞"), on_visible=lambda _on: self._sync_layers(), swatch="#facc15", note=tr("包裹计数运行后显示"))
        dock.add("positive", tr("荧光阳性"), on_visible=lambda _on: self._sync_layers(), swatch="#22c55e", note=tr("阴阳性判读运行后显示"))
        dock.add("flagged", tr("可疑液滴"), on_visible=lambda _on: self._sync_layers(), swatch="#f59e0b", note=tr("需要人工看一眼的液滴"))
        dock.add("line", tr("计数线"), on_visible=lambda _on: self._sync_layers(), swatch="#22d3ee", note=tr("液滴越过它时计数"))
        dock.add("channel", tr("流道区域"), visible=False, on_visible=lambda _on: self._sync_layers(), swatch="#38bdf8", note=tr("运行后显示流道"))
        from vexel.ui.layer_panel import controls_box
        from vexel.ui.shared.histogram_lut import HistogramLutWidget

        ctl, v = controls_box()  # the frames' display range, as SEM's image layer and 荧光's channel layers (UI9)
        self.frame_hist = HistogramLutWidget(ctl)
        self.frame_hist.lut_changed.connect(lambda lo, hi, g: self.frame_view.set_display(lo, hi, g))
        v.addWidget(self.frame_hist)
        v.addStretch(1)
        from qtpy.QtWidgets import QListWidget

        mctl, mv = controls_box()  # 标记的帧 (UI9, plan §3.7): the frames marked with 标记帧, a click jumps there
        self.marks_list = QListWidget()
        self.marks_list.setMaximumHeight(160)
        self.marks_list.itemClicked.connect(lambda it: self.frame_view.show_frame(sorted(self.frame_view.marked)[self.marks_list.row(it)]))
        self.marks_list.hide()
        mv.addWidget(self.marks_list)
        dock.add("marks", tr("标记的帧"), swatch="#f472b6", note=tr("工具栏的“标记帧”（M）标记现在这一帧"), controls=mctl)
        dock.add("frame", tr("帧"), note=tr("液滴通道的一帧"), controls=ctl)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

    def _measured(self, cy: float, cx: float, d: float) -> None:
        """量液滴: the diameter on the image and in the status bar (µm when the pixel size is set)."""
        if d <= 0:
            self.statusBar().clearMessage()
            return
        um = self.frame_view.extras.pixel_m
        text = tr(f"直径 {d * um * 1e6:.4g} µm（{d:.1f} 像素）") if um else tr(f"直径 {d:.1f} 像素 · 未标定")
        ends = self.frame_view.measure_ends
        if ends is not None:
            self.frame_view.show_measure(*ends, label=tr(f"直径 {d * um * 1e6:.4g} µm") if um else tr(f"直径 {d:.1f} 像素"))
        self.statusBar().showMessage(text)

    def _marks_changed(self) -> None:
        """标记的帧: the layer lists them; a click jumps there."""
        marked = sorted(self.frame_view.marked)
        self.marks_list.clear()
        for t in marked:
            self.marks_list.addItem(tr(f"第 {t + 1} 帧"))
        self.marks_list.setVisible(bool(marked))
        self.layer_dock.rows["marks"].set_note(tr(f"{len(marked)} 帧") if marked else tr("工具栏的“标记帧”（M）标记现在这一帧"))

    def _layer_notes(self) -> None:
        """细胞, 荧光阳性, 流道区域: what the shown run has for them (UI9)."""
        lay, rows = self.frame_view.layers, self.layer_dock.rows
        cells = lay is not None and (lay.cells is not None or bool(lay.counts))
        n_cells = int(lay.cells["weight"].sum()) if cells and lay.cells is not None and "weight" in lay.cells else None
        rows["cells"].set_note(tr(f"逐帧标出 {n_cells} 个细胞，液滴旁是它的细胞数") if n_cells is not None
                               else (tr("液滴旁是它的细胞数") if cells else tr("包裹计数运行后显示")))  # fmt: skip
        rows["positive"].set_note(tr("绿圈：判为阳性的液滴") if lay is not None and lay.has_positivity else tr("阴阳性判读运行后显示"))
        if lay is not None and lay.channel and lay.channel_from_walls:
            rows["channel"].set_note(tr("从录像的静止背景找出的流道"))
        elif lay is not None and lay.channel:
            rows["channel"].set_note(tr("找不到流道边界，画的是液滴经过的范围"))
        else:
            rows["channel"].set_note(tr("运行后显示流道"))

    def _frame_hist_reset(self) -> None:
        """A new recording or channel: the 帧 histogram from three of its frames, at the view's range;
        the run layers' notes start again."""
        self._layer_notes()
        self.frame_hist.set_image(self.frame_view.sample_pixels(), auto=False)
        lo, hi, g = self.frame_view.display_range()
        self.frame_hist.set_window(lo, hi, g, emit=False)

    def _sync_layers(self) -> None:
        d = self.layer_dock
        if hasattr(self, "outline_act"):
            self.outline_act.blockSignals(True)
            self.outline_act.setChecked(d.is_visible("outlines"))
            self.outline_act.blockSignals(False)
        if hasattr(self, "overlay_control"):
            self.overlay_control.set_overlays_on(d.is_visible("outlines"))
        self.frame_view.set_layers(outlines=d.is_visible("outlines"), flagged=d.is_visible("flagged"), line=d.is_visible("line"),
                                   cells=d.is_visible("cells"), positive=d.is_visible("positive"), channel=d.is_visible("channel"))  # fmt: skip
        if hasattr(self, "frame_bar"):
            self.frame_bar._show(self.frame_view.frame)

    # -- the image area: 图像 | 图表 | 复核 -------------------------------------------------------------

    def _build_image_column(self) -> QWidget:
        col = QWidget()
        v = QVBoxLayout(col)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        from vexel.ui.shell.charts import PageBar

        self.page_bar = PageBar([("image", "图像", "录像的每一帧，运行后画出找到的液滴"), ("charts", "图表", "汇总卡片、复核图、可疑液滴和分布图"),
                                 ("review", "复核", "运行全部帧之后，逐个查看可疑目标，修正后重算")])  # the same bar as every module (UI8)
        self.page_bar.chosen.connect(self.show_page)
        self.page_buttons = self.page_bar.buttons
        v.addWidget(self.page_bar)
        self.stack = QStackedWidget()
        frames = QWidget()
        fv = QVBoxLayout(frames)
        fv.setContentsMargins(0, 0, 0, 0)
        fv.setSpacing(0)
        self.frame_view = FrameView()
        self.frame_view.range_reset.connect(self._frame_hist_reset)  # the 帧 layer's histogram (UI9)
        fv.addWidget(self.frame_view, 1)
        self.frame_bar = FrameBar(self.frame_view)
        fv.addWidget(self.frame_bar)
        self.stack.addWidget(frames)
        self.stack.addWidget(self._build_dashboard())
        v.addWidget(self.stack, 1)
        return col

    def show_page(self, key: str) -> None:
        """图像, 图表 or 复核 in the image area (图表 once there are results, 复核 once it is open)."""
        if key == "review":
            rw = getattr(self, "review_window", None)
            if rw is None:
                if self.run_dir is not None and not self._preview:
                    self.open_review()
                return
            self.stack.setCurrentWidget(self.review_page)
        elif key == "charts":
            if not self._has_results:
                return
            self.stack.setCurrentIndex(1)
        else:
            self.stack.setCurrentIndex(0)
        self._sync_pages()

    def _sync_pages(self) -> None:
        cur = "review" if self.stack.currentIndex() >= 2 else PAGE_KEYS[self.stack.currentIndex()]
        self._fold_layers_for_review(cur == "review")
        enabled = {"image": True, "charts": self._has_results, "review": self.run_dir is not None and not self._preview}
        for key, b in self.page_buttons.items():
            b.setChecked(key == cur)
            b.setEnabled(enabled[key] and not self.is_running())
            if hasattr(self, "page_acts"):
                self.page_acts[key].setEnabled(enabled[key])

    def _fold_layers_for_review(self, on_review: bool) -> None:
        """The 复核 page has its own image and needs the width; the layers are the frame view's.
        The panel folds while 复核 shows and comes back after, without changing the remembered
        choice (signals blocked)."""
        dock = self.layer_dock
        if on_review and dock.isVisible():
            self._layers_folded = True
        elif not on_review and getattr(self, "_layers_folded", False):
            self._layers_folded = False
        else:
            return
        dock.blockSignals(True)
        dock.setVisible(not on_review)
        dock.blockSignals(False)

    # -- the step pages ---------------------------------------------------------------------------

    def _build_prep(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("标定与通道")), "像素尺寸和帧间隔从文件读取时请核对；视频里记录的常是回放帧率，不是相机采集帧率。"
                                                        "不知道像素尺寸可以先留空，粒径以像素为单位。")[0])  # fmt: skip
        self.file_label = QLabel(tr("未选择数据"))
        self.file_label.setObjectName("fileName")
        self.file_label.setWordWrap(True)
        self.info_label = muted("")
        v.addWidget(self.file_label)
        v.addWidget(self.info_label)
        form = self.prep_form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.pixel_edit = number_edit("例如 2.0")
        self.interval_edit = number_edit("例如 1.0")
        self.flow_combo = QComboBox()
        add_choice(self.flow_combo, tr("水平（左右流动）"), "x")
        add_choice(self.flow_combo, tr("竖直（上下流动）"), "y")
        form.addRow(tr("像素尺寸 (µm)"), self.pixel_edit)
        form.addRow(tr("帧间隔 (ms)"), self.interval_edit)
        form.addRow(tr("流动方向"), self.flow_combo)
        self.height_edit = number_edit("可不填")
        self.height_edit.setToolTip(tr("流道高度。液滴直径大于它时按被压扁的形状换算体积；不填则按球形换算"))
        form.addRow(tr("流道高度 (µm)"), self.height_edit)
        self.channel_combo = QComboBox()
        self.channel_combo.setToolTip(tr("在哪个通道里分割液滴（液滴轮廓最清楚的通道，通常是明场）"))
        self.channel_combo.currentIndexChanged.connect(lambda _i: self.frame_view.set_channel(int(self.channel_combo.currentData() or 0)))
        form.addRow(tr("液滴通道"), self.channel_combo)
        v.addLayout(form)
        for e in (self.pixel_edit, self.interval_edit):
            e.textChanged.connect(lambda _t: self._update_step_summaries())
        self.calib_note = muted("")
        v.addWidget(self.calib_note)

    def _build_analysis(self, v: QVBoxLayout) -> None:
        from vexel.ui.recipe_icons import recipe_icon
        from vexel.ui.shell.pages import DescribeBox, ModelRow, RecipeTiles, RunRow

        v.addWidget(with_info(heading(tr("工作流程")), "点一个图标选择要测什么，或点“用文字描述”，用一句话说明，由 Vexel 看一遍数据、起草设置、"
                                                         "在前几百帧上试运行，再交给你确认。")[0])  # fmt: skip
        self.workflow_tiles = RecipeTiles(columns=4)
        for key, name, _flags, tip in WORKFLOWS:
            self.workflow_tiles.add(key, tr(name), recipe_icon(f"droplet_{key}"), f"<b>{tr(name)}</b><br>{tr(tip)}")
        self.workflow_tiles.chosen.connect(lambda key: self.choose_workflow(key))
        self.workflow_tiles.add_describe(tr("看一遍数据，给出最多 3 个配方建议；或用一句话描述要测什么：起草设置、在前几百帧上试运行，再交给你确认"))
        v.addWidget(self.workflow_tiles)
        self.describe_box = DescribeBox(tr("例如：数每个液滴里的细胞"),
                                        tr("登录 AI 规划服务（帮助 → AI 规划服务）后会请云端模型帮忙；否则只用离线规则"))  # fmt: skip
        self.goal_edit, self.plan_btn = self.describe_box.goal, self.describe_box.plan_btn
        self.workflow_tiles.describe_toggled.connect(self._describe_toggled)
        self.describe_box.generate.connect(lambda _t: self.auto_plan())
        v.addWidget(self.describe_box)
        self._add_suggest_card(v)  # up to three recipes from the probe (droplet/suggest)
        self.options_box = QWidget()
        of = self.options_form = QFormLayout(self.options_box)
        of.setContentsMargins(0, 0, 0, 0)
        self.cells_channel_combo = QComboBox()
        self.polarity_combo = QComboBox()
        add_choice(self.polarity_combo, tr("比液滴内部暗（明场）"), "dark")
        add_choice(self.polarity_combo, tr("比液滴内部亮（荧光）"), "bright")
        self.fluo_channel_combo = QComboBox()
        of.addRow(tr("细胞所在通道"), self.cells_channel_combo)
        of.addRow(tr("细胞外观"), self.polarity_combo)
        of.addRow(tr("荧光通道"), self.fluo_channel_combo)
        v.addWidget(self.options_box)

        v.addWidget(with_info(heading(tr("液滴识别")), "自动（找圆）适用于圆形液滴；轮廓找不准时，改用画笔训练：在图上标几笔，训练一个识别器；"
                                                         "或用导入的模型（管理…），它也能数液滴里的细胞（明场）。")[0])  # fmt: skip
        model_row = ModelRow(self.open_models, tr("导入、删除模型；在复核里训练的模型也在这里"))
        self.seg_combo = model_row.combo
        self.seg_combo.addItem(tr("自动找圆"), "circles")
        self.seg_combo.addItem(tr("画笔训练"), "brush")
        self._fill_models()
        self.seg_combo.currentIndexChanged.connect(self._seg_mode_changed)
        self.brush_btn = QPushButton(tr("训练…"))
        self.brush_btn.setToolTip(tr("到“标注与训练”，在图上用画笔标出液滴和背景"))
        self.brush_btn.clicked.connect(lambda: self.open_brush())
        self.brush_btn.hide()
        model_row.add(self.brush_btn)
        v.addWidget(model_row)

        self.adv_toggle = QToolButton()
        self.adv_toggle.setText(tr("高级设置"))
        self.adv_toggle.setCheckable(True)
        self.adv_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.adv_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.adv_toggle.setAutoRaise(True)
        self.adv_toggle.toggled.connect(self._toggle_advanced)
        v.addWidget(self.adv_toggle)
        self.adv_box = QWidget()
        adv = QFormLayout(self.adv_box)
        adv.setContentsMargins(0, 0, 0, 0)
        self.spins: dict[str, tuple[QDoubleSpinBox, float]] = {}
        self.spin_labels: dict[str, QLabel] = {}
        for key, label, lo, hi, step, decimals, suffix, scale, tip in ADVANCED:
            spin = QDoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setDecimals(decimals)
            spin.setSuffix(suffix)
            spin.setToolTip(tr(tip))
            if key in AUTO_KEYS:
                spin.setSpecialValueText(tr("自动"))
            name = QLabel(tr(label))
            name.setToolTip(tr(tip))
            adv.addRow(name, spin)
            self.spins[key] = (spin, scale)
            self.spin_labels[key] = name
        reset = QPushButton(tr("恢复默认"))
        reset.setFlat(True)
        reset.clicked.connect(self.reset_advanced)
        adv.addRow("", reset)
        self.adv_box.setVisible(False)
        v.addWidget(self.adv_box)

        v.addWidget(self._build_frame_range())
        self._run_row = run_row = RunRow()
        self.run_btn = run_row.run_btn
        self.run_btn.setToolTip(tr("分析帧范围里的帧，结果保存在数据旁边的文件夹里"))
        self.run_btn.clicked.connect(lambda: self.start(preview=False))
        self.preview_btn = QPushButton(tr("预览"))
        self.preview_btn.setToolTip(tr(f"只分析帧范围的前 {PREVIEW_FRAMES} 帧，检查红线是否套准液滴；结果不保存"))
        self.preview_btn.clicked.connect(lambda: self.start(preview=True))
        run_row.row.insertWidget(0, self.preview_btn)
        self.cancel_btn = QPushButton(tr("取消"))
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel)
        run_row.add(self.cancel_btn)
        v.addWidget(run_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setVisible(False)
        v.addWidget(self.progress)
        self.status = muted("")
        v.addWidget(self.status)

    def _build_frame_range(self) -> QWidget:
        """帧范围 on ③ 分析 (the droplet window's 区域 row, plan §3.5): from frame … to frame …, or all."""
        from qtpy.QtWidgets import QSpinBox

        box = QWidget()
        bv = QVBoxLayout(box)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.addWidget(with_info(heading(tr("帧范围")), "只分析录像的一段：开头不稳定、中途换液或结尾空白时用。帧号与图下面的帧滑块一致（从 1 数）。")[0])
        row = QHBoxLayout()
        self.range_from, self.range_to = QSpinBox(), QSpinBox()
        for spin, label in ((self.range_from, "从"), (self.range_to, "到")):
            spin.setRange(1, 1)
            spin.setToolTip(tr("帧号，从 1 数"))
            spin.valueChanged.connect(self._range_changed)
            row.addWidget(QLabel(tr(label)))
            row.addWidget(spin, 1)
        self.range_all_btn = QPushButton(tr("全部帧"))
        self.range_all_btn.clicked.connect(lambda: self.set_frame_range(None))
        row.addWidget(self.range_all_btn)
        bv.addLayout(row)
        self.range_label = muted(tr("全部帧"))
        bv.addWidget(self.range_label)
        self.frame_view.range_reset.connect(lambda: self.set_frame_range(None))  # a new recording: all of it
        return box

    def frame_range(self) -> tuple[int, int] | None:
        """(first frame, number of frames), 0-based, or None for the whole recording."""
        n = self.frame_view.n_frames
        a, b = self.range_from.value() - 1, self.range_to.value()
        return None if n == 0 or (a == 0 and b >= n) else (a, max(1, b - a))

    def set_frame_range(self, frames: tuple[int, int] | None) -> None:
        """帧范围 from frame ``first`` (1-based) to ``last``, or None for all frames."""
        n = max(1, self.frame_view.n_frames)
        for spin in (self.range_from, self.range_to):
            spin.blockSignals(True)
            spin.setRange(1, n)
        self.range_from.setValue(1 if frames is None else max(1, min(n, frames[0])))
        self.range_to.setValue(n if frames is None else max(1, min(n, frames[1])))
        for spin in (self.range_from, self.range_to):
            spin.blockSignals(False)
        self._range_changed()

    def _range_changed(self) -> None:
        if self.range_to.value() < self.range_from.value():  # the one not being changed follows
            moved, other = (self.range_to, self.range_from) if self.sender() is self.range_to else (self.range_from, self.range_to)
            other.blockSignals(True)
            other.setValue(moved.value())
            other.blockSignals(False)
        r = self.frame_range()
        n = self.frame_view.n_frames
        self.range_all_btn.setEnabled(r is not None)
        self.range_label.setText(tr(f"全部 {n} 帧") if r is None else tr(f"第 {r[0] + 1}–{r[0] + r[1]} 帧，共 {r[1]} 帧（录像 {n} 帧）"))

    def _build_results_page(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("结果")), "汇总、复核图和分布图在图像区的“图表”里；红线和可疑液滴也画在每一帧上（“图像”）。"
                                                     "复核与纠错：逐个确认或修正可疑液滴，然后重算。")[0])  # fmt: skip
        self.result_title = QLabel(tr("分析结果"))
        self.result_title.setObjectName("title")
        self.result_path = muted("")
        self.result_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result_line = QLabel("")
        self.result_line.setWordWrap(True)
        self.notes = QLabel()
        self.notes.setObjectName("notes")
        self.notes.setWordWrap(True)
        self.notes.setVisible(False)
        for w in (self.result_title, self.result_path, self.result_line, self.notes):
            v.addWidget(w)
        row = QHBoxLayout()
        self.charts_btn = QPushButton(tr("图表"))
        self.charts_btn.clicked.connect(lambda: self.show_page("charts"))
        self.review_btn = QPushButton(tr("复核与纠错…"))
        self.review_btn.setObjectName("primary")
        self.review_btn.setToolTip(tr("逐个查看可疑目标，修正轮廓、细胞数、阴阳性或排除目标，然后重算"))
        self.review_btn.clicked.connect(self.open_review)
        self.open_dir_btn = QPushButton(tr("打开结果文件夹"))
        self.open_dir_btn.clicked.connect(self._open_run_dir)
        for b in (self.charts_btn, self.review_btn, self.open_dir_btn):
            row.addWidget(b)
        v.addLayout(row)

    def _build_report(self, v: QVBoxLayout) -> None:
        from vexel.ui.shell.pages import ExportStep

        self.report_step = ExportStep("HTML 报告：标定、设置、汇总、分布图、复核图和可疑液滴，一个文件，浏览器打开，可以打印成 PDF。"
                                      "表格是每个液滴一行（CSV）。标注图是图像区现在显示的帧和红线（PNG）。")  # fmt: skip
        self.report_btn = self.report_step.preview_btn
        self.report_btn.clicked.connect(self._open_report)
        self.report_step.add_export("导出报告…", self._export_report, tr("HTML 报告的一份副本，可以直接发送"))
        self.report_step.add_export("导出表格…", self._export_table, tr("每个液滴一行：直径、体积、圆度、细胞数、荧光（CSV）"))
        self.report_step.add_export("导出标注图…", self._export_frame, tr("现在显示的帧和液滴轮廓（PNG，原始像素）"))
        self.report_step.ready_changed.connect(lambda on: hasattr(self, "export_any_act") and self.export_any_act.setEnabled(on))
        self.report_step.set_ready(False)
        v.addWidget(self.report_step)

    def _set_ready(self, ready: bool) -> None:
        self.preview_btn.setEnabled(ready)
        self.run_btn.setEnabled(ready)
        self.plan_btn.setEnabled(ready)
        self._sync_pages()
        self._update_step_summaries()

    def _update_steps(self, active: str | None = None) -> None:
        DropletStepsMixin._update_steps(self, active)
        if hasattr(self, "page_buttons"):
            self._sync_pages()

    # -- files ------------------------------------------------------------------------------------

    def run_status(self, state: str, text: str = "", detail: str = "") -> None:
        """How the last run went, under 运行 (``RunRow.set_status``)."""
        self._run_row.set_status(state, text, detail)

    def run_state(self) -> str:
        return self._run_row.state

    def warn(self, title: str, text: str) -> None:
        QMessageBox.warning(self, title, text)

    def _start_dir(self) -> str:
        return str(self.settings.value("last_dir", str(Path.home())))

    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("选择数据"), self._start_dir(),
                                              tr("图像与视频") + " (*.tif *.tiff *.avi *.mp4 *.mov *.mkv *.m4v *.npy);;" + tr("所有文件") + " (*)")  # fmt: skip
        if path:
            self.open_path(path)

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("选择图像序列文件夹或 OME-Zarr"), self._start_dir())
        if path:
            self.open_path(path)

    def _choose_results(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("选择结果文件夹"), self._start_dir())
        if path:
            if (Path(path) / "summary.json").exists():
                self.open_results(Path(path))
            else:
                self.warn(tr("不是结果文件夹"), tr("该文件夹里没有 summary.json。"))

    def open_results(self, run_dir: Path) -> bool:
        """A saved run (打开已有结果…), with the recording it was made from."""
        self._open_source_of(run_dir, always=True)
        return bool(self.load_results(run_dir))

    def _open_source_of(self, run_dir: Path, always: bool = False) -> None:
        """Open the recording a run was made from, when that file is still there, so the frames
        show its droplets and the steps can go on: when no recording is open, or (``always``)
        when another one is."""
        import json

        if getattr(self, "_opening_results", False) or (self.path is not None and not always):
            return
        try:
            src = Path(json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))["input"]["source"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        if src.exists() and src != self.path:
            self._opening_results = True
            try:
                self.open_path(src)
            finally:
                self._opening_results = False

    def _report_path(self) -> Path | None:
        if self.run_dir is None:
            return None
        path = self.run_dir / "report.html"
        if not path.exists():
            from vexel.report import write_report

            try:
                write_report(self.run_dir)
            except Exception as e:  # noqa: BLE001
                self.warn(tr("无法生成报告"), str(e))
                return None
        return path

    def _open_report(self) -> None:
        """预览报告: the run's HTML report in the browser (not counted as reported)."""
        path = self._report_path()
        if path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _save_as(self, title: str, default: str, kinds: str) -> Path | None:
        path, _ = QFileDialog.getSaveFileName(self, tr(title), str(Path(self._start_dir()) / default), kinds)
        return Path(path) if path else None

    def _exported(self, out: Path) -> Path:
        self._reported = True
        self.status.setText(tr(f"已导出 {out.name}"))
        self.statusBar().showMessage(tr(f"已导出 {out.name}"), 8000)
        self._audit("export", after={"path": str(out)})
        self._update_step_summaries()
        return out

    def export_report(self, path: str | Path) -> Path | None:
        src = self._report_path()
        if src is None:
            return None
        return self._exported(Path(shutil.copyfile(src, path)))

    def export_table(self, path: str | Path) -> Path | None:
        src = self.run_dir / "tables" / "droplets.droplets.csv" if self.run_dir is not None else None
        if src is None or not src.exists():
            return None
        return self._exported(Path(shutil.copyfile(src, path)))

    def export_frame(self, path: str | Path) -> Path | None:
        """The frame shown, with its outlines, at the recording's pixels."""
        from qtpy.QtGui import QImage, QPainter

        if self.frame_view.volume is None:
            return None
        scene = self.frame_view.scene()
        rect = scene.sceneRect()
        img = QImage(int(rect.width()), int(rect.height()), QImage.Format.Format_RGB32)
        p = QPainter(img)
        scene.render(p, rect, rect)
        p.end()
        img.save(str(path))
        return self._exported(Path(path))

    def _stem(self) -> str:
        return (self.path.name.split(".")[0] if self.path else "droplets") or "droplets"

    def _export_any(self) -> None:
        """文件 → 导出…: the report, the table or the frame shown, by the file type."""
        self._shell_export(Path(self._start_dir()) / f"{self._stem()}_report.html", [
            ("报告 HTML", ".html", self.export_report),
            ("表格 CSV", ".csv", self.export_table),
            ("标注图 PNG", ".png", self.export_frame),
        ])  # fmt: skip

    def _export_report(self) -> None:
        p = self._save_as("导出报告", f"{self._stem()}_report.html", "HTML (*.html)")
        if p:
            self.export_report(p)

    def _export_table(self) -> None:
        p = self._save_as("导出表格", f"{self._stem()}_droplets.csv", "CSV (*.csv)")
        if p:
            self.export_table(p)

    def _export_frame(self) -> None:
        p = self._save_as("导出标注图", f"{self._stem()}_frame{self.frame_view.frame + 1}.png", "PNG (*.png)")
        if p:
            self.export_frame(p)

    def _open_run_dir(self) -> None:
        if self.run_dir is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir)))

    # -- help -------------------------------------------------------------------------------------

    def bugreport(self, path: str | Path, note: str = "") -> Path:
        from vexel.bugreport import write_bundle

        runs = [self.run_dir] if self.run_dir is not None and self.run_dir.is_dir() else []
        return write_bundle(path, runs, note=note)

    def export_bugreport(self, path: str | Path | None = None) -> Path | None:
        """A zip for a problem report: versions, settings and the current run's recipe and
        summary, without images or keys (see ``vexel bugreport``)."""
        if path is None:
            default = str(Path.home() / f"vexel-bugreport-{datetime.now():%Y%m%d-%H%M}.zip")
            path, _ = QFileDialog.getSaveFileName(self, tr("导出诊断包"), default, "Zip (*.zip)")
            if not path:
                return None
        out = self.bugreport(path)
        self.status.setText(tr(f"诊断包已保存：{out}（含版本、设置、配方与汇总；不含图像和密钥）。发送前可以打开看一看。"))
        return out

    def open_model_settings(self) -> None:
        from vexel.ui.model_settings import ModelSettingsDialog

        self.model_dialog = ModelSettingsDialog(self)
        self.model_dialog.show()

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        if getattr(self, "batch_window", None) is not None and self.batch_window.is_running():
            self.batch_window.shutdown()
        for name in ("live_window", "review_window", "batch_window"):
            if getattr(self, name, None) is not None:
                getattr(self, name).close()
        if self._worker is not None:
            self._worker.cancel()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(30000)
        self._stop_probe()
        for d in self._preview_dirs:
            shutil.rmtree(d, ignore_errors=True)
        super().closeEvent(event)


__all__ = ["DropletWindow", "KINDS"]
