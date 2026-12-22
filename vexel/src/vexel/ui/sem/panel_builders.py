"""SEM window sidebar, toolbar, and dock panel layout builders (extracted in P2 M2.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QAction, QActionGroup, QGuiApplication, QKeySequence
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.info import InfoButton, with_info
from vexel.ui.quick_prep import PreprocessSummaryBar, QuickPrepStrip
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
    _CalibrateJob,
    _config,
    _framed,
    _hide_when_empty,
    _inside,
    _PanelScroll,
    _param_value,
    _param_widget,
    _PlanJob,
    _PreviewJob,
    _ProcessJob,
    _RecommendJob,
    _set_config,
    _slow,
    _spec_name,
    _TiltJob,
    background_pixels,
    plan_preview,
)
from vexel.ui.sem_canvas import BRUSH_TOOLS, TOOL_HINTS, ProfilePlot
from vexel.ui.widgets import heading, muted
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
    WorkflowBar,
    WorkflowState,
    WorkflowStep,
    tab_to_workflow,
)


class SemPanelBuildersMixin:
    def _build_layer_dock(self) -> None:
        """The 图层 panel on the left: the image and each kind of annotation, with an eye each;
        the segmentation result's drawing style and opacities under it when picked."""
        from vexel.ui.layer_panel import LayerDock, controls_box, slider_row
        from vexel.ui.sem_canvas import LAYERS
        from vexel.ui.shared.histogram_lut import HistogramLutWidget

        dock = self.layer_dock = LayerDock(self, "sem")  # open by default, as in every module (12-21); folding is remembered
        img_ctl, iv = controls_box()
        iv.addWidget(QLabel(tr("直方图与窗宽窗位（仅影响显示）")))
        self.hist_lut = HistogramLutWidget(img_ctl)
        self.hist_lut.lut_changed.connect(self._apply_display_lut)
        iv.addWidget(self.hist_lut)
        iv.addStretch(1)
        self._display_lut: tuple[float, float, float] | None = None
        dock.add("image", tr("图像"), note=tr("尚未打开图片"), controls=img_ctl)
        for key, label in LAYERS:
            controls = None
            if key == "auto":
                controls, v = controls_box()
                v.addWidget(QLabel(tr("显示方式")))
                style = self.layer_style = QComboBox()
                for k, name in (("outline", tr("轮廓")), ("fill", tr("填充")), ("pseudocolor", tr("伪彩（相邻不同色）"))):
                    style.addItem(name, k)
                style.setCurrentIndex(max(0, style.findData(self.view.auto_style)))
                style.currentIndexChanged.connect(lambda _i: self._set_auto_style(self.layer_style.currentData()))
                v.addWidget(style)
                box, self.layer_fill = slider_row(tr("填充不透明度"), 0, 95, int(round(self.view.mask_fill_opacity * 100)),
                                                  lambda x: self.view.set_fill_opacity(x / 100, emit=True))  # fmt: skip
                v.addWidget(box)
                self.view.fill_opacity_changed.connect(self._sync_layer_fill)
                box, self.layer_opacity = slider_row(tr("标注不透明度"), 10, 100, int(round(self.view.overlay_opacity * 100)),
                                                     lambda x: self._set_overlay_opacity(x / 100))  # fmt: skip
                v.addWidget(box)
                v.addStretch(1)
            dock.add(key, tr(label), visible=self.view.layers[key], on_visible=lambda on, k=key: self.view.set_layer(k, on), controls=controls)
            self.view.layer_actions[key].toggled.connect(lambda _on: self._sync_layer_rows())
        self.overlay_act.toggled.connect(lambda _on: self._sync_layer_rows())
        sat = self.view.layer_actions["saturation"]  # 过曝: off until asked for, one state with sat_show
        sat.setChecked(self.sat_show.isChecked())
        sat.toggled.connect(lambda on: self.sat_show.isChecked() != on and self.sat_show.setChecked(on))
        self.sat_show.toggled.connect(lambda on: sat.isChecked() != on and sat.setChecked(on))
        self._sync_layer_rows()
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.view_menu.insertAction(self.processing_act, dock.toggle_action)
        # the 标注 button on the image shows or hides everything (H); its arrow opens the panel, not a copy of it
        pop = QMenu(self.view)
        pop.addAction(dock.toggle_action)
        self.view.overlay_btn.setMenu(pop)
        self.view.overlay_btn.setToolTip(tr("显示或隐藏全部标注（H）；箭头：图层面板，逐层显示、样式与不透明度"))
        from vexel.ui.theme import add_appearance_menu

        add_appearance_menu(self.view_menu, self)

    def _build_toolbar(self) -> None:
        """A short toolbar - open, the four everyday tools, the others under "更多工具", undo,
        export - and menus for everything used now and then (0.8: simple first screen)."""
        from qtpy.QtWidgets import QToolButton

        from qtpy.QtCore import QSize

        from vexel.ui.icons import icon

        bar = QToolBar(tr("测量工具"))
        bar.setMovable(False)
        bar.setIconSize(QSize(18, 18))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(bar)
        self.open_act = bar.addAction(icon("open"), tr("打开…"), self._choose)
        self.open_act.setShortcut(QKeySequence.StandardKey.Open)
        bar.addSeparator()
        self.tool_actions: dict[str, QAction] = {}
        group = QActionGroup(self)
        for tool, label, key in TOOLS:
            act = QAction(icon(tool), label, self)
            act.setCheckable(True)
            act.setShortcut(QKeySequence(key))
            act.setToolTip(tr(f"{label}（{key}）：{TOOL_HINTS[tool]}"))
            act.triggered.connect(lambda _c=False, t=tool: self.set_tool(t))
            group.addAction(act)
            self.tool_actions[tool] = act
            if tool in CORE_TOOLS:
                bar.addAction(act)
        self.more_menu = QMenu(tr("更多工具"), self)
        for tool, _label, _key in TOOLS:
            if tool not in CORE_TOOLS:
                self.more_menu.addAction(self.tool_actions[tool])
                self.addAction(self.tool_actions[tool])  # shortcuts work while the menu is closed
        self.more_btn = QToolButton()
        self.more_btn.setText(tr("更多工具"))
        self.more_btn.setIcon(icon("more"))
        self.more_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.more_btn.setMenu(self.more_menu)
        self.more_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more_btn.setToolTip(tr("面积、折线、自由画、魔棒、角度、圆、椭圆、线剖面"))
        bar.addWidget(self.more_btn)
        group.triggered.connect(self._tool_chosen)
        self.tool_actions["pan"].setChecked(True)
        bar.addSeparator()
        self.undo_act = bar.addAction(icon("undo"), tr("撤销"), self.undo)
        self.undo_act.setShortcut(QKeySequence.StandardKey.Undo)
        from vexel.ui.shell.window import REDO_KEYS

        self.redo_act = bar.addAction(icon("redo"), tr("重做"), self.redo)
        self.redo_act.setShortcuts(list(REDO_KEYS))  # the same in every module
        bar.addSeparator()
        self.clear_all_act = QAction(icon("clear"), tr("清空结果"), self)  # 编辑 menu: a destructive action does not sit next to 撤销
        self.clear_all_act.triggered.connect(self.clear_all_results)
        self.clear_all_act.setToolTip(tr("一键清除本图全部测量、分割结果与标注叠加层（可撤销）（Ctrl+Shift+Delete）"))
        self.live_toolbar_act = QAction(icon("live"), tr("实时预览"), self)  # 视图 menu; the 分割 panel has the switch
        self.live_toolbar_act.setCheckable(True)
        self.live_toolbar_act.setChecked(bool(_config().get("sem_live_preview", True)))
        self.live_toolbar_act.setToolTip(tr("修改参数时实时更新图片预览结果"))
        self.export_act = QAction(tr("导出…"), self)  # File menu; the report step has the usual exports
        self.export_act.triggered.connect(self._export)
        self.fit_act = QAction(icon("fit"), tr("适应窗口"), self)
        self.fit_act.triggered.connect(self.view.fit)
        self.fit_act.setShortcut(QKeySequence("Ctrl+0"))
        self.clear_meas_act = QAction(tr("一键删除全部测量"), self)
        self.clear_meas_act.triggered.connect(self.delete_all)
        self.clear_seg_act = QAction(tr("一键清空全部分割"), self)
        self.clear_seg_act.triggered.connect(self.clear_analyses)
        self.merge_sel_act = QAction(tr("合并多选分割个体"), self)
        self.merge_sel_act.triggered.connect(self.merge_selected_objects)
        self.split_act = QAction(icon("split"), tr("左右对比卷帘"), self)
        self.split_act.setIconText(tr("卷帘"))
        self.split_act.setToolTip(tr("左右对比卷帘：黄线左侧显示原图，右侧显示处理后的图；在每个步骤都可以开关，切换步骤时保持"))
        self.split_act.setCheckable(True)
        self.split_act.triggered.connect(self.toggle_compare_split)
        bar.addAction(self.split_act)  # one switch for every step (预处理, 测量, 分割, ...)
        bar.addAction(self.fit_act)
        self.style_act = QAction(tr("切换分割显示样式（轮廓/填充/伪彩）"), self)
        self.style_act.triggered.connect(self.cycle_segmentation_style)
        self.wheel_mode_act = QAction(tr("滚轮调阈值模式"), self)
        self.wheel_mode_act.setCheckable(True)
        self.wheel_mode_act.triggered.connect(self.toggle_wheel_threshold_mode)
        self.prefs_act = QAction(tr("偏好设置与快捷键…"), self)
        self.prefs_act.triggered.connect(self.open_preferences)
        self.shortcuts_act = QAction(tr("快捷键速查…"), self)
        self.shortcuts_act.triggered.connect(self.open_shortcuts)
        self.load_act = QAction(tr("载入测量记录…"), self)
        self.load_act.triggered.connect(self._load_record_file)
        self.bug_act = QAction(tr("诊断包…"), self)
        self.bug_act.triggered.connect(self._bugreport)
        self.bug_act.setToolTip(tr("报告问题用：版本、系统、这张图的标定与测量记录；不含图像，也不含信息栏上的文字"))
        from vexel.i18n import language

        other = "en" if language() == "zh" else "zh"
        self.lang_act = QAction("English" if other == "en" else "中文", self)
        self.lang_act.triggered.connect(lambda: self.switch_language(other))
        self.lang_act.setToolTip("Show the SEM window in English (when it is next opened)" if other == "en" else "下次打开 SEM 窗口时使用中文界面")
        self.processing_act = QAction(tr("图像增强"), self)
        self.processing_act.setCheckable(True)
        self.processing_act.setVisible(False)  # the 图像增强 link under ② 预处理 opens the page; no second way in the menu
        self.processing_act.setToolTip(tr("校平、去条纹、背景、去噪、对比度、饱和区与多帧平均"))
        self.processing_act.toggled.connect(lambda _on: self._update_tabs(show_processing=_on))
        menus = self.menuBar()
        m = menus.addMenu(tr("文件"))
        m.addAction(self.open_act)
        m.addAction(self.load_act)
        m.addAction(self.export_act)
        m.addSeparator()
        self.training_act = m.addAction(tr("导出训练包（修正过的颗粒）…"))
        self.training_act.triggered.connect(self._export_training_dialog)
        self.outlines_in_act = m.addAction(tr("导入颗粒轮廓（标注图）…"))
        self.outlines_in_act.setToolTip(tr("从一张标注图（0 为背景，每个颗粒一个编号）开始核对颗粒，例如机器草稿；修正照常记录"))
        self.outlines_in_act.triggered.connect(lambda: self.import_outlines())
        self.outlines_out_act = m.addAction(tr("保存颗粒轮廓为标准答案…"))
        self.outlines_out_act.setToolTip(tr("把核对好的颗粒存成标注图（labels/ 下同名 PNG），用于 vexel sem benchmark 给方法打分"))
        self.outlines_out_act.triggered.connect(lambda: self.save_outlines())
        from vexel.ui.shared.interop_actions import add_interop_menu_actions

        self.interop_actions = add_interop_menu_actions(
            m,
            self,
            get_labels=self._active_sem_labels,
            get_image=lambda: self.image,
            get_default_stem=lambda: str(self.path.with_suffix("")) if self.path else "sem_labels",
            classification_name="Particle",
            on_exported=lambda p, fmt: (
                self._audit("export_interop", after={"format": fmt, "path": str(p)}),
                self.say(tr(f"已导出标注：{p.name}")),
            ),
        )
        self.models_act = m.addAction(tr("模型（导入、删除）…"))
        self.models_act.triggered.connect(self.open_models)
        m.addSeparator()
        m.addAction(tr("关闭窗口")).triggered.connect(self.close)
        m = menus.addMenu(tr("编辑"))
        m.addAction(self.undo_act)
        m.addAction(self.redo_act)
        m.addSeparator()
        m.addAction(self.clear_meas_act)
        m.addAction(self.clear_seg_act)
        m.addAction(self.clear_all_act)
        m.addSeparator()
        m.addAction(self.merge_sel_act)
        m.addSeparator()
        m.addAction(self.prefs_act)
        m = menus.addMenu(tr("视图"))
        self.view_menu = m
        m.addAction(self.fit_act)
        from vexel.ui.view_extras import add_scale_bar_action

        self.scale_bar_act = add_scale_bar_action(m, self, lambda: [self.view])
        m.addAction(self.split_act)
        self.sync_compare_act = m.addAction(tr("并排同步对比（原图 / 处理后）…"))
        self.sync_compare_act.triggered.connect(lambda: self.open_sync_compare(show=True))
        m.addAction(self.style_act)
        m.addAction(self.wheel_mode_act)
        m.addSeparator()
        self.qc_audit_act = m.addAction(tr("质控与审计（SPC / MSA / Audit）…"))
        self.qc_audit_act.triggered.connect(lambda: self.open_qc_audit(show=True))
        m.addAction(self.processing_act)
        m = menus.addMenu(tr("帮助"))
        m.addAction(self.shortcuts_act)
        self.sample_act = m.addAction(tr("示例数据"))
        self.sample_act.setToolTip(tr("打开一张为这个模块合成的小图，试一试整个流程"))
        self.sample_act.triggered.connect(self.open_sample)
        self.ai_act = m.addAction(tr("AI 规划服务…"))
        self.ai_act.triggered.connect(self.open_ai_service)
        m.addAction(self.bug_act)
        m.addAction(self.lang_act)
        for act in (
            self.redo_act,
            self.fit_act,
            self.clear_meas_act,
            self.clear_seg_act,
            self.clear_all_act,
            self.merge_sel_act,
            self.split_act,
            self.style_act,
            self.wheel_mode_act,
            self.prefs_act,
            self.shortcuts_act,
        ):
            self.addAction(act)

    def _build_calibration(self, v: QVBoxLayout) -> None:
        self.file_label = muted("")
        v.addWidget(self.file_label)
        v.addWidget(with_info(heading(tr("标定")), "标定把像素换成实际长度。Vexel 先读仪器写在文件里的像素尺寸，没有时识别信息栏里的比例尺并读出它的长度。"
                                                   "自动读出的标定要人工核对一次：核对后点“确认标定”；不对时按比例尺重新标定，或直接输入像素尺寸。")[0])  # fmt: skip
        self.pixel = QLabel("–")
        self.pixel.setObjectName("cardValue")
        v.addWidget(self.pixel)
        self.state = QLabel("")
        self.state.setWordWrap(True)
        v.addWidget(self.state)
        self.detail = muted("")  # one line: whether the cross-checks agree; the full checks behind its ⓘ
        detail_row, self.detail_info = with_info(self.detail, "")
        v.addWidget(detail_row)
        self.notes = QLabel("")
        self.notes.setObjectName("notes")
        self.notes.setWordWrap(True)
        self.notes.hide()
        v.addWidget(self.notes)
        # the scale bar: its ends are dragged on the image, its length typed here
        self.bar_box = QWidget()
        bl = QVBoxLayout(self.bar_box)
        bl.setContentsMargins(0, 4, 0, 4)
        brow = QHBoxLayout()
        self.bar_px_label = QLabel("")
        self.bar_len = QLineEdit()
        self.bar_len.setPlaceholderText(tr("例如 15 µm"))
        self.bar_len.setToolTip(tr("比例尺代表的长度，带单位：nm、µm（或 um）、mm"))
        self.bar_len.returnPressed.connect(lambda: self.apply_bar())
        self.bar_len.textEdited.connect(lambda _t: self._set_buttons())
        self.bar_apply_btn = QPushButton(tr("按比例尺标定"))
        self.bar_apply_btn.clicked.connect(lambda: self.apply_bar())
        brow.addWidget(self.bar_px_label)
        brow.addWidget(self.bar_len, 1)
        brow.addWidget(self.bar_apply_btn)
        bar_info = InfoButton()
        brow.addWidget(bar_info)
        bl.addLayout(brow)
        bar_info.inline_label = muted("")
        bl.addWidget(bar_info.inline_label)
        bar_info.set_text("比例尺从一端端线的中心量到另一端端线的中心。位置不对时，拖动图上的橙色标记对准端线中心，再核对长度")
        v.addWidget(self.bar_box)
        self.view.bar_moved.connect(lambda *_e: self._show_bar_length())
        self.confirm_btn = QPushButton(tr("确认标定"))
        self.confirm_btn.setObjectName("primary")
        self.confirm_btn.clicked.connect(self._confirm)
        v.addWidget(self.confirm_btn)
        row = QHBoxLayout()
        self.pick_btn = QPushButton(tr("点比例尺两端…"))
        self.pick_btn.setToolTip(tr("在图上依次点击比例尺的两端，再输入它代表的长度"))
        self.pick_btn.clicked.connect(lambda: self.set_tool("calibrate"))
        self.size_btn = QPushButton(tr("输入像素尺寸…"))
        self.size_btn.clicked.connect(self._enter_size)
        row.addWidget(self.pick_btn)
        row.addWidget(self.size_btn)
        v.addLayout(row)
        self.cal_change_btn = QPushButton(tr("更改标定…"))
        self.cal_change_btn.setFlat(True)
        self.cal_change_btn.setObjectName("disclosure")
        self.cal_change_btn.clicked.connect(lambda: (setattr(self, "_cal_edit", not self._cal_edit), self._set_buttons()))
        v.addWidget(self.cal_change_btn)
        self._cal_edit = False
        self.tilt_on = QCheckBox(tr("样品台倾斜校正"))
        self.tilt_on.setToolTip(tr("样品台倾斜时，垂直方向的距离被缩短；勾选后按 1/cos(倾角) 校正（倾转轴为图像水平方向）"))
        self.tilt = QDoubleSpinBox()
        self.tilt.setRange(0, 89)
        self.tilt.setDecimals(1)
        self.tilt.setSuffix("°")
        self.tilt.setEnabled(False)
        self.tilt_on.toggled.connect(lambda on: (self.tilt.setEnabled(on), self._apply_scale()))
        self.tilt.valueChanged.connect(lambda _v: self._apply_scale())
        trow = QHBoxLayout()
        trow.addWidget(self.tilt_on)
        trow.addWidget(self.tilt)
        trow.addStretch(1)
        self.tilt_row = QWidget()
        self.tilt_row.setLayout(trow)
        v.addWidget(self.tilt_row)
        self.meta = muted(tr("仪器信息"))  # the instrument's metadata behind the ⓘ
        meta_row, self.meta_info = with_info(self.meta, "")
        v.addWidget(meta_row)

    def _build_steps(self) -> QWidget:
        """The shared five-step panel (导入 → 预处理 → 分析 → 结果 → 报告) with the 预处理
        sub-links (标定 / 信息栏 / 图像增强) and the 三维 button in the 分析 row."""
        from vexel.ui.workflow import KEY_STEP

        self.workflow_bar = WorkflowBar(self)
        self.workflow_bar.step_clicked.connect(lambda key: self.jump_workflow(KEY_STEP[key]))
        self.workflow_bar.sub_clicked.connect(lambda href: self._open_prep_subtab(int(href)))

        # Compatibility map so legacy tests/scripts addressing step_buttons[TAB_*] keep working
        self.step_buttons: dict[int, QPushButton] = {
            TAB_CALIBRATION: self.workflow_bar.buttons[WorkflowStep.PREPROCESS],
            TAB_DATABAR: self.workflow_bar.buttons[WorkflowStep.PREPROCESS],
            TAB_PROCESSING: self.workflow_bar.buttons[WorkflowStep.PREPROCESS],
            TAB_MEASURE: self.workflow_bar.buttons[WorkflowStep.MEASURE],
            TAB_AUTO: self.workflow_bar.buttons[WorkflowStep.SEGMENT],
            TAB_REPORT: self.workflow_bar.buttons[WorkflowStep.REPORT],
        }
        b3d = QPushButton(tr("三维"))
        b3d.setObjectName("substep")
        b3d.setCheckable(True)
        b3d.setProperty("done", False)
        b3d.clicked.connect(self._toggle_3d)
        b3d.hide()
        self.workflow_bar.header_extra(WorkflowStep.ANALYZE).addWidget(b3d)  # 三维 sits in the 分析 row
        self.step_buttons[TAB_3D] = b3d
        return self.workflow_bar

    def _build_nav(self) -> QWidget:
        """上一步 / 跳过此步 / 下一步 under the panel (the shared ``NavBar``)."""
        from vexel.ui.shell.steps import NavBar

        bar = NavBar()
        self.prev_btn, self.skip_btn, self.next_btn = bar.prev_btn, bar.skip_btn, bar.next_btn
        self.prev_btn.clicked.connect(lambda: self._step_clicked(-1))
        self.skip_btn.clicked.connect(lambda: self.skip_step())
        self.next_btn.clicked.connect(lambda: self._step_clicked(1))
        return bar

    def _build_databar(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("信息栏")), "仪器在图片底部加的信息栏（比例尺、放大倍数等）不参与测量。Vexel 自动找出它的上边缘；请核对图上的分界线，"
                                                     "确认后测量、分割和报告只用分界线以上的部分，图上也不再显示信息栏。")[0])  # fmt: skip
        self.bar_state = QLabel("")
        self.bar_state.setWordWrap(True)
        v.addWidget(self.bar_state)
        self.bar_confirm_btn = QPushButton(tr("确认分界线"))
        self.bar_confirm_btn.setObjectName("primary")
        self.bar_confirm_btn.clicked.connect(self.confirm_databar)
        v.addWidget(self.bar_confirm_btn)
        row = QHBoxLayout()
        self.bar_adjust_btn = QPushButton(tr("调整分界线"))
        self.bar_adjust_btn.setObjectName("toggle")
        self.bar_adjust_btn.setCheckable(True)
        self.bar_adjust_btn.setToolTip(tr("在图上信息栏的上边缘点击或拖动"))
        self.bar_adjust_btn.toggled.connect(lambda on: self.set_tool("crop" if on else "pan"))
        self.bar_none_btn = QPushButton(tr("没有信息栏"))
        self.bar_none_btn.setToolTip(tr("整张图都是显微图像"))
        self.bar_none_btn.clicked.connect(lambda: self.set_databar(None))
        self.bar_detect_btn = QPushButton(tr("重新识别"))
        self.bar_detect_btn.clicked.connect(self.detect_databar)
        for b in (self.bar_adjust_btn, self.bar_none_btn, self.bar_detect_btn):
            row.addWidget(b)
        v.addLayout(row)

    def _build_report(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("报告")), "报告包括标定、图像处理、标注图、手动测量和分割结果及其分布：一个 HTML 文件，任何浏览器都能打开，"
                                                   "也可以从浏览器打印成 PDF。完整的表格在 Excel 里。")[0])  # fmt: skip
        self.report_info = QLabel("")
        self.report_info.setWordWrap(True)
        v.addWidget(self.report_info)
        self.report_preview_btn = QPushButton(tr("预览报告"))
        self.report_preview_btn.setObjectName("primary")
        self.report_preview_btn.clicked.connect(lambda: self.preview_report())
        v.addWidget(self.report_preview_btn)
        row = QHBoxLayout()
        self.report_html_btn = QPushButton(tr("导出报告…"))
        self.report_html_btn.clicked.connect(lambda: self._export_as(".html"))
        self.report_xlsx_btn = QPushButton(tr("导出表格…"))
        self.report_xlsx_btn.clicked.connect(lambda: self._export_as(".xlsx"))
        self.report_png_btn = QPushButton(tr("导出标注图…"))
        self.report_png_btn.clicked.connect(lambda: self._export_as(".png"))
        for b in (self.report_html_btn, self.report_xlsx_btn, self.report_png_btn):
            row.addWidget(b)
        v.addLayout(row)

    def _build_measurements(self, v: QVBoxLayout) -> None:
        """④ 结果: the segmentation results and their corrections (placed here by ``_build_auto``),
        then the manual measurements."""
        v.addWidget(with_info(heading(tr("结果")), "分割结果（每次运行一项，可以修正）和手动测量都在这里。在 ③ 分析 里运行工作流，或用上方工具栏在图上手动测量。")[0])  # fmt: skip
        self.results_empty = muted(tr("还没有结果：在 ③ 分析 里运行，或用工具栏手动测量"))
        v.addWidget(self.results_empty)
        self.results_seg_box = QVBoxLayout()  # 详细结果 and 修正与纠错 (built with the 分析 page)
        self.results_seg_box.setContentsMargins(0, 0, 0, 0)
        self.results_seg_box.setSpacing(6)
        v.addLayout(self.results_seg_box)
        self.manual_title = with_info(heading(tr("手动测量")), "用上方工具栏在图上手动测量：长度、面积、角度、圆、计数、线剖面……结果列在下面的表里，点一行在图上高亮它。点选轮廓（S）点一下就勾出一个颗粒的轮廓；面积类测量自动给出面积、周长和圆形度。")[0]  # fmt: skip
        v.addWidget(self.manual_title)
        # area and perimeter: two ways, side by side
        area_title = QLabel(tr("<b>面积与周长</b>"))
        area_title.hide()  # 点选轮廓 (S) and 画笔 (B) are on the toolbar; these two stay for scripts
        v.addWidget(area_title)
        arow = QHBoxLayout()
        self.area_sam_btn = QPushButton(tr("SAM 自动"))
        self.area_brush_btn = QPushButton(tr("手动画笔"))
        for b, tool in ((self.area_sam_btn, "outline"), (self.area_brush_btn, "brush")):
            b.setObjectName("toggle")
            b.setCheckable(True)
            b.setToolTip(TOOL_HINTS[tool])
            b.clicked.connect(lambda on, t=tool: self.set_tool(t if on else "pan"))
            b.hide()
            arow.addWidget(b)
        v.addLayout(arow)
        self.area_info = muted("")
        self.area_info.setWordWrap(True)
        v.addWidget(self.area_info)
        form = QFormLayout()
        self.category = QComboBox()
        self.category.setEditable(True)
        self.category.addItems(["", tr("颗粒"), tr("缺陷"), tr("孔")])
        self.category.setToolTip(tr("计数工具：这一组标记属于哪一类"))
        form.addRow(tr("计数类别"), self.category)
        self.profile_width = QSpinBox()
        self.profile_width.setRange(1, 101)
        self.profile_width.setValue(5)
        self.profile_width.setSuffix(tr(" 像素"))
        self.profile_width.setToolTip(tr("线剖面在垂直方向上平均的宽度：越宽越抗噪，但会把倾斜的边缘抹宽"))
        form.addRow(tr("剖面宽度"), self.profile_width)
        self.edge_method = QComboBox()
        for key, label in EDGE_METHODS:
            self.edge_method.addItem(label, key)
        self.edge_method.setToolTip(tr("边缘的定义不同，测得的线宽也不同；结果中总会写明所用定义"))
        form.addRow(tr("边缘定义"), self.edge_method)
        self.edge_level = QSpinBox()
        self.edge_level.setRange(5, 95)
        self.edge_level.setValue(50)
        self.edge_level.setSuffix(" %")
        form.addRow(tr("阈值"), self.edge_level)
        for w in (self.edge_method, self.edge_level, self.profile_width):
            (w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged).connect(lambda _x: self._profile_settings_changed())
        v.addLayout(form)
        self.meas_form = form
        self.tool_hint = muted("")  # the heading's ⓘ explains the tools; this only names a chosen tool's use
        self.tool_hint.hide()
        v.addWidget(self.tool_hint)
        self._update_tool_settings("pan")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", tr("工具"), tr("结果"), tr("名称"), ""])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        hh.resizeSection(3, 80)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        hh.resizeSection(4, 28)
        self.table.setMinimumHeight(220)
        self.table.itemSelectionChanged.connect(self._table_selected)
        self.table.itemChanged.connect(self._name_edited)
        v.addWidget(self.table, 1)
        _hide_when_empty(self.table)
        brow = QHBoxLayout()
        self.delete_btn = QPushButton(tr("删除所选"))
        self.delete_btn.clicked.connect(self.delete_selected)
        self.delete_btn.setShortcut(QKeySequence.StandardKey.Delete)
        brow.addWidget(self.delete_btn)
        self.delete_all_btn = QPushButton(tr("全部删除"))
        self.delete_all_btn.setToolTip(tr("删除这张图的全部手动测量（可撤销）"))
        self.delete_all_btn.clicked.connect(self.delete_all)
        brow.addWidget(self.delete_all_btn)
        brow.addStretch(1)
        v.addLayout(brow)
        self.item_detail = QLabel("")  # the selected measurement's common values (area, perimeter, circularity...)
        self.item_detail.setObjectName("card")
        self.item_detail.setWordWrap(True)
        self.item_detail.setContentsMargins(10, 8, 10, 8)
        self.item_detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.item_detail.hide()
        v.addWidget(self.item_detail)
        self.summary = muted("")
        v.addWidget(self.summary)
        self.profile_plot = ProfilePlot()
        self.profile_plot.hide()
        v.addWidget(self.profile_plot)
        self.profile_info = muted("")
        v.addWidget(self.profile_info)

    def _build_processing(self, v: QVBoxLayout) -> None:
        from vexel.packs.sem.process import OPS

        v.addWidget(with_info(heading(tr("预处理 · 图像增强")), "标定、裁切信息栏，以及对整张图的去条纹、平滑降噪、均一化都在这一步；不需要时可直接跳过。\n"
                                                           "校正（去条纹、均一化、降噪）作用于整张图，手动测量和所有分割都用校正后的图；多尺度融合、反卷积只用于分割（改变灰度值，手动测量不用）。"
                                                           "分割总是在这里处理后的图上进行，再加上所选方法自己的预处理。\n"
                                                           "荷电最有效的办法在采集端（降低电压、缩短驻留时间、交错扫描、镀膜）；软件处理只是补救。")[0])  # fmt: skip
        self.quick_prep = QuickPrepStrip(self)
        self.quick_prep.toggled_op.connect(self._toggle_quick_prep)
        self.quick_prep.compare_toggled.connect(self.toggle_compare_split)
        v.addWidget(self.quick_prep)
        # the full step list and each step's settings: advanced mode only (视图 → 专家模式)
        self.proc_expert = QWidget()
        outer_v, v = v, QVBoxLayout(self.proc_expert)
        v.setContentsMargins(0, 0, 0, 0)
        outer_v.addWidget(self.proc_expert)
        row = QHBoxLayout()
        self.op_choice = QComboBox()
        for name, op in OPS.items():
            self.op_choice.addItem(tr(op.label) + (tr("（仅显示）") if op.role == "display" else tr("（用于分割）") if op.role == "prep" else ""), name)
            self.op_choice.setItemData(self.op_choice.count() - 1, tr(op.help), Qt.ItemDataRole.ToolTipRole)
        self.add_step_btn = QPushButton(tr("添加"))
        self.add_step_btn.clicked.connect(lambda: self.add_step(self.op_choice.currentData()))
        row.addWidget(self.op_choice, 1)
        row.addWidget(self.add_step_btn)
        v.addLayout(row)
        self.steps = QListWidget()
        self.steps.setMaximumHeight(150)
        self.steps.currentRowChanged.connect(lambda _r: self._show_params())
        self.steps.itemChanged.connect(self._step_toggled)
        v.addWidget(self.steps)
        brow = QHBoxLayout()
        self.up_btn = QPushButton(tr("上移"))
        self.up_btn.clicked.connect(lambda: self.move_step(self.steps.currentRow(), -1))
        self.down_btn = QPushButton(tr("下移"))
        self.down_btn.clicked.connect(lambda: self.move_step(self.steps.currentRow(), 1))
        self.remove_step_btn = QPushButton(tr("删除"))
        self.remove_step_btn.clicked.connect(lambda: self.remove_step(self.steps.currentRow()))
        for b in (self.up_btn, self.down_btn, self.remove_step_btn):
            brow.addWidget(b)
        v.addLayout(brow)
        self.params_box = QWidget()
        self.params_form = QFormLayout(self.params_box)
        self.params_form.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.params_box)
        self.step_help = muted("")
        v.addWidget(self.step_help)
        v = outer_v

        v.addWidget(with_info(heading(tr("饱和区")), "严重荷电或探测器削顶的像素（过曝）只标记、不修复：那里的信息已经丢失。魔棒、线剖面和分割都不使用这些像素。")[0])  # fmt: skip
        self.sat_on = QCheckBox(tr("标记饱和区（魔棒和线剖面不使用）"))
        self.sat_on.setToolTip(tr("严重荷电或探测器饱和处的信息已经丢失，只能标记，不能“修复”"))
        self.sat_on.toggled.connect(lambda on: self.set_saturation(enabled=on))
        v.addWidget(self.sat_on)
        self.sat_show = QCheckBox(tr("在图上显示（红色）"))
        self.sat_show.setChecked(False)  # a warning above the panel offers to show it
        self.sat_show.toggled.connect(lambda _on: (self._show_mask(), self._show_sat_badge()))
        self.sat_show.setParent(self)
        self.sat_show.hide()  # the 过曝 eye in the 图层 panel (and the warning's link) is the one switch
        self.sat_info = muted("")
        v.addWidget(self.sat_info)
        self.proc_notes = QLabel("")
        self.proc_notes.setObjectName("notes")
        self.proc_notes.setWordWrap(True)
        self.proc_notes.hide()
        v.addWidget(self.proc_notes)

        # 前后对比 is the 卷帘 switch on the toolbar (Shift+B) and the yellow line on the image; these
        # two only keep its state, out of sight (2026-12-19: one switch, not three)
        crow = QHBoxLayout()
        self.compare_on = QCheckBox(tr("左侧显示原图"))
        self.compare_on.toggled.connect(lambda _on: self._apply_split())
        self.compare_pos = QSlider(Qt.Orientation.Horizontal)
        self.compare_pos.setRange(0, 100)
        self.compare_pos.setValue(50)
        self.compare_pos.valueChanged.connect(lambda _v: self._apply_split())
        crow.addWidget(self.compare_on)
        crow.addWidget(self.compare_pos, 1)
        compare_row = QWidget()
        compare_row.setLayout(crow)
        compare_row.hide()
        v.addWidget(compare_row)

        v.addWidget(with_info(heading(tr("多帧与导出")), "多帧平均：同一位置连拍的几张图对齐后平均，降低噪声。导出处理后的图：带标定写成新的 TIFF，原文件不变。")[0])  # fmt: skip
        orow = QHBoxLayout()
        self.average_btn = QPushButton(tr("多帧平均…"))
        self.average_btn.setToolTip(tr("选择同一位置的其他帧：对齐（亚像素）后平均，结果另存为新图并沿用本图的标定"))
        self.average_btn.clicked.connect(self._choose_frames)
        self.export_proc_btn = QPushButton(tr("导出处理后的图…"))
        self.export_proc_btn.setToolTip(tr("校正后的图（32 位浮点 TIFF，信息栏保留），在 Vexel 中打开时沿用本图的标定"))
        self.export_proc_btn.clicked.connect(self._export_processed)
        orow.addWidget(self.average_btn)
        orow.addWidget(self.export_proc_btn)
        v.addLayout(orow)

    def _step_head(self, number: str, title: str, info: str = "") -> QWidget:
        """A numbered step heading on the 分割 page (one short line; the explanation behind ⓘ)."""
        mark = f"<span style='font-weight:700'>{number}</span>&nbsp; " if number else ""  # unnumbered: an option of the step above
        lab = QLabel(f"{mark}<span style='font-weight:650'>{tr(title)}</span>")
        lab.setObjectName("stepHead")
        lab.setTextFormat(Qt.TextFormat.RichText)
        if info:
            return with_info(lab, info)[0]
        return lab

    def _build_auto(self, v: QVBoxLayout) -> None:
        """④ 分割, two sub-pages:

        - 分割: ① 工作流 (method tiles, or a description turned into a workflow by AI; the chosen
          workflow's steps on one line), with 分割模型 under it for particle methods (the classical
          method or a trained model; unnumbered, as it is often hidden) → ② 区域 (whole image or a
          box) → ③ 运行, results; "结果不满意？" leads to
        - 标注与训练: the segmentation outlines are hidden, ≥ 3 training regions are outlined with
          SAM clicks or the brush, the model is trained here or on the online GPU, and the new
          model's result comes back on the 分割 page (继续微调 / 保存模型)."""
        from qtpy.QtWidgets import QButtonGroup

        from vexel.ui.section import Section

        head = QHBoxLayout()
        head.addWidget(with_info(heading(tr("分割")), "选工作流 → 选模型 → 选区域 → 运行。结果不满意时，在“标注与训练”里用 SAM 或画笔标出几个区域里的颗粒，"
                                                     "训练一个适合这类图的模型，再回到这里看新结果。")[0])  # fmt: skip
        head.addStretch(1)
        self.seg_page_btn = QPushButton(tr("分割"))
        self.train_page_btn = QPushButton(tr("标注与训练"))
        self._page_group = QButtonGroup(self)
        for b, page in ((self.seg_page_btn, "segment"), (self.train_page_btn, "train")):
            b.setObjectName("toggle")
            b.setCheckable(True)
            self._page_group.addButton(b)
            b.clicked.connect(lambda _c=False, p=page: self.set_seg_page(p))
            head.addWidget(b)
        self.seg_page_btn.setChecked(True)
        v.addLayout(head)
        outer = v

        # == the 分割 sub-page ==========================================================================
        self.seg_page = QWidget()
        sp = QVBoxLayout(self.seg_page)
        sp.setContentsMargins(0, 0, 0, 0)
        sp.setSpacing(6)
        self.prep_summary = PreprocessSummaryBar(self)
        self.prep_summary.edit_requested.connect(lambda: self.jump_workflow(WorkflowStep.PREPROCESS))
        self.prep_summary.hide()  # the calibration banner and the workflow line say this; kept for scripts
        sp.addWidget(self.prep_summary)
        self._build_my_model_card(sp)
        self.my_model_card.hide()  # replaced by ② 分割模型 and the 标注与训练 page
        # the former AI side: plan card for auto_plan (scripts, open-time planning)
        self.seg_ai_btn = QPushButton(tr("AI"))
        self.seg_preset_btn = QPushButton(tr("预设流程"))
        self._seg_group = QButtonGroup(self)
        for b in (self.seg_ai_btn, self.seg_preset_btn):
            b.setCheckable(True)
            self._seg_group.addButton(b)
            b.hide()
        self.seg_ai = QWidget()
        av = QVBoxLayout(self.seg_ai)
        av.setContentsMargins(0, 0, 0, 0)
        self.autoplan_on = QCheckBox(tr("打开图片时自动规划"))
        self.autoplan_on.setChecked(bool(_config().get("sem_autoplan", True)))
        self.autoplan_on.toggled.connect(lambda on: _set_config("sem_autoplan", bool(on)))
        self.autoplan_on.hide()
        av.addWidget(self.autoplan_on)
        from vexel.ui.sem_cards import PlanCard

        self.plan_card = PlanCard()
        self.plan_card.accepted.connect(lambda: self._decide_plan("accept"))
        self.plan_card.adjust.connect(lambda: self._decide_plan("adjust"))
        self.plan_card.dismissed.connect(lambda: self._decide_plan("dismiss"))
        av.addWidget(self.plan_card)
        self._ai_model_btn = QPushButton(tr("用模型找颗粒"))
        self._ai_model_btn.clicked.connect(lambda: self.run_model_particles())
        self._ai_model_btn.hide()
        av.addWidget(self._ai_model_btn)
        self.model_info = muted("")
        self.model_info.hide()
        av.addWidget(self.model_info)
        self.seg_ai.setVisible(False)
        sp.addWidget(self.seg_ai)
        self.seg_preset = QWidget()  # kept as the container of steps ① - ④ (scripts toggle it)
        v = QVBoxLayout(self.seg_preset)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)

        # ① 工作流 --------------------------------------------------------------------------------------
        v.addWidget(self._step_head("①", "工作流", "点一个图标选择预设的工作流（标“推荐”的是按这张图的特征推荐的），或点“用文字描述”，"
                                                  "用一句话说明要测什么，由 AI 生成工作流。选定后下面一行是它的步骤；参数在 视图 → 专家模式 里。"))  # fmt: skip
        mrow = QHBoxLayout()
        self.method_box = QComboBox()
        self.method_box.setToolTip(tr("保存过的方案：方法、设置、区域与图像处理"))
        self.method_box.currentIndexChanged.connect(lambda _i: self._method_selected())
        self.method_apply_btn = QPushButton(tr("应用方案"))
        self.method_apply_btn.clicked.connect(lambda: self.apply_method())
        mrow.addWidget(self.method_box, 1)
        mrow.addWidget(self.method_apply_btn)
        self.method_row = QWidget()
        self.method_row.setLayout(mrow)
        mrow.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.method_row)
        self.method_hint, _b = with_info(muted(tr("还没有保存的方案")), "方案是一次满意的自动测量：方法、设置、预处理和区域。选一种方法运行后，点“存为方案…”；"
                                                                               "以后在别的图上一键应用，或用它批量测量。")  # fmt: skip
        self.method_hint.hide()  # no text when there is nothing saved: the row appears once there is
        v.addWidget(self.method_hint)
        methods_row, self.recipe_info = with_info(muted(tr("方法：")), "")
        methods_row.hide()
        v.addWidget(methods_row)
        self.recipe = QComboBox()  # the method chosen; shown as the tiles below
        from vexel.ui.launcher import preview_enabled

        from vexel.packs.sem.analysis import PRESETS

        for key, pr in PRESETS.items():
            if pr.recipe in PREVIEW_RECIPES and not preview_enabled():
                continue  # 0.8: new, not yet checked on real images (VEXEL_PREVIEW=1 shows them)
            self.recipe.addItem(tr(pr.label), key)
        self.recipe.currentIndexChanged.connect(self._recipe_changed)
        self.recipe.hide()
        v.addWidget(self.recipe)
        self.recipe_tiles = QWidget()
        self._tile_grid = QGridLayout(self.recipe_tiles)
        self._tile_grid.setContentsMargins(0, 0, 0, 0)
        self._tile_grid.setSpacing(4)
        self._tile_group = QButtonGroup(self)
        self._tile_group.setExclusive(True)
        self.recipe_tile: dict[str, Any] = {}
        for i in range(self.recipe.count()):
            self._add_recipe_tile(self.recipe.itemData(i))
        v.addWidget(self.recipe_tiles)
        self._add_ai_tile()
        # describing the workflow in words (the AI tile)
        self.ai_box = QFrame()
        self.ai_box.setObjectName("card")
        al = QVBoxLayout(self.ai_box)
        al.setContentsMargins(8, 6, 8, 8)
        prow = QHBoxLayout()
        self.goal = QLineEdit()
        self.goal.setPlaceholderText(tr("例如：统计亮颗粒的粒径分布，忽略边缘的颗粒"))
        self.goal.returnPressed.connect(lambda: self.generate_workflow())
        self.plan_btn = QPushButton(tr("生成"))
        self.plan_btn.setObjectName("primary")
        self.plan_btn.setToolTip(tr("识别这张图，按描述选择方法、设置、预处理和区域，先试运行再填到下面；联网时用 AI，离线时按关键词规则"))
        self.plan_btn.clicked.connect(lambda: self.generate_workflow())
        prow.addWidget(self.goal, 1)
        prow.addWidget(self.plan_btn)
        al.addLayout(prow)
        self.ai_status = muted("")
        self.ai_status.setWordWrap(True)
        self.ai_status_row = QWidget()
        asr = QHBoxLayout(self.ai_status_row)
        asr.setContentsMargins(0, 0, 0, 0)
        asr.addWidget(self.ai_status, 1)
        self.ai_info = InfoButton("")
        asr.addWidget(self.ai_info, 0, Qt.AlignmentFlag.AlignTop)
        self.ai_status_row.hide()
        al.addWidget(self.ai_status_row)
        self.ai_box.hide()
        v.addWidget(self.ai_box)
        self.workflow_label = muted("")
        self.workflow_label.setWordWrap(True)
        wf_row = QHBoxLayout()
        wf_row.addWidget(self.workflow_label, 1)
        self.workflow_info = InfoButton("")
        wf_row.addWidget(self.workflow_info, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(wf_row)
        self.advanced_btn = QPushButton("")
        self.advanced_btn.setCheckable(True)
        self.advanced_btn.setFlat(True)
        self.advanced_btn.setObjectName("disclosure")
        self.advanced_btn.setToolTip(tr("这个方法的全部参数，显示的是默认值，可以直接改。选中一项自动测量时，改动会立即重算它"))
        self.advanced_btn.setChecked(bool(_config().get("sem_params_open", True)))
        self.advanced_btn.toggled.connect(lambda on: (_set_config("sem_params_open", bool(on)), self._mark_params()))
        v.addWidget(self.advanced_btn)
        self.auto_box = QWidget()
        box_v = QVBoxLayout(self.auto_box)
        box_v.setContentsMargins(0, 0, 0, 0)
        self.prep_title = QLabel(tr("预处理"))
        self.prep_title.setStyleSheet("font-weight: 600;")
        box_v.addWidget(with_info(self.prep_title, "分割前依次执行，只作用于这项测量的区域，不改变显示的图和手动测量。"
                                                   "每一步可以勾掉、改设置、点 ✕ 去掉；“＋ 添加预处理步骤…”在末尾加一步。")[0])  # fmt: skip
        self.prep_list = QVBoxLayout()
        self.prep_list.setContentsMargins(0, 0, 0, 0)
        self.prep_list.setSpacing(4)
        box_v.addLayout(self.prep_list)
        self.prep_empty = muted(tr("无：直接在原图上分割"))
        box_v.addWidget(self.prep_empty)
        self.prep_add = QComboBox()
        self.prep_add.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.prep_add.setMinimumContentsLength(8)
        self.prep_add.setToolTip(tr("在分割前加一步图像处理"))
        self.prep_add.activated.connect(self._prep_add_chosen)
        box_v.addWidget(self.prep_add)
        self._prep_rows: list[Any] = []
        self.seg_title = QLabel(tr("分割与测量"))
        self.seg_title.setStyleSheet("font-weight: 600;")
        box_v.addWidget(self.seg_title)
        self.auto_form = QFormLayout()
        self.auto_form.setContentsMargins(0, 0, 0, 0)
        self.auto_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        box_v.addLayout(self.auto_form)
        self.reset_params_btn = QPushButton(tr("恢复默认设置"))
        self.reset_params_btn.clicked.connect(self.reset_params)
        box_v.addWidget(self.reset_params_btn)
        self.auto_box.hide()
        v.addWidget(self.auto_box)

        # 分割模型 (an option of ①, shown for particle methods) ------------------------------------------------------------------------------------
        self.model_step = QWidget()
        ml = QVBoxLayout(self.model_step)
        ml.setContentsMargins(0, 4, 0, 0)
        ml.addWidget(self._step_head("", "分割模型", "经典方法用这个工作流自己的算法；也可以选导入的或在“标注与训练”里训练的颗粒模型。"
                                                   "只有颗粒类的工作流可以用模型。"))  # fmt: skip
        self.seg_model = QComboBox()
        self.seg_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.seg_model.setMinimumContentsLength(8)
        self.seg_model.currentIndexChanged.connect(lambda _i: self._seg_model_chosen())
        ml.addWidget(self.seg_model)
        self.model_step.hide()
        v.addWidget(self.model_step)

        # ② 区域 ----------------------------------------------------------------------------------------
        v.addWidget(self._step_head("②", "区域", "整张图：信息栏以上的全部；框选区域：在图上点两个对角，只分割框里的部分。"))
        rrow = QHBoxLayout()
        self.whole_btn = QPushButton(tr("整张图"))
        self.whole_btn.clicked.connect(lambda: self.set_region(None))
        self.region_btn = QPushButton(tr("框选区域"))
        self.region_btn.setToolTip(tr("在图上点击区域的两个对角"))
        self.region_btn.clicked.connect(lambda: self.set_tool("region"))
        rrow.addWidget(self.whole_btn)
        rrow.addWidget(self.region_btn)
        v.addLayout(rrow)
        self.region_label = muted(tr("区域：整张图（信息栏以上）"))
        v.addWidget(self.region_label)

        # ③ 运行 ----------------------------------------------------------------------------------------
        v.addWidget(self._step_head("③", "运行"))
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(int(self._prefs.get("live_debounce_ms", 120)))
        self._live_timer.timeout.connect(self._live_update)
        arow = QHBoxLayout()
        self.run_btn = QPushButton(tr("运行"))
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(lambda: self.run_analysis())
        self.rerun_btn = QPushButton(tr("用当前设置重算所选"))
        self.rerun_btn.clicked.connect(self._rerun_selected)
        self.live_on = QCheckBox(tr("实时预览"))
        self.live_on.setToolTip(tr("改方法、参数、滚轮调阈值或框选区域后，实时更新图上结果（未加入记录，点“运行”加入）"))
        self.live_on.setChecked(bool(_config().get("sem_live_preview", True)))
        self.live_on.toggled.connect(self._sync_live_toggle)
        self.live_toolbar_act.toggled.connect(self._sync_live_toggle)
        self.sam_refine = QCheckBox(tr("SAM 精修轮廓"))
        self.sam_refine.setToolTip(tr("找出颗粒后，用 Segment Anything 按每个颗粒的中心和外框重画轮廓：在真实电镜图上直径误差约从 9% 降到 3%。"
                                      "需要在 文件 → 模型 导入 SAM；每个颗粒约 20 毫秒"))  # fmt: skip
        self.sam_refine.toggled.connect(self._sam_refine_toggled)
        self.sam_refine.hide()
        arow.addWidget(self.run_btn, 1)
        arow.addWidget(self.rerun_btn)
        arow.addWidget(self.live_on)
        arow.addWidget(self.sam_refine)
        v.addLayout(arow)
        self.preview_info = muted("")
        self.preview_info.setWordWrap(True)
        self.preview_info.hide()
        v.addWidget(self.preview_info)
        # the newest training's outcome, shown with its result: go on fine-tuning or keep the model
        self.train_outcome = QFrame()
        self.train_outcome.setObjectName("card")
        tol = QVBoxLayout(self.train_outcome)
        tol.setContentsMargins(8, 6, 8, 8)
        self.train_outcome_text = QLabel("")
        self.train_outcome_text.setWordWrap(True)
        tol.addWidget(self.train_outcome_text)
        orow = QHBoxLayout()
        self.finetune_btn = QPushButton(tr("继续微调"))
        self.finetune_btn.setToolTip(tr("回到“标注与训练”：再加区域或修正标注，从这个模型继续训练"))
        self.finetune_btn.clicked.connect(lambda: self.set_seg_page("train", mode=self.train_mode))
        self.keep_model_btn = QPushButton(tr("保存模型"))
        self.keep_model_btn.setObjectName("primary")
        self.keep_model_btn.setToolTip(tr("把这个模型设为“我的模型”：以后在 ② 分割模型 里默认选它"))
        self.keep_model_btn.clicked.connect(lambda: self.keep_trained_model())
        orow.addWidget(self.finetune_btn)
        orow.addWidget(self.keep_model_btn)
        tol.addLayout(orow)
        self.train_outcome.hide()
        v.addWidget(self.train_outcome)
        self.auto_summary = QLabel("")
        self.auto_summary.setWordWrap(True)
        self.auto_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.auto_summary)
        self.auto_notes = QLabel("")
        self.auto_notes.setObjectName("notes")
        self.auto_notes.setWordWrap(True)
        self.auto_notes.hide()
        v.addWidget(self.auto_notes)
        self.improve_row = QWidget()
        irow = QHBoxLayout(self.improve_row)
        irow.setContentsMargins(0, 0, 0, 0)
        irow.addWidget(muted(tr("结果不满意？")))
        self.finetune_result_btn = QPushButton(tr("微调这个结果 ›"))
        self.finetune_result_btn.setToolTip(tr("保留自动分割的结果：框选至少 3 个区域，删掉错的、补上漏的，没动的颗粒也一起用来训练"))
        self.finetune_result_btn.clicked.connect(lambda: self.start_finetune())
        self.improve_btn = QPushButton(tr("从零标注 ›"))
        self.improve_btn.setToolTip(tr("打开“标注与训练”：隐藏现在的分割结果，框选至少 3 个区域，用 SAM 或画笔标出颗粒，再训练"))
        self.improve_btn.clicked.connect(lambda: self.set_seg_page("train"))
        irow.addWidget(self.finetune_result_btn)
        irow.addWidget(self.improve_btn)
        irow.addStretch(1)
        self.improve_row.hide()
        v.addWidget(self.improve_row)
        # details: every measurement of this image, its table and distribution, and what to do with them
        self.details_section = Section("seg_details", "详细结果")
        self.auto_list = QListWidget()
        self.auto_list.setMaximumHeight(110)
        self.auto_list.currentRowChanged.connect(lambda _r: self._show_auto_detail())
        self.details_section.addWidget(self.auto_list)
        drow = QHBoxLayout()
        self.auto_delete = QPushButton(tr("删除所选"))
        self.auto_delete.clicked.connect(self._delete_analysis)
        self.auto_clear_all = QPushButton(tr("清空分割"))
        self.auto_clear_all.setToolTip(tr("一键清除本图全部分割结果与预览（可撤销）（Ctrl+Shift+S）"))
        self.auto_clear_all.clicked.connect(self.clear_analyses)
        self.method_save_btn = QPushButton(tr("存为方案…"))
        self.method_save_btn.setToolTip(tr("把所选自动测量（连同本图的图像处理）存为方案，以后可以一键用在别的图上"))
        self.method_save_btn.clicked.connect(self._save_method_dialog)
        drow.addWidget(self.auto_delete)
        drow.addWidget(self.auto_clear_all)
        drow.addWidget(self.method_save_btn)
        self.details_section.addLayout(drow)
        self.auto_show = QCheckBox(tr("在图上显示"))
        self.auto_show.setChecked(True)
        self.auto_show.toggled.connect(self.view.set_show_auto)
        self.auto_show.hide()  # ◉ 标注 → 分割结果 shows and hides the segmentation outlines
        self.details_section.addWidget(self.auto_show)
        self.auto_summary_full = QLabel("")
        self.auto_summary_full.setWordWrap(True)
        self.auto_summary_full.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details_section.addWidget(self.auto_summary_full)
        self.auto_table = QTableWidget(0, 0)
        self.auto_table.verticalHeader().setVisible(False)
        self.auto_table.verticalHeader().setDefaultSectionSize(20)
        self.auto_table.setMinimumHeight(180)
        self.auto_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.auto_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.auto_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.auto_table.itemSelectionChanged.connect(self._object_picked)
        self.view.object_clicked.connect(self._pick_object_at)
        self.details_section.addWidget(self.auto_table)
        _hide_when_empty(self.auto_table)
        from vexel.ui.sem_charts import DistributionChart

        self.auto_chart = DistributionChart()
        self.auto_chart.hide()
        self.details_section.addWidget(self.auto_chart)
        brow = QHBoxLayout()
        self.pool_btn = QPushButton(tr("多张图合并统计…"))
        self.pool_btn.setToolTip(tr("用所选自动测量的方法和设置（及本图的图像处理）测量其他图片，把所有对象合在一起统计；每张图用自己的标定"))
        self.pool_btn.clicked.connect(self._pool_dialog)
        self.batch_btn = QPushButton(tr("批量测量…"))
        self.batch_btn.setToolTip(tr("用所选方案测量一批图片：每张用自己的标定；只把需要看的（出错、未确认标定、有提示、与其余相差很大）排在前面"))
        self.batch_btn.clicked.connect(self._batch_dialog)
        brow.addWidget(self.pool_btn)
        brow.addWidget(self.batch_btn)
        self.details_section.addLayout(brow)
        self.method_auto = QCheckBox(tr("打开图片时自动套用这个方案"))
        self.method_auto.toggled.connect(self._method_auto_toggled)
        self.method_auto.hide()  # opening never runs anything (2026-12-07); kept for scripts
        self.details_section.addWidget(self.method_auto)
        self.results_seg_box.addWidget(self.details_section)  # on the ④ 结果 page
        self.details_section.hide()
        # expert mode: correct the result itself (by example, or particle by particle)
        self.fix_section = Section("fix", "修正与纠错", info="点选纠错：在图上点几个应该测到（左键）和不该测到（右键）的对象，Vexel 换设置重测，给出几个候选。\n"
                                   "修正颗粒：直接加、画、删、合并、切开、擦除颗粒；修正记在这项测量里，可撤销。")  # fmt: skip
        xrow = QHBoxLayout()
        self.example_btn = QPushButton(tr("点选纠错"))
        self.example_btn.setCheckable(True)
        self.example_btn.setToolTip(tr("在图上点例子：左键点应该测到的对象，右键（或 Shift+左键）点不该测到的；Vexel 据此换设置重测，给出几个候选"))
        self.example_btn.toggled.connect(lambda on: self.set_tool("example" if on else "pan"))
        self.tune_btn = QPushButton(tr("按例子调整"))
        self.tune_btn.setObjectName("primary")
        self.tune_btn.clicked.connect(lambda: self.tune_examples())
        self.clear_examples_btn = QPushButton(tr("清除例子"))
        self.clear_examples_btn.clicked.connect(self.clear_examples)
        xrow.addWidget(self.example_btn)
        xrow.addWidget(self.tune_btn)
        xrow.addWidget(self.clear_examples_btn)
        self.fix_section.addLayout(xrow)
        self.example_info = muted("")
        self.fix_section.addWidget(self.example_info)
        self.fix_box = QWidget()
        fl = QVBoxLayout(self.fix_box)
        fl.setContentsMargins(0, 4, 0, 4)
        fl.addWidget(QLabel(tr("<b>修正颗粒</b>")))
        grid = QGridLayout()
        self.fix_buttons: dict[str, QPushButton] = {}
        for i, (tool, label) in enumerate(FIX_TOOLS):
            b = QPushButton(tr(label))
            b.setCheckable(True)
            b.setToolTip(TOOL_HINTS[tool])
            b.toggled.connect(lambda on, t=tool: self._fix_toggled(t, on))
            grid.addWidget(b, i // 2, i % 2)
            self.fix_buttons[tool] = b
        fl.addLayout(grid)
        self.fix_info = muted("")
        self.fix_info.setWordWrap(True)
        self.fix_checked = QCheckBox(tr("已逐个核对"))
        self.fix_checked.setToolTip(tr("每个颗粒都看过、都对了：这次测量可以导出为训练数据（文件 → 导出训练包）"))
        self.fix_checked.toggled.connect(self._fix_checked)
        fl.addWidget(self.fix_info)
        fl.addWidget(self.fix_checked)
        self.fix_section.addWidget(self.fix_box)
        self.fix_box.hide()
        self.results_seg_box.addWidget(self.fix_section)  # on the ④ 结果 page
        self.fix_section.hide()
        sp.addWidget(self.seg_preset)
        outer.addWidget(self.seg_page)
        self.seg_preset_btn.setChecked(True)

        # == the 标注与训练 sub-page =====================================================================
        self.train_page = QWidget()
        tp = QVBoxLayout(self.train_page)
        tp.setContentsMargins(0, 0, 0, 0)
        tp.setSpacing(6)
        self._build_train_section(tp)
        self.train_page.hide()
        outer.addWidget(self.train_page)
        self._examples: dict[str, list[list[float]]] = {"yes": [], "no": []}
        self._fill_methods()
        self._show_recipe()

    def _build_3d(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("倾转三维（2.5D 高度图）")), "同一位置在不同样品台倾角下拍的图：本图为参考图（高度图画在它上面），再添加其他倾角的图。")[0])
        self.tilt_table = QTableWidget(0, 2)
        self.tilt_table.setHorizontalHeaderLabels([tr("图像"), tr("倾角 (°)")])
        self.tilt_table.verticalHeader().setVisible(False)
        self.tilt_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tilt_table.setMaximumHeight(130)
        v.addWidget(self.tilt_table)
        row = QHBoxLayout()
        self.tilt_add_btn = QPushButton(tr("添加倾转图…"))
        self.tilt_add_btn.clicked.connect(self._choose_tilt_views)
        self.tilt_remove_btn = QPushButton(tr("移除所选"))
        self.tilt_remove_btn.clicked.connect(self._remove_tilt_view)
        row.addWidget(self.tilt_add_btn)
        row.addWidget(self.tilt_remove_btn)
        v.addLayout(row)
        form = QFormLayout()
        self.tilt_axis = QDoubleSpinBox()
        self.tilt_axis.setRange(-180, 180)
        self.tilt_axis.setDecimals(1)
        self.tilt_axis.setSuffix("°")
        self.tilt_axis.setToolTip(tr("倾转轴在图像中的方向（与水平方向的夹角）：通常为 0°（水平）；扫描旋转过时按实际方向填写"))
        form.addRow(tr("倾转轴方向"), self.tilt_axis)
        self.tilt_level = QComboBox()
        for k, label in ((1, tr("扣除平面")), (2, tr("扣除二次曲面")), (0, tr("不校平"))):
            self.tilt_level.addItem(label, k)
        form.addRow(tr("校平"), self.tilt_level)
        self.tilt_smooth = QDoubleSpinBox()
        self.tilt_smooth.setRange(0, 10)
        self.tilt_smooth.setValue(1.5)
        self.tilt_smooth.setSuffix(tr(" 像素"))
        self.tilt_smooth.setToolTip(tr("对高度做高斯平滑：降低噪声，细节变模糊"))
        form.addRow(tr("平滑"), self.tilt_smooth)
        self.tilt_conf = QDoubleSpinBox()
        self.tilt_conf.setRange(0, 1)
        self.tilt_conf.setSingleStep(0.05)
        self.tilt_conf.setValue(0.3)
        self.tilt_conf.setToolTip(tr("匹配置信度低于此值的像素标为不可靠（缺少纹理的平坦区域），不参与粗糙度和台阶高度"))
        form.addRow(tr("最低置信度"), self.tilt_conf)
        self.tilt_cutoff = QDoubleSpinBox()
        self.tilt_cutoff.setRange(0, 1e7)
        self.tilt_cutoff.setDecimals(1)
        self.tilt_cutoff.setSpecialValueText(tr("自动（剖面长度的 1/5）"))
        self.tilt_cutoff.setToolTip(tr("剖面粗糙度（ISO 21920）的截止波长 λc：比它长的起伏算作波纹度，从粗糙度中扣除"))
        self.tilt_cutoff.valueChanged.connect(self._tilt_cutoff_edited)
        form.addRow(tr("剖面 λc"), self.tilt_cutoff)
        v.addLayout(form)
        self.tilt_run_btn = QPushButton(tr("重建高度图"))
        self.tilt_run_btn.setObjectName("primary")
        self.tilt_run_btn.clicked.connect(lambda: self.run_tilt3d())
        v.addWidget(self.tilt_run_btn)
        srow = QHBoxLayout()
        srow.addWidget(QLabel(tr("显示")))
        self.tilt_show = QComboBox()
        for k, label in (("image", tr("原图")), ("height", tr("高度图（彩色）")), ("confidence", tr("置信度")), ("surface", tr("三维（拖动转动）")),
                         ("stereo_height", tr("红青立体（高度图）")), ("stereo_tilt", tr("红青立体（倾转图）"))):  # fmt: skip
            self.tilt_show.addItem(label, k)
        self.tilt_show.setToolTip(tr("三维和红青立体画在图像区：拖动转动，滚轮调高度放大。红青立体要戴红青眼镜（红色镜片在左眼）；"
                                     "倾转图立体直接用两张倾转图，不经过重建"))  # fmt: skip
        self.tilt_show.currentIndexChanged.connect(lambda _i: self._show_tilt_picture())
        srow.addWidget(self.tilt_show, 1)
        v.addLayout(srow)
        self.tilt3d_row = QWidget()  # what the 3D and stereo pictures are made of
        trow = QHBoxLayout(self.tilt3d_row)
        trow.setContentsMargins(0, 0, 0, 0)
        trow.addWidget(QLabel(tr("表面")))
        self.tilt_texture = QComboBox()
        self.tilt_texture.addItem(tr("原图贴在表面上"), "image")
        self.tilt_texture.addItem(tr("按高度着色"), "height")
        self.tilt_texture.currentIndexChanged.connect(lambda _i: self._show_tilt_picture())
        trow.addWidget(self.tilt_texture, 1)
        self.tilt_swap = QCheckBox(tr("左右互换"))
        self.tilt_swap.setToolTip(tr("红青立体看起来凹凸反了，或者要交叉眼看并排图时，交换左右两眼的图"))
        self.tilt_swap.toggled.connect(lambda on: self.surface_view.set_swap(on))
        trow.addWidget(self.tilt_swap)
        self.tilt3d_row.hide()
        v.addWidget(self.tilt3d_row)
        mrow = QHBoxLayout()
        self.hprofile_btn = QPushButton(tr("画高度剖面"))
        self.hprofile_btn.clicked.connect(lambda: self.set_tool("hprofile"))
        self.step_btn = QPushButton(tr("测台阶高度"))
        self.step_btn.setToolTip(tr("先框选下平面，再框选上平面；按 ISO 5436-1 用两个平行平面拟合，不受整体倾斜影响"))
        self.step_btn.clicked.connect(lambda: self._start_step())
        mrow.addWidget(self.hprofile_btn)
        mrow.addWidget(self.step_btn)
        v.addLayout(mrow)
        self.tilt_info = QLabel("")
        self.tilt_info.setWordWrap(True)
        self.tilt_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.tilt_info)
        self.tilt_notes = QLabel("")
        self.tilt_notes.setObjectName("notes")
        self.tilt_notes.setWordWrap(True)
        self.tilt_notes.hide()
        v.addWidget(self.tilt_notes)
        self.height_plot = ProfilePlot()
        self.height_plot.hide()
        v.addWidget(self.height_plot)
        erow = QHBoxLayout()
        self.tilt_export_btn = QPushButton(tr("导出…"))
        self.tilt_export_btn.setToolTip(tr("高度图 TIFF（高度、置信度、不确定度）、STL / OBJ / GLB 三维模型、彩色高度图、三维视图、红青立体、并排立体 PNG、摆动立体 GIF、剖面 CSV"))
        self.tilt_export_btn.clicked.connect(self._export_tilt)
        self.tilt_clear_btn = QPushButton(tr("清除三维"))
        self.tilt_clear_btn.clicked.connect(self._clear_tilt)
        erow.addWidget(self.tilt_export_btn)
        erow.addWidget(self.tilt_clear_btn)
        v.addLayout(erow)

