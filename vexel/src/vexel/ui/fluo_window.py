"""The fluorescence cells window: multichannel images, workflows, results per cell.

Modular coordinator shell: channel layers/display, Z/T/Scene navigation, unified outline/mask
editing, and workflows/export live in focused mixins under ``vexel.ui.fluo``, sharing
``AuditQcMixin``, ``CommandStack``, ``HistogramLutWidget``, and ``interop_actions`` with SEM
and Droplet windows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtGui import QAction
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo.io import SUFFIXES, FluoImage, read
from vexel.packs.fluo.prep import channel_qc
from vexel.ui.fluo.session import session_properties
from vexel.ui.fluo.charts import FluoChartsMixin
from vexel.ui.fluo.compare_panel import FluoCompareMixin
from vexel.ui.fluo.prep_panel import FluoPrepMixin
from vexel.ui.fluo.tools import FluoRegionMixin, FluoToolsMixin
from vexel.ui.fluo.steps import FluoStepsMixin
from vexel.ui.fluo.suggest_panel import FluoSuggestMixin
from vexel.ui.fluo.timelapse_panel import FluoTimeLapseMixin
from vexel.ui.shell.window import REDO_KEYS, ShellMixin
from vexel.ui.fluo import (
    MAX_TABLE_ROWS,
    METHODS,
    ROLES,
    CellSamDialog,
    FluoChannelMixin,
    FluoEditMixin,
    FluoWorkflowMixin,
    FluoZStackMixin,
    _config,
    _set_config,
    column_label,
)
from vexel.ui.fluo_canvas import FluoView, auto_range, composite
from vexel.ui.info import InfoButton
from vexel.ui.fluo.cell_pick import FluoCellPickMixin
from vexel.ui.fluo.calibration import FluoCalibrationMixin
from vexel.ui.fluo.opening import FluoOpenMixin
from vexel.ui.shared.audit_mixin import AuditQcMixin
from vexel.ui.task_bar import TaskBar
from vexel.ui.theme import colors, set_tone
from vexel.ui.widgets import add_choice, heading, muted


@session_properties
class FluoWindow(
    FluoOpenMixin,  # a big file's digest on a thread; audit entries wait for it
    FluoCalibrationMixin,  # 像素 / z 间距 typed for a file without them
    AuditQcMixin,
    FluoCellPickMixin,  # a cell on the picture and its row in the table, picked together
    FluoTimeLapseMixin,
    FluoPrepMixin,
    FluoChannelMixin,
    FluoZStackMixin,
    FluoToolsMixin,
    FluoEditMixin,
    FluoRegionMixin,
    FluoWorkflowMixin,
    FluoCompareMixin,  # 比较方法: every usable method ranked by agreement
    FluoSuggestMixin,
    FluoChartsMixin,
    FluoStepsMixin,
    ShellMixin,
    QMainWindow,
):
    SHELL_MODULE = "fluo"  # 示例数据

    def _audit_identity(self) -> tuple[str, str, str] | None:
        if self.img is None:
            return None
        from vexel.engine.provenance import content_sha256

        sha = content_sha256(self.path, None if self.path else self.img.channels)
        target = Path(self.path).name if self.path else "fluo_image"
        return ("fluo", str(sha)[:16], target)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(tr("Vexel · 荧光细胞"))
        self.resize(1400, 900)
        from vexel.ui.fluo.session import FluoSession

        self.session = FluoSession()  # img, path, settings, result ... (the window's names read and write it)
        self.channel_rows: list[dict[str, Any]] = []
        self._build_menus()
        self._build()
        self._apply_advanced()
        self.statusBar().showMessage(tr("打开一张多通道荧光图像（OME-TIFF、TIFF、CZI、ND2、LIF）"))
        self._shell_keys("run_button")  # Ctrl+Enter 运行, Alt+S 跳过此步, Alt+← / → (as in every module)
        self._shell_pointer(self.view)
        self._shell_annotate_button(self.outline_act)
        self._shell_overlay_control(self.view, self.outline_act, self.view.set_overlay_opacity)  # 叠加层 on the image
    def _build_menus(self) -> None:
        """The menus and toolbar every module has (``vexel.ui.shell.window``), with the
        fluorescence items in their places."""
        self.toolbar = self._shell_toolbar(self._open_dialog)  # 打开 first; the tools: _build_tools
        mb = self.menuBar()
        fm = mb.addMenu(tr("文件"))
        fm.addAction(self.open_act)
        self._shell_recent_menu(fm)
        self.load_act = fm.addAction(tr("载入记录…"), self._load_record_file)  # the same name in every module (UI7)
        self.load_act.setToolTip(tr("导出表格时旁边存的记录（.summary.json）：打开它的图，按记录重新计算"))
        fm.addSeparator()
        # the three exports: ⑤ 报告's buttons; the menu has one 导出… (the format by the file type), as in every module
        self.export_act = QAction(tr("导出每个细胞的结果（CSV）…"), self)
        self.export_act.triggered.connect(self._export_dialog)
        self.export_act.setEnabled(False)
        self.export_html_act = QAction(tr("导出 HTML 报告…"), self)
        self.export_html_act.triggered.connect(self._export_html_dialog)
        self.export_html_act.setEnabled(False)
        self.export_view_act = QAction(tr("导出当前显示的图（PNG）…"), self)
        self.export_view_act.setToolTip(tr("按图像原始像素保存现在显示的图：通道、轮廓、并排的每一格和它的名字"))
        self.export_view_act.triggered.connect(self._export_view_dialog)
        from vexel.ui.shared.interop_actions import add_interop_menu_actions

        self.interop_actions = add_interop_menu_actions(
            fm,
            self,
            get_labels=lambda: None if self.result is None else (self.result.segmentation.cells if self.result.segmentation.cells is not None else self.result.segmentation.nuclei),
            get_image=lambda: None if self.img is None else self.img.channels,
            get_default_stem=lambda: str(Path(self.path).with_suffix("")) if self.path else "fluo_cells",
            classification_name="Cell",
            on_exported=lambda p, fmt: (self._audit("export_interop", after={"format": fmt, "path": str(p)}), self.statusBar().showMessage(tr(f"已导出标注：{p.name}"))),
        )
        fm.addSeparator()
        self.export_any_act = fm.addAction(tr("导出…"), self._export_any)
        self.export_any_act.setEnabled(False)
        self.export_act.changed.connect(lambda: self.export_any_act.setEnabled(self.export_act.isEnabled()))
        self.batch_act = fm.addAction(tr("批量分析…"), self.open_batch)
        self.models_act = fm.addAction(tr("模型…"), lambda: self.cellsam_dialog())
        self.models_act.setToolTip(tr("CellSAM 的访问令牌与许可（③ 分析 → 模型 → 管理… 也是这里）"))
        fm.addSeparator()
        fm.addAction(tr("关闭窗口")).triggered.connect(self.close)
        em = mb.addMenu(tr("编辑"))
        self.undo_act = em.addAction(tr("撤销"))
        self.undo_act.setShortcut("Ctrl+Z")
        self.undo_act.triggered.connect(self.undo_any)
        self.redo_act = em.addAction(tr("重做"))
        self.redo_act.setShortcuts(list(REDO_KEYS))
        self.redo_act.triggered.connect(self.redo_any)
        em.addSeparator()
        self.prefs_act = em.addAction(tr("偏好设置与快捷键…"))
        self.prefs_act.triggered.connect(self.open_preferences)
        vm = self.view_menu = mb.addMenu(tr("视图"))
        self.advanced_act = vm.addAction(tr("专家模式"))
        self.advanced_act.setCheckable(True)
        self.advanced_act.setChecked(bool(_config().get("fluo_advanced", False)))
        self.advanced_act.setToolTip(tr("显示分割与测量的全部参数，可以逐项修改；关掉时用按图像自动调整的工作流程"))
        self.advanced_act.toggled.connect(lambda on: (_set_config("fluo_advanced", bool(on)), self._apply_advanced()))
        self.adapt_act = vm.addAction(tr("按图像自动调整工作流参数"))
        self.adapt_act.setCheckable(True)
        self.adapt_act.setChecked(bool(_config().get("fluo_auto_adapt", True)))
        self.adapt_act.toggled.connect(lambda on: (_set_config("fluo_auto_adapt", bool(on)), self._refresh_workflow()))
        vm.addSeparator()
        self.outline_act = QAction(tr("显示轮廓"), self)  # driven by the eyes in the 图层 panel
        self.outline_act.setCheckable(True)
        self.outline_act.setChecked(True)
        self.outline_act.toggled.connect(lambda on: self.view.set_layers(outlines=on))
        self.spots_act = QAction(tr("显示斑点"), self)
        self.spots_act.setCheckable(True)
        self.spots_act.setChecked(True)
        self.spots_act.toggled.connect(lambda on: self.view.set_layers(spots=on))
        self._layers_anchor = vm.addSeparator()
        self.side_by_side_act = vm.addAction(tr("通道并排显示"))
        self.side_by_side_act.setCheckable(True)
        self.side_by_side_act.setShortcut("Ctrl+T")
        self.side_by_side_act.setToolTip(tr("每个显示的通道单独一格（用它的颜色），最后一格是合并图；轮廓画在每一格上"))
        self.side_by_side_act.toggled.connect(lambda _on: (self._refresh_display(), self.view.fit()))
        self._shell_page_actions(vm)  # 图像 (Ctrl+1) · 图表 (Ctrl+2), as in every module (UI8)
        self.fit_act = vm.addAction(tr("适应窗口"))
        self.fit_act.setShortcut("Ctrl+0")
        self.fit_act.triggered.connect(lambda: self.view.fit())
        from vexel.ui.view_extras import add_scale_bar_action

        self.scale_bar_act = add_scale_bar_action(vm, self, lambda: [self.view])
        vm.addSeparator()
        self.qc_audit_act = vm.addAction(tr("质控与审计（SPC / MSA / Audit）…"))
        self.qc_audit_act.triggered.connect(lambda: self.open_qc_audit(show=True))
        self._shell_help_menu()

    def _build_tools(self) -> None:
        """The toolbar after 打开: 选择 · 点选轮廓 · 长度 · 改轮廓 | 撤销 重做 | 适应窗口 · 标注 (H) · 通道并排."""
        from vexel.ui.icons import icon

        bar = self.toolbar
        bar.addSeparator()
        self._build_tool_group(bar)  # 选择 · 点选轮廓 · 长度 · 改轮廓 (ui/fluo/tools.py)
        bar.addSeparator()
        self.undo_act.setIcon(icon("undo"))
        bar.addAction(self.undo_act)
        self.redo_act.setIcon(icon("redo"))
        bar.addAction(self.redo_act)
        bar.addSeparator()
        self.fit_act.setIcon(icon("fit"))
        bar.addAction(self.fit_act)
        self.outline_act.setShortcut("H")  # 标注: as in every module
        self.outline_act.setIconText(tr("标注"))
        self.outline_act.setIcon(icon("outline"))  # the same icon as 标注 in every module
        self.outline_act.setToolTip(tr("显示或隐藏细胞与核轮廓（H）；逐层在图层面板"))
        bar.addAction(self.outline_act)
        from vexel.ui.shared.compare import compare_action

        self.split_act = compare_action(self, self.toggle_compare_split)  # 卷帘, the same switch as SEM's
        self.split_act.setShortcut("Shift+B")
        bar.addAction(self.split_act)
        self.view_menu.insertAction(self.side_by_side_act, self.split_act)
        bar.addAction(self.side_by_side_act)
        self.side_by_side_act.setIconText(tr("并排"))
        self.side_by_side_act.setIcon(icon("tiles"))

    def _snapshot_state(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "settings": self.settings.to_dict() if self.settings is not None else None,
            "ranges": [list(r) for r in self.ranges],
            "workflow": self.workflow,
        }
        if self.result is not None:
            snap["result"] = self.result  # replaced, never changed in place, by analysis and remeasure
            seg = self.result.segmentation
            snap["used"] = seg.used  # "+ edited" or not
            snap["cell_labels"] = None if seg.cells is None else seg.cells.copy()
            snap["nuclear_labels"] = None if seg.nuclei is None else seg.nuclei.copy()
        return self._snapshot_tracks(snap)  # with tracks: theirs instead of the frame's result (timelapse_panel)
    def push_undo(self, label: str = "") -> None:
        self._cmd_stack.push(self._snapshot_state(), label=label)
    def undo(self) -> bool:
        prev = self._cmd_stack.undo(self._snapshot_state())
        if prev is None:
            return False
        self._restore_state(prev)
        return True
    def undo_any(self) -> bool:
        """撤销 (Ctrl+Z): while outlines are being edited, the last unapplied change; otherwise the
        last applied change to the result (outline edits, mask edits)."""
        done = self.undo_edit() if self._edit is not None else self.undo()
        if not done:
            self.statusBar().showMessage(tr("没有可撤销的操作"))
        return done
    def redo_any(self) -> bool:
        done = self.redo_edit() if self._edit is not None else self.redo()
        if not done:
            self.statusBar().showMessage(tr("没有可重做的操作"))
        return done
    def redo(self) -> bool:
        nxt = self._cmd_stack.redo(self._snapshot_state())
        if nxt is None:
            return False
        self._restore_state(nxt)
        return True
    def _restore_state(self, state: dict[str, Any]) -> None:
        if state.get("settings") is not None:
            self.settings = an.Settings.from_dict(state["settings"])
        if state.get("ranges"):
            self.ranges = [(float(r[0]), float(r[1])) for r in state["ranges"]]
            for i, (lo_v, hi_v) in enumerate(self.ranges):
                if i < len(self.channel_rows):
                    row = self.channel_rows[i]
                    for sp, val in ((row["lo"], lo_v), (row["hi"], hi_v)):
                        sp.blockSignals(True)
                        sp.setValue(val)
                        sp.blockSignals(False)
                    if row.get("hist") is not None:
                        row["hist"].set_window(lo_v, hi_v, row["gamma"].value() / 100.0, emit=False)
        if state.get("result") is not None and state["result"] is not self.result:
            self.result = state["result"]
            self._show_summary(self.result)
            self._show_cells(self.result)
        if self.result is not None and ("cell_labels" in state or "nuclear_labels" in state):
            if "cell_labels" in state and state["cell_labels"] is not None:
                self.result.segmentation.cells = state["cell_labels"].copy()
            if "nuclear_labels" in state and state["nuclear_labels"] is not None:
                self.result.segmentation.nuclei = state["nuclear_labels"].copy()
            self._after_mask_edit_refresh(mark=False)
            if state.get("used"):
                self.result.segmentation.used = state["used"]
        if self.img is not None:
            self._refresh_display()
        self._restore_tracks(state)
    def _build(self) -> None:
        split = QWidget()  # the picture, then the step panel at its fixed width (as in every module)
        split_lay = QHBoxLayout(split)
        split_lay.setContentsMargins(0, 0, 0, 0)
        split_lay.setSpacing(0)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        self.view = FluoView()
        self.view.hovered.connect(self._hover)
        self.view.pointer_left.connect(lambda: self.show_pointer(None, clear=True))
        self.view.clicked.connect(self._picture_clicked)
        from qtpy.QtWidgets import QStackedWidget

        from vexel.ui.volume_view import VolumeView

        self.image_stack = QStackedWidget()  # the 2D picture, or the z-stack turned in 3D
        self.image_stack.addWidget(self.view)
        self.volume_view = VolumeView()
        self.image_stack.addWidget(self.volume_view)
        ll.addWidget(self._shell_image_area(self._build_cell_chart(self._with_profile(self.image_stack)), tr("多通道荧光图像：OME-TIFF、TIFF、CZI、ND2、LIF")), 1)
        ll.addWidget(self._build_z_bar())
        ll.addWidget(self._build_ts_bar())
        self.task_bar = TaskBar(compact=True)  # in the panel, under the open step (see self.steps)
        self.task_bar.changed.connect(self._update_step_locks)
        split_lay.addWidget(left, 1)

        from vexel.ui.info import with_info

        # the five steps every module has (UI1): ① 导入 (a link: open) ② 预处理 ③ 分析 ④ 结果 ⑤ 报告;
        # only the current step is open, its page under its row; 上一步 / 跳过此步 / 下一步 below
        side, pages = self._build_steps()  # ② … ⑤: a page each, filled below
        pl = pages["prep"]
        pl.addWidget(with_info(heading(tr("预处理")), "每个通道是左侧图层面板里的一层，用自己的颜色叠加显示；眼睛决定是否显示。选中一个通道，可以改颜色、"
                                                    "“用途”（哪个是细胞核染色 DAPI、Hoechst，哪个是胞质或细胞膜，用来找细胞边界，其余是要测量的标记）、"
                                                    "显示范围和伽马。显示范围和伽马只影响显示，不影响测量。相机位深用来判断饱和；串扰校正从测量里扣除漏进别的通道的光。")[0])  # fmt: skip
        self.image_label = muted("")
        self.image_label.setWordWrap(True)
        pl.addWidget(self.image_label)
        pl.addWidget(self._build_calibration_row())
        self.analyse_row = QWidget()  # a z-stack: what the analysis measures
        arow = QHBoxLayout(self.analyse_row)
        arow.setContentsMargins(0, 0, 0, 0)
        arow.addWidget(QLabel(tr("分析用")))
        self.analyse_combo = QComboBox()
        for key, label in (("max", tr("最大强度投影")), ("mean", tr("平均投影")), ("plane", tr("当前层")),
                           ("3d", tr("三维"))):  # fmt: skip
            self.analyse_combo.addItem(label, key)
        self.analyse_combo.setToolTip(tr("z-stack 测什么：所有层的最大值、平均值、运行时 Z 滑块所在的那一层（二维），"
                                         "或整个 z-stack（三维：每个细胞的体积、跨层数、球度和各通道强度；经典方法在三维里分割，"
                                         "分割模型逐层运行再跨层连接）。三维暂不支持斑点计数和共定位"))  # fmt: skip
        self.analyse_combo.currentIndexChanged.connect(lambda _i: self._analysis_choice_changed())
        arow.addWidget(self.analyse_combo, 1)
        self.analyse_row.hide()
        self.bit_row = QWidget()  # integer images: the camera's bit depth, for saturation
        brow = QHBoxLayout(self.bit_row)
        brow.setContentsMargins(0, 0, 0, 0)
        brow.addWidget(QLabel(tr("相机位深")))
        self.bit_combo = QComboBox()
        self.bit_combo.setToolTip(tr("用来判断饱和：相机在 2^位深 − 1 处饱和。12 位或 14 位相机常存成 16 位文件，"
                                     "文件没有记录时请在这里选，否则饱和的像素不会被标出"))  # fmt: skip
        self.bit_combo.currentIndexChanged.connect(lambda _i: self._bit_depth_changed())
        brow.addWidget(self.bit_combo, 1)
        self.bit_row.hide()
        pl.addWidget(self.bit_row)
        self.bit_hint = QLabel()
        self.bit_hint.setWordWrap(True)
        set_tone(self.bit_hint, "warn")
        self.bit_hint.hide()
        pl.addWidget(self.bit_hint)
        self.mixing_row = QWidget()  # bleed-through between channels, from single-stain controls (P10)
        mrow_ = QHBoxLayout(self.mixing_row)
        mrow_.setContentsMargins(0, 0, 0, 0)
        mrow_.addWidget(QLabel(tr("串扰校正")))
        self.mixing_status = muted(tr("未校正"))
        mrow_.addWidget(self.mixing_status, 1)
        self.mixing_btn = QPushButton(tr("用单染对照计算…"))
        self.mixing_btn.setToolTip(tr("一种染料的光会漏进别的通道（光谱串扰）。选每种染料单独染色的对照图，自动算出漏进的比例，测量前扣除"))
        self.mixing_btn.clicked.connect(lambda: self.open_mixing_dialog())
        mrow_.addWidget(self.mixing_btn)
        self.mixing_row.hide()
        pl.addWidget(self.mixing_row)
        self._build_prep_options(pl)  # flat field, registration, denoising, deconvolution (ui/fluo/prep_panel.py)
        self._build_layer_dock()

        # workflows
        pl = self._build_analysis_pages(pages["analysis"])
        pl.setSpacing(8)
        pl.addWidget(self.analyse_row)  # a z-stack: what the analysis measures
        from vexel.ui.recipe_icons import recipe_icon
        from vexel.ui.shell.pages import DescribeBox, ExportStep, ModelRow, RecipeTiles, RunRow

        pl.addWidget(with_info(heading(tr("工作流程")), "点一个图标选择工作流程，或点“用文字描述”，用一句话说明要测什么。"
                                                         "选定后下面一行是它用到的通道；参数在 视图 → 专家模式 里。")[0])  # fmt: skip
        self.workflow_tiles = RecipeTiles(columns=4)
        for key, w in an.WORKFLOWS.items():
            self.workflow_tiles.add(key, tr(w.name), recipe_icon(f"fluo_{key}"), f"<b>{tr(w.name)}</b><br>{tr(w.description)}")
        self.workflow_buttons = self.workflow_tiles.tiles
        self.workflow_tiles.chosen.connect(lambda key: self.choose_workflow(key))
        self.workflow_tiles.add_describe(tr("按通道给出最多 3 个建议，或用一句话描述要测什么（离线规则，不运行）"))
        pl.addWidget(self.workflow_tiles)
        self.describe_box = DescribeBox(tr("例如：数每个细胞核里的 FISH 斑点"), tr("按描述选出工作流程和通道，填到下面，还没有运行"))
        self.workflow_tiles.describe_toggled.connect(self._describe_toggled)
        self.describe_box.generate.connect(lambda text: self.describe_workflow(text))
        pl.addWidget(self.describe_box)
        self._add_suggest_card(pl)  # suggestions from the channels (suggest_panel)
        row = QHBoxLayout()
        self.workflow_label = QLabel(tr("先选择一个工作流程"))
        self.workflow_label.setWordWrap(True)
        row.addWidget(self.workflow_label, 1)
        self.workflow_info = InfoButton("")
        row.addWidget(self.workflow_info)
        pl.addLayout(row)
        self.choice_box = QWidget()
        cf = QFormLayout(self.choice_box)
        cf.setContentsMargins(0, 0, 0, 0)
        self.coloc_a, self.coloc_b = QComboBox(), QComboBox()
        cr = QHBoxLayout()
        cr.setContentsMargins(0, 0, 0, 0)
        cr.addWidget(self.coloc_a)
        cr.addWidget(QLabel("×"))
        cr.addWidget(self.coloc_b)
        self.coloc_row = QWidget()
        self.coloc_row.setLayout(cr)
        cf.addRow(tr("共定位通道"), self.coloc_row)
        self.spot_combo = QComboBox()
        cf.addRow(tr("斑点通道"), self.spot_combo)
        self.live_combo, self.dead_combo = QComboBox(), QComboBox()
        self.live_combo.setToolTip(tr("活细胞染料：Calcein-AM、FDA 等，活细胞的酯酶把它变成荧光"))
        self.dead_combo.setToolTip(tr("死细胞染料：PI、EthD-1、7-AAD、SYTOX 等，只进入膜破损的细胞、染细胞核"))
        vr = QHBoxLayout()
        vr.setContentsMargins(0, 0, 0, 0)
        vr.addWidget(QLabel(tr("活")))
        vr.addWidget(self.live_combo, 1)
        vr.addWidget(QLabel(tr("死")))
        vr.addWidget(self.dead_combo, 1)
        self.viability_row = QWidget()
        self.viability_row.setLayout(vr)
        cf.addRow(tr("活/死染料"), self.viability_row)
        self.live_combo.currentTextChanged.connect(lambda _t: self._channel_choice_changed("viability"))
        self.dead_combo.currentTextChanged.connect(lambda _t: self._channel_choice_changed("viability"))
        self.coloc_a.currentTextChanged.connect(lambda _t: self._channel_choice_changed("coloc"))
        self.coloc_b.currentTextChanged.connect(lambda _t: self._channel_choice_changed("coloc"))
        self.spot_combo.currentTextChanged.connect(lambda _t: self._channel_choice_changed("spots"))
        self.choice_box.hide()
        pl.addWidget(self.choice_box)

        # expert settings
        self.expert_box = QGroupBox(tr("参数"))
        ef = QFormLayout(self.expert_box)
        self.diameter_spin = QDoubleSpinBox()
        self.diameter_spin.setRange(0, 500)
        self.diameter_spin.setSpecialValueText(tr("自动"))
        self.diameter_spin.setSuffix(tr(" 像素"))
        ef.addRow(tr("核直径"), self.diameter_spin)
        self.expand_spin = QDoubleSpinBox()
        self.expand_spin.setRange(0, 200)
        self.expand_spin.setSuffix(tr(" 像素"))
        ef.addRow(tr("细胞扩展"), self.expand_spin)
        # the background radius: ② 预处理 → 均一化/去背景 (ui/fluo/prep_panel.py)
        self.offset_box = QCheckBox(tr("自动扣除相机偏置"))
        ef.addRow("", self.offset_box)
        self.gate_edit = QLineEdit()
        self.gate_edit.setPlaceholderText(tr("通道=阈值，逗号分隔；只写通道名为自动（Otsu）"))
        ef.addRow(tr("阳性判读"), self.gate_edit)
        self.random_spin = QSpinBox()
        self.random_spin.setRange(0, 1000)
        ef.addRow(tr("Costes 随机化次数"), self.random_spin)
        self.spot_spin = QDoubleSpinBox()
        self.spot_spin.setRange(0.5, 10)
        self.spot_spin.setSingleStep(0.25)
        self.spot_spin.setSuffix(tr(" 像素"))
        ef.addRow(tr("斑点尺度（σ）"), self.spot_spin)
        self.ring_spin = QDoubleSpinBox()
        self.ring_spin.setRange(0, 50)
        self.ring_spin.setSingleStep(0.5)
        self.ring_spin.setSpecialValueText(tr("不测"))
        self.ring_spin.setSuffix(" µm")
        self.ring_spin.setToolTip(tr("在每个细胞核外取一圈这么宽的环测强度，作为胞质的近似；没有胞质染色时也能用。图像没有标定时单位是像素"))
        ef.addRow(tr("核周环宽度"), self.ring_spin)
        self.mad_spin = QDoubleSpinBox()
        self.mad_spin.setRange(0.5, 20)
        self.mad_spin.setSingleStep(0.5)
        self.mad_spin.setToolTip(tr("细胞之间的背景取中位数和 MAD（中位绝对偏差）；高于“中位数 + k × MAD”的像素算阳性，每个细胞给出阳性像素比例"))
        ef.addRow(tr("阳性像素阈值 k（× MAD）"), self.mad_spin)
        self.mixing_table = QTableWidget(0, 0)
        self.mixing_table.setMaximumHeight(150)
        self.mixing_table.setToolTip(tr("串扰系数：第 i 行第 j 列是染料 j 的光进入通道 i 的比例（对角线为 1）。用单染对照测得，或 vexel fluo 命令行计算"))
        ef.addRow(tr("串扰校正"), self.mixing_table)
        self.mixing_table.itemChanged.connect(lambda _it: self._show_mixing_status())
        pl.addWidget(self.expert_box)

        # model
        pl.addWidget(with_info(heading(tr("分割模型")), "自动：有可商用的 InstanSeg 或 StarDist 时用它们，否则用 CellSAM（启用时）或经典方法。"
                                                         "“管理…”里设置 CellSAM（需要访问令牌，仅限非商业学术使用）。")[0])  # fmt: skip
        model_row = ModelRow(self.cellsam_dialog, tr("CellSAM 的访问令牌与许可"))
        self.method_combo, self.model_label, self.cellsam_button = model_row.combo, model_row.note, model_row.manage_btn
        for i, (key, label) in enumerate(METHODS):  # the short name in the box, the whole on hover
            add_choice(self.method_combo, tr(label), key)
        model_row.note.show()
        pl.addWidget(model_row)
        pl.addWidget(self._build_compare_row())  # 比较方法 and its 候选 (fluo/compare_panel.py)
        self._show_models()

        pl.addWidget(self._build_region_row())  # 区域: 整张图 or 框选区域 (UI9, fluo/tools.py)
        pl.addWidget(self._build_track_row())  # 所有时间点 (time series, fluo/timelapse_panel.py)
        self.run_row = run_row = RunRow()
        pl.addWidget(run_row)
        self.run_button = run_row.run_btn
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(lambda: self.run())

        # results
        pl = pages["results"]
        pl.addWidget(heading(tr("结果")))
        self.notes_label = QLabel("")
        self.notes_label.setWordWrap(True)
        set_tone(self.notes_label, "warn")
        pl.addWidget(self.notes_label)
        pl.addWidget(self._build_edit_box())
        self.summary_table = QTableWidget(0, 2)
        self.summary_table.setHorizontalHeaderLabels([tr("项目"), tr("数值")])
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.summary_table.verticalHeader().setVisible(False)
        self.summary_table.setMinimumHeight(160)
        pl.addWidget(self.summary_table)
        pl.addWidget(self._build_track_results())  # counts per frame and lineages, after 所有时间点
        pl.addWidget(self._build_charts_link())  # 分布图 › (UI8, fluo/charts.py)
        self.cell_table = QTableWidget(0, 0)
        self.cell_table.setMinimumHeight(220)
        self.cell_table.verticalHeader().setVisible(False)
        pl.addWidget(self.cell_table)
        self._build_cell_pick()
        # report: the exports (also in 文件)
        pl = pages["report"]
        self.report_step = ExportStep("HTML 报告：通道预览、质控提示、汇总和审计记录，浏览器打开，可以打印成 PDF。"
                                      "表格是每个细胞的结果（CSV），旁边存一份可以重新运行的记录。标注图是现在显示的图（PNG）。")  # fmt: skip
        self.report_step.preview_btn.clicked.connect(lambda: self.preview_report())
        self.export_html_button = self.report_step.add_export("导出报告…", self.export_html_act.trigger, tr("HTML 报告，浏览器打开，可打印成 PDF"))
        self.export_button = self.report_step.add_export("导出表格…", self._export_dialog, tr("每个细胞的结果（CSV），旁边存一份可以重新运行的记录"))
        self.export_view_button = self.report_step.add_export("导出标注图…", self.export_view_act.trigger, tr("现在显示的图和轮廓（PNG，原始像素）"))
        self.report_step.set_ready(False)
        pl.addWidget(self.report_step)
        for lay in pages.values():
            lay.addStretch(1)

        split_lay.addWidget(side)
        self.setCentralWidget(split)
        self.open_step("prep")
        self._update_step_locks()  # ② … ⑤ wait for an image, ④ and ⑤ for a run
        self._build_tools()
        from vexel.ui.shell.window import order_view_menu

        order_view_menu(self.view_menu)
    def _apply_advanced(self) -> None:
        self.expert_box.setVisible(self.advanced_act.isChecked())
    def _ask(self, title: str, text: str) -> bool:
        return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes
    def run_status(self, state: str, text: str = "", detail: str = "") -> None:
        """How the last run went, under 运行 (``RunRow.set_status``)."""
        self.run_row.set_status(state, text, detail)
    def _tell(self, text: str) -> None:
        """A message that needs no answer: under 结果 and in the status bar (no dialog to dismiss)."""
        self.notes_label.setText(text)
        self.statusBar().showMessage(text)
    def _open_dialog(self) -> None:
        pattern = " ".join(f"*{s}" for s in sorted(SUFFIXES))
        path, _ = QFileDialog.getOpenFileName(self, tr("打开图像"), "", tr(f"荧光图像 ({pattern})"))
        if path:
            self.open_path(path)
    def open_path(self, path: str | Path, *, wait: bool = True, offer: bool = True) -> bool:  # noqa: ARG002  (same signature as the SEM window)
        self._digest_ahead(path)  # a big file: its digest is worked out while it is read and shown
        try:
            img = read(path)
        except Exception as e:  # noqa: BLE001
            self._tell(tr("无法打开") + f" {Path(path).name}: {e}")
            return False
        self.set_image(img, str(path))
        self._shell_remember(path)
        if offer:
            self._when_digested(lambda: self._offer_earlier(Path(path)))
        return True

    def set_image(self, img: FluoImage, path: str = "") -> None:
        self.img = img = self._new_file_calibration(img, path)
        self._shell_show_image(True)
        self.path = path
        self._setup_z(img)
        self._setup_ts(img)
        self.spot_choice = None
        self.coloc_choice = None
        self.viability_choice = None
        self._unchoose_workflow()
        self._clear_results()
        self.ranges = [auto_range(ch) for ch in img.channels]
        self._build_channel_rows()
        self._fill_channel_combos()
        self._suggest_new_image()
        self.view.set_pixel_size(img.pixel_size)
        self._show_image_info()
        self.setWindowTitle(tr("Vexel · 荧光细胞") + (f" — {Path(path).name}" if path else ""))
        self._refresh_display()
        self._audit(
            "open_image",
            after={"shape": list(img.shape), "channels": img.names, "z_planes": img.z_planes, "pixel_size": img.pixel_size},
        )
        self._reported, self._skipped = False, set()  # a new image: its steps start again
        self._setup_bit_depth(img)
        sat = [img.names[q.channel] for q in channel_qc(img.channels, img.saturation) if q.saturated]
        self._update_step_summaries()
        if not self.bit_hint.isHidden():
            self.open_step("prep")
            self.statusBar().showMessage(tr("文件没有记录相机位深：请在 ② 预处理 的“相机位深”里选，饱和的像素才能标出"))
            return
        self.open_step("analysis")
        self.statusBar().showMessage(tr(f"有饱和像素的通道：{', '.join(sat)}（饱和的细胞会在结果中标出）") if sat else tr("选择工作流程，然后运行"))
    def _show_image_info(self) -> None:
        self.image_label.setText(self.image_info_text())
        self._fill_calibration()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        self._stop_run()
        self._settle_digests(wait=True)  # audit entries still waiting for a digest are written
        super().closeEvent(event)


__all__ = ["CellSamDialog", "FluoWindow", "column_label"]
