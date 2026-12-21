"""The fluorescence cells window: multichannel images, workflows, results per cell.

Follows the SEM window's conventions:

- nothing is analysed when an image opens: the person chooses a workflow first (细胞核计数,
  细胞与强度, 阳性判读, 核质转位, 斑点计数, 共定位); switching to another workflow asks before
  removing the previous one's results;
- a workflow's sizes are fitted to the image when it is chosen (视图 → 按图像自动调整, on by
  default); what changed and why is behind the ⓘ next to the workflow;
- settings are hidden unless 视图 → 专家模式 is on; channel roles (nucleus, cytoplasm,
  marker) are always shown, they are part of the question;
- the strip under the image shows what is being computed;
- segmentation uses CellSAM when the person has accepted its non-commercial terms and given
  a DeepCell token (and the organisation allows it); otherwise StarDist / InstanSeg when
  installed, otherwise the classical route; the result says which one ran.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QObject, Qt, QThread, Signal
from qtpy.QtGui import QAction, QColor
from qtpy.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                            QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
                            QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout,
                            QWidget)  # fmt: skip

from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import models
from vexel.packs.fluo.io import SUFFIXES, FluoImage, read
from vexel.packs.fluo.prep import channel_qc
from vexel.ui.fluo_canvas import FluoView, auto_range, composite
from vexel.ui.info import InfoButton, with_info
from vexel.ui.task_bar import TaskBar
from vexel.ui.theme import colors, set_tone
from vexel.ui.visual_tokens import DEFAULT_MASK_FILL_OPACITY
from vexel.ui.widgets import heading, muted

ROLES = [("nuclear", "细胞核"), ("cytoplasm", "胞质或膜"), ("marker", "标记"), ("none", "不使用")]
METHODS = [("auto", "自动（InstanSeg / StarDist 可商用优先，否则 CellSAM / 经典方法）"), ("classical", "经典方法（阈值与分水岭）"),
           ("instanseg", "InstanSeg"), ("stardist", "StarDist"), ("cellsam", "CellSAM")]  # fmt: skip
MAX_TABLE_ROWS = 2000


def _config() -> dict[str, Any]:
    from vexel.i18n import _config_path

    try:
        return json.loads(_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _set_config(key: str, value: Any) -> None:
    from vexel.i18n import _config_path

    cfg = _config()
    cfg[key] = value
    p = _config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


class _Job(QObject):
    step = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, img: FluoImage, settings: an.Settings, runner: Any = None) -> None:
        super().__init__()
        self.img = img
        self.settings = settings
        self.runner = runner or an.run

    def run(self) -> None:
        try:
            res = self.runner(self.img, self.settings, adapt_to_image=False, progress=self.step.emit)
        except Exception as e:  # noqa: BLE001  shown to the person, the window stays usable
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.done.emit(res)


class CellSamDialog(QDialog):
    """Accept CellSAM's non-commercial terms and give the DeepCell token."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("启用 CellSAM"))
        lay = QVBoxLayout(self)
        text = QLabel(tr("CellSAM（加州理工学院 Van Valen 实验室）的模型权重仅限非商业学术使用（DeepCell 条款）。"
                         "权重不随 Vexel 提供：首次使用时用你的 DeepCell 访问令牌从 users.deepcell.org 下载到本机。"
                         "用于企业或商业项目时，请改用 StarDist / InstanSeg（可商用），或先取得商业许可。"))  # fmt: skip
        text.setWordWrap(True)
        lay.addWidget(text)
        self.accept_box = QCheckBox(tr("我只把 CellSAM 用于非商业的学术研究"))
        self.accept_box.setChecked(bool(models.terms_accepted()))
        lay.addWidget(self.accept_box)
        form = QFormLayout()
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText(tr("已保存") if models.get_token() else tr("在 users.deepcell.org 登录后创建"))
        form.addRow(tr("DeepCell 访问令牌"), self.token)
        lay.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("保存"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("取消"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def apply(self) -> None:
        models.accept_terms(self.accept_box.isChecked())
        if self.token.text().strip():
            models.set_token(self.token.text().strip())


# per-cell table headers (the CSV keeps the column names; the header's tooltip shows them)
_COLUMN_LABELS = {
    "cell": "细胞", "x": "x（像素）", "y": "y（像素）", "area_px": "面积（像素）", "area_um2": "面积（µm²）",
    "circularity": "圆度", "eccentricity": "偏心率", "major_um": "长轴（µm）", "minor_um": "短轴（µm）",
    "nucleus_area_px": "核面积（像素）", "nucleus_area_um2": "核面积（µm²）", "nucleus_fraction": "核占细胞比例",
    "saturated": "含饱和像素", "z": "z（层）", "volume_vox": "体积（体素）", "volume_um3": "体积（µm³）", "z_planes": "跨层数",
    "sphericity": "球度", "surface_um2": "表面积（µm²）", "surface_px2": "表面积（像素²）", "nucleus_volume_um3": "核体积（µm³）",
    "nucleus_volume_vox": "核体积（体素）", "state": "活/死", "live_stain": "活细胞染料", "dead_stain": "死细胞染料",
}
STATE_LABELS = {"live": "活", "dead": "死", "double": "濒死（两种都有）", "unstained": "未染色"}
_CHANNEL_SUFFIXES = (  # longest first
    ("_cytoplasm_mean", "胞质平均"), ("_nucleus_mean", "核平均"), ("_saturated_px", "饱和像素"), ("_integrated", "积分强度"),
    ("_positive_fraction", "阳性像素比例"), ("_mean_corrected", "扣背景平均"), ("_nuc_ring_ratio", "核 / 核周环"),
    ("_ring_mean", "核周环平均"), ("_nc_ratio", "核质比"), ("_positive", "阳性"), ("_pearson", "Pearson"), ("_median", "中位数"), ("_spots", "斑点数"),
    ("_mean", "平均强度"), ("_ctcf", "CTCF"), ("_m1", "Manders M1"), ("_m2", "Manders M2"),
)


def column_label(col: str) -> str:
    """A per-cell column's header in the interface language: "GFP 平均强度" for ``GFP_mean``."""
    if col in _COLUMN_LABELS:
        return tr(_COLUMN_LABELS[col])
    for suffix, label in _CHANNEL_SUFFIXES:
        if col.endswith(suffix) and len(col) > len(suffix):
            return col[: -len(suffix)].replace("|", "/") + " " + tr(label)
    return col


class FluoWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(tr("Vexel · 荧光细胞"))
        self.resize(1400, 900)
        self.img: FluoImage | None = None
        self._volume: Any = None  # the z-stack prepared for turning in 3D (made when first shown)
        self._result_serial = 0  # counts results, so cached outlines of an old one are not reused
        self._labels_in_3d = 0  # the result whose objects the 3D view shows (0: none)
        self._planes_cache: dict[str, Any] = {}
        self._shown: np.ndarray | None = None  # the channels in the picture now (for the readout)
        self._cross = (0, 0)  # orthogonal views: the row and column they cross at
        self.path: str | None = None
        self.workflow: str | None = None
        self._method_chosen = False
        self.settings: an.Settings | None = None
        self.changes: list[an.Change] = []
        self.result: an.Result | None = None
        self._stale = False
        self._thread: QThread | None = None
        self._job: _Job | None = None
        self.channel_rows: list[dict[str, Any]] = []
        self.ranges: list[tuple[float, float]] = []
        self.spot_choice: str | None = None  # channels the person chose for this workflow (None: guessed)
        self.coloc_choice: tuple[str, str] | None = None
        self.viability_choice: tuple[str, str] | None = None  # (live stain, dead stain)
        from vexel.ui.shared.command_stack import CommandStack

        self._cmd_stack: CommandStack[dict[str, Any]] = CommandStack(max_depth=50)
        self._build_menus()
        self._build()
        self._apply_advanced()
        self.statusBar().showMessage(tr("打开一张多通道荧光图像（OME-TIFF、TIFF、CZI、ND2、LIF）"))

    # -- layout ------------------------------------------------------------------------------------

    def _build_menus(self) -> None:
        mb = self.menuBar()
        fm = mb.addMenu(tr("文件"))
        self.open_act = fm.addAction(tr("打开图像…"))
        self.open_act.setShortcut("Ctrl+O")
        self.open_act.triggered.connect(self._open_dialog)
        self.export_act = fm.addAction(tr("导出每个细胞的结果（CSV）…"))
        self.export_act.triggered.connect(self._export_dialog)
        self.export_act.setEnabled(False)
        self.export_view_act = fm.addAction(tr("导出当前显示的图（PNG）…"))
        self.export_view_act.setToolTip(tr("按图像原始像素保存现在显示的图：通道、轮廓、并排的每一格和它的名字"))
        self.export_view_act.triggered.connect(self._export_view_dialog)
        fm.addSeparator()
        fm.addAction(tr("关闭窗口")).triggered.connect(self.close)
        vm = self.view_menu = mb.addMenu(tr("视图"))
        self.advanced_act = vm.addAction(tr("专家模式（显示全部参数）"))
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
        fit = vm.addAction(tr("适合窗口"))
        fit.setShortcut("Ctrl+0")
        fit.triggered.connect(lambda: self.view.fit())
        from vexel.ui.view_extras import add_scale_bar_action

        self.scale_bar_act = add_scale_bar_action(vm, self, lambda: [self.view])

    def _snapshot_state(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "settings": self.settings.to_dict() if self.settings is not None else None,
            "ranges": [list(r) for r in self.ranges],
            "workflow": self.workflow,
        }
        if self.result is not None:
            seg = self.result.segmentation
            snap["cell_labels"] = None if seg.cells is None else seg.cells.copy()
            snap["nuclear_labels"] = None if seg.nuclei is None else seg.nuclei.copy()
        return snap

    def push_undo(self, label: str = "") -> None:
        self._cmd_stack.push(self._snapshot_state(), label=label)

    def undo(self) -> bool:
        prev = self._cmd_stack.undo(self._snapshot_state())
        if prev is None:
            return False
        self._restore_state(prev)
        return True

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
        if self.result is not None and ("cell_labels" in state or "nuclear_labels" in state):
            if "cell_labels" in state and state["cell_labels"] is not None:
                self.result.segmentation.cells = state["cell_labels"].copy()
            if "nuclear_labels" in state and state["nuclear_labels"] is not None:
                self.result.segmentation.nuclei = state["nuclear_labels"].copy()
            self._after_mask_edit_refresh()
        if self.img is not None:
            self._refresh_display()

    def audit_trail(self) -> Any:
        import hashlib
        import os

        from vexel.engine.audit import AuditTrail

        if self.img is None:
            return None
        key = hashlib.sha256((self.path or str(self.img.shape)).encode("utf-8")).hexdigest()[:16]
        root = Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "fluo" / "audit"
        return AuditTrail(root / f"{key}.audit.jsonl")

    def _audit(self, action: str, *, reason: str = "", before: Any = None, after: Any = None, extra: dict[str, Any] | None = None) -> Any:
        trail = self.audit_trail()
        if trail is None:
            return None
        target = Path(self.path).name if self.path else "fluo_image"
        try:
            return trail.append(action, target, reason=reason, before=before, after=after, extra=extra)
        except OSError:
            return None

    def verify_audit(self) -> Any:
        from vexel.engine.audit import verify_audit_log

        trail = self.audit_trail()
        if trail is None:
            return None
        return verify_audit_log(trail.path)

    def _build(self) -> None:
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        self.view = FluoView()
        self.view.hovered.connect(self._hover)
        self.view.clicked.connect(self._picture_clicked)
        from qtpy.QtWidgets import QStackedWidget

        from vexel.ui.volume_view import VolumeView

        self.image_stack = QStackedWidget()  # the 2D picture, or the z-stack turned in 3D
        self.image_stack.addWidget(self.view)
        self.volume_view = VolumeView()
        self.image_stack.addWidget(self.volume_view)
        ll.addWidget(self.image_stack, 1)
        ll.addWidget(self._build_z_bar())
        ll.addWidget(self._build_ts_bar())
        self.task_bar = TaskBar(compact=True)  # in the panel, under the open step (see self.steps)
        split.addWidget(left)

        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setSpacing(6)
        from vexel.ui.section import Accordion, Section

        # three steps, one open at a time (U4): ① the image, ② the analysis, ③ the results
        self.step_image = Section("fluo_image", "① 图像", default_open=True, remember=False, info=tr(
            "每个通道是左侧图层面板里的一层，用自己的颜色叠加显示；眼睛决定是否显示。选中一个通道，可以改颜色、"
            "“用途”（哪个是细胞核染色 DAPI、Hoechst，哪个是胞质或细胞膜，用来找细胞边界，其余是要测量的标记）、"
            "显示范围和伽马。显示范围和伽马只影响显示，不影响测量。"))  # fmt: skip
        self.step_analysis = Section("fluo_analysis", "② 分析", remember=False)
        self.step_results = Section("fluo_results", "③ 结果", remember=False)
        for sec in (self.step_image, self.step_analysis, self.step_results):
            sec.setObjectName("accordionStep")
            outer.addWidget(sec)
        self.steps = Accordion([self.step_image, self.step_analysis, self.step_results])
        pl = self.step_image.body
        self.image_label = muted("")
        self.image_label.setWordWrap(True)
        pl.addWidget(self.image_label)
        self.analyse_row = QWidget()  # a z-stack: what the analysis measures
        arow = QHBoxLayout(self.analyse_row)
        arow.setContentsMargins(0, 0, 0, 0)
        arow.addWidget(QLabel(tr("分析用")))
        self.analyse_combo = QComboBox()
        for key, label in (("max", tr("最大强度投影")), ("mean", tr("平均投影")), ("plane", tr("当前层（Z 滑块）")),
                           ("3d", tr("三维（整个 z-stack）"))):  # fmt: skip
            self.analyse_combo.addItem(label, key)
        self.analyse_combo.setToolTip(tr("z-stack 测什么：所有层的最大值、平均值、运行时 Z 滑块所在的那一层（二维），"
                                         "或整个 z-stack（三维：每个细胞的体积、跨层数、球度和各通道强度；经典方法在三维里分割，"
                                         "分割模型逐层运行再跨层连接）。三维暂不支持斑点计数和共定位"))  # fmt: skip
        self.analyse_combo.currentIndexChanged.connect(lambda _i: self._analysis_choice_changed())
        arow.addWidget(self.analyse_combo, 1)
        self.analyse_row.hide()
        pl.addWidget(self.analyse_row)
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
        self._file_saturation: float | None = None

        self._build_layer_dock()

        # workflows
        pl = self.step_analysis.body
        pl.setSpacing(8)
        pl.addWidget(heading(tr("工作流程")))
        wf = QGridLayout()
        self.workflow_buttons: dict[str, QPushButton] = {}
        for k, (key, w) in enumerate(an.WORKFLOWS.items()):
            b = QPushButton(tr(w.name))
            b.setCheckable(True)
            b.setToolTip(tr(w.description))
            b.clicked.connect(lambda _c=False, key=key: self.choose_workflow(key))
            wf.addWidget(b, k // 3, k % 3)
            self.workflow_buttons[key] = b
        wfw = QWidget()
        wfw.setLayout(wf)
        pl.addWidget(wfw)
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
        self.method_combo = QComboBox()
        for key, label in METHODS:
            self.method_combo.addItem(tr(label), key)
        ef.addRow(tr("分割方法"), self.method_combo)
        self.diameter_spin = QDoubleSpinBox()
        self.diameter_spin.setRange(0, 500)
        self.diameter_spin.setSpecialValueText(tr("自动"))
        self.diameter_spin.setSuffix(tr(" 像素"))
        ef.addRow(tr("核直径"), self.diameter_spin)
        self.expand_spin = QDoubleSpinBox()
        self.expand_spin.setRange(0, 200)
        self.expand_spin.setSuffix(tr(" 像素"))
        ef.addRow(tr("细胞扩展（无胞质通道时）"), self.expand_spin)
        self.bg_spin = QDoubleSpinBox()
        self.bg_spin.setRange(0, 2000)
        self.bg_spin.setSpecialValueText(tr("不扣除"))
        self.bg_spin.setSuffix(tr(" 像素"))
        ef.addRow(tr("背景半径（滚球）"), self.bg_spin)
        self.offset_box = QCheckBox(tr("自动扣除相机偏置"))
        ef.addRow("", self.offset_box)
        self.gate_edit = QLineEdit()
        self.gate_edit.setPlaceholderText(tr("通道=阈值，逗号分隔；只写通道名为自动（Otsu）"))
        ef.addRow(tr("阳性判读"), self.gate_edit)
        self.random_spin = QSpinBox()
        self.random_spin.setRange(0, 1000)
        ef.addRow(tr("随机化次数（Costes 检验）"), self.random_spin)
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
        pl.addWidget(heading(tr("分割模型")))
        mrow = QHBoxLayout()
        self.model_label = QLabel("")
        self.model_label.setWordWrap(True)
        mrow.addWidget(self.model_label, 1)
        self.cellsam_button = QToolButton()
        self.cellsam_button.setText(tr("CellSAM 设置…"))
        self.cellsam_button.clicked.connect(self.cellsam_dialog)
        mrow.addWidget(self.cellsam_button)
        pl.addLayout(mrow)
        self._show_models()

        self.run_button = QPushButton(tr("运行"))
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(lambda: self.run())
        pl.addWidget(self.run_button)

        # results
        pl = self.step_results.body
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
        self.cell_table = QTableWidget(0, 0)
        self.cell_table.setMinimumHeight(220)
        self.cell_table.verticalHeader().setVisible(False)
        pl.addWidget(self.cell_table)
        self.export_button = QPushButton(tr("导出 CSV…"))
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_dialog)
        pl.addWidget(self.export_button)
        outer.addStretch(1)
        self.steps.set_footer(self.task_bar)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumWidth(440)
        scroll.setMaximumWidth(620)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setCollapsible(0, False)
        split.setSizes([900, 560])
        self.setCentralWidget(split)

    # -- editing the labels on the picture (U6) ------------------------------------------------------

    EDIT_TOOLS = (("delete", "删除", "点击一个细胞把它删掉（连同它的核）"), ("merge", "合并", "先点要保留的细胞，再点要并进来的细胞"),
                  ("split", "切开", "在细胞上拖一条线，沿这条线切成两个"), ("add", "添加", "逐点点击新细胞的轮廓，双击或回车闭合"))  # fmt: skip

    def _build_edit_box(self) -> QWidget:
        from qtpy.QtWidgets import QButtonGroup

        self.edit_box = QWidget()
        v = QVBoxLayout(self.edit_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        row = QHBoxLayout()
        self.edit_btn = QPushButton(tr("在图上修改轮廓"))
        self.edit_btn.setCheckable(True)
        self.edit_btn.setToolTip(tr("删除、合并、切开或添加细胞；改完点“应用”，只重新测量，不重新分割"))
        self.edit_btn.toggled.connect(self.start_editing)
        row.addWidget(self.edit_btn)
        self.edit_status = muted("")
        row.addWidget(self.edit_status, 1)
        v.addLayout(row)
        self.edit_tools = QWidget()
        tv = QVBoxLayout(self.edit_tools)
        tv.setContentsMargins(0, 0, 0, 0)
        tr_ = QHBoxLayout()
        self.edit_group = QButtonGroup(self)
        self.edit_group.setExclusive(True)
        self.edit_tool_buttons: dict[str, QPushButton] = {}
        for key, label, tip in self.EDIT_TOOLS:
            b = QPushButton(tr(label))
            b.setCheckable(True)
            b.setToolTip(tr(tip))
            b.clicked.connect(lambda _c=False, k=key: self.set_edit_tool(k))
            self.edit_group.addButton(b)
            self.edit_tool_buttons[key] = b
            tr_.addWidget(b)
        tv.addLayout(tr_)
        self.edit_hint = muted("")
        self.edit_hint.setWordWrap(True)
        tv.addWidget(self.edit_hint)
        ar = QHBoxLayout()
        self.edit_undo = QPushButton(tr("撤销"))
        self.edit_undo.clicked.connect(self.undo_edit)
        self.edit_apply = QPushButton(tr("应用并重新测量"))
        self.edit_apply.setObjectName("primary")
        self.edit_apply.clicked.connect(self.apply_edits)
        self.edit_cancel = QPushButton(tr("放弃修改"))
        self.edit_cancel.clicked.connect(lambda: self.edit_btn.setChecked(False))
        for b in (self.edit_undo, self.edit_apply, self.edit_cancel):
            ar.addWidget(b)
        tv.addLayout(ar)
        self.edit_tools.hide()
        v.addWidget(self.edit_tools)
        self.edit_box.hide()
        self._edit: dict[str, Any] | None = None
        self.view.clicked.connect(self._edit_click)
        self.view.line_drawn.connect(self._edit_split)
        self.view.polygon_drawn.connect(self._edit_add)
        return self.edit_box

    def _result_labels(self) -> tuple[np.ndarray, np.ndarray | None]:
        assert self.result is not None
        seg = self.result.segmentation
        return (seg.cells, seg.nuclei) if seg.cells is not None else (seg.nuclei, None)

    def start_editing(self, on: bool) -> None:
        """修改轮廓 on: a copy of the result's labels to edit; off without applying: the edits are dropped."""
        if on and (self.result is None or self.result.dims != 2):
            self.edit_btn.setChecked(False)
            return
        if on:
            if self.side_by_side_act.isChecked():
                self.side_by_side_act.setChecked(False)
            cells, nuclei = self._result_labels()
            self._edit = {"cells": np.array(cells), "nuclei": None if nuclei is None else np.array(nuclei), "history": [], "first": 0}
            self.side_by_side_act.setEnabled(False)  # tools work on the single picture
            self.edit_tools.show()
            self.set_edit_tool("delete")
        else:
            self._edit = None
            self.side_by_side_act.setEnabled(True)
            self.edit_tools.hide()
            self.view.set_edit_tool(None)
            self.view.set_selection(None)
            self._show_result_labels()
        self._edit_status()

    def set_edit_tool(self, tool: str) -> None:
        if self._edit is None:
            return
        self._edit["first"] = 0
        self.view.set_selection(None)
        self.edit_tool_buttons[tool].setChecked(True)
        self.view.set_edit_tool(tool)
        self.edit_hint.setText(tr(dict((k, t) for k, _l, t in self.EDIT_TOOLS)[tool]))

    def _edit_status(self) -> None:
        n = len(self._edit["history"]) if self._edit else 0
        self.edit_status.setText(tr(f"{n} 处修改，未应用") if n else "")
        set_tone(self.edit_status, "warn" if n else None)
        self.edit_undo.setEnabled(n > 0)
        self.edit_apply.setEnabled(n > 0)

    def _edit_push(self, cells: np.ndarray, nuclei: np.ndarray | None) -> None:
        assert self._edit is not None
        self._edit["history"].append((self._edit["cells"], self._edit["nuclei"]))
        self._edit["cells"], self._edit["nuclei"] = cells, nuclei
        self.view.set_outlines(cells, nuclei)
        self._edit_status()

    def undo_edit(self) -> None:
        if self._edit and self._edit["history"]:
            self._edit["cells"], self._edit["nuclei"] = self._edit["history"].pop()
            self._edit["first"] = 0
            self.view.set_selection(None)
            self.view.set_outlines(self._edit["cells"], self._edit["nuclei"])
            self._edit_status()

    def _edit_click(self, y: int, x: int) -> None:
        from vexel.packs.fluo import edit

        if self._edit is None:
            return
        cells, nuclei = self._edit["cells"], self._edit["nuclei"]
        k = edit.cell_at(cells, y, x)
        tool = self.view.edit_tool
        if not k:
            return
        if tool == "delete":
            self._edit_push(*edit.delete(cells, nuclei, [k]))
        elif tool == "merge":
            first = self._edit["first"]
            if not first or first == k:
                self._edit["first"] = k
                self.view.set_selection(cells == k)
                self.edit_hint.setText(tr(f"已选细胞 {k}：再点要并进来的细胞"))
                return
            self._edit["first"] = 0
            self.view.set_selection(None)
            self._edit_push(*edit.merge(cells, nuclei, first, k))
            self.edit_hint.setText(tr(f"细胞 {k} 已并入细胞 {first}"))

    def _edit_split(self, y0: float, x0: float, y1: float, x1: float) -> None:
        from vexel.packs.fluo import edit

        if self._edit is None:
            return
        cells, nuclei = self._edit["cells"], self._edit["nuclei"]
        t = np.linspace(0, 1, 64)
        ys = np.clip(np.round(y0 + t * (y1 - y0)).astype(int), 0, cells.shape[0] - 1)
        xs = np.clip(np.round(x0 + t * (x1 - x0)).astype(int), 0, cells.shape[1] - 1)
        under = cells[ys, xs]
        under = under[under > 0]
        if not under.size:
            self.edit_hint.setText(tr("这条线没有经过细胞"))
            return
        k = int(np.bincount(under).argmax())
        c2, n2, new = edit.split(cells, nuclei, k, (y0, x0), (y1, x1))
        if not new:
            self.edit_hint.setText(tr("这条线没有把细胞切成两块：从细胞外拖到细胞外"))
            return
        self._edit_push(c2, n2)
        self.edit_hint.setText(tr(f"细胞 {k} 已切开"))

    def _edit_add(self, pts: list) -> None:
        from vexel.packs.fluo import edit

        if self._edit is None:
            return
        c2, n2, new = edit.add(self._edit["cells"], self._edit["nuclei"], pts)
        if not new:
            self.edit_hint.setText(tr("轮廓里没有空白处：新细胞不能盖住已有的细胞"))
            return
        self._edit_push(c2, n2)
        self.edit_hint.setText(tr(f"已添加细胞 {new}"))

    def apply_edits(self) -> bool:
        """The edited labels measured again (same image, settings and corrections)."""
        if self._edit is None or not self._edit["history"] or self.result is None:
            return False
        before = int(self.result.summary.get("cells") or 0)
        n = len(self._edit["history"])
        res = an.remeasure(self.result, self._edit["cells"], self._edit["nuclei"], note=f"labels edited by hand: {n} changes")
        self.result = res
        self._result_serial += 1
        self._stale = False
        self.edit_btn.setChecked(False)  # leaves editing and shows the new labels
        self._show_summary(res)
        self._show_cells(res)
        self._audit("edit_labels", reason=f"{n} changes", before={"cells": before}, after={"cells": res.summary.get("cells")})
        self.statusBar().showMessage(tr(f"已应用 {n} 处修改：{res.summary['cells']} 个细胞"))
        self._update_step_summaries()
        return True

    def _build_layer_dock(self) -> None:
        """The 图层 panel: outlines and spots, then one layer per channel (added when an image opens)."""
        from vexel.ui.layer_panel import LayerDock, controls_box, slider_row

        dock = self.layer_dock = LayerDock(self, "fluo")
        ctl, v = controls_box()
        init_pct = max(0, min(95, int(round(float(_config().get("fluo_mask_fill_opacity", DEFAULT_MASK_FILL_OPACITY)) * 100))))

        def fill(val: int) -> None:
            self.view.set_fill_opacity(val / 100.0)
            _set_config("fluo_mask_fill_opacity", round(val / 100.0, 2))

        box, self.fill_opacity_slider = slider_row(tr("掩膜填充不透明度"), 0, 95, init_pct, fill)
        self.view.set_fill_opacity(init_pct / 100.0)
        v.addWidget(box)
        v.addStretch(1)
        dock.add("outlines", tr("细胞与核轮廓"), on_visible=lambda on: self.outline_act.setChecked(on), controls=ctl,
                 note=tr("运行后显示"))  # fmt: skip
        dock.add("spots", tr("斑点"), on_visible=lambda on: self.spots_act.setChecked(on), note=tr("斑点计数时显示"))
        self.outline_act.toggled.connect(lambda on: dock.set_visible("outlines", on))
        self.spots_act.toggled.connect(lambda on: dock.set_visible("spots", on))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.view_menu.insertAction(self._layers_anchor, dock.toggle_action)
        from vexel.ui.theme import add_appearance_menu

        add_appearance_menu(self.view_menu, self)

    def _apply_advanced(self) -> None:
        self.expert_box.setVisible(self.advanced_act.isChecked())

    def _ask(self, title: str, text: str) -> bool:
        return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes

    def _tell(self, text: str) -> None:
        """A message that needs no answer: under 结果 and in the status bar (no dialog to dismiss)."""
        self.notes_label.setText(text)
        self.statusBar().showMessage(text)

    # -- opening -------------------------------------------------------------------------------------

    def _open_dialog(self) -> None:
        pattern = " ".join(f"*{s}" for s in sorted(SUFFIXES))
        path, _ = QFileDialog.getOpenFileName(self, tr("打开图像"), "", tr(f"荧光图像 ({pattern})"))
        if path:
            self.open_path(path)

    def open_path(self, path: str | Path, *, wait: bool = True) -> bool:  # noqa: ARG002  (same signature as the SEM window)
        try:
            img = read(path)
        except Exception as e:  # noqa: BLE001
            self._tell(tr("无法打开") + f" {Path(path).name}: {e}")
            return False
        self.set_image(img, str(path))
        return True

    def set_image(self, img: FluoImage, path: str = "") -> None:
        self.img = img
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
        px = f"{img.pixel_size:.4g} µm" if img.pixel_size else tr("未标定")
        self.view.set_pixel_size(img.pixel_size)
        if img.stack is not None:
            z = tr(f"，{img.z_planes} 层 z-stack") + (tr(f"（z 间距 {img.z_step:.3g} µm）") if img.z_step else tr("（z 间距未知）"))
        else:
            z = tr(f"，{img.z_planes} 层 z 最大投影") if img.z_planes > 1 else ""
        self.image_label.setText(tr(f"{img.shape[1]} × {img.shape[0]} 像素，{img.n_channels} 个通道，像素 {px}") + z)
        self.setWindowTitle(tr("Vexel · 荧光细胞") + (f" — {Path(path).name}" if path else ""))
        self._refresh_display()
        self._audit(
            "open_image",
            after={"shape": list(img.shape), "channels": img.names, "z_planes": img.z_planes, "pixel_size": img.pixel_size},
        )
        self._setup_bit_depth(img)
        sat = [img.names[q.channel] for q in channel_qc(img.channels, img.saturation) if q.saturated]
        self._update_step_summaries()
        if not self.bit_hint.isHidden():
            self.steps.open("fluo_image")
            self.statusBar().showMessage(tr("文件没有记录相机位深：请在 ① 图像 的“相机位深”里选，饱和的像素才能标出"))
            return
        self.steps.open("fluo_analysis")
        self.statusBar().showMessage(tr(f"有饱和像素的通道：{', '.join(sat)}（饱和的细胞会在结果中标出）") if sat else tr("选择工作流程，然后运行"))

    def _update_step_summaries(self) -> None:
        """One line per folded step: the image, the workflow and method, the cell counts."""
        if not hasattr(self, "steps"):
            return
        img = self.img
        if img is None:
            for key in ("fluo_image", "fluo_analysis", "fluo_results"):
                self.steps.set_summary(key, "")
            return
        parts = [f"{img.shape[1]} × {img.shape[0]}", tr(f"{img.n_channels} 通道")]
        if img.stack is not None:
            parts.append(tr(f"{img.z_planes} 层"))
        if not self.bit_hint.isHidden():
            parts.append(tr("⚠ 位深待选"))
        elif not self.bit_row.isHidden() and self.bit_combo.currentData():
            parts.append(tr(f"{self.bit_combo.currentData()} 位"))
        self.steps.set_summary("fluo_image", " · ".join(parts))
        res = self.result
        wf = tr(an.WORKFLOWS[self.workflow].name) if self.workflow else ""
        if wf and res is not None:
            wf += " · " + self._method_name(res.segmentation.used)
        self.steps.set_summary("fluo_analysis", wf)
        text = ""
        if res is not None:
            sm = res.summary
            n, cut = int(sm.get("cells") or 0), int(sm.get("at_border") or 0)
            text = tr(f"{n} 个细胞 · {n - cut} 个完整 · {cut} 个被边缘截断") if cut else tr(f"{n} 个细胞")
            via = sm.get("viability")
            if via and via["viability"] == via["viability"]:
                text += " · " + tr(f"存活率 {via['viability']:.0%}")
            if self._stale:
                text += " · " + tr("设置已改，需重新运行")
        self.steps.set_summary("fluo_results", text)

    def _setup_bit_depth(self, img: FluoImage) -> None:
        """Integer images deeper than 8 bit: offer the camera bit depth. When the file does not
        record it, saturation is judged at the container's maximum (16 bit), which a 12- or 14-bit
        camera never reaches, so a warning asks the user to pick it (with the likely depth)."""
        from vexel.packs.fluo.io import bit_depth_unknown, likely_bit_depth

        self._file_saturation = img.saturation
        self.bit_combo.blockSignals(True)
        self.bit_combo.clear()
        show = img.saturation is not None and img.saturation > 255
        if show:
            container = int(round(np.log2(float(img.saturation) + 1)))
            source = tr("文件记录") if "significant_bits" in img.meta else tr("按文件类型")
            self.bit_combo.addItem(tr(f"{container} 位（{source}）"), None)
            for bits in (8, 10, 12, 14, 16):
                if bits <= container and bits != container:
                    self.bit_combo.addItem(tr(f"{bits} 位"), bits)
        self.bit_combo.setCurrentIndex(0)
        self.bit_combo.blockSignals(False)
        self.bit_row.setVisible(show)
        unknown = bit_depth_unknown(img)
        if unknown:
            guess = likely_bit_depth(img)
            text = tr("文件没有记录相机位深，现在按文件类型判断饱和。12 位或 14 位相机存成 16 位时，饱和像素不会被标出：请选相机的位深。")
            if guess:
                text += tr(f"图像最亮值在 {guess} 位范围内，可能是 {guess} 位相机。")
            self.bit_hint.setText(text)
        self.bit_hint.setVisible(unknown)

    def _bit_depth_changed(self) -> None:
        if self.img is None:
            return
        bits = self.bit_combo.currentData()
        self.img.saturation = float(2**bits - 1) if bits else self._file_saturation
        self.bit_hint.setVisible(False if bits else not self.bit_hint.isHidden())
        for i, row in enumerate(self.channel_rows):  # the histograms mark the saturation level
            row["hist"].set_image(self.img.channels[i], saturation=self.img.saturation, auto=False)
            row["hist"].set_window(self.ranges[i][0], self.ranges[i][1], 1.0, emit=False)
        sat = [self.img.names[q.channel] for q in channel_qc(self.img.channels, self.img.saturation) if q.saturated]
        self.statusBar().showMessage(tr(f"有饱和像素的通道：{', '.join(sat)}") if sat else tr("没有饱和像素"))
        if self.result is not None:
            self._stale = True
            self.notes_label.setText(tr("相机位深已改变：点“运行”更新结果"))
        self._update_step_summaries()

    def _build_channel_rows(self) -> None:
        """One layer per channel in the 图层 panel: the eye shows or hides it; picked, it shows its
        colour, role (用途), display range and gamma."""
        from vexel.packs.fluo.io import wavelength_text
        from vexel.ui.layer_panel import controls_box, slider_row

        self.layer_dock.clear(keep=("outlines", "spots"))
        self.channel_rows = []
        assert self.img is not None
        nuc, cyto, _ = an.guess_roles(self.img)
        ex = list(self.img.excitation) + [None] * self.img.n_channels
        em = list(self.img.emission) + [None] * self.img.n_channels
        for i, name in enumerate(self.img.names):
            ctl, v = controls_box()
            top = QHBoxLayout()
            colour = QToolButton()
            colour.setFixedSize(22, 22)
            colour.setStyleSheet(f"background: {self.img.colours[i]}; border-radius: 4px;")
            colour.setToolTip(tr("点击更改显示颜色"))
            colour.clicked.connect(lambda _c=False, i=i: self._pick_colour(i))
            top.addWidget(colour)
            role = QComboBox()
            for key, label in ROLES:
                role.addItem(tr(label), key)
            role.setCurrentIndex([r[0] for r in ROLES].index("nuclear" if i == nuc else "cytoplasm" if i == cyto else "marker"))
            role.currentIndexChanged.connect(lambda _i: self._roles_changed())
            role.setToolTip(tr("这个通道在分析里的用途"))
            top.addWidget(role, 1)
            v.addLayout(top)
            v.addWidget(QLabel(tr("显示范围")))
            lo, hi = QDoubleSpinBox(), QDoubleSpinBox()
            for sp, val in ((lo, self.ranges[i][0]), (hi, self.ranges[i][1])):
                sp.setRange(-1e9, 1e9)
                sp.setDecimals(0 if (self.img.saturation or 0) > 1 else 3)
                sp.setValue(val)
                sp.valueChanged.connect(lambda _v, i=i: self._range_changed(i))
            rr = QHBoxLayout()
            rr.addWidget(lo, 1)
            rr.addWidget(QLabel("–"))
            rr.addWidget(hi, 1)
            auto = QToolButton()
            auto.setText(tr("自动"))
            auto.clicked.connect(lambda _c=False, i=i: self._auto_range(i))
            rr.addWidget(auto)
            v.addLayout(rr)
            box, gamma = slider_row(tr("伽马"), 20, 300, 100, lambda _x, i=i: self._gamma_changed(i), suffix="", scale=0.01)
            gamma.setToolTip(tr("小于 1 时暗处的信号更亮；只影响显示"))
            v.addWidget(box)
            from vexel.ui.shared.histogram_lut import HistogramLutWidget

            hist = HistogramLutWidget(ctl)
            hist.set_image(self.img.channels[i], saturation=self.img.saturation, auto=False)
            hist.set_window(self.ranges[i][0], self.ranges[i][1], 1.0, emit=False)
            hist.lut_changed.connect(lambda lo_v, hi_v, g_v, i=i: self._hist_lut_changed(i, lo_v, hi_v, g_v))
            v.addWidget(hist)
            v.addStretch(1)
            row = self.layer_dock.add(f"ch{i}", name, on_visible=lambda _on: self._refresh_display(), swatch=self.img.colours[i],
                                      controls=ctl, note=self._channel_note(i, role, wavelength_text(name, ex[i], em[i])))  # fmt: skip
            role.currentIndexChanged.connect(lambda _i, i=i: self._update_channel_note(i))
            self.channel_rows.append({"visible": row.eye, "colour": colour, "role": role, "lo": lo, "hi": hi, "gamma": gamma,
                                      "hist": hist, "row": row, "wavelength": wavelength_text(name, ex[i], em[i])})  # fmt: skip
        if self.channel_rows:
            self.layer_dock.pick("ch0")

    @staticmethod
    def _channel_note(i: int, role: Any, wavelength: str) -> str:  # noqa: ARG004
        return " · ".join(t for t in (role.currentText(), tr(wavelength) if wavelength else "") if t)

    def _update_channel_note(self, i: int) -> None:
        r = self.channel_rows[i]
        r["row"].set_note(self._channel_note(i, r["role"], r["wavelength"]))

    def _fill_channel_combos(self) -> None:
        assert self.img is not None
        for combo in (self.coloc_a, self.coloc_b, self.spot_combo, self.live_combo, self.dead_combo):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(self.img.names)
            combo.blockSignals(False)
        n = self.img.n_channels
        self.mixing_table.setRowCount(n)
        self.mixing_table.setColumnCount(n)
        self.mixing_table.setHorizontalHeaderLabels(self.img.names)
        self.mixing_table.setVerticalHeaderLabels(self.img.names)
        for r in range(n):
            for c in range(n):
                self.mixing_table.setItem(r, c, QTableWidgetItem("1" if r == c else "0"))
        self._mixing_source = ""
        self.mixing_row.setVisible(n > 1)
        self._show_mixing_status()

    # -- display ---------------------------------------------------------------------------------------

    def _pick_colour(self, i: int) -> None:
        assert self.img is not None
        c = QColorDialog.getColor(QColor(self.img.colours[i]), self, tr("显示颜色"))
        if c.isValid():
            self.set_channel_colour(i, c.name())

    def set_channel_colour(self, i: int, colour: str) -> None:
        assert self.img is not None
        self.img.colours[i] = colour
        self.channel_rows[i]["colour"].setStyleSheet(f"background: {colour}; border-radius: 4px;")
        self.channel_rows[i]["row"].set_swatch(colour)
        self._refresh_display()

    def _range_changed(self, i: int) -> None:
        row = self.channel_rows[i]
        lo_v = row["lo"].value()
        hi_v = max(row["hi"].value(), lo_v + 1e-3)
        self.ranges[i] = (lo_v, hi_v)
        hist = row.get("hist")
        if hist is not None:
            hist.set_window(lo_v, hi_v, row["gamma"].value() / 100.0, emit=False)
        self._refresh_display()

    def _gamma_changed(self, i: int) -> None:
        row = self.channel_rows[i]
        hist = row.get("hist")
        if hist is not None:
            hist.set_window(self.ranges[i][0], self.ranges[i][1], row["gamma"].value() / 100.0, emit=False)
        self._refresh_display()

    def _hist_lut_changed(self, i: int, lo_v: float, hi_v: float, gamma_v: float) -> None:
        row = self.channel_rows[i]
        hi_v = max(hi_v, lo_v + 1e-3)
        self.ranges[i] = (lo_v, hi_v)
        for sp, val in ((row["lo"], lo_v), (row["hi"], hi_v)):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        g_int = int(round(max(20, min(300, gamma_v * 100.0))))
        row["gamma"].blockSignals(True)
        row["gamma"].setValue(g_int)
        row["gamma"].blockSignals(False)
        self._refresh_display()

    def _auto_range(self, i: int) -> None:
        assert self.img is not None
        lo, hi = auto_range(self.img.channels[i])
        row = self.channel_rows[i]
        for sp, v in ((row["lo"], lo), (row["hi"], hi)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        self._range_changed(i)

    def visible_channels(self) -> list[bool]:
        return [r["visible"].isChecked() for r in self.channel_rows]

    def _compose(self, channels: np.ndarray) -> np.ndarray:
        """Any (C, Y, X) of this image in the channels' colours, ranges, gammas and eyes."""
        assert self.img is not None
        gammas = [r["gamma"].value() / 100 for r in self.channel_rows] if self.channel_rows else None
        return composite(np.nan_to_num(channels, nan=-1e30), self.img.colours, self.ranges, self.visible_channels(), gammas)

    def _refresh_display(self) -> None:
        if self.img is None:
            return
        mode = self.z_mode.currentData() if self.img.stack is not None else "max"
        self.view.allow_overlays(mode != "ortho")
        if mode in ("project", "stereo"):
            self.image_stack.setCurrentWidget(self.volume_view)
            if self._volume is None:
                from vexel.packs.fluo.volume import prepare

                self._volume = prepare(self.img.stack, self.img.pixel_size, self.img.z_step, max_side=192)
                self.volume_view.set_volume(self._volume)
            self.volume_view.set_compose(self._compose)
            self.volume_view.set_mode(mode)
            self._show_result_labels()
            return
        self.image_stack.setCurrentWidget(self.view)
        if mode == "ortho":
            from vexel.packs.fluo.volume import mosaic, orthogonal, z_ratio

            ratio, _known = z_ratio(self.img.pixel_size, self.img.z_step)
            z, (y, x) = self.z_slider.value(), self._cross
            xy, xz, yz = orthogonal(self.img.stack, z, y, x)
            pic, t, _t = mosaic(xy, xz, yz, ratio=ratio)
            rgb = self._compose(pic)
            ny, nx = self.img.shape
            zr = int(min(t - 1, (z + 0.5) * ratio))
            mark = np.array([250, 204, 21], np.float32)  # where the three views cross
            for sl in (np.s_[y, :nx], np.s_[: ny, x], np.s_[ny + 4 + zr, :nx], np.s_[ny + 4 :, x], np.s_[y, nx + 4 :], np.s_[:ny, nx + 4 + zr]):
                rgb[sl] = (rgb[sl] * 0.45 + mark * 0.55).astype(np.uint8)
            self._shown = xy  # the readout over the XY part
            self.view.set_tiles(None)
            self.view.set_composite(rgb)
            return
        self._shown = self._display_channels(mode)
        if self.side_by_side_act.isChecked():
            self._show_side_by_side(self._shown)
        else:
            self.view.set_tiles(None)
            self.view.set_composite(self._compose(self._shown))
        if self.result is not None and self.result.dims == 3:
            self._show_result_labels()

    def _show_side_by_side(self, channels: np.ndarray) -> None:
        """Each visible channel alone in its colour, then the merge (the eyes choose the channels)."""
        from vexel.ui.fluo_canvas import montage

        assert self.img is not None
        vis = self.visible_channels()
        gammas = [r["gamma"].value() / 100 for r in self.channel_rows] if self.channel_rows else None
        c = np.nan_to_num(channels, nan=-1e30)
        tiles, labels = [], []
        for i, on in enumerate(vis):
            if on:
                only = [k == i for k in range(len(vis))]
                tiles.append(composite(c, self.img.colours, self.ranges, only, gammas))
                labels.append(self.img.names[i])
        if len(tiles) > 1:
            tiles.append(composite(c, self.img.colours, self.ranges, vis, gammas))
            labels.append(tr("合并"))
        if not tiles:
            tiles, labels = [composite(c, self.img.colours, self.ranges, vis, gammas)], [""]
        pic, corners = montage(tiles)
        self.view.set_composite(pic)
        self.view.set_tiles(tiles[0].shape[:2], corners, labels)

    def _export_view_dialog(self) -> None:
        if self.img is None:
            return
        stem = Path(self.img.source).stem if self.img.source else "vexel"
        path, _ = QFileDialog.getSaveFileName(self, tr("导出当前显示的图"), f"{stem}_view.png", "PNG (*.png)")
        if path:
            ok = self.view.render_png(path)
            self.statusBar().showMessage(tr(f"已保存 {Path(path).name}") if ok else tr("保存失败"))

    def _display_channels(self, mode: str) -> np.ndarray:
        assert self.img is not None
        if self.img.stack is None or mode == "max":
            return self.img.channels
        key = (mode, self.z_slider.value() if mode == "plane" else None)
        if self._planes_cache.get("key") != key:
            self._planes_cache = {"key": key, "data": self.img.planes(self.z_slider.value() if mode == "plane" else mode)}
        return self._planes_cache["data"]

    # -- z-stacks ----------------------------------------------------------------------------------

    def _build_z_bar(self) -> QWidget:
        """Under the image, for a z-stack: how to look at it, and the plane."""
        bar = self.z_bar = QWidget()
        bar.setObjectName("zBar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 4, 8, 4)
        self.z_mode = QComboBox()
        for key, label in (("max", tr("最大强度投影")), ("mean", tr("平均投影")), ("plane", tr("单层")), ("ortho", tr("正交视图（XY / XZ / YZ）")),
                           ("project", tr("三维投影（拖动转动）")), ("stereo", tr("红青立体"))):  # fmt: skip
            self.z_mode.addItem(label, key)
        self.z_mode.setToolTip(tr("z-stack 怎么看：投影、单层、正交视图（点图像设交叉点）、转动的三维投影，或红青立体（戴红青眼镜）。只影响显示"))
        self.z_mode.currentIndexChanged.connect(lambda _i: self._z_mode_changed())
        h.addWidget(self.z_mode)
        h.addWidget(QLabel("Z"))
        self.z_slider = QSlider(Qt.Orientation.Horizontal)
        self.z_slider.setMinimum(0)
        self.z_slider.valueChanged.connect(lambda _v: self._z_moved())
        h.addWidget(self.z_slider, 1)
        self.z_label = QLabel("")
        self.z_label.setMinimumWidth(110)
        h.addWidget(self.z_label)
        self.z_swap = QCheckBox(tr("左右互换"))
        self.z_swap.setToolTip(tr("红青立体看起来前后反了时，交换左右两眼的图"))
        self.z_swap.toggled.connect(lambda on: self.volume_view.set_swap(on))
        h.addWidget(self.z_swap)
        bar.hide()
        return bar

    def _setup_z(self, img: FluoImage) -> None:
        self._volume = None
        self._planes_cache: dict[str, Any] = {}
        self._shown = None
        has = img.stack is not None
        self.z_bar.setVisible(has)
        self.analyse_row.setVisible(has)
        if not has:
            self.image_stack.setCurrentWidget(self.view)
            self.view.allow_overlays(True)
            return
        nz = img.stack.shape[1]
        self._cross = (img.shape[0] // 2, img.shape[1] // 2)
        for w in (self.z_mode, self.z_slider, self.analyse_combo):
            w.blockSignals(True)
        self.z_mode.setCurrentIndex(0)
        self.analyse_combo.setCurrentIndex(0)
        self.z_slider.setMaximum(nz - 1)
        self.z_slider.setValue(nz // 2)
        for w in (self.z_mode, self.z_slider, self.analyse_combo):
            w.blockSignals(False)
        self._z_controls()

    def _z_controls(self) -> None:
        mode = self.z_mode.currentData()
        self.z_slider.setEnabled(mode in ("plane", "ortho"))
        self.z_swap.setVisible(mode == "stereo")
        if self.img is not None and self.img.stack is not None:
            z = self.z_slider.value()
            depth = f" · {z * self.img.z_step:.2f} µm" if self.img.z_step else ""
            self.z_label.setText(f"{z + 1} / {self.img.stack.shape[1]}{depth}")

    def _z_mode_changed(self) -> None:
        self._z_controls()
        self._refresh_display()

    def _z_moved(self) -> None:
        self._z_controls()
        if self.z_mode.currentData() in ("plane", "ortho"):
            self._refresh_display()
        if self.analyse_combo.currentData() == "plane" and self.result is not None:
            self._stale = True
            self._update_step_summaries()
            self.statusBar().showMessage(tr("分析用的是运行时的那一层；换了层，要重新运行才会测这一层"))

    def _picture_clicked(self, y: int, x: int) -> None:
        """Orthogonal views: a click in XY moves the crossing; in XZ or YZ, also the plane."""
        if self.img is None or self.img.stack is None or self.z_mode.currentData() != "ortho":
            return
        from vexel.packs.fluo.volume import z_ratio

        ny, nx = self.img.shape
        ratio, _k = z_ratio(self.img.pixel_size, self.img.z_step)
        cy, cx = self._cross
        if y < ny and x < nx:
            self._cross = (y, x)
        elif y >= ny + 4 and x < nx:
            self._cross = (cy, x)
            self.z_slider.setValue(int((y - ny - 4) / ratio))
        elif x >= nx + 4 and y < ny:
            self._cross = (y, cx)
            self.z_slider.setValue(int((x - nx - 4) / ratio))
        self._refresh_display()

    def _analysis_image(self) -> FluoImage:
        """What 运行 measures: for a z-stack, the projection or plane chosen under 分析用."""
        assert self.img is not None
        if self.img.stack is None or self.analyse_combo.currentData() in ("max", "3d"):
            return self.img
        how = self.z_slider.value() if self.analyse_combo.currentData() == "plane" else "mean"
        return self.img.analysed_as(how)

    def _analyse_3d(self) -> bool:
        return self.img is not None and self.img.stack is not None and self.analyse_combo.currentData() == "3d"

    def _labels_2d(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """A 3D result's (cells, nuclei) for the 2D picture shown: the plane in 单层, else the
        object nearest the top of the stack at each pixel."""
        from vexel.packs.fluo.seg3d import project_labels

        assert self.result is not None
        seg = self.result.segmentation
        cells = seg.cells if seg.cells is not None else seg.nuclei
        nuclei = seg.nuclei if seg.cells is not None else None
        if self.z_mode.currentData() == "plane":
            z = self.z_slider.value()
            return cells[z], None if nuclei is None else nuclei[z]
        key = ("proj", self._result_serial)
        if self._planes_cache.get("labels_key") != key:
            self._planes_cache["labels_key"] = key
            self._planes_cache["labels"] = (project_labels(cells), None if nuclei is None else project_labels(nuclei))
        return self._planes_cache["labels"]

    def _show_result_labels(self) -> None:
        """Outlines of the result on the picture shown; a 3D result's objects also in the turned view."""
        if self.result is None:
            return
        seg = self.result.segmentation
        if self.result.dims != 3:
            self.view.set_outlines(seg.cells, seg.nuclei if seg.cells is not None else None)
            return
        cells, nuclei = self._labels_2d()
        self.view.set_outlines(cells, nuclei)
        if self.image_stack.currentWidget() is self.volume_view and self._volume is not None:
            lab = seg.cells if seg.cells is not None else seg.nuclei
            if self._labels_in_3d != self._result_serial:
                self._labels_in_3d = self._result_serial
                self.volume_view.set_labels(lab)

    def _analysis_choice_changed(self) -> None:
        if self.result is not None:
            self._clear_results()
            self.statusBar().showMessage(tr("分析用的图换了，原来的结果已移除；重新运行"))
        if self.analyse_combo.currentData() == "plane" and self.z_mode.currentData() not in ("plane", "ortho"):
            self.z_mode.setCurrentIndex(self.z_mode.findData("plane"))  # show the plane that will be measured

    def _hover(self, y: int, x: int) -> None:
        if self.img is None:
            return
        shown = self._shown if getattr(self, "_shown", None) is not None else self.img.channels
        if y >= shown.shape[1] or x >= shown.shape[2]:
            return
        vals = "  ".join(f"{n} {shown[i, y, x]:.0f}" for i, n in enumerate(self.img.names))
        cell = ""
        if self.result is not None:
            lab = self.result.segmentation.cells if self.result.segmentation.cells is not None else self.result.segmentation.nuclei
            if lab is not None and lab.ndim == 3:
                lab = self._labels_2d()[0]
            if lab is not None and y < lab.shape[0] and x < lab.shape[1] and lab[y, x]:
                cell = tr(f"  细胞 {int(lab[y, x])}")
        self.statusBar().showMessage(f"x {x}  y {y}   {vals}{cell}")

    # -- roles and workflow ----------------------------------------------------------------------------

    def roles(self) -> tuple[int | None, int | None, list[int]]:
        keys = [r["role"].currentData() for r in self.channel_rows]
        nuc = next((i for i, k in enumerate(keys) if k == "nuclear"), None)
        cyto = next((i for i, k in enumerate(keys) if k == "cytoplasm"), None)
        return nuc, cyto, [i for i, k in enumerate(keys) if k == "marker"]

    def set_role(self, channel: int, role: str) -> None:
        self.channel_rows[channel]["role"].setCurrentIndex([r[0] for r in ROLES].index(role))

    def _roles_changed(self) -> None:
        if self.workflow is not None:
            self._refresh_workflow()
            if self.result is not None:
                self._stale = True
                self._update_step_summaries()
                self.notes_label.setText(tr("通道用途已改变：点“运行”更新结果"))

    def _unchoose_workflow(self) -> None:
        self.workflow = None
        self._method_chosen = False
        self.settings = None
        self.changes = []
        for b in self.workflow_buttons.values():
            b.setChecked(False)
        self.workflow_label.setText(tr("先选择一个工作流程"))
        self.workflow_info.set_text("")
        self.run_button.setEnabled(False)
        self.choice_box.hide()

    def choose_workflow(self, key: str) -> bool:
        """Choose a workflow; switching from another one with results asks before removing them."""
        if self.img is None:
            self.workflow_buttons[key].setChecked(False)
            return False
        if key == self.workflow:
            self.workflow_buttons[key].setChecked(True)
            return True
        if self.result is not None and self.workflow is not None:
            old, new = tr(an.WORKFLOWS[self.workflow].name), tr(an.WORKFLOWS[key].name)
            if not self._ask(tr("切换工作流程"), tr(f"切换到“{new}”会移除“{old}”的结果。继续吗？")):
                for k, b in self.workflow_buttons.items():
                    b.setChecked(k == self.workflow)
                return False
            self._clear_results()
        self.workflow = key
        self._method_chosen = True
        self._update_step_summaries()
        self.steps.open("fluo_analysis")
        for k, b in self.workflow_buttons.items():
            b.setChecked(k == key)
        try:
            self._refresh_workflow()
        except ValueError as e:  # e.g. colocalisation with one marker channel
            msg = str(e)
            self._tell(tr("共定位需要细胞核以外的两个通道") if "colocalisation" in msg else tr("斑点计数需要细胞核以外的标记通道") if "spot" in msg
                       else tr("活/死染色需要细胞核以外的活细胞染料和死细胞染料两个通道") if "live/dead" in msg else msg)  # fmt: skip
            self._unchoose_workflow()
            return False
        return True

    def _refresh_workflow(self) -> None:
        if self.workflow is None or self.img is None:
            return
        nuc, cyto, markers = self.roles()
        s = an.workflow_settings(self.workflow, self.img, nuclear=nuc, cytoplasm=cyto, markers=markers)
        if self.workflow == "spots" and self.spot_choice in self.img.names:
            s.spots = {self.spot_choice: 1.5}
        if self.workflow == "coloc" and self.coloc_choice and all(c in self.img.names for c in self.coloc_choice):
            s.coloc = [self.coloc_choice]  # kept even when both are the same channel: Run says why it cannot
        if self.workflow == "viability" and self.viability_choice and all(c in self.img.names for c in self.viability_choice):
            s.viability = {"live": self.viability_choice[0], "dead": self.viability_choice[1]}
        self.changes = []
        if self.adapt_act.isChecked():
            s, self.changes = an.adapt(s, self.img)
        self.settings = s
        self._settings_to_widgets(s)
        w = an.WORKFLOWS[self.workflow]
        self.workflow_label.setText(tr(f"工作流程：{w.name}") + ("" if not self.changes else tr("（已按图像调整）")))
        info = tr(w.description)
        if self.changes:
            info += "\n\n" + tr("按这张图调整：") + "\n" + "\n".join("· " + tr(c.text()) for c in self.changes)
        if nuc is None and cyto is None:
            info += "\n\n" + tr("没有细胞核或胞质通道：请在“通道”里指定用途")
        self.workflow_info.set_text(info)
        self.choice_box.setVisible(self.workflow in ("spots", "coloc", "viability"))
        self.viability_row.setVisible(self.workflow == "viability")
        self.choice_box.layout().labelForField(self.viability_row).setVisible(self.workflow == "viability")
        self.coloc_row.setVisible(self.workflow == "coloc")
        self.choice_box.layout().labelForField(self.coloc_row).setVisible(self.workflow == "coloc")
        self.spot_combo.setVisible(self.workflow == "spots")
        self.choice_box.layout().labelForField(self.spot_combo).setVisible(self.workflow == "spots")
        self.run_button.setEnabled(self._method_chosen and (nuc is not None or cyto is not None))

    def _settings_to_widgets(self, s: an.Settings) -> None:
        assert self.img is not None
        self.method_combo.setCurrentIndex(max(0, [m[0] for m in METHODS].index(s.method)))
        self.diameter_spin.setValue(s.diameter or 0)
        self.expand_spin.setValue(s.expand)
        self.bg_spin.setValue(s.background_radius or 0)
        self.offset_box.setChecked(s.offset_auto)
        self.gate_edit.setText(", ".join(k if v == "otsu" else f"{k}={v}" for k, v in s.gates.items()))
        for combo in (self.coloc_a, self.coloc_b, self.spot_combo, self.live_combo, self.dead_combo):
            combo.blockSignals(True)
        if s.viability:
            self.live_combo.setCurrentText(s.viability["live"])
            self.dead_combo.setCurrentText(s.viability["dead"])
        if s.coloc:
            self.coloc_a.setCurrentText(s.coloc[0][0])
            self.coloc_b.setCurrentText(s.coloc[0][1])
        self.random_spin.setValue(s.coloc_random)
        self.ring_spin.setValue(s.ring_um or 0)
        self.mad_spin.setValue(s.mad_k)
        if s.bit_depth_override and self.bit_combo.findData(s.bit_depth_override) >= 0:  # a recipe that names the camera
            self.bit_combo.setCurrentIndex(self.bit_combo.findData(s.bit_depth_override))
        if s.spots:
            name, sigma = next(iter(s.spots.items()))
            self.spot_combo.setCurrentText(name)
            self.spot_spin.setValue(sigma)
        else:
            self.spot_spin.setValue(1.5)
        for combo in (self.coloc_a, self.coloc_b, self.spot_combo, self.live_combo, self.dead_combo):
            combo.blockSignals(False)

    def _channel_choice_changed(self, what: str) -> None:
        if what == "spots":
            self.spot_choice = self.spot_combo.currentText() or None
        elif what == "viability":
            self.viability_choice = (self.live_combo.currentText(), self.dead_combo.currentText())
        else:
            self.coloc_choice = (self.coloc_a.currentText(), self.coloc_b.currentText())
        if self.workflow is not None:
            self._refresh_workflow()
            if self.result is not None:
                self._stale = True
                self._update_step_summaries()
                self.notes_label.setText(tr("通道用途已改变：点“运行”更新结果"))

    def current_settings(self) -> an.Settings:
        """The workflow's settings with the expert fields applied (they show the adapted values)."""
        assert self.img is not None and self.settings is not None and self.workflow is not None
        nuc, cyto, _ = self.roles()
        s = an.Settings.from_dict(self.settings.to_dict())
        s.nuclear, s.cytoplasm = nuc, (None if self.workflow == "nuclei" else cyto)
        s.method = self.method_combo.currentData()
        s.diameter = self.diameter_spin.value() or None
        s.expand = self.expand_spin.value()
        s.background_radius = self.bg_spin.value() or None
        s.offset_auto = self.offset_box.isChecked()
        if self.workflow == "positivity":
            gates: dict[str, Any] = {}
            for part in self.gate_edit.text().split(","):
                name, _, val = part.strip().partition("=")
                if name:
                    gates[self.img.names[self.img.index(name)]] = float(val) if val.strip() else "otsu"
            s.gates = gates
        if self.workflow == "coloc":
            s.coloc = [(self.coloc_a.currentText(), self.coloc_b.currentText())]
        if self.workflow == "viability":
            s.viability = {**(s.viability or {}), "live": self.live_combo.currentText(), "dead": self.dead_combo.currentText()}
            stains = {self.img.index(s.viability["live"]), self.img.index(s.viability["dead"])}
            if s.nuclear in stains or (self.settings.nuclear is None and s.nuclear is not None and self.img.n_channels == 2):
                s.nuclear = None  # a two-colour kit: cells from the live stain, dead cells from the dead stain's nuclei
                s.cytoplasm = self.img.index(s.viability["live"])
        s.coloc_random = self.random_spin.value()
        s.ring_um = self.ring_spin.value() or None
        s.mad_k = self.mad_spin.value()
        s.bit_depth_override = self.bit_combo.currentData() if not self.bit_row.isHidden() else None
        if self.workflow == "spots":
            s.spots = {self.spot_combo.currentText(): self.spot_spin.value()}
        m = self._mixing()
        s.mixing = None if np.allclose(m, np.eye(len(m))) else m.tolist()
        return s

    def open_mixing_dialog(self, controls: dict[int, str] | None = None, *, accept: bool | None = None) -> Any:
        """串扰校正 → 用单染对照计算…. For tests and scripts: ``controls`` pre-fills the images;
        ``accept=True`` computes and applies without showing the dialog, ``accept=False`` returns
        the dialog without showing it; None (the menu) shows it and waits."""
        from vexel.ui.fluo_mixing import MixingDialog

        if self.img is None:
            return None
        dlg = MixingDialog(self.img.names, self)
        for i, p in (controls or {}).items():
            dlg.set_control(i, p)
        if accept:
            if dlg.compute() is not None:
                self.set_mixing(dlg.matrix, tr("单染对照"))
            return dlg
        if accept is False:
            return dlg
        if dlg.exec() and dlg.matrix is not None:
            self.set_mixing(dlg.matrix, tr("单染对照"))
        return dlg

    def set_mixing(self, m: Any, source: str = "") -> None:
        """Put a mixing matrix (channels × dyes) into the settings; the identity means none."""
        m = np.asarray(m, np.float64)
        n = self.mixing_table.rowCount()
        if m.shape != (n, n):
            return
        for r in range(n):
            for c in range(n):
                self.mixing_table.setItem(r, c, QTableWidgetItem(f"{m[r, c]:.4g}"))
        self._mixing_source = source
        self._show_mixing_status()
        if self.result is not None:
            self._stale = True
            self.notes_label.setText(tr("串扰校正已改变：点“运行”更新结果"))
        self._update_step_summaries()

    def _show_mixing_status(self) -> None:
        if self.img is None:
            return
        m = self._mixing()
        if np.allclose(m, np.eye(len(m))):
            self.mixing_status.setText(tr("未校正"))
            return
        off = m - np.eye(len(m))
        r, c = np.unravel_index(int(np.argmax(off)), off.shape)
        src = getattr(self, "_mixing_source", "") or tr("手填")
        self.mixing_status.setText(tr(f"已校正（{src}）：最大 {self.img.names[c]} → {self.img.names[r]} {off[r, c]:.1%}"))

    def _mixing(self) -> np.ndarray:
        n = self.mixing_table.rowCount()
        m = np.eye(n)
        for r in range(n):
            for c in range(n):
                it = self.mixing_table.item(r, c)
                try:
                    m[r, c] = float(it.text()) if it else (1.0 if r == c else 0.0)
                except ValueError:
                    pass
        return m

    # -- models ----------------------------------------------------------------------------------------

    def _show_models(self) -> None:
        ok, why = models.available("cellsam")
        if ok:
            text = tr("CellSAM（仅限非商业学术使用）已启用")
        else:
            others = [m for m in ("stardist", "instanseg") if models.available(m)[0]]
            fallback = " + ".join(models.MODELS[m].name for m in others) if others else tr("经典方法")
            text = tr(f"CellSAM 未启用（{why}）；现在使用：{fallback}")
        self.model_label.setText(text)

    def cellsam_dialog(self) -> None:
        d = CellSamDialog(self)
        if d.exec():
            d.apply()
        self._show_models()

    # -- running ---------------------------------------------------------------------------------------

    def run(self, wait: bool = False) -> bool:
        if self.img is None or not self._method_chosen or self.workflow is None:
            return False
        if self._thread is not None:
            return False
        try:
            s = self.current_settings()
        except (KeyError, IndexError, ValueError) as e:
            self._tell(tr("参数") + f": {e}")
            return False
        if s.coloc and s.coloc[0][0] == s.coloc[0][1]:
            self._tell(tr("共定位需要两个不同的通道"))
            return False
        in_3d = self._analyse_3d()
        if in_3d and (s.spots or s.coloc):
            self._tell(tr(an.NOT_IN_3D))
            return False
        runner = an.run_3d if in_3d else an.run
        name = tr(an.WORKFLOWS[self.workflow].name)
        step = lambda t: self.task_bar.progress("analyze", 0, text=tr(t) if tr(t).startswith(name) else f"{name} · {tr(t)}")  # noqa: E731
        self.task_bar.begin("analyze", f"{name} · {tr('开始')}", repaint=wait)
        self.run_button.setEnabled(False)
        if wait:
            try:
                res = runner(self._analysis_image(), s, adapt_to_image=False, progress=step)
            except Exception as e:  # noqa: BLE001
                self._failed(f"{type(e).__name__}: {e}")
                return False
            self._done(res)
            return True
        self._job = _Job(self._analysis_image(), s, runner)
        self._thread = QThread(self)
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._job.step.connect(step)
        self._job.done.connect(self._done)
        self._job.failed.connect(self._failed)
        self._job.done.connect(self._thread.quit)
        self._job.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._thread_finished)
        self._thread.start()
        return True

    def _thread_finished(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        if self._job is not None:
            self._job.deleteLater()
        self._thread = None
        self._job = None

    def wait_for_job(self, timeout_ms: int = 120000) -> None:
        """Tests: wait until a background run has finished and its signals were handled."""
        from qtpy.QtCore import QCoreApplication, QElapsedTimer

        t = QElapsedTimer()
        t.start()
        while self._thread is not None and t.elapsed() < timeout_ms:
            QCoreApplication.processEvents()
            QThread.msleep(10)
        QCoreApplication.processEvents()

    def _failed(self, message: str) -> None:
        self.task_bar.end("analyze")
        self.run_button.setEnabled(self._method_chosen)
        self._tell(tr("分析失败") + f": {message}")

    def _done(self, res: an.Result) -> None:
        self.task_bar.end("analyze")
        self.run_button.setEnabled(self._method_chosen)
        self.result = res
        self._result_serial += 1
        self._stale = False
        seg = res.segmentation
        self._show_result_labels()
        spots = np.concatenate(list(res.spots.values())) if res.spots else None
        self.view.set_spots(spots)
        self._show_summary(res)
        self._show_cells(res)
        self.export_act.setEnabled(True)
        self.export_button.setEnabled(True)
        self._audit(
            "run_analysis",
            reason=str(self.workflow or "custom"),
            after={"cells": res.summary.get("cells"), "dims": res.dims, "segmentation": seg.used},
        )
        self.statusBar().showMessage(tr(f"{res.summary['cells']} 个细胞（{self._method_name(seg.used)}）"))
        if self.edit_btn.isChecked():
            self.edit_btn.setChecked(False)
        self.edit_box.setVisible(res.dims == 2)
        self._update_step_summaries()
        self.steps.open("fluo_results")

    def _method_name(self, used: str) -> str:
        parts = []
        for p in used.split("+"):
            p = p.strip()
            parts.append(models.MODELS[p].name if p in models.MODELS else tr({"classical": "经典方法", "classical nuclei": "经典方法（细胞核）"}.get(p, p)))
        return " + ".join(parts)

    def _show_summary(self, res: an.Result) -> None:
        rows: list[tuple[str, str]] = [(tr("细胞数"), str(res.summary["cells"])), (tr("分割方法"), self._method_name(res.segmentation.used))]
        if res.dims == 3:
            route = tr("三维分割") if res.summary.get("route") == "3d" else tr("逐层分割，跨层连接")
            rows[1] = (tr("分割方法"), f"{self._method_name(res.segmentation.used)}（{route}）")
            if "median_volume_um3" in res.summary:
                rows.append((tr("细胞体积中位数"), f"{res.summary['median_volume_um3']:.0f} µm³"))
            else:
                rows.append((tr("细胞体积中位数"), tr(f"{res.summary.get('median_volume_vox', 0):.0f} 体素")))
        elif "median_area_um2" in res.summary:
            rows.append((tr("细胞面积中位数"), f"{res.summary['median_area_um2']:.1f} µm²"))
        else:
            rows.append((tr("细胞面积中位数"), tr(f"{res.summary.get('median_area_px', 0):.0f} 像素")))
        via = res.summary.get("viability")
        if via:
            rows.append((tr("存活率"), f"{via['viability']:.1%}" if via["viability"] == via["viability"] else "—"))
            rows += [(tr("活细胞"), f"{via['live']:.0f}"), (tr("死细胞"), f"{via['dead']:.0f}")]
            if via["double"]:
                rows.append((tr("两种染料都有（濒死，算死）"), f"{via['double']:.0f}"))
            if via["unstained"]:
                rows.append((tr("两种染料都没有（不计入）"), f"{via['unstained']:.0f}"))
        pos = res.summary.get("positivity", {})
        for k, v in pos.items():
            if k.endswith("fraction"):
                rows.append((k.replace(" fraction", ""), f"{v:.1%}"))
        for k, v in res.summary.items():
            if k.endswith("_median_nc_ratio") and self.workflow == "translocation":
                rows.append((tr(f"{k.replace('_median_nc_ratio', '')} 核质比（中位数）"), f"{v:.2f}"))
            if k.endswith("_spots_per_cell"):
                rows.append((tr(f"{k.replace('_spots_per_cell', '')} 每个细胞的斑点"), f"{v:.2f}"))
        notes = []
        model_reasons = ""
        for key, co in res.coloc.items():
            a, b = key.split("|")
            rows += [(f"Pearson {a}/{b}", f"{co.pearson:.3f}"), (f"Manders M1 ({a})", f"{co.m1:.3f}"), (f"Manders M2 ({b})", f"{co.m2:.3f}")]
            if co.p_value is not None:
                rows.append((tr("Costes 随机化 p"), f"{co.p_value:.3g}"))
            if not co.costes:
                notes.append(tr(an.COSTES_NOTE))
        if res.summary.get("z_note"):
            notes.append(tr(res.summary["z_note"]))
        if res.summary.get("saturated_cells"):
            notes.append(tr(f"{res.summary['saturated_cells']} 个细胞含饱和像素：它们的强度偏低"))
        if res.segmentation.note and res.segmentation.used == "classical":
            reasons = "\n".join(tr(r) for r in res.segmentation.note.split("；") if r)
            notes.append(tr("用经典方法分割：没有可用的分割模型（把鼠标放在这里查看原因）。"))
            model_reasons = reasons
        self.summary_table.setRowCount(len(rows))
        for r, (k, v) in enumerate(rows):
            self.summary_table.setItem(r, 0, QTableWidgetItem(k))
            self.summary_table.setItem(r, 1, QTableWidgetItem(v))
        self.notes_label.setText("\n".join(notes))
        self.notes_label.setToolTip(tr("模型没有用上的原因：") + "\n" + model_reasons if model_reasons else "")

    def _show_cells(self, res: an.Result) -> None:
        df = res.cells
        cols = [c for c in df.columns if c not in ("perimeter_px", "major_px", "minor_px")]
        n = min(len(df), MAX_TABLE_ROWS)
        self.cell_table.setColumnCount(len(cols))
        self.cell_table.setRowCount(n)
        self.cell_table.setHorizontalHeaderLabels([column_label(c) for c in cols])
        for c, name in enumerate(cols):
            self.cell_table.horizontalHeaderItem(c).setToolTip(tr("导出的 CSV 中的列名：") + name)
        values = df[cols].head(n).to_numpy()
        for r in range(n):
            for c, v in enumerate(values[r]):
                text = f"{v:.4g}" if isinstance(v, (float, np.floating)) else tr(STATE_LABELS[v]) if cols[c] == "state" and v in STATE_LABELS else str(v)
                self.cell_table.setItem(r, c, QTableWidgetItem(text))

    def _clear_results(self) -> None:
        if self.edit_btn.isChecked():
            self.edit_btn.setChecked(False)
        self.edit_box.hide()
        self.result = None
        self._stale = False
        self.view.clear_results()
        self.volume_view.set_labels(None)
        self._labels_in_3d = 0
        self.summary_table.setRowCount(0)
        self.cell_table.setRowCount(0)
        self.cell_table.setColumnCount(0)
        self.notes_label.setText("")
        self.export_act.setEnabled(False)
        self.export_button.setEnabled(False)
        self._update_step_summaries()

    # -- export ----------------------------------------------------------------------------------------

    def _export_dialog(self) -> None:
        if self.result is None:
            return
        default = str(Path(self.path).with_suffix(".cells.csv")) if self.path else "cells.csv"
        path, _ = QFileDialog.getSaveFileName(self, tr("导出 CSV"), default, "CSV (*.csv)")
        if path:
            self.export_csv(path)

    def export_csv(self, path: str | Path) -> Path:
        """The per-cell table, plus ``<name>.summary.json`` with the summary, settings and corrections."""
        assert self.result is not None
        p = Path(path)
        self.result.cells.to_csv(p, index=False)
        if self.result.dims == 3:  # the 3D objects, for Fiji, napari or another program
            import tifffile

            seg = self.result.segmentation
            lab = seg.cells if seg.cells is not None else seg.nuclei
            dt = np.uint16 if lab.max() < 65536 else np.uint32
            tifffile.imwrite(p.with_suffix(".labels.tif"), lab.astype(dt), imagej=dt == np.uint16, metadata={"axes": "ZYX"})
        meta = {"image": self.path, "workflow": self.workflow, "summary": self.result.summary, "settings": self.result.settings.to_dict(),
                "adjusted": [c.text() for c in self.changes], "corrections": self.result.prep_log}  # fmt: skip
        p.with_suffix(".summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        self.statusBar().showMessage(tr(f"已导出 {p.name}"))
        return p

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(5000)
        super().closeEvent(event)

    # -- timepoint / scene bar, manual mask editing & synced channel comparison (P2 M2.1) ------------

    def _build_ts_bar(self) -> QWidget:
        bar = self.ts_bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(8)
        self.t_prefix = QLabel(tr("时间帧 T"))
        self.t_slider = QSlider(Qt.Orientation.Horizontal)
        self.t_slider.setMinimum(0)
        self.t_slider.valueChanged.connect(self._timepoint_changed)
        self.t_label = QLabel("1 / 1")
        self.scene_prefix = QLabel(tr("视野"))
        self.scene_combo = QComboBox()
        self.scene_combo.currentIndexChanged.connect(self._scene_changed)
        for w in (self.t_prefix, self.t_slider, self.t_label, self.scene_prefix, self.scene_combo):
            lay.addWidget(w)
        lay.addStretch(1)
        bar.hide()
        return bar

    def _setup_ts(self, img: FluoImage) -> None:
        has_t = int(getattr(img, "n_timepoints", 1)) > 1
        scenes = list(getattr(img, "scenes", []) or [])
        has_s = len(scenes) > 1
        self.t_prefix.setVisible(has_t)
        self.t_slider.setVisible(has_t)
        self.t_label.setVisible(has_t)
        if has_t:
            self.t_slider.blockSignals(True)
            self.t_slider.setRange(0, img.n_timepoints - 1)
            self.t_slider.setValue(int(img.timepoint))
            self.t_slider.blockSignals(False)
            self.t_label.setText(f"{img.timepoint + 1} / {img.n_timepoints}")
        self.scene_prefix.setVisible(has_s)
        self.scene_combo.setVisible(has_s)
        if has_s:
            self.scene_combo.blockSignals(True)
            self.scene_combo.clear()
            for sc in scenes:
                self.scene_combo.addItem(sc, sc)
            self.scene_combo.blockSignals(False)
        self.ts_bar.setVisible(has_t or has_s)

    def _timepoint_changed(self, t_idx: int) -> None:
        if self.img is None:
            return
        self.t_label.setText(f"{t_idx + 1} / {self.img.n_timepoints}")
        if self.path and Path(self.path).is_file():
            scene = self.scene_combo.currentData() if self.scene_combo.count() > 1 else None
            nxt = read(self.path, timepoint=int(t_idx), scene=scene)
            self.set_image(nxt, self.path)
            self._audit("switch_timepoint", after={"timepoint": int(t_idx)})

    def _scene_changed(self, _idx: int) -> None:
        if self.img is None or not self.path or not Path(self.path).is_file():
            return
        scene = self.scene_combo.currentData()
        if scene is None:
            return
        t_idx = self.t_slider.value() if self.t_slider.isVisible() else 0
        nxt = read(self.path, scene=scene, timepoint=int(t_idx))
        self.set_image(nxt, self.path)
        self._audit("switch_scene", after={"scene": str(scene)})

    def _active_label_plane(self, target: str = "cells") -> tuple[np.ndarray, int | None]:
        if self.result is None:
            raise RuntimeError("No analysis result loaded for mask editing")
        seg = self.result.segmentation
        arr = seg.cells if (target == "cells" and seg.cells is not None) else seg.nuclei
        if arr is None:
            raise RuntimeError(f"Segmentation target {target!r} is empty")
        if arr.ndim == 3:
            z = int(self.z_slider.value()) if hasattr(self, "z_slider") else 0
            z = min(max(0, z), arr.shape[0] - 1)
            return arr[z], z
        return arr, None

    def _after_mask_edit_refresh(self) -> None:
        if self.result is None:
            return
        seg = self.result.segmentation
        lab = seg.cells if seg.cells is not None else seg.nuclei
        if lab is not None:
            n_ids = int(len(np.unique(lab)) - (1 if 0 in lab else 0))
            self.result.summary["cells"] = n_ids
        self._result_serial += 1
        self._refresh_display()

    def edit_mask_paint(self, rr: Any, cc: Any, label_id: int | None = None, *, target: str = "cells") -> int:
        """Paint pixels (rr, cc) onto the active 2D or Z-slice segmentation mask (undoable + audited)."""
        self.push_undo("mask_paint")
        plane, z = self._active_label_plane(target)
        seg = self.result.segmentation  # type: ignore[union-attr]
        full = seg.cells if (target == "cells" and seg.cells is not None) else seg.nuclei
        lid = int(label_id) if label_id is not None else int(full.max()) + 1
        plane[rr, cc] = lid
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "paint", "target": target, "label_id": lid, "z": z, "n_pixels": int(np.asarray(rr).size)})
        return lid

    def edit_mask_erase(self, rr: Any, cc: Any, *, target: str = "cells") -> None:
        """Erase pixels (rr, cc) to background (0) on the active 2D or Z-slice mask."""
        self.push_undo("mask_erase")
        plane, z = self._active_label_plane(target)
        plane[rr, cc] = 0
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "erase", "target": target, "z": z, "n_pixels": int(np.asarray(rr).size)})

    def edit_mask_delete(self, label_id: int, *, target: str = "cells") -> None:
        """Delete an entire cell/nucleus instance across the active 2D/3D mask."""
        self.push_undo("mask_delete")
        seg = self.result.segmentation  # type: ignore[union-attr]
        full = seg.cells if (target == "cells" and seg.cells is not None) else seg.nuclei
        assert full is not None
        full[full == int(label_id)] = 0
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "delete", "target": target, "label_id": int(label_id)})

    def edit_mask_merge(self, label_ids: list[int], *, target: str = "cells") -> int:
        """Merge multiple instance IDs into the smallest positive ID."""
        ids = sorted({int(i) for i in label_ids if int(i) > 0})
        if len(ids) < 2:
            raise ValueError("edit_mask_merge requires at least 2 positive label IDs")
        self.push_undo("mask_merge")
        seg = self.result.segmentation  # type: ignore[union-attr]
        full = seg.cells if (target == "cells" and seg.cells is not None) else seg.nuclei
        assert full is not None
        keep = ids[0]
        for other in ids[1:]:
            full[full == other] = keep
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "merge", "target": target, "merged": ids, "kept": keep})
        return keep

    def edit_mask_split(self, label_id: int, split_mask: np.ndarray, *, target: str = "cells") -> int:
        """Split ``label_id`` on the active plane where boolean ``split_mask`` is True into a new ID."""
        self.push_undo("mask_split")
        plane, z = self._active_label_plane(target)
        seg = self.result.segmentation  # type: ignore[union-attr]
        full = seg.cells if (target == "cells" and seg.cells is not None) else seg.nuclei
        assert full is not None
        new_id = int(full.max()) + 1
        plane[(plane == int(label_id)) & np.asarray(split_mask, dtype=bool)] = new_id
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "split", "target": target, "from_id": int(label_id), "new_id": new_id, "z": z})
        return new_id

    def open_sync_channels_view(self) -> Any:
        """Open a multi-channel side-by-side comparison dialog synchronized by CanvasSyncGroup."""
        from qtpy.QtWidgets import QGraphicsScene, QGraphicsView

        from vexel.ui.shared.pyramid_canvas import _array_to_pixmap
        from vexel.ui.shared.sync_canvas import CanvasSyncGroup

        if self.img is None:
            return None
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("多通道同步对比"))
        dlg.resize(960, 460)
        lay = QHBoxLayout(dlg)
        group = CanvasSyncGroup()
        views: list[QGraphicsView] = []
        planes = self._shown if self._shown is not None else self.img.channels
        for i, name in enumerate(self.img.names):
            box = QVBoxLayout()
            box.addWidget(QLabel(name))
            v = QGraphicsView(dlg)
            sc = QGraphicsScene(v)
            lo, hi = self.ranges[i] if i < len(self.ranges) else (float(planes[i].min()), float(planes[i].max()))
            sc.addPixmap(_array_to_pixmap(planes[i], (lo, hi, 1.0)))
            v.setScene(sc)
            group.add(v)
            views.append(v)
            box.addWidget(v, 1)
            lay.addLayout(box, 1)
        dlg._sync_group = group  # type: ignore[attr-defined]
        dlg._views = views  # type: ignore[attr-defined]
        self._sync_channels_dialog = dlg
        return dlg

    def open_qc_audit(self) -> Any:
        """Open the interactive Audit Trail / MSA / SPC compliance dialog for the current fluorescence image."""
        from vexel.ui.shared.qc_audit_dialog import QcAuditDialog

        trail = self.audit_trail()
        dlg = QcAuditDialog(self, audit_path=trail.path if trail is not None else None)
        self._qc_audit_dialog = dlg
        return dlg


__all__ = ["CellSamDialog", "FluoWindow"]
