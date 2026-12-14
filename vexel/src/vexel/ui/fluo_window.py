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
from qtpy.QtGui import QColor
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

    def __init__(self, img: FluoImage, settings: an.Settings) -> None:
        super().__init__()
        self.img = img
        self.settings = settings

    def run(self) -> None:
        try:
            res = an.run(self.img, self.settings, adapt_to_image=False, progress=self.step.emit)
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
    "nucleus_area_px": "核面积（像素）", "nucleus_area_um2": "核面积（µm²）", "nucleus_fraction": "核占细胞面积",
    "saturated": "含饱和像素",
}
_CHANNEL_SUFFIXES = (  # longest first
    ("_cytoplasm_mean", "胞质平均"), ("_nucleus_mean", "核平均"), ("_saturated_px", "饱和像素"), ("_integrated", "积分强度"),
    ("_nc_ratio", "核质比"), ("_positive", "阳性"), ("_pearson", "Pearson"), ("_median", "中位数"), ("_spots", "斑点数"),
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
        fm.addSeparator()
        fm.addAction(tr("关闭窗口")).triggered.connect(self.close)
        vm = mb.addMenu(tr("视图"))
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
        self.outline_act = vm.addAction(tr("显示轮廓"))
        self.outline_act.setCheckable(True)
        self.outline_act.setChecked(True)
        self.outline_act.toggled.connect(lambda on: self.view.set_layers(outlines=on))
        self.spots_act = vm.addAction(tr("显示斑点"))
        self.spots_act.setCheckable(True)
        self.spots_act.setChecked(True)
        self.spots_act.toggled.connect(lambda on: self.view.set_layers(spots=on))
        fit = vm.addAction(tr("适合窗口"))
        fit.setShortcut("Ctrl+0")
        fit.triggered.connect(lambda: self.view.fit())

    def _build(self) -> None:
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        self.view = FluoView()
        self.view.hovered.connect(self._hover)
        ll.addWidget(self.view, 1)
        self.task_bar = TaskBar()
        ll.addWidget(self.task_bar)
        split.addWidget(left)

        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setSpacing(10)
        # channels
        box, self.channels_info = with_info(heading(tr("通道")), tr(
            "每个通道一种颜色叠加显示；勾选决定是否显示。“用途”告诉分析哪个通道是细胞核染色（DAPI、Hoechst）、"
            "哪个是胞质或细胞膜（用来找细胞边界），其余是要测量的标记。显示范围只影响显示，不影响测量。"))  # fmt: skip
        pl.addWidget(box)
        self.channels_grid = QGridLayout()
        self.channels_grid.setHorizontalSpacing(6)
        cw = QWidget()
        cw.setLayout(self.channels_grid)
        pl.addWidget(cw)
        self.image_label = muted("")
        self.image_label.setWordWrap(True)
        pl.addWidget(self.image_label)

        # Mask fill opacity control (matches Web 0-95%, default 60%)
        op_row = QHBoxLayout()
        op_row.setContentsMargins(0, 0, 0, 0)
        op_row.addWidget(muted(tr("掩膜填充透明度")))
        self.fill_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.fill_opacity_slider.setRange(0, 95)
        init_pct = int(round(float(_config().get("fluo_mask_fill_opacity", DEFAULT_MASK_FILL_OPACITY)) * 100))
        self.fill_opacity_slider.setValue(max(0, min(95, init_pct)))
        self.fill_opacity_value = QLabel(f"{self.fill_opacity_slider.value()}%")
        self.fill_opacity_value.setMinimumWidth(36)
        self.view.set_fill_opacity(self.fill_opacity_slider.value() / 100.0)

        def _on_fill_opacity(val: int) -> None:
            self.fill_opacity_value.setText(f"{val}%")
            self.view.set_fill_opacity(val / 100.0)
            _set_config("fluo_mask_fill_opacity", round(val / 100.0, 2))

        self.fill_opacity_slider.valueChanged.connect(_on_fill_opacity)
        op_row.addWidget(self.fill_opacity_slider, 1)
        op_row.addWidget(self.fill_opacity_value)
        pl.addLayout(op_row)

        # workflows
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
        self.mixing_table = QTableWidget(0, 0)
        self.mixing_table.setMaximumHeight(150)
        self.mixing_table.setToolTip(tr("串扰系数：第 i 行第 j 列是染料 j 的光进入通道 i 的比例（对角线为 1）。用单染对照测得，或 vexel fluo 命令行计算"))
        ef.addRow(tr("串扰校正"), self.mixing_table)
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
        pl.addWidget(heading(tr("结果")))
        self.notes_label = QLabel("")
        self.notes_label.setWordWrap(True)
        self.notes_label.setStyleSheet("color: #f59e0b;")
        pl.addWidget(self.notes_label)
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
        pl.addStretch(1)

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
        self.spot_choice = None
        self.coloc_choice = None
        self._unchoose_workflow()
        self._clear_results()
        self.ranges = [auto_range(ch) for ch in img.channels]
        self._build_channel_rows()
        self._fill_channel_combos()
        px = f"{img.pixel_size:.4g} µm" if img.pixel_size else tr("未标定")
        z = tr(f"，{img.z_planes} 层 z 最大投影") if img.z_planes > 1 else ""
        self.image_label.setText(tr(f"{img.shape[1]} × {img.shape[0]} 像素，{img.n_channels} 个通道，像素 {px}") + z)
        self.setWindowTitle(tr("Vexel · 荧光细胞") + (f" — {Path(path).name}" if path else ""))
        self._refresh_display()
        sat = [img.names[q.channel] for q in channel_qc(img.channels, img.saturation) if q.saturated]
        self.statusBar().showMessage(tr(f"有饱和像素的通道：{', '.join(sat)}（饱和的细胞会在结果中标出）") if sat else tr("选择工作流程，然后运行"))

    def _build_channel_rows(self) -> None:
        while self.channels_grid.count():
            it = self.channels_grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.channel_rows = []
        assert self.img is not None
        nuc, cyto, _ = an.guess_roles(self.img)
        for col, title in enumerate((tr("显示"), tr("颜色"), tr("用途"), tr("显示范围"))):
            self.channels_grid.addWidget(muted(title), 0, col + (1 if col else 0))
        for i, name in enumerate(self.img.names):
            vis = QCheckBox(name)
            vis.setChecked(True)
            vis.toggled.connect(lambda _on: self._refresh_display())
            colour = QToolButton()
            colour.setFixedSize(22, 22)
            colour.setStyleSheet(f"background: {self.img.colours[i]}; border-radius: 4px;")
            colour.setToolTip(tr("点击更改显示颜色"))
            colour.clicked.connect(lambda _c=False, i=i: self._pick_colour(i))
            role = QComboBox()
            role.setMaximumWidth(150)
            for key, label in ROLES:
                role.addItem(tr(label), key)
            role.setCurrentIndex([r[0] for r in ROLES].index("nuclear" if i == nuc else "cytoplasm" if i == cyto else "marker"))
            role.currentIndexChanged.connect(lambda _i: self._roles_changed())
            lo, hi = QDoubleSpinBox(), QDoubleSpinBox()
            for sp, v in ((lo, self.ranges[i][0]), (hi, self.ranges[i][1])):
                sp.setRange(-1e9, 1e9)
                sp.setDecimals(0 if (self.img.saturation or 0) > 1 else 3)
                sp.setValue(v)
                sp.setMaximumWidth(80)
                sp.valueChanged.connect(lambda _v, i=i: self._range_changed(i))
            auto = QToolButton()
            auto.setText(tr("自动"))
            auto.clicked.connect(lambda _c=False, i=i: self._auto_range(i))
            r = i + 1
            self.channels_grid.addWidget(vis, r, 0)
            self.channels_grid.addWidget(colour, r, 2)
            self.channels_grid.addWidget(role, r, 3)
            rw = QWidget()
            rl = QHBoxLayout(rw)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.addWidget(lo)
            rl.addWidget(QLabel("–"))
            rl.addWidget(hi)
            rl.addWidget(auto)
            self.channels_grid.addWidget(rw, r, 4)
            self.channel_rows.append({"visible": vis, "colour": colour, "role": role, "lo": lo, "hi": hi})

    def _fill_channel_combos(self) -> None:
        assert self.img is not None
        for combo in (self.coloc_a, self.coloc_b, self.spot_combo):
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
        self._refresh_display()

    def _range_changed(self, i: int) -> None:
        row = self.channel_rows[i]
        self.ranges[i] = (row["lo"].value(), max(row["hi"].value(), row["lo"].value() + 1e-3))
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

    def _refresh_display(self) -> None:
        if self.img is None:
            return
        self.view.set_composite(composite(self.img.channels, self.img.colours, self.ranges, self.visible_channels()))

    def _hover(self, y: int, x: int) -> None:
        if self.img is None:
            return
        vals = "  ".join(f"{n} {self.img.channels[i, y, x]:.0f}" for i, n in enumerate(self.img.names))
        cell = ""
        if self.result is not None:
            lab = self.result.segmentation.cells if self.result.segmentation.cells is not None else self.result.segmentation.nuclei
            if lab is not None and lab[y, x]:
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
        for k, b in self.workflow_buttons.items():
            b.setChecked(k == key)
        try:
            self._refresh_workflow()
        except ValueError as e:  # e.g. colocalisation with one marker channel
            msg = str(e)
            self._tell(tr("共定位需要细胞核以外的两个通道") if "colocalisation" in msg else tr("斑点计数需要细胞核以外的标记通道") if "spot" in msg else msg)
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
        self.choice_box.setVisible(self.workflow in ("spots", "coloc"))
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
        for combo in (self.coloc_a, self.coloc_b, self.spot_combo):
            combo.blockSignals(True)
        if s.coloc:
            self.coloc_a.setCurrentText(s.coloc[0][0])
            self.coloc_b.setCurrentText(s.coloc[0][1])
        self.random_spin.setValue(s.coloc_random)
        if s.spots:
            name, sigma = next(iter(s.spots.items()))
            self.spot_combo.setCurrentText(name)
            self.spot_spin.setValue(sigma)
        else:
            self.spot_spin.setValue(1.5)
        for combo in (self.coloc_a, self.coloc_b, self.spot_combo):
            combo.blockSignals(False)

    def _channel_choice_changed(self, what: str) -> None:
        if what == "spots":
            self.spot_choice = self.spot_combo.currentText() or None
        else:
            self.coloc_choice = (self.coloc_a.currentText(), self.coloc_b.currentText())
        if self.workflow is not None:
            self._refresh_workflow()
            if self.result is not None:
                self._stale = True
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
        s.coloc_random = self.random_spin.value()
        if self.workflow == "spots":
            s.spots = {self.spot_combo.currentText(): self.spot_spin.value()}
        m = self._mixing()
        s.mixing = None if np.allclose(m, np.eye(len(m))) else m.tolist()
        return s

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
        name = tr(an.WORKFLOWS[self.workflow].name)
        step = lambda t: self.task_bar.progress("analyze", 0, text=tr(t) if tr(t).startswith(name) else f"{name} · {tr(t)}")  # noqa: E731
        self.task_bar.begin("analyze", f"{name} · {tr('开始')}", repaint=wait)
        self.run_button.setEnabled(False)
        if wait:
            try:
                res = an.run(self.img, s, adapt_to_image=False, progress=step)
            except Exception as e:  # noqa: BLE001
                self._failed(f"{type(e).__name__}: {e}")
                return False
            self._done(res)
            return True
        self._job = _Job(self.img, s)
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
        self._stale = False
        seg = res.segmentation
        self.view.set_outlines(seg.cells, seg.nuclei if seg.cells is not None else None)
        spots = np.concatenate(list(res.spots.values())) if res.spots else None
        self.view.set_spots(spots)
        self._show_summary(res)
        self._show_cells(res)
        self.export_act.setEnabled(True)
        self.export_button.setEnabled(True)
        self.statusBar().showMessage(tr(f"{res.summary['cells']} 个细胞（{self._method_name(seg.used)}）"))

    def _method_name(self, used: str) -> str:
        parts = []
        for p in used.split("+"):
            p = p.strip()
            parts.append(models.MODELS[p].name if p in models.MODELS else tr({"classical": "经典方法", "classical nuclei": "经典方法（细胞核）"}.get(p, p)))
        return " + ".join(parts)

    def _show_summary(self, res: an.Result) -> None:
        rows: list[tuple[str, str]] = [(tr("细胞数"), str(res.summary["cells"])), (tr("分割方法"), self._method_name(res.segmentation.used))]
        if "median_area_um2" in res.summary:
            rows.append((tr("细胞面积中位数"), f"{res.summary['median_area_um2']:.1f} µm²"))
        else:
            rows.append((tr("细胞面积中位数"), tr(f"{res.summary.get('median_area_px', 0):.0f} 像素")))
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
                text = f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
                self.cell_table.setItem(r, c, QTableWidgetItem(text))

    def _clear_results(self) -> None:
        self.result = None
        self._stale = False
        self.view.clear_results()
        self.summary_table.setRowCount(0)
        self.cell_table.setRowCount(0)
        self.cell_table.setColumnCount(0)
        self.notes_label.setText("")
        self.export_act.setEnabled(False)
        self.export_button.setEnabled(False)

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


__all__ = ["CellSamDialog", "FluoWindow"]
