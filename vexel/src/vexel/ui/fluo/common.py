"""Shared constants, dialogs, worker jobs, and table formatting for modular Fluorescence UI."""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout

from vexel.core.config import load_config, set_config
from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import models
from vexel.packs.fluo.io import FluoImage

ROLES = [("nuclear", "细胞核"), ("cytoplasm", "胞质或膜"), ("marker", "标记"), ("none", "不使用")]
METHODS = [
    ("auto", "自动（InstanSeg / StarDist 可商用优先，否则 CellSAM / 经典方法）"),
    ("classical", "经典方法（阈值与分水岭）"),
    ("instanseg", "InstanSeg"),
    ("stardist", "StarDist"),
    ("cellsam", "CellSAM"),
]
MAX_TABLE_ROWS = 2000

_COLUMN_LABELS = {
    "cell": "细胞", "x": "x（像素）", "y": "y（像素）", "area_px": "面积（像素）", "area_um2": "面积（µm²）",
    "circularity": "圆度", "eccentricity": "偏心率", "major_um": "长轴（µm）", "minor_um": "短轴（µm）",
    "nucleus_area_px": "核面积（像素）", "nucleus_area_um2": "核面积（µm²）", "nucleus_fraction": "核占细胞比例",
    "saturated": "含饱和像素", "z": "z（层）", "volume_vox": "体积（体素）", "volume_um3": "体积（µm³）", "z_planes": "跨层数",
    "sphericity": "球度", "surface_um2": "表面积（µm²）", "surface_px2": "表面积（像素²）", "nucleus_volume_um3": "核体积（µm³）",
    "nucleus_volume_vox": "核体积（体素）", "state": "活/死", "live_stain": "活细胞染料", "dead_stain": "死细胞染料",
}
STATE_LABELS = {"live": "活", "dead": "死", "double": "濒死（两种都有）", "unstained": "未染色"}
_CHANNEL_SUFFIXES = (
    ("_cytoplasm_mean", "胞质平均"), ("_nucleus_mean", "核平均"), ("_saturated_px", "饱和像素"), ("_integrated", "积分强度"),
    ("_positive_fraction", "阳性像素比例"), ("_mean_corrected", "扣背景平均"), ("_nuc_ring_ratio", "核 / 核周环"),
    ("_ring_mean", "核周环平均"), ("_nc_ratio", "核质比"), ("_positive", "阳性"), ("_pearson", "Pearson"), ("_median", "中位数"), ("_spots", "斑点数"),
    ("_mean", "平均强度"), ("_ctcf", "CTCF"), ("_m1", "Manders M1"), ("_m2", "Manders M2"),
)


def _config() -> dict[str, Any]:
    return load_config()


def _set_config(key: str, value: Any) -> None:
    set_config(key, value)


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
                         "用于企业或商业项目时，请改用 StarDist / InstanSeg（可商用），或先取得商业许可。"))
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


def column_label(col: str) -> str:
    """A per-cell column's header in the interface language: "GFP 平均强度" for ``GFP_mean``."""
    if col in _COLUMN_LABELS:
        return tr(_COLUMN_LABELS[col])
    for suffix, label in _CHANNEL_SUFFIXES:
        if col.endswith(suffix) and len(col) > len(suffix):
            return col[: -len(suffix)].replace("|", "/") + " " + tr(label)
    return col
