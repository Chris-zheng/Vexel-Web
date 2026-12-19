"""Unified quick preprocessing controls and segmentation summary bar.

- ``QuickPrepStrip``: one-click toggles for the three everyday whole-image corrections
  (destripe, background/flattening, denoise/smooth) plus split comparison.
- ``PreprocessSummaryBar``: compact one-line summary shown at the top of Segmentation so users
  always see active calibration and preprocessing without duplicating the full prep form.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from vexel.i18n import tr

QUICK_PREP_OPS: tuple[tuple[str, str, str], ...] = (
    ("destripe", "去条纹", "抑制扫描线水平条纹与帘幕伪影"),
    ("background", "均一化/去背景", "扣除低频光照与背景漂移"),
    ("denoise", "平滑降噪", "抑制散粒噪声并保留主要结构边界"),
    ("multiscale_fusion", "多尺度融合", "融合细、中、粗三个尺度的局部对比度，弱对比度、亮度不均的图在分割前更清楚；只用于分割，手动测量仍用校正后的图"),
    ("deconvolve", "反卷积", "按电子束斑的模糊去卷积，紧贴的颗粒分开、边缘变锐；只用于分割，手动测量仍用校正后的图"),
)  # the last two change grey levels: they feed segmentation (process.Result.seg), not the manual grey-level tools


class QuickPrepStrip(QFrame):
    """Compact one-click preprocessing toggles synced with the image's processing chain."""

    toggled_op = Signal(str, bool)  # op_name, enabled
    compare_toggled = Signal(bool)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("quickPrepStrip")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 4)
        lay.setSpacing(4)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        title = QLabel(f"<b>{tr('常用一键预处理')}</b>")
        self.compare_btn = QPushButton(tr("对比卷帘 (Shift+B)"))
        self.compare_btn.setObjectName("toggle")
        self.compare_btn.setCheckable(True)
        self.compare_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.compare_btn.setToolTip(tr("开启或关闭原图与处理结果的左右分屏对比，可在图上直接拖动中线"))
        self.compare_btn.toggled.connect(self.compare_toggled.emit)
        head.addWidget(title, 1)
        self.compare_btn.hide()  # the 卷帘 switch on the toolbar does this (2026-12-19)
        lay.addLayout(head)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        self.buttons: dict[str, QPushButton] = {}
        for i, (op, label, tip) in enumerate(QUICK_PREP_OPS):
            btn = QPushButton(tr(label))
            btn.setObjectName("toggle")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tr(tip))
            btn.toggled.connect(lambda on, name=op: self.toggled_op.emit(name, on))
            grid.addWidget(btn, i // 3, i % 3)
            self.buttons[op] = btn
        lay.addLayout(grid)

    def sync(self, active_ops: set[str], compare_on: bool) -> None:
        for op, btn in self.buttons.items():
            want = op in active_ops
            if btn.isChecked() != want:
                btn.blockSignals(True)
                btn.setChecked(want)
                btn.blockSignals(False)
        if self.compare_btn.isChecked() != compare_on:
            self.compare_btn.blockSignals(True)
            self.compare_btn.setChecked(compare_on)
            self.compare_btn.blockSignals(False)


class PreprocessSummaryBar(QFrame):
    """One-line read-only summary of calibration and preprocessing at the top of Segmentation."""

    edit_requested = Signal()

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("prepSummary")
        self.setStyleSheet(
            "#prepSummary { border: 1px solid palette(mid); border-radius: 6px; "
            "background: rgba(148, 163, 184, 24); }"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 5, 6, 5)
        lay.setSpacing(6)
        self.text = QLabel("")
        self.text.setWordWrap(True)
        self.edit_btn = QPushButton(tr("调整预处理"))
        self.edit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_btn.setToolTip(tr("跳转到“② 预处理”修改标定、信息栏或图像增强（2）"))
        self.edit_btn.clicked.connect(self.edit_requested.emit)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.edit_btn)

    def set_summary(self, text: str) -> None:
        self.text.setText(text)


__all__ = ["PreprocessSummaryBar", "QUICK_PREP_OPS", "QuickPrepStrip"]
