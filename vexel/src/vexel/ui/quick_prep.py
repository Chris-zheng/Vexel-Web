"""Unified quick preprocessing controls and segmentation summary bar.

- ``QuickPrepStrip``: the shared ``vexel.ui.shared.prep_panel.PrepPanel`` under its old name: one
  button per everyday preprocessing step (each module passes its own list; SEM: destripe,
  background, denoise, multiscale fusion, deconvolution) and the clicked step's short form.
- ``PreprocessSummaryBar``: compact one-line summary shown at the top of Segmentation so users
  always see active calibration and preprocessing without duplicating the full prep form.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton

from vexel.i18n import tr

from vexel.ui.shared.prep_panel import PrepPanel, QuickOps

QuickPrepStrip = PrepPanel  # the step buttons and the clicked step's short form (ui/shared/prep_panel.py)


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


__all__ = ["PreprocessSummaryBar", "QuickOps", "QuickPrepStrip"]
