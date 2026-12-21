"""串扰校正：用单染对照计算混合矩阵 (P10).

One row per channel of the open image: pick an image of cells stained with that channel's dye
only (taken with the same settings), or leave it empty when the dye bleeds nowhere. 计算 fits the
bleed-through (``prep.mixing_from_controls``) and shows the matrix and a consistency check per
control; 应用 puts the matrix into the window's settings (the 串扰校正 table in expert mode).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
                            QTableWidgetItem, QVBoxLayout)  # fmt: skip

from vexel.i18n import tr
from vexel.ui.theme import set_tone

SPREAD_WARN = 0.25  # a control whose coefficient differs more than this between dim and bright pixels


class MixingDialog(QDialog):
    def __init__(self, names: list[str], parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("串扰校正：用单染对照计算"))
        self.names = list(names)
        self.paths: dict[int, Path] = {}
        self.matrix: np.ndarray | None = None
        self.fits: list[Any] = []
        v = QVBoxLayout(self)
        intro = QLabel(tr("每个通道选一张只染了这个通道染料的对照图（和样品用同样的设置拍）。没有串扰的通道可以不选。"
                          "Vexel 扣除相机偏置和背景后，算出每种染料进入其它通道的比例。"))  # fmt: skip
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.table = QTableWidget(len(names), 2)
        self.table.setHorizontalHeaderLabels([tr("通道"), tr("单染对照图")])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.pick_buttons: list[QPushButton] = []
        for i, n in enumerate(names):
            self.table.setItem(i, 0, QTableWidgetItem(n))
            b = QPushButton(tr("选择…"))
            b.clicked.connect(lambda _c=False, i=i: self._pick(i))
            self.table.setCellWidget(i, 1, b)
            self.pick_buttons.append(b)
        v.addWidget(self.table)
        row = QHBoxLayout()
        self.compute_btn = QPushButton(tr("计算"))
        self.compute_btn.setEnabled(False)
        self.compute_btn.clicked.connect(self.compute)
        row.addWidget(self.compute_btn)
        row.addStretch(1)
        v.addLayout(row)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        v.addWidget(self.result)
        self.warn = QLabel("")
        self.warn.setWordWrap(True)
        set_tone(self.warn, "warn")
        self.warn.hide()
        v.addWidget(self.warn)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("应用"))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)
        self.resize(560, 420)

    def _pick(self, i: int) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr(f"{self.names[i]} 的单染对照图"), "",
                                              tr("图像") + " (*.tif *.tiff *.ome.tif *.czi *.nd2 *.lif *.png)")  # fmt: skip
        if path:
            self.set_control(i, path)

    def set_control(self, i: int, path: str | Path | None) -> None:
        """The control image for channel ``i`` (None removes it)."""
        if path is None:
            self.paths.pop(i, None)
            self.pick_buttons[i].setText(tr("选择…"))
        else:
            self.paths[i] = Path(path)
            self.pick_buttons[i].setText(Path(path).name)
        self.compute_btn.setEnabled(bool(self.paths))
        self.matrix = None
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)

    def compute(self) -> np.ndarray | None:
        from vexel.packs.fluo.io import read
        from vexel.packs.fluo.prep import mixing_from_controls

        self.warn.hide()
        controls: dict[int, np.ndarray] = {}
        try:
            for i, p in sorted(self.paths.items()):
                img = read(p)
                if img.n_channels != len(self.names):
                    raise ValueError(tr(f"{p.name} 有 {img.n_channels} 个通道，当前图像有 {len(self.names)} 个"))
                controls[i] = img.channels
            m, fits = mixing_from_controls(controls, len(self.names))
        except (OSError, ValueError) as e:
            self.matrix = None
            self.result.setText("")
            msg = str(e)
            if "too few pixels" in msg:
                msg = tr("对照图里这种染料的亮像素太少（至少要 50 个）：是不是选错了通道或图？")
            self.warn.setText(tr("无法计算：") + msg)
            self.warn.show()
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
            return None
        self.matrix, self.fits = m, fits
        lines = []
        for f in fits:
            into = [f"{self.names[i]} {f.coefficients[i]:.1%}" for i in range(len(self.names)) if i != f.dye and f.coefficients[i] >= 0.005]
            lines.append(tr(f"{self.names[f.dye]} 的染料进入：") + ("，".join(into) if into else tr("其它通道几乎没有")))
        self.result.setText("\n".join(lines))
        bad = [self.names[f.dye] for f in fits if (f.worst_spread() or 0) > SPREAD_WARN]
        if bad:
            self.warn.setText(tr(f"{'、'.join(bad)} 的对照在暗处和亮处算出的比例差得多：可能不只染了这一种染料，或有自发荧光、饱和。"
                                 "可以应用，但最好换一张对照图"))  # fmt: skip
            self.warn.show()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)
        return m


__all__ = ["MixingDialog", "SPREAD_WARN"]
