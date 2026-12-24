"""Fluorescence Z-stack, T timepoint, Scene navigation, and 3D volume/ortho display controller mixin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import Qt, QThread
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import models
from vexel.packs.fluo.io import SUFFIXES, FluoImage, read
from vexel.packs.fluo.prep import channel_qc
from vexel.ui.fluo.common import (
    MAX_TABLE_ROWS,
    METHODS,
    ROLES,
    CellSamDialog,
    _config,
    _Job,
    _set_config,
    column_label,
)
from vexel.ui.fluo_canvas import FluoView, auto_range, composite
from vexel.ui.theme import colors, set_tone
from vexel.ui.visual_tokens import DEFAULT_MASK_FILL_OPACITY
from vexel.ui.widgets import heading, muted


class FluoZStackMixin:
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
        self._suggest_analysis_changed()  # suggest_panel: 3D cannot run every workflow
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
        self.show_pointer((x, y), f"{vals}{cell}")  # bottom right, as in every module (UI7)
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

