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


T_PLAY_MS = 250  # ▶: one time point every quarter second
T_CACHE = 16  # time points kept in memory once read
T_CACHE_BYTES = 2 * 1024**3  # ... and at most this much of them (a confocal time point can be over 1 GB)
T_DRAG_MS = 120  # dragging the T slider: a time point is read once the handle rests this long


def _image_bytes(img: FluoImage) -> int:
    return int(img.channels.nbytes) + (int(img.stack.nbytes) if img.stack is not None else 0)


class FluoZStackMixin:
    def _build_z_bar(self) -> QWidget:
        """Under the image, for a z-stack: how to look at it, and the plane."""
        bar = self.z_bar = QWidget()
        bar.setObjectName("zBar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 4, 8, 4)
        self.z_mode = QComboBox()
        for key, label in (("max", tr("最大强度投影")), ("mean", tr("平均投影")), ("plane", tr("单层")), ("ortho", tr("正交视图（XY / XZ / YZ）")),
                           ("project", tr("三维投影")), ("stereo", tr("红青立体"))):  # fmt: skip
            self.z_mode.addItem(label, key)
        self.z_mode.setToolTip(tr("z-stack 怎么看：投影、单层、正交视图（点图像设交叉点）、转动的三维投影，或红青立体（戴红青眼镜）。只影响显示"))
        self.z_mode.currentIndexChanged.connect(lambda _i: self._z_mode_changed())
        h.addWidget(self.z_mode)
        h.addWidget(QLabel("Z"))
        self.z_slider = QSlider(Qt.Orientation.Horizontal)
        self.z_slider.setMinimum(0)
        self.z_slider.valueChanged.connect(lambda _v: self._z_moved())
        from qtpy.QtCore import QTimer

        self._z_drag = QTimer(self)  # dragging: draw the plane once the queued moves are handled (latest wins)
        self._z_drag.setSingleShot(True)
        self._z_drag.setInterval(0)
        self._z_drag.timeout.connect(self._refresh_display)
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
            if self.z_slider.isSliderDown():
                self._z_drag.start()
            else:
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
    def analysis_how(self) -> str | int | None:
        """How 运行 turns a z-stack into the 2D image it measures (``FluoImage.analysed_as``): "mean",
        a plane, or None (the image as read: 2D, the max projection, or 3D)."""
        if self.img is None or self.img.stack is None or self.analyse_combo.currentData() in ("max", "3d"):
            return None
        return self.z_slider.value() if self.analyse_combo.currentData() == "plane" else "mean"
    def _analysis_image(self) -> FluoImage:
        """What 运行 measures: for a z-stack, the projection or plane chosen under 分析用."""
        assert self.img is not None
        how = self.analysis_how()
        return self.img if how is None else self.img.analysed_as(how)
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
        """Under the image, for a time series (T) or a file with several fields of view: the time
        point (slider, ▶ to play through them) and the field."""
        bar = self.ts_bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(8)
        self.t_prefix = QLabel(tr("时间帧 T"))
        self.t_play = QToolButton()
        self.t_play.setCheckable(True)
        self.t_play.setText("▶")
        self.t_play.setToolTip(tr("逐帧播放（循环）；再点一次停止"))
        self.t_play.toggled.connect(self._play_toggled)
        self.t_slider = QSlider(Qt.Orientation.Horizontal)
        self.t_slider.setMinimum(0)
        self.t_slider.valueChanged.connect(self._timepoint_changed)
        self.t_slider.sliderReleased.connect(lambda: self._timepoint_changed(self.t_slider.value()))
        self.t_label = QLabel("1 / 1")
        self.t_label.setMinimumWidth(56)
        self.scene_prefix = QLabel(tr("视野"))
        self.scene_combo = QComboBox()
        self.scene_combo.currentIndexChanged.connect(self._scene_changed)
        for w in (self.t_prefix, self.t_play, self.t_slider, self.t_label, self.scene_prefix, self.scene_combo):
            lay.addWidget(w, 1 if w is self.t_slider else 0)
        from qtpy.QtCore import QTimer

        self._t_timer = QTimer(self)
        self._t_timer.setInterval(T_PLAY_MS)
        self._t_timer.timeout.connect(self._play_step)
        self._t_cache: dict[tuple[str, Any, int], FluoImage] = {}
        self._t_drag = QTimer(self)
        self._t_drag.setSingleShot(True)
        self._t_drag.setInterval(T_DRAG_MS)
        self._t_drag.timeout.connect(lambda: self._timepoint_changed(self.t_slider.value(), rested=True))
        self._t_next: tuple[tuple[str, Any, int], Any] | None = None  # (key, future): the next frame, read ahead while ▶ plays
        bar.hide()
        return bar
    def _setup_ts(self, img: FluoImage) -> None:
        has_t = int(getattr(img, "n_timepoints", 1)) > 1
        scenes = list(getattr(img, "scenes", []) or [])
        has_s = len(scenes) > 1
        for w in (self.t_prefix, self.t_play, self.t_slider, self.t_label):
            w.setVisible(has_t)
        if not has_t and self.t_play.isChecked():
            self.t_play.setChecked(False)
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
    def current_scene(self) -> str | None:
        """The field of view shown, in a file with several (None: the file has one)."""
        return self.scene_combo.currentData() if self.scene_combo.count() > 1 else None
    def go_to_timepoint(self, t_idx: int) -> None:
        """Show time point ``t_idx`` (the T slider moves; nothing for a single frame)."""
        if self.t_slider.isVisible():
            self.t_slider.setValue(int(t_idx))
    def _read_timepoint(self, t_idx: int) -> FluoImage:
        """Time point ``t_idx`` of the open file (the last few kept, so playing back loops fast)."""
        scene = self.current_scene()
        key = (str(self.path), scene, int(t_idx))
        img = self._t_cache.get(key)
        if img is None and self._t_next is not None and self._t_next[0] == key:
            try:
                img = self._t_next[1].result()  # read ahead: wait for the rest of it
            except Exception:  # noqa: BLE001 - read again below, which reports the error
                img = None
            self._t_next = None
        if img is None:
            img = read(self.path, timepoint=int(t_idx), scene=scene)
        self._keep_timepoint(key, img)
        return self._calibrated(img)  # 像素 / z 间距 typed for this file
    def _keep_timepoint(self, key: tuple[str, Any, int], img: FluoImage) -> None:
        """Into the cache, newest last; the oldest go beyond T_CACHE frames or T_CACHE_BYTES."""
        self._t_cache.pop(key, None)
        self._t_cache[key] = img
        while len(self._t_cache) > 1 and (len(self._t_cache) > T_CACHE or sum(_image_bytes(i) for i in self._t_cache.values()) > T_CACHE_BYTES):
            self._t_cache.pop(next(iter(self._t_cache)))
    def _read_ahead(self, t_idx: int) -> None:
        """Start reading time point ``t_idx`` on a worker thread (while ▶ plays), unless it is kept."""
        key = (str(self.path), self.current_scene(), int(t_idx))
        if key in self._t_cache or (self._t_next is not None and (self._t_next[0] == key or not self._t_next[1].done())):
            return
        from concurrent.futures import ThreadPoolExecutor

        if getattr(self, "_t_pool", None) is None:
            self._t_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vexel-t")
        self._t_next = (key, self._t_pool.submit(read, self.path, timepoint=int(t_idx), scene=key[1]))
    def _timepoint_changed(self, t_idx: int, rested: bool = False) -> None:
        if self.img is None:
            return
        self.t_label.setText(f"{t_idx + 1} / {self.img.n_timepoints}")
        if self.t_slider.isSliderDown() and not rested:  # dragging: read only where the handle rests, not every frame passed
            self._t_drag.start()
            return
        self._t_drag.stop()
        if int(self.img.timepoint) == int(t_idx):  # already shown (the drag rested here)
            return
        if self.path and Path(self.path).is_file():
            self.show_timepoint(self._read_timepoint(t_idx))
            self._audit("switch_timepoint", after={"timepoint": int(t_idx)})
    def show_timepoint(self, nxt: FluoImage) -> None:
        """Another time point of the same series: the channels, their colours and display ranges,
        the workflow and the preprocessing stay; a result belongs to the frame it was run on and
        is removed (the status bar says so)."""
        if self.img is None or nxt.n_channels != self.img.n_channels or nxt.shape != self.img.shape:
            self.set_image(nxt, self.path)
            return
        had = self.result is not None
        nxt.colours = list(self.img.colours)
        nxt.names = list(self.img.names)
        self.img = nxt
        self._volume = None
        self._planes_cache = {}
        if had:
            self._clear_results()
            self.statusBar().showMessage(tr(f"时间帧 {nxt.timepoint + 1}：结果属于运行时的那一帧，已移除；在 ③ 分析 重新运行"))
        if self.workflow is not None:
            self._refresh_workflow()  # sizes fitted to this frame, as for a new image
        self._prep_image_changed()  # the ② preview is of the frame shown
        self._refresh_display()
        self._update_step_summaries()
    def _play_toggled(self, on: bool) -> None:
        self.t_play.setText("⏸" if on else "▶")
        if on:
            self._t_timer.start()
        else:
            self._t_timer.stop()
    def _play_step(self) -> None:
        if self.img is None or int(getattr(self.img, "n_timepoints", 1)) <= 1:
            self.t_play.setChecked(False)
            return
        n = max(self.t_slider.maximum() + 1, 1)
        self.t_slider.setValue((self.t_slider.value() + 1) % n)
        if self.path and Path(self.path).is_file():
            self._read_ahead((self.t_slider.value() + 1) % n)  # the next frame, read while this one is shown
    def _scene_changed(self, _idx: int) -> None:
        if self.img is None or not self.path or not Path(self.path).is_file():
            return
        scene = self.scene_combo.currentData()
        if scene is None:
            return
        t_idx = self.t_slider.value() if self.t_slider.isVisible() else 0
        nxt = self._calibrated(read(self.path, scene=scene, timepoint=int(t_idx)))
        self.set_image(nxt, self.path)
        self._audit("switch_scene", after={"scene": str(scene)})

