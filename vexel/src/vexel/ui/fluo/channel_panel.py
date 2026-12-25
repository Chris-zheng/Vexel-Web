"""Fluorescence channel layers, camera bit-depth, histogram LUT, and composite/side-by-side display mixin."""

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


class FluoChannelMixin:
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
            self.bit_combo.addItem(tr(f"{container} 位") + " · " + source, None)
            for bits in (8, 10, 12, 14, 16):
                if bits <= container and bits != container:
                    self.bit_combo.addItem(tr(f"{bits} 位"), bits)
        self.bit_combo.setCurrentIndex(0)
        self.bit_combo.blockSignals(False)
        self.bit_row.setVisible(show)
        unknown = bit_depth_unknown(img)
        if unknown:
            guess = likely_bit_depth(img)
            why = tr("文件没有记录相机位深，现在按文件类型判断饱和。12 位或 14 位相机存成 16 位时，饱和像素不会被标出：请选相机的位深。")
            # one line in the panel (12-21), the explanation on hover
            self.bit_hint.setText(tr(f"⚠ 请选相机位深 · 可能是 {guess} 位") if guess else tr("⚠ 请选相机位深"))
            self.bit_hint.setToolTip(why)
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
            # 显示范围 and 伽马 as numbers: kept for scripts and in step with the histogram below, which has the
            # same Min / Max / γ / Auto (as in SEM's image layer); hidden, so the panel is as wide as in every module (UI6)
            range_label = QLabel(tr("显示范围"))
            range_label.hide()
            v.addWidget(range_label)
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
            numbers = QWidget()
            numbers.setLayout(rr)
            numbers.hide()
            v.addWidget(numbers)
            box, gamma = slider_row(tr("伽马"), 20, 300, 100, lambda _x, i=i: self._gamma_changed(i), suffix="", scale=0.01)
            gamma.setToolTip(tr("小于 1 时暗处的信号更亮；只影响显示"))
            box.hide()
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
        return self._colour()(channels)
    def _colour(self, visible: list[bool] | None = None) -> Any:
        """How (C, h, w) of this image is coloured now (``visible``: these channels, not the eyes'):
        the colours, ranges and gammas as they are at this moment."""
        assert self.img is not None
        gammas = [r["gamma"].value() / 100 for r in self.channel_rows] if self.channel_rows else None
        colours, ranges, vis = list(self.img.colours), list(self.ranges), list(visible if visible is not None else self.visible_channels())
        return lambda c: composite(np.nan_to_num(c, nan=-1e30), colours, ranges, vis, gammas)
    def _side_by_side_eyes(self) -> tuple[list[list[bool]], list[str]]:
        """The side-by-side tiles: each visible channel alone, then the merge (eyes, label per tile)."""
        assert self.img is not None
        vis = self.visible_channels()
        eyes = [[k == i for k in range(len(vis))] for i, on in enumerate(vis) if on]
        labels = [self.img.names[i] for i, on in enumerate(vis) if on]
        if len(eyes) > 1:
            eyes, labels = eyes + [vis], labels + [tr("合并")]
        return (eyes, labels) if eyes else ([vis], [""])
    def _show_tiled(self, channels: np.ndarray) -> None:
        """A huge picture: coloured tile by tile at screen resolution (the side-by-side view and the
        ② preview with its 卷帘 too), never composited whole."""
        from vexel.packs.fluo.render import montage_corners

        if self.side_by_side_act.isChecked():
            eyes, labels = self._side_by_side_eyes()
            corners = montage_corners(len(eyes), channels.shape[-2:])
            self.view.set_tiled(channels, [(self._colour(e), c) for e, c in zip(eyes, corners)])
            self.view.set_tiles(tuple(channels.shape[-2:]), corners, labels)
            return
        self.view.set_tiles(None)
        prep = self._prep_source()  # on ②: the preview, 卷帘 against the picture before
        if prep is None:
            self.view.set_tiled(channels, [(self._colour(), (0, 0))])
        else:
            self.view.set_tiled(prep[0], [(prep[1], (0, 0))], before=(channels, self._colour()))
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
        if self.view.wants_tiles(self._shown.shape):
            self._show_tiled(self._shown)
        elif self.side_by_side_act.isChecked():
            self._show_side_by_side(self._shown)
        else:
            self.view.set_tiles(None)
            self.view.set_composite(*self._prep_picture(self._compose(self._shown)))  # on ②: the preview, 卷帘 against the picture before
        if self.result is not None and self.result.dims == 3:
            self._show_result_labels()
    def _show_side_by_side(self, channels: np.ndarray) -> None:
        """Each visible channel alone in its colour, then the merge (the eyes choose the channels)."""
        from vexel.ui.fluo_canvas import montage

        eyes, labels = self._side_by_side_eyes()
        tiles = [self._colour(e)(channels) for e in eyes]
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
            self.statusBar().showMessage(self.view.saved_note(Path(path).name) if ok else tr("保存失败"))
    def _display_channels(self, mode: str) -> np.ndarray:
        assert self.img is not None
        if self.img.stack is None or mode == "max":
            return self.img.channels
        key = (mode, self.z_slider.value() if mode == "plane" else None)
        if self._planes_cache.get("key") != key:
            self._planes_cache = {"key": key, "data": self.img.planes(self.z_slider.value() if mode == "plane" else mode)}
        return self._planes_cache["data"]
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

