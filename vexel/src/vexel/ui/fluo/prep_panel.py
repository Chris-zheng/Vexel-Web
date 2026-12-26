"""② 预处理: the preprocessing buttons (``vexel.ui.shared.prep_panel.PrepPanel``, as in SEM):
平场校正 · 均一化/去背景 · 降噪 · 反卷积 · 通道配准.

A click on a button turns the step on and shows its few settings (the catalog's short form,
``vexel.ops.prep.catalog``: ``fluo_background``, ``fluo_denoise``, ``fluo_deconvolve``) and the
effect on the image: while ② is open, the picture is the corrected image of what is shown (the
projection or plane, in 2D), computed in the background; the toolbar's 卷帘 compares it with the
picture before. Steps whose input is a file or a channel (flat-field image, reference channel,
PSF file and objective) get their own controls under the form.

The steps feed ``Settings`` in ``current_settings`` under the keys records have always used; they
stay as the user set them when a workflow is chosen, and a record's settings restore them
(``_prep_from_settings``). 均一化 off is ``background_radius`` 0 (no background subtracted); on with
radius 自动 leaves it to the workflow (None: from the nucleus size), as before.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QThread, QTimer, Signal
from qtpy.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from vexel.ui.shared import threads
from vexel.i18n import tr
from vexel.ops.prep.catalog import CATALOG
from vexel.packs.fluo import restore as rs
from vexel.ui.shared.prep_panel import PrepPanel

FLUO_PREP_OPS = (
    ("fluo_flat", "平场校正", "除以均匀荧光样品拍的平场图，校正照明不均"),
    ("fluo_background", "均一化/去背景", "扣除细胞之间的背景和照明不均"),
    ("fluo_denoise", "降噪", "分割前降噪；测量仍用未降噪的图像"),
    ("fluo_deconvolve", "反卷积", "按显微镜的点扩散函数（PSF）去掉一部分模糊；用于分割"),
    ("fluo_register", "通道配准", "测出并消除各通道之间的平移（色差）"),
)
DEFAULT_ON = frozenset({"fluo_background"})  # as before: background subtracted, radius from the workflow
IMMERSION = (("air", "空气"), ("water", "水"), ("silicone", "硅油"), ("glycerol", "甘油"), ("oil", "油"))
MODALITY = (("widefield", "宽场"), ("confocal", "共聚焦"), ("multiphoton", "双光子"))
PREVIEW_MS = 300  # pause after an edit before the preview is computed


def _row(*widgets: QWidget, stretch: int | None = None) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for i, x in enumerate(widgets):
        lay.addWidget(x, 1 if i == stretch else 0)
    return w


def _combo(items: tuple[tuple[str, str], ...]) -> QComboBox:
    c = QComboBox()
    for key, label in items:
        c.addItem(tr(label), key)
    return c


class _Preview(QThread):
    """The corrected (and restored) 2D channels for the ② preview, off the interface thread."""

    finished_with = Signal(object, object)  # key, channels (C, Y, X) or the error text

    def __init__(self, key: str, channels: np.ndarray, img: Any, s: Any) -> None:
        super().__init__()
        self.key, self.channels, self.img, self.s = key, channels, img, s

    def run(self) -> None:
        from vexel.packs.fluo import analysis as an

        try:
            img = self.img.with_channels(self.channels) if self.channels.shape != self.img.channels.shape else self.img
            p = an.make_prep(self.s, img)
            restore = (lambda d, lg: rs.restore(d, img, self.s, lg)) if rs.needed(self.s) else None
            out: Any = p.apply(self.channels, restore=restore)
        except Exception as e:  # noqa: BLE001 - shown in the status bar, the window stays usable
            out = str(e) or type(e).__name__
        self.finished_with.emit(self.key, out)


class FluoPrepMixin:
    """The preprocessing buttons on the ② 预处理 page and their preview."""

    # -- building ----------------------------------------------------------------------------------

    def _build_prep_options(self: Any, layout: Any) -> None:
        self._prep_on: set[str] = set(DEFAULT_ON)
        self._prep_vals: dict[str, dict[str, Any]] = {name: self._prep_on_values(name) for name in ("fluo_background", "fluo_denoise", "fluo_deconvolve")}
        self._flat_path: str | None = None
        self._psf_path: str | None = None
        self._preview: dict[str, Any] = {"key": None, "channels": None, "thread": None, "pending": None}
        self.prep_strip = PrepPanel(FLUO_PREP_OPS, describe=CATALOG.get, values=lambda name: self._prep_vals.get(name, {}))
        self.flat_box = self.prep_strip.buttons["fluo_flat"]  # the buttons are the switches (checked = on)
        self.register_box = self.prep_strip.buttons["fluo_register"]
        self.prep_strip.toggled_op.connect(self._prep_toggled)
        self.prep_strip.params_changed.connect(self._prep_params)
        # 平场校正: the image
        self.flat_label = QLabel(tr("未选择"))
        self.flat_label.setWordWrap(True)
        self.flat_btn = QPushButton(tr("选择平场图…"))
        self.flat_btn.clicked.connect(lambda: self.choose_flat())
        self.prep_strip.add_extra("fluo_flat", _row(self.flat_label, self.flat_btn, stretch=0))
        # 通道配准: the reference channel
        self.register_combo = QComboBox()
        self.register_combo.currentIndexChanged.connect(lambda _i: self._prep_changed())
        self.prep_strip.add_extra("fluo_register", _row(QLabel(tr("参考通道")), self.register_combo, stretch=1))
        # 反卷积: the PSF file or the objective, and what the measurement uses
        dec = QWidget()
        dv = QVBoxLayout(dec)
        dv.setContentsMargins(0, 0, 0, 0)
        self.psf_file_btn = QPushButton(tr("选择文件…"))
        self.psf_file_btn.clicked.connect(lambda: self.choose_psf_file())
        self.bead_btn = QPushButton(tr("从珠子图生成…"))
        self.bead_btn.setToolTip(tr("选一张亚分辨率荧光珠的图（最好是 z-stack），把孤立、未饱和的珠子对齐平均，得到实测 PSF；"
                                    "多色珠子图每个通道各得一个 PSF，通道顺序须与样品图相同"))  # fmt: skip
        self.bead_btn.clicked.connect(lambda: self.psf_from_bead_image())
        dv.addWidget(_row(self.psf_file_btn, self.bead_btn))
        self.psf_label = QLabel("")
        self.psf_label.setWordWrap(True)
        self.psf_label.setObjectName("muted")
        dv.addWidget(self.psf_label)
        self.na_spin = QDoubleSpinBox()
        self.na_spin.setRange(0.05, 1.7)
        self.na_spin.setDecimals(2)
        self.na_spin.setSingleStep(0.05)
        self.na_spin.setPrefix("NA ")
        self.immersion_combo = _combo(IMMERSION)
        self.modality_combo = _combo(MODALITY)
        self.optics_row = _row(self.na_spin, self.immersion_combo, self.modality_combo)
        self.optics_row.setToolTip(tr("理论 PSF 用的物镜数值孔径、浸没介质和成像方式；文件里有记录时自动填入"))
        dv.addWidget(self.optics_row)
        for w in (self.na_spin,):
            w.valueChanged.connect(lambda _v: self._prep_changed())
        for w in (self.immersion_combo, self.modality_combo):
            w.currentIndexChanged.connect(lambda _i: self._prep_changed())
        self.measure_decon_box = QCheckBox(tr("测量也用降噪/反卷积后的图像"))
        self.measure_decon_box.setToolTip(tr("默认只在降噪、反卷积后的图像上分割，强度在校正后的原图上测量，"
                                              "因为反卷积会在像素之间搬动光、改变每个细胞的强度和"))  # fmt: skip
        dv.addWidget(self.measure_decon_box)
        self.prep_strip.add_extra("fluo_deconvolve", dec)
        self.preview_note = QLabel("")  # what the picture shows while ② is open
        self.preview_note.setObjectName("muted")
        self.preview_note.setWordWrap(True)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_MS)
        self._preview_timer.timeout.connect(self._start_preview)
        self.view.split_moved.connect(lambda pos: self._preview.__setitem__("split_pos", pos))
        layout.addWidget(self.prep_strip)
        layout.addWidget(self.preview_note)
        self._prep_sync()

    @staticmethod
    def _prep_on_values(name: str) -> dict[str, Any]:
        """A step's settings with its switch on (the catalog's defaults; 降噪 Gaussian, 反卷积 RL)."""
        op = CATALOG[name]
        vals = op.defaults()
        if op.switch is not None:
            vals[op.switch[0]] = op.switch[2]
        return vals

    # -- the buttons -------------------------------------------------------------------------------

    def _prep_toggled(self: Any, name: str, on: bool) -> None:
        if on and name == "fluo_flat" and not self._flat_path and not self.choose_flat():
            self._prep_sync()  # no image chosen: stays off
            return
        (self._prep_on.add if on else self._prep_on.discard)(name)
        self._prep_sync()
        self._prep_changed()

    def _prep_params(self: Any, name: str, values: dict[str, Any]) -> None:
        self._prep_vals[name] = {**self._prep_vals.get(name, {}), **values}
        self._prep_visibility()
        self._prep_changed()

    def _prep_sync(self: Any) -> None:
        self.prep_strip.sync(set(self._prep_on))
        self._prep_visibility()

    def _prep_visibility(self: Any) -> None:
        dec = self._prep_vals["fluo_deconvolve"]
        theoretical = dec.get("psf_source") == "theoretical"
        self.psf_file_btn.setEnabled(not theoretical)
        self.optics_row.setVisible(theoretical)
        self.measure_decon_box.setEnabled("fluo_deconvolve" in self._prep_on or "fluo_denoise" in self._prep_on)
        self._show_psf_source()

    def _show_psf_source(self: Any) -> None:
        if self._prep_vals["fluo_deconvolve"].get("psf_source") == "file":
            self.psf_label.setText(tr("PSF 文件：") + (Path(self._psf_path).name if self._psf_path else tr("未选择")))
            return
        img = getattr(self, "img", None)
        if img is None:
            self.psf_label.setText("")
            return
        known = set(rs.read_optics(img)["known"])
        lacking = [tr(t) for k, t in (("na", "数值孔径"), ("immersion", "浸没介质"), ("modality", "成像方式")) if k not in known]
        text = tr("物镜参数来自文件") if not lacking else tr("文件没有记录：") + tr("、").join(lacking) + tr("，请核对")
        if not img.pixel_size:  # the theoretical PSF cannot be made without it
            text += " · " + tr("需要像素大小：在本页上方的“像素”里填写")
        self.psf_label.setText(text)

    def _prep_changed(self: Any) -> None:
        """Something on ② changed: the preview again, and a result made before is out of date."""
        if getattr(self, "result", None) is not None and not getattr(self, "_filling_prep", False):
            self._stale = True
        if hasattr(self, "_update_step_summaries"):
            self._update_step_summaries()
        self._schedule_preview()

    def prep_summary(self: Any) -> list[str]:
        """What differs from the defaults, for the ② row's summary: the steps turned on, and
        均一化 when it is off."""
        out = [tr(label) for name, label, _tip in FLUO_PREP_OPS if name in self._prep_on and name not in DEFAULT_ON]
        return out + [tr("不扣除背景") for name in DEFAULT_ON if name not in self._prep_on]

    # -- the image ---------------------------------------------------------------------------------

    def _fill_channel_combos(self: Any) -> None:
        super()._fill_channel_combos()
        self.register_combo.blockSignals(True)
        self.register_combo.clear()
        self.register_combo.addItems(self.img.names)
        self.register_combo.blockSignals(False)
        o = rs.read_optics(self.img)
        for w, v in ((self.na_spin, o["na"]),):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        for combo, key in ((self.immersion_combo, o["immersion"]), (self.modality_combo, o["modality"])):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, combo.findData(key)))
            combo.blockSignals(False)
        self._prep_image_changed()
        self._show_psf_source()
        self._check_flat_fits()

    def _prep_image_changed(self: Any) -> None:
        """Another image or time point: the preview made for the last one is dropped."""
        self._preview.update(key=None, channels=None)

    def _check_flat_fits(self: Any) -> None:
        """A new image: the chosen flat-field image stays only if it fits (size, channels)."""
        if not self._flat_path:
            return
        from vexel.packs.fluo.analysis import load_flat

        try:
            load_flat(self._flat_path, self.img)
        except (OSError, ValueError) as e:
            self._flat_path = None
            self._prep_on.discard("fluo_flat")
            self._prep_sync()
            self.flat_label.setText(tr("已关闭：平场图与这张图不符"))
            self.flat_label.setToolTip(tr(str(e)))

    def choose_flat(self: Any, path: str | None = None) -> bool:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("平场图"), "", tr("图像") + " (*.tif *.tiff *.png)")
        if not path:
            return False
        self._flat_path = str(path)
        self.flat_label.setText(Path(path).name)
        self.flat_label.setToolTip(str(path))
        self._prep_on.add("fluo_flat")
        self._prep_sync()
        self._prep_changed()
        return True

    def choose_psf_file(self: Any, path: str | None = None) -> bool:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("PSF 文件"), "", "PSF (*.tif *.tiff *.npy)")
        if not path:
            return False
        try:
            rs.load_psf(path)
        except (OSError, ValueError) as e:
            self._tell(tr(f"无法使用这个 PSF：{e}"))
            return False
        self._psf_path = str(path)
        self._prep_vals["fluo_deconvolve"]["psf_source"] = "file"
        self.prep_strip.refresh()
        self._prep_visibility()
        self._prep_changed()
        return True

    def psf_from_bead_image(self: Any, path: str | None = None, out: str | None = None) -> str | None:
        """PSF → 从珠子图生成…: average the beads of an image, save the PSF as a TIFF (next to
        Vexel's settings unless ``out``) and use it (反卷积 on). Returns the PSF file."""
        from vexel.core.config import vexel_home
        from vexel.packs.fluo.io import read

        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("荧光珠图像"), "", tr("图像") + " (*.tif *.tiff *.czi *.nd2 *.lif)")
        if not path:
            return None
        try:
            beads = read(path)
            if beads.n_channels > 1:  # multi-colour beads: one PSF per channel, in the channels' order
                psf, counts = rs.psf_from_beads_all(beads)
                n = min(counts)
            else:
                psf, n = rs.psf_from_beads(beads, 0)
            target = Path(out) if out else vexel_home() / "psf" / f"{Path(path).name.split('.')[0]}_psf.tif"
            rs.save_psf(psf, target, pixel_um=beads.pixel_size, z_step_um=beads.z_step)
        except (OSError, ValueError) as e:
            self._tell(tr(f"无法从这张图生成 PSF：{e}"))
            return None
        self._psf_path = str(target)
        self._prep_vals["fluo_deconvolve"]["psf_source"] = "file"
        self._prep_on.add("fluo_deconvolve")
        self._prep_sync()
        self.prep_strip.refresh()
        self._prep_changed()
        self.statusBar().showMessage(tr(f"PSF 由 {n} 个珠子平均得到，已保存为 {target.name}"))
        return str(target)

    # -- Settings ----------------------------------------------------------------------------------

    def _apply_prep(self: Any, s: Any) -> Any:
        """The ② steps written into analysis ``Settings`` ``s`` (in place; returned)."""
        on = self._prep_on
        s.flat_path = self._flat_path if "fluo_flat" in on else None
        s.register_to = self.register_combo.currentIndex() if "fluo_register" in on and self.register_combo.count() else None
        bg = self._prep_vals["fluo_background"]
        s.background_method = bg["background_method"]
        if "fluo_background" not in on:
            s.background_radius = 0.0  # off: nothing subtracted (and the workflow does not fill it in)
        elif bg["background_radius"]:
            s.background_radius = float(bg["background_radius"])
        elif not s.background_radius:
            s.background_radius = None  # 自动: the workflow's (from the nucleus size)
        den, dec = self._prep_vals["fluo_denoise"], self._prep_vals["fluo_deconvolve"]
        s.denoise = den["denoise"] if "fluo_denoise" in on else "none"
        s.denoise_strength = float(den["denoise_strength"])
        s.decon = dec["decon"] if "fluo_deconvolve" in on else "none"
        s.decon_iterations = int(dec["decon_iterations"])
        s.decon_tv = float(dec.get("decon_tv", 0.0))
        for key in ("decon_fidelity", "decon_sparsity", "decon_z_continuity"):
            if key in dec:
                setattr(s, key, float(dec[key]))
        if "decon_sparse_iterations" in dec:
            s.decon_sparse_iterations = int(dec["decon_sparse_iterations"])
        s.psf_source = dec["psf_source"]
        s.psf_path = self._psf_path if s.psf_source == "file" else None
        if s.decon != "none" and s.psf_source == "theoretical":  # the optics used, so a batch run makes the same PSF
            s.na = float(self.na_spin.value())
            s.immersion = self.immersion_combo.currentData()
            s.modality = self.modality_combo.currentData()
        s.measure_deconvolved = bool(self.measure_decon_box.isChecked()) and (s.decon != "none" or s.denoise != "none")
        return s

    def current_settings(self: Any) -> Any:
        return self._apply_prep(super().current_settings())

    def _prep_from_settings(self: Any, s: Any) -> None:
        """A record's corrections back into the steps (a step the record does not use: off)."""
        self._filling_prep = True
        try:
            on: set[str] = set()
            if s.flat_path:
                self._flat_path = str(s.flat_path)
                self.flat_label.setText(Path(s.flat_path).name)
                self.flat_label.setToolTip(str(s.flat_path))
                on.add("fluo_flat")
            if s.register_to is not None:
                on.add("fluo_register")
                if s.register_to < self.register_combo.count():
                    self.register_combo.setCurrentIndex(s.register_to)
            if s.background_radius is None or s.background_radius > 0:
                on.add("fluo_background")
            self._prep_vals["fluo_background"] = {"background_method": s.background_method or "rolling_ball",
                                                  "background_radius": float(s.background_radius or 0.0)}  # fmt: skip
            den = self._prep_on_values("fluo_denoise")
            if s.denoise != "none":
                on.add("fluo_denoise")
                den["denoise"] = s.denoise
            den["denoise_strength"] = float(s.denoise_strength)
            dec = self._prep_on_values("fluo_deconvolve")
            if s.decon != "none":
                on.add("fluo_deconvolve")
                dec["decon"] = s.decon
            dec.update(decon_iterations=int(s.decon_iterations), decon_tv=float(s.decon_tv), psf_source=s.psf_source,
                       decon_fidelity=float(s.decon_fidelity), decon_sparsity=float(s.decon_sparsity),
                       decon_sparse_iterations=int(s.decon_sparse_iterations), decon_z_continuity=float(s.decon_z_continuity))  # fmt: skip
            self._prep_vals["fluo_denoise"], self._prep_vals["fluo_deconvolve"] = den, dec
            self._psf_path = s.psf_path
            if s.na:
                self.na_spin.setValue(s.na)
            if s.immersion:
                self.immersion_combo.setCurrentIndex(max(0, self.immersion_combo.findData(s.immersion)))
            if s.modality:
                self.modality_combo.setCurrentIndex(max(0, self.modality_combo.findData(s.modality)))
            self.measure_decon_box.setChecked(bool(s.measure_deconvolved))
            self._prep_on = on
            self._prep_sync()
            self.prep_strip.refresh()
        finally:
            self._filling_prep = False
        self._schedule_preview()

    # -- the preview -------------------------------------------------------------------------------

    def _preview_wanted(self: Any) -> bool:
        """The ② page is open, an image is shown in 2D (not side by side, not in 3D) and a step is on."""
        if getattr(self, "img", None) is None or not hasattr(self, "steps") or self.steps.current() != "prep":
            return False
        mode = self.z_mode.currentData() if self.img.stack is not None else "max"
        return bool(self._prep_on) and mode in ("max", "mean", "plane") and not self.side_by_side_act.isChecked()

    def _preview_settings(self: Any) -> Any:
        from vexel.packs.fluo import analysis as an

        base = self.settings if getattr(self, "settings", None) is not None else an.Settings()
        s = self._apply_prep(an.Settings.from_dict(base.to_dict()))
        if s.background_radius is None:  # 自动 before a workflow: from the nucleus size, as the workflow would
            s.background_radius = self._auto_background_radius()
        return s

    AUTO_RADIUS_SIDE = 2048  # 自动 背景半径 is measured on a copy at most this many pixels on its long side

    def _auto_background_radius(self: Any) -> float | None:
        """背景 自动 before a workflow: 3 × the nucleus diameter, as ``analysis.adapt`` would, measured
        on a reduced copy (a 1 GB picture took 71 s on the main thread in full) and kept for the file
        and picture size, so another time point or plane does not measure it again."""
        cache = self._preview.setdefault("auto_radius", {})
        key = (str(getattr(self, "path", "") or id(self.img)), tuple(self.img.channels.shape))
        if key not in cache:
            from dataclasses import replace

            from vexel.packs.fluo import analysis as an

            ch = self.img.channels
            f = max(1, int(np.ceil(max(ch.shape[-2:]) / self.AUTO_RADIUS_SIDE)))
            small = replace(self.img, channels=np.ascontiguousarray(ch[:, ::f, ::f]), stack=None,
                            pixel_size=None if self.img.pixel_size is None else self.img.pixel_size * f)  # fmt: skip
            nuc, cyto, _m = an.guess_roles(small)
            try:
                d = an.adapt(an.Settings(nuclear=nuc, cytoplasm=cyto), small)[0].diameter
                cache[key] = float(round(max(15.0, 3 * d * f))) if d else None  # adapt's rule, in full-size pixels
            except Exception:  # noqa: BLE001 - only the preview's background
                cache[key] = None
        return cache[key]

    def _preview_key(self: Any, s: Any) -> str:
        mode = self.z_mode.currentData() if self.img.stack is not None else "max"
        z = self.z_slider.value() if mode == "plane" else -1
        keep = {k: v for k, v in s.to_dict().items() if k not in ("gates", "coloc", "spots", "viability", "region", "method")}
        cal = [self.img.pixel_size, self.img.z_step]  # the theoretical PSF changes with them (像素 typed in ②)
        return json.dumps([id(self.img), mode, z, keep, self._psf_path, cal], sort_keys=True, default=str)

    def _schedule_preview(self: Any) -> None:
        if self._preview_wanted():
            self._preview_timer.start()
        if hasattr(self, "_refresh_display") and getattr(self, "img", None) is not None:
            self._refresh_display()

    def _start_preview(self: Any) -> None:
        if not self._preview_wanted():
            return
        s = self._preview_settings()
        key = self._preview_key(s)
        if key == self._preview["key"]:
            return
        if self._preview["thread"] is not None:
            self._preview["pending"] = True  # one at a time: the settings then in force run next
            return
        shown = self._shown if getattr(self, "_shown", None) is not None else self.img.channels
        th = _Preview(key, np.array(shown, np.float32, copy=True), self.img, s)
        th.finished_with.connect(self._preview_done)
        self._preview.update(thread=th, pending=False)
        self.preview_note.setText(tr("正在计算预览…"))
        threads.start(th)

    def _preview_done(self: Any, key: str, out: Any) -> None:
        th = self._preview["thread"]
        if th is not None:
            th.wait()
        self._preview["thread"] = None
        if isinstance(out, str):
            self.preview_note.setText(tr("预览失败：") + tr(out))
            self._preview.update(key=key, channels=None)
        else:
            self._preview.update(key=key, channels=out)
            self.preview_note.setText(tr("图上是预处理后的二维预览；卷帘左侧为原图"))
        if self._preview["pending"]:
            self._preview["pending"] = False
            self._start_preview()
        self._refresh_display()

    def wait_prep_preview(self: Any, timeout_ms: int = 60000) -> bool:
        """Tests and scripts: wait until the preview in force is computed."""
        from qtpy.QtCore import QCoreApplication, QElapsedTimer

        t = QElapsedTimer()
        t.start()
        while t.elapsed() < timeout_ms:
            QCoreApplication.processEvents()
            busy = self._preview_timer.isActive() or self._preview["thread"] is not None
            if not busy:
                return True
            QThread.msleep(10)
        return False

    def _prep_source(self: Any) -> tuple[np.ndarray, Any] | None:
        """On ② with a step on and its preview computed: the preview's channels and how they are
        coloured (``(C, h, w) -> RGB``); otherwise None (and the preview is started when due)."""
        from vexel.ui.fluo_canvas import auto_range, composite

        if not self._preview_wanted():
            self.preview_note.setText("")
            return None
        if self._preview["key"] != self._preview_key(self._preview_settings()) or self._preview["channels"] is None:
            self._preview_timer.start()
            return None
        c = self._preview["channels"]
        gammas = [r["gamma"].value() / 100 for r in self.channel_rows] if self.channel_rows else None
        colours, ranges, vis = list(self.img.colours), [auto_range(ch) for ch in c], self.visible_channels()
        return c, lambda t: composite(np.nan_to_num(t), colours, ranges, vis, gammas)

    def _prep_picture(self: Any, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """What the 2D view shows for ``rgb`` (the composite of the shown channels): on ② with a step
        on, the preview (once computed) and ``rgb`` as the 卷帘's "before"."""
        prep = self._prep_source()
        if prep is None:
            return rgb, None
        return prep[1](prep[0]), rgb

    def toggle_compare_split(self: Any, checked: bool | None = None) -> bool:
        """卷帘 (toolbar, Shift+B): the picture before preprocessing left of the yellow line."""
        on = (self.view.split is None) if checked is None else bool(checked)
        self.view.set_split(self._preview.get("split_pos", 0.5) if on else None)
        if self.split_act.isChecked() != on:
            self.split_act.setChecked(on)
        if on and not self.view.curtain.active():
            self.statusBar().showMessage(tr("卷帘对比预处理前后：在 ② 预处理 里打开一个步骤"))
        return on

    def open_step(self: Any, key: str) -> None:
        super().open_step(key)
        if getattr(self, "img", None) is not None:
            self._schedule_preview()  # on ②: the preview; elsewhere: the picture as it is


__all__ = ["DEFAULT_ON", "FLUO_PREP_OPS", "FluoPrepMixin"]
