"""② 预处理: flat field, channel registration, denoising and deconvolution (``fluo.restore``).

The switches feed ``Settings`` in ``current_settings``; they stay as the user set them when a
workflow is chosen, and a record's settings restore them (``_prep_from_settings``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QWidget,
)

from vexel.i18n import tr
from vexel.packs.fluo import restore as rs

DENOISE = (("none", "关"), ("gaussian", "高斯"), ("median", "中值"), ("nlm", "非局部均值（保边，较慢）"))
DECON = (("none", "关"), ("rl", "Richardson–Lucy（迭代，效果好）"), ("wiener", "Wiener（一次计算，快）"))
IMMERSION = (("air", "空气"), ("water", "水"), ("silicone", "硅油"), ("glycerol", "甘油"), ("oil", "油"))
MODALITY = (("widefield", "宽场"), ("confocal", "共聚焦"), ("multiphoton", "双光子"))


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


class FluoPrepMixin:
    """The image-correction switches on the ② 预处理 page."""

    def _build_prep_options(self: Any, layout: Any) -> None:
        box = QGroupBox(tr("校正与复原"))
        form = QFormLayout(box)
        self.flat_box = QCheckBox(tr("平场校正"))
        self.flat_box.setToolTip(tr("除以均匀荧光样品拍的平场图，校正照明不均；平场图为单通道（所有通道共用）或与图像同样通道数"))
        self.flat_label = QLabel(tr("未选择"))
        self.flat_btn = QPushButton(tr("选择平场图…"))
        self.flat_btn.clicked.connect(lambda: self.choose_flat())
        self.flat_box.toggled.connect(lambda on: (on and not self._flat_path and self.choose_flat()))
        form.addRow(self.flat_box, _row(self.flat_label, self.flat_btn, stretch=0))
        self.register_box = QCheckBox(tr("通道配准"))
        self.register_box.setToolTip(tr("用相位相关测出各通道相对参考通道的平移（色差），测量前对齐"))
        self.register_combo = QComboBox()
        form.addRow(self.register_box, _row(QLabel(tr("参考通道")), self.register_combo, stretch=1))
        self.denoise_combo = _combo(DENOISE)
        self.denoise_combo.setToolTip(tr("分割前降噪；测量仍用未降噪的图像"))
        self.denoise_spin = QDoubleSpinBox()
        self.denoise_spin.setRange(0.2, 5)
        self.denoise_spin.setSingleStep(0.1)
        self.denoise_spin.setValue(1.0)
        self.denoise_spin.setToolTip(tr("降噪强度：高斯、中值为像素半径，非局部均值为噪声水平的倍数"))
        form.addRow(tr("降噪"), _row(self.denoise_combo, self.denoise_spin, stretch=0))
        self.decon_combo = _combo(DECON)
        self.decon_combo.setToolTip(tr("反卷积：按显微镜的点扩散函数（PSF）去掉一部分模糊，z-stack 在投影前三维计算；用于分割，测量默认仍用校正后的原图"))
        self.decon_iter = QSpinBox()
        self.decon_iter.setRange(1, 200)
        self.decon_iter.setValue(30)
        self.decon_iter.setSuffix(tr(" 次"))
        self.decon_iter.setToolTip(tr("Richardson–Lucy 迭代次数：越多越锐利，噪声也越多"))
        form.addRow(tr("反卷积"), _row(self.decon_combo, self.decon_iter, stretch=0))
        self.psf_combo = _combo((("theoretical", "理论（按物镜参数）"), ("file", "PSF 文件")))
        self.psf_file_btn = QPushButton(tr("选择文件…"))
        self.psf_file_btn.clicked.connect(lambda: self.choose_psf_file())
        self.bead_btn = QPushButton(tr("从珠子图生成…"))
        self.bead_btn.setToolTip(tr("选一张亚分辨率荧光珠的图（最好是 z-stack），把孤立、未饱和的珠子对齐平均，得到实测 PSF；"
                                    "多色珠子图每个通道各得一个 PSF，通道顺序须与样品图相同"))  # fmt: skip
        self.bead_btn.clicked.connect(lambda: self.psf_from_bead_image())
        form.addRow(tr("PSF"), _row(self.psf_combo, self.psf_file_btn, self.bead_btn, stretch=0))
        self.psf_label = QLabel("")
        self.psf_label.setWordWrap(True)
        form.addRow("", self.psf_label)
        self.na_spin = QDoubleSpinBox()
        self.na_spin.setRange(0.05, 1.7)
        self.na_spin.setDecimals(2)
        self.na_spin.setSingleStep(0.05)
        self.na_spin.setPrefix("NA ")
        self.immersion_combo = _combo(IMMERSION)
        self.modality_combo = _combo(MODALITY)
        self.optics_row = _row(self.na_spin, self.immersion_combo, self.modality_combo)
        self.optics_row.setToolTip(tr("理论 PSF 用的物镜数值孔径、浸没介质和成像方式；文件里有记录时自动填入"))
        form.addRow(tr("物镜"), self.optics_row)
        self.measure_decon_box = QCheckBox(tr("测量也用降噪/反卷积后的图像（高级）"))
        self.measure_decon_box.setToolTip(tr("默认只在降噪、反卷积后的图像上分割，强度在校正后的原图上测量，"
                                              "因为反卷积会在像素之间搬动光、改变每个细胞的强度和"))  # fmt: skip
        form.addRow("", self.measure_decon_box)
        self._flat_path: str | None = None
        self._psf_path: str | None = None
        for w in (self.decon_combo, self.psf_combo):
            w.currentIndexChanged.connect(lambda _i: self._prep_visibility())
        self._prep_visibility()
        layout.addWidget(box)

    def _prep_visibility(self: Any) -> None:
        on = self.decon_combo.currentData() != "none"
        theoretical = self.psf_combo.currentData() == "theoretical"
        self.decon_iter.setVisible(on and self.decon_combo.currentData() == "rl")
        for w in (self.psf_combo, self.bead_btn, self.psf_label, self.measure_decon_box):
            w.setEnabled(on)
        self.psf_file_btn.setEnabled(on and not theoretical)
        self.optics_row.setEnabled(on and theoretical)
        self._show_psf_source()

    def _show_psf_source(self: Any) -> None:
        if self.psf_combo.currentData() == "file":
            self.psf_label.setText(tr("PSF 文件：") + (Path(self._psf_path).name if self._psf_path else tr("未选择")))
            return
        img = getattr(self, "img", None)
        if img is None:
            self.psf_label.setText("")
            return
        known = set(rs.read_optics(img)["known"])
        lacking = [tr(t) for k, t in (("na", "数值孔径"), ("immersion", "浸没介质"), ("modality", "成像方式")) if k not in known]
        self.psf_label.setText(tr("物镜参数来自文件") if not lacking else tr("文件没有记录：") + tr("、").join(lacking) + tr("，请核对"))

    def _fill_channel_combos(self: Any) -> None:
        super()._fill_channel_combos()
        self.register_combo.clear()
        self.register_combo.addItems(self.img.names)
        o = rs.read_optics(self.img)
        self.na_spin.setValue(o["na"])
        self.immersion_combo.setCurrentIndex(max(0, self.immersion_combo.findData(o["immersion"])))
        self.modality_combo.setCurrentIndex(max(0, self.modality_combo.findData(o["modality"])))
        self._show_psf_source()
        self._check_flat_fits()

    def _check_flat_fits(self: Any) -> None:
        """A new image: the chosen flat-field image stays only if it fits (size, channels)."""
        if not self._flat_path:
            return
        from vexel.packs.fluo.analysis import load_flat

        try:
            load_flat(self._flat_path, self.img)
        except (OSError, ValueError) as e:
            self._flat_path = None
            self.flat_box.blockSignals(True)
            self.flat_box.setChecked(False)
            self.flat_box.blockSignals(False)
            self.flat_label.setText(tr("已关闭：平场图与这张图不符"))
            self.flat_label.setToolTip(tr(str(e)))

    def choose_flat(self: Any, path: str | None = None) -> bool:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("平场图"), "", tr("图像") + " (*.tif *.tiff *.png)")
        if not path:
            if not self._flat_path:
                self.flat_box.setChecked(False)
            return False
        self._flat_path = str(path)
        self.flat_label.setText(Path(path).name)
        self.flat_label.setToolTip(str(path))
        self.flat_box.setChecked(True)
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
        self.psf_combo.setCurrentIndex(self.psf_combo.findData("file"))
        self._show_psf_source()
        return True

    def psf_from_bead_image(self: Any, path: str | None = None, out: str | None = None) -> str | None:
        """PSF → 从珠子图生成…: average the beads of an image, save the PSF as a TIFF (next to
        Vexel's settings unless ``out``) and use it. Returns the PSF file."""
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
        self.psf_combo.setCurrentIndex(self.psf_combo.findData("file"))
        self.decon_combo.setCurrentIndex(max(self.decon_combo.currentIndex(), 1))
        self._show_psf_source()
        self.statusBar().showMessage(tr(f"PSF 由 {n} 个珠子平均得到，已保存为 {target.name}"))
        return str(target)

    def current_settings(self: Any) -> Any:
        s = super().current_settings()
        s.flat_path = self._flat_path if self.flat_box.isChecked() else None
        s.register_to = self.register_combo.currentIndex() if self.register_box.isChecked() and self.register_combo.count() else None
        s.denoise = self.denoise_combo.currentData()
        s.denoise_strength = float(self.denoise_spin.value())
        s.decon = self.decon_combo.currentData()
        s.decon_iterations = int(self.decon_iter.value())
        s.psf_source = self.psf_combo.currentData()
        s.psf_path = self._psf_path if s.psf_source == "file" else None
        if s.decon != "none" and s.psf_source == "theoretical":  # the optics used, so a batch run makes the same PSF
            s.na = float(self.na_spin.value())
            s.immersion = self.immersion_combo.currentData()
            s.modality = self.modality_combo.currentData()
        s.measure_deconvolved = bool(self.measure_decon_box.isChecked()) and (s.decon != "none" or s.denoise != "none")
        return s

    def _prep_from_settings(self: Any, s: Any) -> None:
        """A record's corrections back into the switches."""
        if s.flat_path:
            self.choose_flat(s.flat_path)
        else:
            self.flat_box.setChecked(False)
        self.register_box.setChecked(s.register_to is not None)
        if s.register_to is not None and s.register_to < self.register_combo.count():
            self.register_combo.setCurrentIndex(s.register_to)
        self.denoise_combo.setCurrentIndex(max(0, self.denoise_combo.findData(s.denoise)))
        self.denoise_spin.setValue(s.denoise_strength)
        self.decon_combo.setCurrentIndex(max(0, self.decon_combo.findData(s.decon)))
        self.decon_iter.setValue(s.decon_iterations)
        self._psf_path = s.psf_path
        self.psf_combo.setCurrentIndex(max(0, self.psf_combo.findData(s.psf_source)))
        if s.na:
            self.na_spin.setValue(s.na)
        if s.immersion:
            self.immersion_combo.setCurrentIndex(max(0, self.immersion_combo.findData(s.immersion)))
        if s.modality:
            self.modality_combo.setCurrentIndex(max(0, self.modality_combo.findData(s.modality)))
        self.measure_decon_box.setChecked(bool(s.measure_deconvolved))
        self._prep_visibility()


__all__ = ["FluoPrepMixin"]
