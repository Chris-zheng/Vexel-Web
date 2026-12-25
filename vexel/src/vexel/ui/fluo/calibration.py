"""像素大小 and z 间距 typed in the 荧光细胞 window (2026-12-25).

A file without a calibration left the window with no way to give one: the theoretical PSF of
② 反卷积 asked for a pixel size "in the image information", which did not exist, and the
measurements stayed in pixels. ``FluoCalibrationMixin`` puts both values under the image line of
② 预处理, filled from the file (未知 when it has none), and applies a typed value to every time
point and scene of that file, to the preview, the scale bar and the analysis record (so 重新运行
replays with it: ``record.read_info`` keeps ``pixel_size`` and ``z_step``)."""

from __future__ import annotations

from typing import Any

from qtpy.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from vexel.i18n import tr


def _spin(tip: str) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(0.0, 1000.0)
    s.setDecimals(4)
    s.setSingleStep(0.01)
    s.setSuffix(" µm")
    s.setSpecialValueText(tr("未知"))  # 0: not known
    s.setKeyboardTracking(False)  # applied when typing is done, not at every digit
    s.setToolTip(tr(tip))
    return s


class FluoCalibrationMixin:
    _cal_override: dict[str, Any] = {}

    def _build_calibration_row(self: Any) -> QWidget:
        """像素 [ ] µm · z 间距 [ ] µm (z only for a z-stack)."""
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        self.pixel_spin = _spin("每个像素的边长（微米），文件里有记录时自动填入。理论 PSF、以微米计的尺寸和比例尺都用它")
        self.z_step_spin = _spin("z-stack 相邻两层的间距（微米），文件里有记录时自动填入。三维的理论 PSF 和体积用它")
        self.z_step_label = QLabel(tr("z 间距"))
        h.addWidget(QLabel(tr("像素")))
        h.addWidget(self.pixel_spin, 1)
        h.addWidget(self.z_step_label)
        h.addWidget(self.z_step_spin, 1)
        for s in (self.pixel_spin, self.z_step_spin):
            s.valueChanged.connect(lambda _v: self.set_calibration(self.pixel_spin.value() or None, self.z_step_spin.value() or None))
        self._cal_override = {}
        return row

    def _fill_calibration(self: Any) -> None:
        img = getattr(self, "img", None)
        if img is None or not hasattr(self, "pixel_spin"):
            return
        stack = img.stack is not None or img.z_planes > 1
        for s, v in ((self.pixel_spin, img.pixel_size), (self.z_step_spin, img.z_step)):
            s.blockSignals(True)
            s.setValue(float(v or 0.0))
            s.blockSignals(False)
        self.z_step_label.setVisible(stack)
        self.z_step_spin.setVisible(stack)

    def _calibrated(self: Any, img: Any, path: Any = None) -> Any:
        """``img`` with the values typed for its file (another time point or scene of it)."""
        o = self._cal_override
        if img is not None and o and str(path if path is not None else getattr(self, "path", "")) == o.get("path"):
            img.pixel_size = o.get("pixel_size")
            img.z_step = o.get("z_step") if (img.stack is not None or img.z_planes > 1) else None
        return img

    def _new_file_calibration(self: Any, img: Any, path: str) -> Any:
        """On every picture shown: a new file forgets the values typed for the last one."""
        if self._cal_override and self._cal_override.get("path") != str(path):
            self._cal_override = {}
        return self._calibrated(img, path)

    def image_info_text(self: Any) -> str:
        img = self.img
        px = f"{img.pixel_size:.4g} µm" if img.pixel_size else tr("未标定")
        if img.stack is not None:
            z = tr(f"，{img.z_planes} 层 z-stack") + (tr(f"（z 间距 {img.z_step:.3g} µm）") if img.z_step else " · " + tr("z 间距未知"))
        else:
            z = tr(f"，{img.z_planes} 层 z 最大投影") if img.z_planes > 1 else ""
        return tr(f"{img.shape[1]} × {img.shape[0]} 像素，{img.n_channels} 个通道，像素 {px}") + z

    def set_calibration(self: Any, pixel_size: float | None, z_step: float | None = None) -> bool:
        """Use ``pixel_size`` (µm per pixel) and ``z_step`` (µm between planes) for this file;
        None = unknown. Results measured with the old values are removed (their µm are wrong)."""
        img = getattr(self, "img", None)
        if img is None:
            return False
        px = float(pixel_size) if pixel_size and pixel_size > 0 else None
        z = float(z_step) if z_step and z_step > 0 and (img.stack is not None or img.z_planes > 1) else None
        if (img.pixel_size, img.z_step) == (px, z):
            return False
        before = {"pixel_size": img.pixel_size, "z_step": img.z_step}
        self._cal_override = {"path": str(getattr(self, "path", "")), "pixel_size": px, "z_step": z}
        self._calibrated(img)  # other time points get it as they are read (zstack_controller)
        self.view.set_pixel_size(px)
        self._show_image_info()
        had = getattr(self, "result", None) is not None or getattr(self, "timelapse", None) is not None
        if had:
            self._clear_results()
        self._audit("calibrate", before=before, after={"pixel_size": px, "z_step": z})
        if hasattr(self, "_show_psf_source"):
            self._show_psf_source()
        if hasattr(self, "_schedule_preview"):
            self._schedule_preview()
        self._update_step_summaries()
        self.statusBar().showMessage(tr("像素大小已改") + (tr("：之前的结果已移除，请重新运行") if had else ""))
        return True


__all__ = ["FluoCalibrationMixin"]
