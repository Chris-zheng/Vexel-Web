"""Interactive intensity histogram and Window/Level (Min/Max/Gamma) LUT control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vexel.i18n import tr


@dataclass(frozen=True)
class HistogramData:
    counts: np.ndarray  # (bins,) float64 counts (or log1p(counts) when log_scale=True)
    edges: np.ndarray  # (bins + 1,) float64 bin edges
    data_min: float
    data_max: float
    p_low: float  # 0.5th percentile auto-window lower bound
    p_high: float  # 99.5th percentile auto-window upper bound
    saturated_fraction: float
    underexposed_fraction: float


def compute_histogram(
    image: np.ndarray,
    *,
    bins: int = 128,
    log_scale: bool = False,
    saturation: float | None = None,
    underexposure: float | None = None,
    sample: int = 1_000_000,
) -> HistogramData:
    """Compute a fast subsampled intensity histogram and auto-window quantiles for 2D/3D arrays."""
    flat = np.asarray(image, dtype=np.float32).ravel()
    if flat.size > sample:
        flat = flat[:: flat.size // sample + 1]
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return HistogramData(
            counts=np.zeros(bins, dtype=np.float64),
            edges=np.linspace(0.0, 1.0, bins + 1),
            data_min=0.0,
            data_max=1.0,
            p_low=0.0,
            p_high=1.0,
            saturated_fraction=0.0,
            underexposed_fraction=0.0,
        )
    dmin = float(finite.min())
    dmax = float(finite.max())
    span = max(dmax - dmin, 1e-6)
    counts_raw, edges = np.histogram(finite, bins=bins, range=(dmin, dmin + span))
    counts = np.log1p(counts_raw.astype(np.float64)) if log_scale else counts_raw.astype(np.float64)
    p_lo, p_hi = np.percentile(finite, (0.5, 99.5))
    if p_hi <= p_lo:
        p_lo, p_hi = dmin, dmin + span
    sat_frac = float(np.mean(finite >= saturation)) if saturation is not None else 0.0
    under_frac = float(np.mean(finite <= underexposure)) if underexposure is not None else 0.0
    return HistogramData(
        counts=counts,
        edges=edges,
        data_min=dmin,
        data_max=dmin + span,
        p_low=float(p_lo),
        p_high=float(p_hi),
        saturated_fraction=sat_frac,
        underexposed_fraction=under_frac,
    )


def display_decimals(span: float, *, integer: bool = False) -> int:
    """Decimals that show a display window over ``span`` to about 1/1000 of it: none for
    integer images; 3 for a 0–1 float image, 5 for 0–0.01, none from a span of 1000 up."""
    if integer:
        return 0
    if not np.isfinite(span) or span <= 0:
        return 3
    return int(min(6, max(0, 3 - int(np.ceil(np.log10(span))))))


def apply_window_lut(image: np.ndarray, lo: float, hi: float, gamma: float = 1.0) -> np.ndarray:
    """Map an arbitrary float/int array into ``[0, 1]`` using window ``[lo, hi]`` and ``gamma``."""
    a = np.asarray(image, dtype=np.float32)
    span = max(float(hi) - float(lo), 1e-6)
    norm = np.clip((a - float(lo)) / span, 0.0, 1.0)
    g = float(gamma)
    if abs(g - 1.0) > 1e-3:
        norm = np.power(norm, 1.0 / max(g, 0.05))
    return norm


try:
    from qtpy.QtCore import Qt, Signal
    from qtpy.QtGui import QColor, QPainter, QPen
    from qtpy.QtWidgets import (
        QCheckBox,
        QDoubleSpinBox,
        QHBoxLayout,
        QLabel,
        QToolButton,
        QVBoxLayout,
        QWidget,
    )

    class _HistogramCanvas(QWidget):
        """Compact bar histogram with draggable min/max window lines."""

        window_dragged = Signal(float, float)

        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self.setMinimumHeight(72)
            self.setMaximumHeight(92)
            self._hist: HistogramData | None = None
            self._lo = 0.0
            self._hi = 1.0
            self._dragging: str | None = None

        def set_state(self, hist: HistogramData | None, lo: float, hi: float) -> None:
            self._hist = hist
            self._lo = lo
            self._hi = hi
            self.update()

        def _val_to_x(self, v: float) -> float:
            if self._hist is None:
                return 0.0
            span = max(self._hist.data_max - self._hist.data_min, 1e-6)
            return ((v - self._hist.data_min) / span) * max(1, self.width() - 2) + 1.0

        def _x_to_val(self, x: float) -> float:
            if self._hist is None:
                return 0.0
            frac = min(1.0, max(0.0, (x - 1.0) / max(1, self.width() - 2)))
            return self._hist.data_min + frac * (self._hist.data_max - self._hist.data_min)

        def mousePressEvent(self, ev: Any) -> None:  # noqa: N802
            if self._hist is None:
                return
            x = float(ev.position().x()) if hasattr(ev, "position") else float(ev.x())
            d_lo = abs(x - self._val_to_x(self._lo))
            d_hi = abs(x - self._val_to_x(self._hi))
            self._dragging = "lo" if d_lo <= d_hi else "hi"
            self._update_drag(x)

        def mouseMoveEvent(self, ev: Any) -> None:  # noqa: N802
            if self._dragging is None:
                return
            x = float(ev.position().x()) if hasattr(ev, "position") else float(ev.x())
            self._update_drag(x)

        def mouseReleaseEvent(self, ev: Any) -> None:  # noqa: N802
            self._dragging = None

        def _update_drag(self, x: float) -> None:
            if self._hist is None:
                return
            v = self._x_to_val(x)
            eps = (self._hist.data_max - self._hist.data_min) * 1e-3
            if self._dragging == "lo":
                self._lo = min(v, self._hi - eps)
            else:
                self._hi = max(v, self._lo + eps)
            self.update()
            self.window_dragged.emit(self._lo, self._hi)

        def paintEvent(self, _ev: Any) -> None:  # noqa: N802
            p = QPainter(self)
            w, h = self.width(), self.height()
            p.fillRect(0, 0, w, h, QColor("#111622"))
            if self._hist is None or self._hist.counts.size == 0:
                p.end()
                return
            top = float(self._hist.counts.max()) or 1.0
            n = int(self._hist.counts.size)
            bw = max(1.0, (w - 2) / n)
            bar_col = QColor("#60a5fa")
            bar_col.setAlpha(180)
            for i, c in enumerate(self._hist.counts):
                bh = int((h - 6) * (float(c) / top))
                if bh > 0:
                    p.fillRect(int(1 + i * bw), h - 2 - bh, max(1, int(bw)), bh, bar_col)
            x_lo = int(self._val_to_x(self._lo))
            x_hi = int(self._val_to_x(self._hi))
            p.setPen(QPen(QColor("#38bdf8"), 2))
            p.drawLine(x_lo, 2, x_lo, h - 2)
            p.setPen(QPen(QColor("#f59e0b"), 2))
            p.drawLine(x_hi, 2, x_hi, h - 2)
            p.end()

    class HistogramLutWidget(QWidget):
        """Interactive histogram + Min/Max/Gamma LUT widget for scientific display."""

        lut_changed = Signal(float, float, float)  # (lo, hi, gamma)

        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self._image: np.ndarray | None = None
            self._saturation: float | None = None
            self._hist: HistogramData | None = None
            self._syncing = False

            lay = QVBoxLayout(self)
            lay.setContentsMargins(2, 0, 2, 0)
            lay.setSpacing(4)

            self.canvas = _HistogramCanvas(self)
            self.canvas.window_dragged.connect(self._on_drag)
            lay.addWidget(self.canvas)

            # The panel is narrow (the 图层 dock is ~230 px): Min and Max get a row of their own and
            # no −/+ buttons, so a value like 65535 is never hidden behind them. Dragging the lines,
            # the arrow keys and the mouse wheel still change the values.
            row1 = QHBoxLayout()
            row1.setSpacing(4)
            self.min_spin = QDoubleSpinBox()
            self.max_spin = QDoubleSpinBox()
            self.gamma_spin = QDoubleSpinBox()
            for sp in (self.min_spin, self.max_spin, self.gamma_spin):
                # no −/+: zero-width buttons (setButtonSymbols(NoButtons) under the theme's style
                # sheet leaves the text field 1 px wide), and no room kept for them
                sp.setStyleSheet(
                    "QDoubleSpinBox { padding-left: 4px; padding-right: 4px; }"
                    " QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 0px; border: none; }"
                    " QDoubleSpinBox::up-arrow, QDoubleSpinBox::down-arrow { image: none; width: 0px; height: 0px; }"
                )
                sp.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                sp.setKeyboardTracking(False)  # typing 65535 applies once, not at 6, 65, 655…
            for sp in (self.min_spin, self.max_spin):
                sp.setRange(0.0, 1.0)
                sp.setDecimals(2)
                sp.setMinimumWidth(56)
            self.min_spin.setToolTip(tr("显示下限（蓝线）：低于它的像素显示为黑"))
            self.max_spin.setToolTip(tr("显示上限（橙线）：高于它的像素显示为白"))
            self.gamma_spin.setRange(0.2, 5.0)
            self.gamma_spin.setSingleStep(0.1)
            self.gamma_spin.setValue(1.0)
            self.gamma_spin.setFixedWidth(46)
            self.gamma_spin.setToolTip(tr("伽马：小于 1 时暗处更亮；只影响显示"))
            self.min_spin.valueChanged.connect(self._emit_controls)
            self.max_spin.valueChanged.connect(self._emit_controls)
            self.gamma_spin.valueChanged.connect(self._emit_controls)
            # Min and Max each on a line of their own: side by side in the 230 px layer panel, a
            # wider font (Windows) hid the last digit of 65535
            row1b = QHBoxLayout()
            row1b.setSpacing(4)
            for row, name, sp in ((row1, "Min", self.min_spin), (row1b, "Max", self.max_spin)):
                label = QLabel(name)
                label.setMinimumWidth(label.fontMetrics().horizontalAdvance("Max") + 4)
                row.addWidget(label)
                row.addWidget(sp, 1)
                lay.addLayout(row)

            row2 = QHBoxLayout()
            row2.setSpacing(6)
            row2.addWidget(QLabel("γ"))
            row2.addWidget(self.gamma_spin)
            self.log_check = QCheckBox("Log")
            self.log_check.toggled.connect(self._recompute)
            self.auto_btn = QToolButton()
            self.auto_btn.setText("Auto")
            self.auto_btn.clicked.connect(self.auto_stretch)
            self.reset_btn = QToolButton()
            self.reset_btn.setText("Full")
            self.reset_btn.clicked.connect(self.reset_full)
            row2.addWidget(self.log_check)
            row2.addStretch(1)
            row2.addWidget(self.auto_btn)
            row2.addWidget(self.reset_btn)
            lay.addLayout(row2)
            self.qc_label = QLabel("")  # its own line: "Sat 12.34%" does not squeeze the buttons
            self.qc_label.setObjectName("muted")
            self.qc_label.hide()
            lay.addWidget(self.qc_label)

        def set_image(self, image: np.ndarray, *, saturation: float | None = None, auto: bool = True) -> None:
            self._image = image
            self._saturation = saturation
            self._recompute()
            if auto and self._hist is not None:
                self.set_window(self._hist.p_low, self._hist.p_high, 1.0, emit=False)

        def _recompute(self) -> None:
            if self._image is None:
                return
            self._hist = compute_histogram(
                self._image,
                log_scale=self.log_check.isChecked(),
                saturation=self._saturation,
                underexposure=0.0,
            )
            self._fit_spins(self._hist.data_min, self._hist.data_max)
            self.canvas.set_state(self._hist, self.min_spin.value(), self.max_spin.value())
            if self._hist.saturated_fraction > 1e-4:
                self.qc_label.setText(f"Sat {self._hist.saturated_fraction * 100:.2f}%")
                self.qc_label.show()
            else:
                self.qc_label.setText("")
                self.qc_label.hide()

        def _fit_spins(self, lo: float, hi: float) -> None:
            """Decimals, step and range for Min/Max from the image: whole numbers for integer
            images, enough decimals for small float ranges (0–0.01 shows 0.00010, not 0.00)."""
            integer = self._image is not None and np.issubdtype(np.asarray(self._image).dtype, np.integer)
            span = max(float(hi) - float(lo), 1e-12)
            decimals = display_decimals(span, integer=integer)
            was = self._syncing
            self._syncing = True  # re-ranging must not look like the person editing
            for sp in (self.min_spin, self.max_spin):
                cur = sp.value()
                sp.setDecimals(decimals)
                sp.setSingleStep(max(1.0, round(span / 100)) if integer else span / 100)
                sp.setRange(min(float(lo) - span, cur), max(float(hi) + span, cur))
            self._syncing = was

        def set_window(self, lo: float, hi: float, gamma: float = 1.0, *, emit: bool = True) -> None:
            self._syncing = True
            for sp in (self.min_spin, self.max_spin):  # a window outside the data (e.g. the camera's full range) is kept
                sp.setRange(min(sp.minimum(), float(lo)), max(sp.maximum(), float(hi)))
            self.min_spin.setValue(float(lo))
            self.max_spin.setValue(float(hi))
            self.gamma_spin.setValue(float(gamma))
            self._syncing = False
            self.canvas.set_state(self._hist, float(lo), float(hi))
            if emit:
                self.lut_changed.emit(float(lo), float(hi), float(gamma))

        def auto_stretch(self) -> None:
            if self._hist is not None:
                self.set_window(self._hist.p_low, self._hist.p_high, 1.0, emit=True)

        def reset_full(self) -> None:
            if self._hist is not None:
                self.set_window(self._hist.data_min, self._hist.data_max, 1.0, emit=True)

        def _on_drag(self, lo: float, hi: float) -> None:
            self.set_window(lo, hi, self.gamma_spin.value(), emit=True)

        def _emit_controls(self) -> None:
            if self._syncing:
                return
            lo, hi, g = self.min_spin.value(), self.max_spin.value(), self.gamma_spin.value()
            self.canvas.set_state(self._hist, lo, hi)
            self.lut_changed.emit(lo, hi, g)
except Exception:  # pragma: no cover - headless environments without Qt
    HistogramLutWidget = None  # type: ignore[assignment,misc]
