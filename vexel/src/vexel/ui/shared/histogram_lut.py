"""Interactive intensity histogram and Window/Level (Min/Max/Gamma) LUT control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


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
        QPushButton,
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
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(4)

            self.canvas = _HistogramCanvas(self)
            self.canvas.window_dragged.connect(self._on_drag)
            lay.addWidget(self.canvas)

            row1 = QHBoxLayout()
            row1.setSpacing(4)
            self.min_spin = QDoubleSpinBox()
            self.max_spin = QDoubleSpinBox()
            self.gamma_spin = QDoubleSpinBox()
            for sp in (self.min_spin, self.max_spin):
                sp.setRange(-1e9, 1e9)
                sp.setDecimals(2)
            self.gamma_spin.setRange(0.2, 5.0)
            self.gamma_spin.setSingleStep(0.1)
            self.gamma_spin.setValue(1.0)
            self.min_spin.valueChanged.connect(self._emit_controls)
            self.max_spin.valueChanged.connect(self._emit_controls)
            self.gamma_spin.valueChanged.connect(self._emit_controls)
            row1.addWidget(QLabel("Min"))
            row1.addWidget(self.min_spin)
            row1.addWidget(QLabel("Max"))
            row1.addWidget(self.max_spin)
            row1.addWidget(QLabel("γ"))
            row1.addWidget(self.gamma_spin)
            lay.addLayout(row1)

            row2 = QHBoxLayout()
            row2.setSpacing(6)
            self.log_check = QCheckBox("Log")
            self.log_check.toggled.connect(self._recompute)
            self.auto_btn = QPushButton("Auto")
            self.auto_btn.clicked.connect(self.auto_stretch)
            self.reset_btn = QPushButton("Full")
            self.reset_btn.clicked.connect(self.reset_full)
            self.qc_label = QLabel("")
            row2.addWidget(self.log_check)
            row2.addWidget(self.auto_btn)
            row2.addWidget(self.reset_btn)
            row2.addWidget(self.qc_label, 1)
            lay.addLayout(row2)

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
            self.canvas.set_state(self._hist, self.min_spin.value(), self.max_spin.value())
            if self._hist.saturated_fraction > 1e-4:
                self.qc_label.setText(f"Sat {self._hist.saturated_fraction * 100:.2f}%")
            else:
                self.qc_label.setText("")

        def set_window(self, lo: float, hi: float, gamma: float = 1.0, *, emit: bool = True) -> None:
            self._syncing = True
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
