"""GUM measurement uncertainty propagation and MSA (Gage R&R / Type 1 repeatability) (M1.3).

Follows JCGM 100:2008 (GUM) for combining Type A (statistical repeatability / edge jitter) and
Type B (calibration scale uncertainty + pixel digitization) components into expanded uncertainty
``U = k * u_c``, and AIAG MSA 4th Ed. for Type 1 and crossed Gage R&R studies.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class UncertaintyBudget:
    value: float
    pixel_size: float
    u_cal: float  # standard uncertainty from calibration scale
    u_edge: float  # standard uncertainty from edge localization / repeatability
    u_pixel: float  # standard uncertainty from pixel digitization
    u_combined: float  # combined standard uncertainty u_c
    k: float  # coverage factor (2.0 -> ~95% confidence)
    expanded: float  # expanded uncertainty U = k * u_c
    rel_expanded: float  # U / |value| (NaN if value == 0)
    contrib_cal: float  # variance share [0, 1]
    contrib_edge: float
    contrib_pixel: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def combine_uncertainty(
    value: float,
    *,
    pixel_size: float = 1.0,
    rel_cal_uncertainty: float = 0.0,
    edge_sigma_px: float = 0.0,
    quantization_px: float = 1.0 / math.sqrt(12.0),
    k: float = 2.0,
) -> UncertaintyBudget:
    """Propagate independent calibration, edge-repeatability and digitization uncertainties.

    Parameters
    ----------
    value:
        Measured physical quantity (same unit as ``pixel_size``, e.g. metres or pixels).
    pixel_size:
        Physical length per pixel (``1.0`` when uncalibrated).
    rel_cal_uncertainty:
        Relative standard uncertainty ``u(s)/s`` of the calibration (e.g. ``0.005`` for 0.5%
        SEM magnification calibration, or ``1 / (sqrt(12) * bar_px)`` for a scale bar).
    edge_sigma_px:
        Standard uncertainty of edge/contour position in pixels (e.g. ``sigma_edge / sqrt(n)``).
    quantization_px:
        Pixel digitization standard uncertainty in pixels (rectangular distribution: ``1/sqrt(12)``).
    k:
        Coverage factor (default ``2.0`` for ~95% confidence).
    """
    v = float(value)
    s = abs(float(pixel_size))
    u_cal = abs(v) * max(0.0, float(rel_cal_uncertainty))
    u_edge = max(0.0, float(edge_sigma_px)) * s
    u_px = max(0.0, float(quantization_px)) * s
    var_total = u_cal**2 + u_edge**2 + u_px**2
    u_c = math.sqrt(var_total)
    expanded = float(k) * u_c
    rel = expanded / abs(v) if abs(v) > 0 else float("nan")
    if var_total > 0:
        c_cal, c_edge, c_px = u_cal**2 / var_total, u_edge**2 / var_total, u_px**2 / var_total
    else:
        c_cal = c_edge = c_px = 0.0
    return UncertaintyBudget(
        value=v,
        pixel_size=s,
        u_cal=u_cal,
        u_edge=u_edge,
        u_pixel=u_px,
        u_combined=u_c,
        k=float(k),
        expanded=expanded,
        rel_expanded=rel,
        contrib_cal=c_cal,
        contrib_edge=c_edge,
        contrib_pixel=c_px,
    )


def scale_bar_rel_uncertainty(bar_length_px: float, endpoint_error_px: float = 0.5) -> float:
    """Type B relative standard uncertainty of a scale-bar calibration (rectangular endpoint error)."""
    if bar_length_px <= 0:
        return float("nan")
    # Two endpoints contribute independently: sqrt(2) * (endpoint_error / sqrt(3))
    u_bar = math.sqrt(2.0 / 3.0) * abs(float(endpoint_error_px))
    return u_bar / float(bar_length_px)


@dataclass(frozen=True)
class Type1MsaResult:
    n: int
    mean: float
    sd: float
    three_sigma: float
    reference: float | None
    bias: float | None
    cg: float | None
    cgk: float | None
    status: str  # "acceptable" | "marginal" | "unacceptable" | "info"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def type1_msa(
    values: Sequence[float],
    *,
    reference: float | None = None,
    tolerance: float | None = None,
) -> Type1MsaResult:
    """AIAG Type 1 gage study (repeatability & bias on one reference standard).

    ``Cg = 0.2 * T / (6 * s)``, ``Cgk = (0.1 * T - |mean - ref|) / (3 * s)``; standard
    industrial acceptance threshold is ``Cg >= 1.33`` and ``Cgk >= 1.33``.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 2:
        raise ValueError("Type 1 MSA requires at least 2 finite repeated measurements")
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    bias = (mean - float(reference)) if reference is not None else None
    cg = cgk = None
    status = "info"
    if tolerance is not None and tolerance > 0:
        if sd > 0:
            cg = (0.2 * float(tolerance)) / (6.0 * sd)
            if bias is not None:
                cgk = (0.1 * float(tolerance) - abs(bias)) / (3.0 * sd)
        else:
            cg = float("inf")
            cgk = float("inf") if bias is not None and abs(bias) < 0.1 * float(tolerance) else None
        metric = min(cg, cgk) if (cg is not None and cgk is not None) else cg
        if metric is not None:
            status = "acceptable" if metric >= 1.33 else ("marginal" if metric >= 1.0 else "unacceptable")
    return Type1MsaResult(
        n=n,
        mean=mean,
        sd=sd,
        three_sigma=3.0 * sd,
        reference=float(reference) if reference is not None else None,
        bias=bias,
        cg=cg,
        cgk=cgk,
        status=status,
    )


@dataclass(frozen=True)
class GageRRResult:
    n_operators: int
    n_parts: int
    n_replicates: int
    sigma_repeatability: float  # EV
    sigma_reproducibility: float  # AV (operator + interaction)
    sigma_grr: float  # sqrt(EV^2 + AV^2)
    sigma_part: float  # PV
    sigma_total: float  # TV
    pct_grr_study: float  # 100 * sigma_grr / sigma_total
    pct_grr_tolerance: float | None  # 100 * 6 * sigma_grr / tolerance
    ndc: int  # number of distinct categories = floor(1.41 * PV / GRR)
    status: str  # "acceptable" (<10%) | "marginal" (10-30%) | "unacceptable" (>30%)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def crossed_gage_rr(data: np.ndarray, *, tolerance: float | None = None) -> GageRRResult:
    """Two-way crossed ANOVA Gage R&R on a balanced array of shape ``(operators, parts, replicates)``."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"crossed_gage_rr expects shape (operators, parts, replicates), got {arr.shape}")
    o, p, r = arr.shape
    if o < 1 or p < 2 or r < 2:
        raise ValueError("crossed_gage_rr requires >= 1 operator, >= 2 parts, >= 2 replicates")
    grand = float(arr.mean())
    op_means = arr.mean(axis=(1, 2))
    part_means = arr.mean(axis=(0, 2))
    cell_means = arr.mean(axis=2)

    ss_op = float(p * r * np.sum((op_means - grand) ** 2))
    ss_part = float(o * r * np.sum((part_means - grand) ** 2))
    ss_inter = float(r * np.sum((cell_means - op_means[:, None] - part_means[None, :] + grand) ** 2))
    ss_equip = float(np.sum((arr - cell_means[:, :, None]) ** 2))

    df_op = max(o - 1, 1)
    df_part = p - 1
    df_inter = max((o - 1) * (p - 1), 1)
    df_equip = o * p * (r - 1)

    ms_op = ss_op / df_op if o > 1 else 0.0
    ms_part = ss_part / df_part
    ms_inter = ss_inter / df_inter if o > 1 else 0.0
    ms_equip = ss_equip / df_equip

    var_repeat = max(ms_equip, 0.0)
    var_inter = max((ms_inter - ms_equip) / r, 0.0) if o > 1 else 0.0
    var_op = max((ms_op - ms_inter) / (p * r), 0.0) if o > 1 else 0.0
    var_reprod = var_op + var_inter
    var_grr = var_repeat + var_reprod
    var_part = max((ms_part - (ms_inter if o > 1 else ms_equip)) / (o * r), 0.0)
    var_total = var_grr + var_part

    ev = math.sqrt(var_repeat)
    av = math.sqrt(var_reprod)
    grr = math.sqrt(var_grr)
    pv = math.sqrt(var_part)
    tv = math.sqrt(var_total)
    pct_study = (100.0 * grr / tv) if tv > 0 else 0.0
    pct_tol = (100.0 * 6.0 * grr / float(tolerance)) if (tolerance is not None and tolerance > 0) else None
    ndc = int(math.floor(1.41 * pv / grr)) if grr > 0 else 999
    key_pct = pct_tol if pct_tol is not None else pct_study
    status = "acceptable" if key_pct < 10.0 else ("marginal" if key_pct <= 30.0 else "unacceptable")
    return GageRRResult(
        n_operators=o,
        n_parts=p,
        n_replicates=r,
        sigma_repeatability=ev,
        sigma_reproducibility=av,
        sigma_grr=grr,
        sigma_part=pv,
        sigma_total=tv,
        pct_grr_study=pct_study,
        pct_grr_tolerance=pct_tol,
        ndc=ndc,
        status=status,
    )
