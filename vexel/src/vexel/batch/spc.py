"""Industrial Statistical Process Control (SPC): I-MR / Xbar-R, Cp/Cpk/Pp/Ppk, Nelson Rules 1-8 & SVG charts (M1.3)."""

from __future__ import annotations

import html
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

# Standard ASTM / AIAG control chart constants for subgroup size n = 2..10
_D2 = {2: 1.128379167, 3: 1.692568751, 4: 2.058750746, 5: 2.325928947, 6: 2.534412721, 7: 2.704356751, 8: 2.847200612, 9: 2.970026324, 10: 3.077505462}
_D3 = {2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 0.076, 8: 0.136, 9: 0.184, 10: 0.223}
_D4 = {2: 3.2665, 3: 2.5746, 4: 2.2821, 5: 2.1145, 6: 2.0038, 7: 1.9241, 8: 1.8640, 9: 1.8161, 10: 1.7770}


@dataclass(frozen=True)
class SpcSpec:
    metric: str
    unit: str = ""
    usl: float | None = None
    lsl: float | None = None
    target: float | None = None
    subgroup_size: int = 1


@dataclass(frozen=True)
class NelsonViolation:
    rule: int
    index: int  # 0-based index of the subgroup/point that triggered the rule
    description: str


@dataclass
class SpcReport:
    spec: SpcSpec
    n_points: int
    n_subgroups: int
    chart_type: str  # "I-MR" | "Xbar-R"
    mean: float
    sigma_within: float
    sigma_overall: float
    cl: float
    ucl: float
    lcl: float
    range_cl: float
    range_ucl: float
    range_lcl: float
    cp: float | None
    cpk: float | None
    pp: float | None
    ppk: float | None
    oos_count: int
    yield_rate: float
    series: list[float] = field(default_factory=list)
    ranges: list[float] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    violations: list[NelsonViolation] = field(default_factory=list)

    @property
    def in_control(self) -> bool:
        return len(self.violations) == 0 and self.oos_count == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_nelson_rules(values: Sequence[float], cl: float, sigma: float) -> list[NelsonViolation]:
    """Evaluate all 8 Nelson Out-of-Control rules on ``values`` against ``cl`` and ``sigma``."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0 or not math.isfinite(sigma) or sigma <= 0:
        return []
    z = (v - cl) / sigma
    out: list[NelsonViolation] = []

    # Rule 1: 1 point > 3 sigma from CL
    for i in range(n):
        if abs(z[i]) > 3.0:
            out.append(NelsonViolation(1, i, f"Point #{i + 1} beyond 3σ (z={z[i]:+.2f})"))

    # Rule 2: 9 consecutive points on same side of CL
    if n >= 9:
        for i in range(8, n):
            w = z[i - 8 : i + 1]
            if np.all(w > 0) or np.all(w < 0):
                out.append(NelsonViolation(2, i, f"9 consecutive points on same side of CL ending at #{i + 1}"))

    # Rule 3: 6 consecutive points strictly increasing or decreasing
    if n >= 6:
        for i in range(5, n):
            d = np.diff(v[i - 5 : i + 1])
            if np.all(d > 0) or np.all(d < 0):
                out.append(NelsonViolation(3, i, f"6 consecutive trending points ending at #{i + 1}"))

    # Rule 4: 14 consecutive points alternating up and down
    if n >= 14:
        for i in range(13, n):
            d = np.diff(v[i - 13 : i + 1])
            if np.all(d != 0) and np.all(d[:-1] * d[1:] < 0):
                out.append(NelsonViolation(4, i, f"14 consecutive alternating points ending at #{i + 1}"))

    # Rule 5: 2 out of 3 consecutive points > 2 sigma on same side
    if n >= 3:
        for i in range(2, n):
            w = z[i - 2 : i + 1]
            if int(np.sum(w > 2.0)) >= 2 or int(np.sum(w < -2.0)) >= 2:
                out.append(NelsonViolation(5, i, f"2 of 3 points beyond 2σ (same side) ending at #{i + 1}"))

    # Rule 6: 4 out of 5 consecutive points > 1 sigma on same side
    if n >= 5:
        for i in range(4, n):
            w = z[i - 4 : i + 1]
            if int(np.sum(w > 1.0)) >= 4 or int(np.sum(w < -1.0)) >= 4:
                out.append(NelsonViolation(6, i, f"4 of 5 points beyond 1σ (same side) ending at #{i + 1}"))

    # Rule 7: 15 consecutive points within 1 sigma of CL (stratification)
    if n >= 15:
        for i in range(14, n):
            if np.all(np.abs(z[i - 14 : i + 1]) < 1.0):
                out.append(NelsonViolation(7, i, f"15 consecutive points within 1σ ending at #{i + 1}"))

    # Rule 8: 8 consecutive points > 1 sigma from CL on either side (mixture)
    if n >= 8:
        for i in range(7, n):
            if np.all(np.abs(z[i - 7 : i + 1]) > 1.0):
                out.append(NelsonViolation(8, i, f"8 consecutive points beyond 1σ (either side) ending at #{i + 1}"))

    return out


def _capability(mean: float, sigma: float, lsl: float | None, usl: float | None) -> tuple[float | None, float | None]:
    if not math.isfinite(sigma) or sigma <= 0:
        return None, None
    cp = (float(usl) - float(lsl)) / (6.0 * sigma) if (usl is not None and lsl is not None) else None
    sides = []
    if usl is not None:
        sides.append((float(usl) - mean) / (3.0 * sigma))
    if lsl is not None:
        sides.append((mean - float(lsl)) / (3.0 * sigma))
    cpk = min(sides) if sides else None
    return cp, cpk


def analyse_spc(
    values: Sequence[float],
    spec: SpcSpec,
    *,
    labels: Sequence[str] | None = None,
) -> SpcReport:
    """Compute I-MR (subgroup=1) or Xbar-R (subgroup 2..10) SPC control limits, Cp/Cpk/Pp/Ppk and Nelson rules."""
    raw = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(raw)
    arr = raw[mask]
    n_pts = int(arr.size)
    if n_pts < 2:
        raise ValueError("SPC analysis requires at least 2 finite observations")
    sg = int(spec.subgroup_size)
    if not 1 <= sg <= 10:
        raise ValueError("subgroup_size must be between 1 and 10")

    mean = float(arr.mean())
    sigma_overall = float(arr.std(ddof=1))

    if sg == 1:
        chart_type = "I-MR"
        series = arr.tolist()
        mr = np.abs(np.diff(arr))
        r_bar = float(mr.mean()) if mr.size else 0.0
        sigma_within = r_bar / _D2[2]
        cl = mean
        ucl = cl + 3.0 * sigma_within
        lcl = cl - 3.0 * sigma_within
        r_ucl = _D4[2] * r_bar
        r_lcl = 0.0
        ranges = [0.0] + mr.tolist()
        sg_sigma = sigma_within
        sg_labels = [labels[i] for i, ok in enumerate(mask) if ok] if labels is not None else [str(i + 1) for i in range(n_pts)]
    else:
        chart_type = "Xbar-R"
        n_sg = n_pts // sg
        if n_sg < 2:
            raise ValueError(f"subgroup_size={sg} requires at least {2 * sg} observations")
        trimmed = arr[: n_sg * sg].reshape(n_sg, sg)
        xbar = trimmed.mean(axis=1)
        rngs = trimmed.max(axis=1) - trimmed.min(axis=1)
        r_bar = float(rngs.mean())
        sigma_within = r_bar / _D2[sg]
        sg_sigma = sigma_within / math.sqrt(sg)
        cl = float(xbar.mean())
        ucl = cl + 3.0 * sg_sigma
        lcl = cl - 3.0 * sg_sigma
        r_ucl = _D4[sg] * r_bar
        r_lcl = _D3[sg] * r_bar
        series = xbar.tolist()
        ranges = rngs.tolist()
        sg_labels = [f"G{i + 1}" for i in range(n_sg)]

    cp, cpk = _capability(mean, sigma_within, spec.lsl, spec.usl)
    pp, ppk = _capability(mean, sigma_overall, spec.lsl, spec.usl)

    oos = 0
    for x in arr.tolist():
        if (spec.usl is not None and x > spec.usl) or (spec.lsl is not None and x < spec.lsl):
            oos += 1
    yield_rate = (n_pts - oos) / n_pts
    violations = detect_nelson_rules(series, cl, sg_sigma)

    return SpcReport(
        spec=spec,
        n_points=n_pts,
        n_subgroups=len(series),
        chart_type=chart_type,
        mean=mean,
        sigma_within=sigma_within,
        sigma_overall=sigma_overall,
        cl=cl,
        ucl=ucl,
        lcl=lcl,
        range_cl=r_bar,
        range_ucl=r_ucl,
        range_lcl=r_lcl,
        cp=cp,
        cpk=cpk,
        pp=pp,
        ppk=ppk,
        oos_count=oos,
        yield_rate=yield_rate,
        series=series,
        ranges=ranges,
        labels=sg_labels,
        violations=violations,
    )


def render_spc_svg(report: SpcReport, *, width: int = 680, height: int = 240) -> str:
    """Render a self-contained SVG SPC control chart with CL/UCL/LCL, USL/LSL and OOC highlights."""
    pl, pr, pt, pb = 58, 72, 24, 30
    vals = report.series
    if not vals:
        return f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg"></svg>'

    bounds = list(vals) + [report.ucl, report.lcl, report.cl]
    if report.spec.usl is not None:
        bounds.append(report.spec.usl)
    if report.spec.lsl is not None:
        bounds.append(report.spec.lsl)
    ymin, ymax = min(bounds), max(bounds)
    pad = max((ymax - ymin) * 0.12, 1e-6)
    ymin -= pad
    ymax += pad

    def sx(i: int) -> float:
        return pl + (width - pl - pr) * (i / max(len(vals) - 1, 1))

    def sy(v: float) -> float:
        return pt + (height - pt - pb) * (1.0 - (v - ymin) / (ymax - ymin))

    ooc_idx = {v.index for v in report.violations}
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">']
    title = f"{report.spec.metric} ({report.chart_type})" + (f" [{report.spec.unit}]" if report.spec.unit else "")
    parts.append(f'<text x="{pl}" y="15" font-size="12" font-family="sans-serif" fill="#1f2937">{html.escape(title)}</text>')

    def hline(val: float, label: str, color: str, dash: str = "") -> None:
        y = sy(val)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{width - pr}" y2="{y:.1f}" stroke="{color}" stroke-width="1.2"{d}/>')
        parts.append(f'<text x="{width - pr + 4}" y="{y + 3.5:.1f}" font-size="10" font-family="sans-serif" fill="{color}">{html.escape(label)} {val:.4g}</text>')

    hline(report.cl, "CL", "#16a34a")
    hline(report.ucl, "UCL", "#d97706", "4 3")
    hline(report.lcl, "LCL", "#d97706", "4 3")
    if report.spec.usl is not None:
        hline(report.spec.usl, "USL", "#dc2626", "2 2")
    if report.spec.lsl is not None:
        hline(report.spec.lsl, "LSL", "#dc2626", "2 2")

    pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(vals))
    parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="1.6" points="{pts}"/>')
    for i, v in enumerate(vals):
        bad = i in ooc_idx or (report.spec.usl is not None and v > report.spec.usl) or (report.spec.lsl is not None and v < report.spec.lsl)
        col = "#dc2626" if bad else "#2563eb"
        r = 4.0 if bad else 2.8
        parts.append(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="{r}" fill="{col}"/>')

    parts.append("</svg>")
    return "".join(parts)


analyze_spc = analyse_spc

__all__ = ["NelsonViolation", "SpcReport", "SpcSpec", "analyse_spc", "analyze_spc", "detect_nelson_rules", "render_spc_svg"]
