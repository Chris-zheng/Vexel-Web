"""Self-contained HTML report for Fluorescence (2D & 3D) analysis using shared Vexel report blocks."""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

import numpy as np

from vexel import __version__
from vexel.i18n import tr
from vexel.report.common import (
    REPORT_CSS,
    fmt_num,
    html_escape,
    png_img_tag,
    render_audit_section_html,
    render_table_html,
)


def _composite_preview(img: Any) -> np.ndarray | None:
    """Build a simple 8-bit RGB composite preview directly from ``FluoImage`` channels."""
    try:
        from vexel.packs.fluo.render import auto_range, composite

        ch = np.asarray(img.channels, np.float32)
        if ch.ndim == 4:  # (C, Z, Y, X): maximum projection along Z
            ch = ch.max(axis=1)
        ranges = [auto_range(c) for c in ch]
        return composite(ch, list(img.colours), ranges, [True] * len(ch))
    except Exception:  # noqa: BLE001
        if img.channels is None or len(img.channels) == 0:
            return None
        ch0 = np.asarray(img.channels[0], dtype=np.float32)
        lo, hi = float(np.nanmin(ch0)), float(np.nanmax(ch0))
        span = hi - lo if hi > lo else 1.0
        g = np.clip((ch0 - lo) / span * 255.0, 0.0, 255.0).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)


def build_report(
    img: Any,
    result: Any,
    *,
    path: str | Path = "",
    workflow: str = "",
    audit_path: str | Path | None = None,
    rendered_rgb: np.ndarray | None = None,
    changes: list[Any] | None = None,
) -> str:
    """Render a self-contained HTML report for a fluorescence analysis result (2D or 3D)."""
    name = Path(str(path or getattr(img, "source", "") or "fluorescence")).name
    parts: list[str] = [
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html_escape(name)} – Vexel</title>"
        f"<style>{REPORT_CSS}</style></head><body>"
    ]
    parts.append(f"<h1>{html_escape(tr('荧光分析报告'))}</h1>")
    wf_txt = f" · {tr(workflow)}" if workflow else ""
    parts.append(
        f'<p class="muted">{html_escape(name)}{html_escape(wf_txt)} · '
        f"{_dt.datetime.now():%Y-%m-%d %H:%M} · Vexel {__version__}</p>"
    )

    # Image & acquisition metadata
    parts.append(f"<h2>{html_escape(tr('图像与标定'))}</h2>")
    px_txt = f"{img.pixel_size:.4g} µm" if img.pixel_size else tr("未标定（像素）")
    z_txt = f"{img.z_planes} ({img.z_step:.3g} µm)" if img.z_planes > 1 and img.z_step else str(img.z_planes)
    sat_txt = f"{img.saturation:g}" if img.saturation is not None else tr("无")
    meta_rows = [
        (tr("尺寸"), f"{img.shape[1]} × {img.shape[0]} px"),
        (tr("通道"), ", ".join(img.names)),
        (tr("像素尺寸"), px_txt),
        ("Z", z_txt),
        (tr("饱和阈值"), sat_txt),
        (tr("分割方法"), str(getattr(result.segmentation, "used", ""))),
    ]
    parts.append("<table>" + "".join(f"<tr><th>{html_escape(k)}</th><td>{html_escape(v)}</td></tr>" for k, v in meta_rows) + "</table>")

    # Saturation QC warnings
    sat_qc = [q for q in (getattr(result, "qc", None) or []) if q.saturated]
    if sat_qc:
        ch_names = ", ".join(img.names[q.channel] if q.channel < len(img.names) else str(q.channel) for q in sat_qc)
        parts.append(f'<div class="warn">{html_escape(tr("饱和像素告警"))}: {html_escape(ch_names)}</div>')

    # Preview image
    rgb = rendered_rgb if rendered_rgb is not None else _composite_preview(img)
    if rgb is not None:
        parts.append(f"<h2>{html_escape(tr('图像预览'))}</h2>")
        parts.append(png_img_tag(rgb, max_width=920, alt=name))

    # Summary metrics
    parts.append(f"<h2>{html_escape(tr('分析汇总'))}</h2>")
    srows = "".join(
        f"<tr><th>{html_escape(k)}</th><td class='num'>{fmt_num(v)}</td></tr>"
        for k, v in (result.summary or {}).items()
        if not isinstance(v, (dict, list))
    )
    parts.append(f"<table>{srows}</table>")

    # Colocalization table if present
    if getattr(result, "coloc", None):
        parts.append(f"<h2>{html_escape(tr('共定位'))}</h2>")
        crows = "".join(
            f"<tr><td>{html_escape(k)}</td><td class='num'>{co.pearson:.4f}</td>"
            f"<td class='num'>{co.m1:.4f}</td><td class='num'>{co.m2:.4f}</td>"
            f"<td class='num'>{fmt_num(co.p_value)}</td></tr>"
            for k, co in result.coloc.items()
        )
        parts.append(
            f"<table><tr><th>{html_escape(tr('通道对'))}</th><th>Pearson</th><th>M1</th><th>M2</th><th>Costes p</th></tr>{crows}</table>"
        )

    # Prep / adaptation notes
    prep_notes = list(getattr(result, "prep_log", None) or [])
    if changes:
        prep_notes += [c.text() if hasattr(c, "text") else str(c) for c in changes]
    if prep_notes:
        parts.append(f"<h2>{html_escape(tr('校正与参数记录'))}</h2><ol>" + "".join(f"<li>{html_escape(n)}</li>" for n in prep_notes) + "</ol>")

    # Per-cell table preview
    if getattr(result, "cells", None) is not None and len(result.cells):
        parts.append(f"<h2>{html_escape(tr('单细胞测量表'))}</h2>")
        parts.append(render_table_html(result.cells, max_rows=60))

    # Shared tamper-evident Audit Trail badge
    parts.append(render_audit_section_html(audit_path))

    parts.append(
        f'<p class="muted" style="margin-top:32px">{html_escape(tr("由 Vexel 生成。所有定量结果来自确定性算子与显式参数，可追溯、可复现。"))}</p>'
    )
    parts.append("</body></html>")
    return "".join(parts)


def write_report(
    img: Any,
    result: Any,
    out_path: str | Path,
    *,
    path: str | Path = "",
    workflow: str = "",
    audit_path: str | Path | None = None,
    rendered_rgb: np.ndarray | None = None,
    changes: list[Any] | None = None,
) -> Path:
    p = Path(out_path)
    if p.suffix.lower() not in (".html", ".htm"):
        p = p.with_suffix(".html")
    p.write_text(
        build_report(
            img,
            result,
            path=path,
            workflow=workflow,
            audit_path=audit_path,
            rendered_rgb=rendered_rgb,
            changes=changes,
        ),
        encoding="utf-8",
    )
    return p


__all__ = ["build_report", "write_report"]
