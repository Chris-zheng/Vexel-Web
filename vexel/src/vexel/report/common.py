"""Shared HTML report building blocks (CSS, escaping, PNG embedding, Audit Trail badge).

Used by SEM, Fluorescence, and Droplet reports so provenance, tamper-evident audit verification,
and formatting stay identical across every Vexel modality.
"""

from __future__ import annotations

import base64
import html
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vexel.i18n import tr

REPORT_CSS = """
body{font:14px/1.5 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;color:#1f2937;background:#fff;max-width:1000px;margin:24px auto;padding:0 16px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #e5e7eb;padding-bottom:4px}h3{font-size:15px;margin:18px 0 6px}
.muted{color:#6b7280}table{border-collapse:collapse;margin:6px 0 10px;font-size:13px}td,th{border:1px solid #e5e7eb;padding:3px 8px;text-align:left}
th{background:#f9fafb}td.num{text-align:right;font-variant-numeric:tabular-nums}.warn{background:#fffbeb;border-left:3px solid #f59e0b;padding:6px 10px;margin:6px 0}
.badge-ok{background:#ecfdf5;border-left:3px solid #10b981;padding:6px 10px;margin:6px 0}
.badge-bad{background:#fef2f2;border-left:3px solid #dc2626;padding:6px 10px;margin:6px 0;color:#991b1b}
img{max-width:100%;height:auto;border:1px solid #e5e7eb}svg{max-width:100%;height:auto}
@media print{body{margin:0}h2{break-after:avoid}}
"""


def html_escape(value: Any) -> str:
    return html.escape(str(value))


def fmt_num(value: Any) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    if isinstance(value, (bool, np.bool_)):
        return tr("是") if value else tr("否")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    return html_escape(tr(str(value)))


def png_img_tag(rgb: np.ndarray, *, max_width: int = 960, alt: str = "") -> str:
    from PIL import Image

    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if im.width > max_width:
        im = im.resize((max_width, max(1, round(im.height * max_width / im.width))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" width="{im.width}" height="{im.height}" alt="{html_escape(alt)}">'


def render_table_html(df: pd.DataFrame | None, *, max_rows: int = 60) -> str:
    if df is None or df.empty:
        return ""
    sub = df.head(max_rows)
    head = "".join(f"<th>{html_escape(c)}</th>" for c in sub.columns)
    rows: list[str] = []
    for rec in sub.itertuples(index=False):
        cells = "".join(
            f'<td class="num">{fmt_num(v)}</td>'
            if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            else f"<td>{fmt_num(v)}</td>"
            for v in rec
        )
        rows.append(f"<tr>{cells}</tr>")
    more = (
        f'<p class="muted">{html_escape(tr(f"只列出前 {max_rows} 行，共 {len(df)} 行；完整表格见 CSV / Excel 导出。"))}</p>'
        if len(df) > max_rows
        else ""
    )
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>{more}"


def render_audit_section_html(audit_path: str | Path | None) -> str:
    """Render the unified Audit Trail verification section if ``audit_path`` exists."""
    if audit_path is None:
        return ""
    p = Path(audit_path)
    if not p.is_file():
        return ""
    from vexel.engine.audit import verify_audit_log

    av = verify_audit_log(p)
    heading = f"<h2>{html_escape(tr('审计追踪校验'))}</h2>"
    if av.ok:
        return (
            heading
            + f'<div class="badge-ok">{html_escape(tr("审计链完整"))} · {av.n_entries} {html_escape(tr("条记录"))} · '
            f'<code>{html_escape((av.head_hash or "")[:16])}</code></div>'
        )
    return (
        heading
        + f'<div class="badge-bad">{html_escape(tr("审计链校验失败（可能已被篡改）"))}：'
        f"{html_escape(av.error or '')} (line {av.failed_line})</div>"
    )


__all__ = [
    "REPORT_CSS",
    "fmt_num",
    "html_escape",
    "png_img_tag",
    "render_audit_section_html",
    "render_table_html",
]
