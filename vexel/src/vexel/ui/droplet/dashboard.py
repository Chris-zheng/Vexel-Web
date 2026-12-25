"""The droplet window's 图表 page (UI4, decision 2: charts go in the image area as 图像 | 图表):
the cards (count, size, CV, frequency; encapsulation; positivity), the run's review pictures and
flagged droplets, and the size, count and fluorescence charts. ``load_results`` fills it, the
side panel's ④ 结果 and the frame view's outlines from a run folder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from vexel.i18n import tr
from vexel.report.notes import pick_summaries, run_notes
from vexel.ui.droplet.common import _UNIT_LABEL, FLAG_SHORT, conc, fmt
from vexel.ui.widgets import Card, CountChart, FlagStrip, Histogram, ReviewViewer, ScatterChart, heading


class DashboardMixin:
    """Mixed into ``DropletWindow``."""

    def _build_dashboard(self) -> QWidget:
        page = QWidget()
        page.setObjectName("dashboard")
        pv = QVBoxLayout(page)
        pv.setContentsMargins(20, 16, 20, 16)
        pv.setSpacing(12)

        def row(cards: list[Card]) -> QWidget:
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(12)
            for c in cards:
                h.addWidget(c)
            pv.addWidget(w)
            return w

        self.card_n, self.card_d, self.card_cv, self.card_f = (Card(tr(t)) for t in ("液滴数", "平均粒径", "粒径 CV", "生成频率"))
        row([self.card_n, self.card_d, self.card_cv, self.card_f])
        self.card_lambda, self.card_empty, self.card_single, self.card_multi = (
            Card(tr(t)) for t in ("平均每滴细胞数 λ", "空滴", "单包裹", "多包裹"))  # fmt: skip
        self.enc_cards = row([self.card_lambda, self.card_empty, self.card_single, self.card_multi])
        self.enc_cards.setVisible(False)
        self.card_pos, self.card_copies, self.card_conc, self.card_sep = (
            Card(tr(t)) for t in ("阳性液滴", "每滴平均拷贝数", "浓度（拷贝/µL）", "阴阳分离度 D"))  # fmt: skip
        self.fluo_cards = row([self.card_pos, self.card_copies, self.card_conc, self.card_sep])
        self.fluo_cards.setVisible(False)

        pv.addWidget(heading(tr("复核图")))
        self.viewer = ReviewViewer()
        self.viewer.setMinimumHeight(260)
        pv.addWidget(self.viewer, 3)
        self.flag_box = QWidget()
        fb = QVBoxLayout(self.flag_box)
        fb.setContentsMargins(0, 0, 0, 0)
        fb.setSpacing(4)
        self.flag_heading = heading(tr("可疑液滴"))
        fb.addWidget(self.flag_heading)
        self.flag_strip = FlagStrip()
        self.flag_strip.itemClicked.connect(self._show_flag)
        fb.addWidget(self.flag_strip)
        self.flag_box.setVisible(False)
        pv.addWidget(self.flag_box)

        charts = QHBoxLayout()
        charts.setSpacing(24)

        def chart(title: str, widget: QWidget) -> QWidget:
            box = QWidget()
            col = QVBoxLayout(box)
            col.setContentsMargins(0, 0, 0, 0)
            col.addWidget(heading(tr(title)))
            col.addWidget(widget, 1)
            box.setMinimumHeight(220)
            charts.addWidget(box, 1)
            return box

        self.hist = Histogram()
        chart("粒径分布", self.hist)
        self.count_chart = CountChart()
        self.count_box = chart("包裹数分布", self.count_chart)
        self.count_box.setVisible(False)
        self.scatter = ScatterChart()
        self.scatter_box = chart("粒径与荧光", self.scatter)
        self.scatter_box.setVisible(False)
        pv.addLayout(charts, 2)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        return scroll

    # -- a run's results ---------------------------------------------------------------------------

    def load_results(self, run_dir: Path, preview: bool = False) -> bool:
        run_dir = Path(run_dir)
        try:
            summaries = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            self.warn(tr("无法读取结果"), f"{run_dir}\n\n{e}")
            return False
        if not preview:
            self._open_source_of(run_dir)  # no recording open: the one this run was made from
        parts = pick_summaries(summaries)
        s, enc, fluo = parts["droplets"] or {}, parts["encapsulation"], parts["fluorescence"]
        unit = _UNIT_LABEL.get(s.get("length_unit", "px"), s.get("length_unit", "px"))
        freq_unit = s.get("frequency_unit", "")
        freq_unit = tr("次/帧") if freq_unit == "1/frame" else freq_unit

        n = s.get("n_droplets")
        self.card_n.set("–" if n is None else str(n), tr(f"共追踪到 {s['n_tracks_total']} 条轨迹") if "n_tracks_total" in s else "")
        volume = s.get("volume_mean_pl")
        shape = {"sphere": tr("按球形"), "flattened": tr("按压扁形状")}.get(s.get("volume_model"), "")
        self.card_d.set(
            f"{fmt(s.get('diameter_mean'))} {unit}",
            tr(f"标准差 {fmt(s.get('diameter_std'), 3)} {unit}") + ("\n" + tr(f"体积 {fmt(volume, 3)} pL（{shape}）") if volume is not None else ""),
        )
        cv = s.get("diameter_cv_percent")
        self.card_cv.set("–" if cv is None else f"{cv:.2f} %", tr(f"范围 {fmt(s.get('diameter_min'))} – {fmt(s.get('diameter_max'))} {unit}"))
        self.card_f.set(f"{fmt(s.get('frequency'))} {freq_unit}", tr(f"平均间距 {fmt(s.get('spacing_mean'))} {unit}"))

        diameters = np.empty(0)
        table = run_dir / "tables" / "droplets.droplets.csv"
        if table.exists():
            diameters = pd.read_csv(table)["diameter"].to_numpy(dtype=np.float64)
        self.hist.set_data(diameters, unit)
        self.viewer.set_images(sorted((run_dir / "review").glob("*.png")))
        self.viewer.legend = tr("红线为液滴轮廓，黄圈为检出的细胞") if enc is not None else tr("红线为分割轮廓")
        self.viewer.show_index(0)
        self._show_flags(run_dir, parts["flags"])
        self._show_encapsulation(run_dir, enc)
        self._show_fluorescence(run_dir, fluo, unit)

        notes = run_notes(summaries, provenance, preview)
        self.notes.setText("\n".join(tr(n) for n in notes))
        self.notes.setVisible(bool(notes))
        self.result_title.setText(tr("预览结果") if preview else tr("分析结果"))
        # beside the recording: "<名>_vexel/<时间>"; the whole path on hover (no user names in a shared screenshot)
        self.result_path.setText(tr("临时目录，关闭程序后删除") if preview else f"{Path(run_dir).parent.name}/{Path(run_dir).name}")
        self.result_path.setToolTip("" if preview else str(run_dir))
        self.result_line.setText(self._result_line(s, unit, enc, fluo))
        self.run_dir = run_dir
        self.review_btn.setVisible(not preview)  # a preview is temporary: nothing to correct
        self._has_results = True
        self._previewed = self._previewed or preview
        self._preview = preview
        flow = (provenance.get("recipe") or {}).get("flow_axis")
        self._show_run_on_frames(run_dir, flow)
        self._shell_show_image(True)  # results without a recording open (打开已有结果…) still show
        # the outlines stay in sight on the frames after a run, as in every module (2026-12-24); the
        # cards and charts are one click away (图表). Without the recording there are no frames: 图表.
        self.show_page("image" if self.frame_view.has_picture() else "charts")
        self.report_step.set_ready(not preview, tr("预览的结果不保存，没有报告：先运行全部帧") if preview else self._report_line(s, unit))
        self.open_step("results")
        self._update_steps()
        return True

    @staticmethod
    def _result_line(s: dict, unit: str, enc: dict | None, fluo: dict | None) -> str:
        parts = [tr(f"{s.get('n_droplets', '–')} 个液滴"), tr(f"平均 {fmt(s.get('diameter_mean'))} {unit}")]
        cv = s.get("diameter_cv_percent")
        if cv is not None:
            parts.append(f"CV {cv:.2f} %")
        if enc is not None and enc.get("lambda") is not None:
            parts.append(f"λ {fmt(enc['lambda'], 3)}")
        if fluo is not None and fluo.get("positive_fraction") is not None:
            parts.append(tr(f"阳性 {100 * fluo['positive_fraction']:.1f} %"))
        return " · ".join(parts)

    @staticmethod
    def _report_line(s: dict, unit: str) -> str:
        return tr(f"HTML 报告：{s.get('n_droplets', '–')} 个液滴的汇总、分布图和复核图；表格是每个液滴一行（CSV）")

    def _show_run_on_frames(self, run_dir: Path, flow: str | None = None) -> None:
        if self.frame_view.volume is None:
            return
        axis = flow or self.flow_combo.currentData() or "x"
        line = self.spins["droplets.count_line"][0].value() / 100 if "droplets.count_line" in self.spins else 0.5
        self.frame_view.set_run(run_dir, axis, line)
        self._layer_notes()
        self.frame_bar.reset()
        self._sync_layers()

    def _show_flags(self, run_dir: Path, summary: dict | None) -> None:
        crops = run_dir / "review" / "flags"
        table = next(
            (p for p in sorted((run_dir / "tables").glob("*.csv")) if {"reason_text", "track_id"} <= set(p.open(encoding="utf-8").readline().strip().split(","))),
            None,
        )
        items: list[tuple[Path, str, str]] = []
        if table is not None and crops.is_dir():
            for r in pd.read_csv(table).itertuples(index=False):
                path = crops / f"track{int(r.track_id):05d}_frame{int(r.frame):06d}.png"
                if path.exists():
                    short = "/".join(tr(FLAG_SHORT.get(code, code)) for code in str(r.reasons).split(";"))
                    t = int(r.frame) + self.frame_view.run_start  # 帧范围: the recording's frame
                    items.append((path, short, tr(f"轨迹 {int(r.track_id)} · 第 {t} 帧：{r.reason_text}")))
        self.flag_strip.set_flags(items)
        n = (summary or {}).get("n_flagged", 0) or 0
        total = (summary or {}).get("n_droplets", 0) or 0
        shown = tr(f"，显示前 {len(items)} 个") if len(items) < n else ""
        self.flag_heading.setText(tr(f"可疑液滴 {n} / {total}{shown} · 点击查看"))
        self.flag_box.setVisible(bool(items))

    def _show_flag(self, item: Any) -> None:
        path, reason = item.data(Qt.ItemDataRole.UserRole)
        self.viewer.show_image(Path(path), reason + " · " + tr("点“上一张/下一张”回到复核图"))

    def _show_encapsulation(self, run_dir: Path, enc: dict | None) -> None:
        self.enc_cards.setVisible(enc is not None)
        self.count_box.setVisible(enc is not None)
        if enc is None:
            return

        def share(key: str) -> str:
            return "–" if enc.get(key) is None else f"{100 * enc[key]:.1f} %"

        lo, hi = enc.get("lambda_ci_low"), enc.get("lambda_ci_high")
        per_ul = enc.get("inclusions_per_ul")
        self.card_lambda.set(
            fmt(enc.get("lambda"), 3),
            (tr(f"95% 区间 {fmt(lo, 3)} – {fmt(hi, 3)}") if lo is not None else "") + ("\n" + tr(f"约 {conc(per_ul)} 个/µL") if per_ul is not None else ""),
        )
        self.card_empty.set(share("frac_empty"), tr(f"泊松预期 {share('poisson_empty')}"))
        self.card_single.set(share("frac_single"), tr(f"泊松预期 {share('poisson_single')}"))
        self.card_multi.set(share("frac_multi"), tr(f"泊松预期 {share('poisson_multi')}"))
        dist = None
        for path in sorted((run_dir / "tables").glob("*.csv")):
            header = path.open(encoding="utf-8").readline().strip().split(",")
            if {"k", "observed_fraction", "poisson_fraction"} <= set(header):
                dist = pd.read_csv(path)
                break
        if dist is None or dist.empty:
            self.count_chart.set_data(np.empty(0), np.empty(0), np.empty(0))
        else:
            self.count_chart.set_data(dist["k"].to_numpy(), dist["observed_fraction"].to_numpy(), dist["poisson_fraction"].to_numpy())

    def _show_fluorescence(self, run_dir: Path, fluo: dict | None, unit: str) -> None:
        self.fluo_cards.setVisible(fluo is not None)
        self.scatter_box.setVisible(fluo is not None)
        if fluo is None:
            return
        p, lo, hi = fluo.get("positive_fraction"), fluo.get("positive_fraction_ci_low"), fluo.get("positive_fraction_ci_high")
        counts = f"{fluo.get('n_positive', 0)} / {fluo.get('n_droplets', 0)}"
        self.card_pos.set("–" if p is None else f"{100 * p:.1f} %", counts + ("" if lo is None else " · " + tr(f"95% 区间 {100 * lo:.1f} – {100 * hi:.1f} %")))
        c_, c_lo, c_hi = fluo.get("copies_per_ul"), fluo.get("copies_per_ul_ci_low"), fluo.get("copies_per_ul_ci_high")
        self.card_conc.set(conc(c_), tr(f"95% 区间 {conc(c_lo)} – {conc(c_hi)}") if c_ is not None else tr("需要像素标定才能换算体积"))
        c, clo, chi = fluo.get("copies_per_droplet"), fluo.get("copies_ci_low"), fluo.get("copies_ci_high")
        self.card_copies.set(fmt(c, 3), tr(f"95% 区间 {fmt(clo, 3)} – {fmt(chi, 3)}") if c is not None else tr("已饱和或无数据"))
        method = {"mixture": tr("自动分群"), "outlier": tr("离群值规则"), "fixed": tr("固定阈值"), "otsu": tr("大津法")}.get(
            fluo.get("threshold_method"), fluo.get("threshold_method") or ""
        )
        d = fluo.get("separation_d")
        self.card_sep.set("–" if d is None else ("∞" if not math.isfinite(d) else f"{d:.1f}"), f"{method} · " + tr(f"阈值 {fmt(fluo.get('threshold'))}"))
        table = None
        for path in sorted((run_dir / "tables").glob("*.csv")):
            header = path.open(encoding="utf-8").readline().strip().split(",")
            if {"positive", "diameter", fluo.get("column", "fluo_mean")} <= set(header):
                table = pd.read_csv(path)
                break
        if table is None or table.empty:
            self.scatter.set_data(np.empty(0), np.empty(0), np.empty(0, dtype=bool), None, unit)
        else:
            positive = table["positive"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
            self.scatter.set_data(table["diameter"].to_numpy(), table[fluo.get("column", "fluo_mean")].to_numpy(), positive, fluo.get("threshold"), unit)


__all__ = ["DashboardMixin"]
