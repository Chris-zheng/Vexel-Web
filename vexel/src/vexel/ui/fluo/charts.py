"""荧光细胞's 图表 page (UI8, decision 2 of 12-21): every cell's values as a histogram or a scatter plot
of two quantities, in the image area (``vexel.ui.shell.charts``), with SEM's ``DistributionChart``.
The chart, the 分布图 › link under ④ 结果 and their filling live here together."""

from __future__ import annotations

from typing import Any

from qtpy.QtWidgets import QPushButton, QVBoxLayout, QWidget

from vexel.i18n import tr
from vexel.packs.fluo import analysis as an


def _number_column(col: object) -> bool:
    """A number column for the chart (not true / false, not text)."""
    import pandas as pd

    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)


class FluoChartsMixin:
    def _build_cell_chart(self, image: QWidget) -> QWidget:
        """图像 | 图表 around the image widget; 图表 holds the per-cell chart."""
        from vexel.ui.sem_charts import DistributionChart

        self.cell_chart = DistributionChart(wide=True, volume=False)
        box = QWidget()  # with tracks (所有时间点), intensity over time above the distribution
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self._build_track_chart(), 3)
        v.addWidget(self.cell_chart, 2)
        return self._shell_pages(image, box, empty="先在 ③ 分析 运行一次",
                                 image_tip="通道图像和细胞轮廓", chart_tip="细胞的分布：直方图或两个量的散点图")  # fmt: skip

    def _build_charts_link(self) -> QPushButton:
        """分布图 › under ④ 结果, as in SEM: opens 图表."""
        self.charts_link = QPushButton(tr("分布图 ›"))
        self.charts_link.setToolTip(tr("在图像区的“图表”里看每个细胞的分布（Ctrl+2）"))
        self.charts_link.clicked.connect(lambda: self.show_page("charts"))
        self.charts_link.hide()
        return self.charts_link

    def _chart_cells(self: Any, res: an.Result | None) -> None:
        """图表 in the image area (UI8): the per-cell table, first the quantity the workflow is about."""
        from vexel.ui.fluo.common import column_label

        df = None if res is None else res.cells
        if res is None:
            self.chart_page.set_cards([])
        if df is None or len(df) < 2:
            why = "先在 ③ 分析 运行一次" if df is None else "细胞少于两个，没有分布图"
            self.chart_page.set_info(tr("分布"), "")
            self.chart_page.empty.setText(tr(why))
            self.chart_page.empty.show()
            self.cell_chart.hide()
            self.charts_link.hide()
            self.set_charts_ready(False, why)
            return
        skip = {"cell", "y", "x"}
        cols = [c for c in df.columns if c not in skip and _number_column(df[c])]
        nuclear = None
        s = getattr(res, "settings", None)
        if s is not None and s.nuclear is not None and self.img is not None and s.nuclear < len(self.img.names):
            nuclear = self.img.names[s.nuclear]
        suffix = {"spots": "_spots", "coloc": "_pearson", "translocation": "_nuc_ring_ratio", "positivity": "_mean", "cells": "_mean"}.get(self.workflow or "", "")
        found = [c for c in cols if suffix and c.endswith(suffix) and (suffix == "_pearson" or "|" not in c)]
        prefer = next((c for c in found if nuclear is None or not c.startswith(nuclear + "_")), found[0] if found else "area_px")
        same = getattr(self, "_charted_workflow", None) == self.workflow  # another workflow: start from its quantity
        self._charted_workflow = self.workflow
        self.cell_chart.set_columns({column_label(c): df[c].to_numpy(float) for c in cols}, column_label(prefer), keep=same)
        name = tr(an.WORKFLOWS[self.workflow].name) if self.workflow in an.WORKFLOWS else tr("细胞")
        self.chart_page.set_info(tr(f"{name}：每个细胞的分布"), tr(f"{len(df)} 个细胞 · 选一个量看直方图，再选第二个量看散点图"))
        self.chart_page.empty.hide()
        self.cell_chart.show()
        self.charts_link.show()
        self.set_charts_ready(True)


__all__ = ["FluoChartsMixin"]
