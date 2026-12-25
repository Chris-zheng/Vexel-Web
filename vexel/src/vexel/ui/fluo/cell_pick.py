"""A cell on the picture and its row in ④ 结果's table, picked together (2026-12-25).

A click on a segmented cell selects its row in the per-cell table (scrolled into view); a row
picked in the table outlines that cell on the picture and brings it into view, as the SEM window
does for particles. A click on the background, a new result or new outlines drop the pick.

In a time-lapse the cell's track is picked as well (``select_track``), so its lineage shows in
图表; the outlines drawn there are by track, and the picked track's cell is the one outlined. The
editing tools of 标注与训练, 框选区域 and 长度 keep their own clicks."""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy.QtWidgets import QAbstractItemView

from vexel.i18n import tr


class FluoCellPickMixin:
    _cell_ids: np.ndarray  # the cell number of each table row
    _picked_cell: int | None

    def _build_cell_pick(self: Any) -> None:
        self._cell_ids = np.zeros(0, int)
        self._picked_cell = None
        t = self.cell_table
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        t.setToolTip(tr("选中一行，图上对应的细胞会被勾出；点图上的细胞也会选中它这一行"))
        t.itemSelectionChanged.connect(self._cell_row_picked)
        self.view.clicked.connect(self._cell_clicked)

    # -- what is shown --------------------------------------------------------------------------

    def _pick_labels(self: Any) -> np.ndarray | None:
        """The result's cell labels as drawn on the 2D picture (a 3D result: as projected)."""
        res = self.result
        if res is None:
            return None
        if res.dims == 3:
            return self._labels_2d()[0]
        seg = res.segmentation
        return seg.cells if seg.cells is not None else seg.nuclei

    def _cells_listed(self: Any, ids: np.ndarray) -> None:
        """``_show_cells`` filled the table with these cells: no pick carries over."""
        self._cell_ids = np.asarray(ids, int)
        self._picked_cell = None
        if not self.tracking_shown():
            self.view.set_selection(None)

    def _show_result_labels(self: Any) -> None:
        super()._show_result_labels()  # type: ignore[misc]
        if self._picked_cell is not None and not self.tracking_shown():
            self._outline_cell(self._picked_cell, bring_into_view=False)

    # -- picking ----------------------------------------------------------------------------------

    def _cell_clicked(self: Any, y: int, x: int) -> None:
        if self.view.edit_tool is not None or getattr(self, "_link_tool", None) is not None:
            return
        lab = self._pick_labels()
        if lab is None or not self.view.has_outlines() or not (0 <= y < lab.shape[0] and 0 <= x < lab.shape[1]):
            return
        cell = int(lab[y, x])
        self.pick_cell(cell or None, from_table=False)

    def _cell_row_picked(self: Any) -> None:
        rows = self.cell_table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._cell_ids):
            return
        self.pick_cell(int(self._cell_ids[rows[0].row()]), from_table=True)

    def pick_cell(self: Any, cell: int | None, *, from_table: bool = False) -> None:
        """Pick cell ``cell`` (None: none): its row in the table and its outline on the picture."""
        self._picked_cell = cell
        hits = np.flatnonzero(self._cell_ids == cell) if cell is not None else np.zeros(0, int)
        t = self.cell_table
        t.blockSignals(True)
        if hits.size:
            t.selectRow(int(hits[0]))
            item = t.item(int(hits[0]), 0)
            if item is not None and not from_table:
                t.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
        else:
            t.clearSelection()
        t.blockSignals(False)
        if cell is None:
            if not self.tracking_shown():
                self.view.set_selection(None)
            return
        self._outline_cell(cell, bring_into_view=from_table)
        if hits.size == 0:
            self.statusBar().showMessage(tr(f"细胞 {cell} 不在表格里：表格只列出前面的细胞，导出的 CSV 有全部"), 6000)

    def _outline_cell(self: Any, cell: int, *, bring_into_view: bool) -> None:
        lab = self._pick_labels()
        if lab is None:
            return
        mask = lab == cell
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return
        if self.tracking_shown():  # the track picked too: its cell is outlined, its lineage in 图表
            if bring_into_view:  # a click on the picture picked the track already (``_picture_clicked``)
                k = ys.size // 2
                self.pick_track_at(int(ys[k]), int(xs[k]))
        else:
            self.view.set_selection(mask)
        if bring_into_view:
            from qtpy.QtCore import QRectF

            box = QRectF(float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))
            self.view.ensureVisible(box, 40, 40)

