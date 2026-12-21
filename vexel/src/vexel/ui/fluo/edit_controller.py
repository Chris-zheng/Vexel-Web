"""Unified fluorescence on-image outline editor & programmatic mask editing controller mixin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import Qt, QThread
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import models
from vexel.packs.fluo.io import SUFFIXES, FluoImage, read
from vexel.packs.fluo.prep import channel_qc
from vexel.ui.fluo.common import (
    MAX_TABLE_ROWS,
    METHODS,
    ROLES,
    CellSamDialog,
    _config,
    _Job,
    _set_config,
    column_label,
)
from vexel.ui.fluo_canvas import FluoView, auto_range, composite
from vexel.ui.theme import colors, set_tone
from vexel.ui.visual_tokens import DEFAULT_MASK_FILL_OPACITY
from vexel.ui.widgets import heading, muted


class FluoEditMixin:
    EDIT_TOOLS = (
        ("delete", "删除", "点击一个细胞把它删掉（连同它的核）"),
        ("merge", "合并", "先点要保留的细胞，再点要并进来的细胞"),
        ("split", "切开", "在细胞上拖一条线，沿这条线切成两个"),
        ("add", "添加", "逐点点击新细胞的轮廓，双击或回车闭合"),
    )

    def _build_edit_box(self) -> QWidget:
        from qtpy.QtWidgets import QButtonGroup

        self.edit_box = QWidget()
        v = QVBoxLayout(self.edit_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        row = QHBoxLayout()
        self.edit_btn = QPushButton(tr("在图上修改轮廓"))
        self.edit_btn.setCheckable(True)
        self.edit_btn.setToolTip(tr("删除、合并、切开或添加细胞；改完点“应用”，只重新测量，不重新分割"))
        self.edit_btn.toggled.connect(self.start_editing)
        row.addWidget(self.edit_btn)
        self.edit_status = muted("")
        row.addWidget(self.edit_status, 1)
        v.addLayout(row)
        self.edit_tools = QWidget()
        tv = QVBoxLayout(self.edit_tools)
        tv.setContentsMargins(0, 0, 0, 0)
        tr_ = QHBoxLayout()
        self.edit_group = QButtonGroup(self)
        self.edit_group.setExclusive(True)
        self.edit_tool_buttons: dict[str, QPushButton] = {}
        for key, label, tip in self.EDIT_TOOLS:
            b = QPushButton(tr(label))
            b.setCheckable(True)
            b.setToolTip(tr(tip))
            b.clicked.connect(lambda _c=False, k=key: self.set_edit_tool(k))
            self.edit_group.addButton(b)
            self.edit_tool_buttons[key] = b
            tr_.addWidget(b)
        tv.addLayout(tr_)
        self.edit_hint = muted("")
        self.edit_hint.setWordWrap(True)
        tv.addWidget(self.edit_hint)
        ar = QHBoxLayout()
        self.edit_undo = QPushButton(tr("撤销"))
        self.edit_undo.clicked.connect(self.undo_edit)
        self.edit_apply = QPushButton(tr("应用并重新测量"))
        self.edit_apply.setObjectName("primary")
        self.edit_apply.clicked.connect(self.apply_edits)
        self.edit_cancel = QPushButton(tr("放弃修改"))
        self.edit_cancel.clicked.connect(lambda: self.edit_btn.setChecked(False))
        for b in (self.edit_undo, self.edit_apply, self.edit_cancel):
            ar.addWidget(b)
        tv.addLayout(ar)
        self.edit_tools.hide()
        v.addWidget(self.edit_tools)
        self.edit_box.hide()
        self._edit: dict[str, Any] | None = None
        self.view.clicked.connect(self._edit_click)
        self.view.line_drawn.connect(self._edit_split)
        self.view.polygon_drawn.connect(self._edit_add)
        return self.edit_box
    def _result_labels(self) -> tuple[np.ndarray, np.ndarray | None]:
        assert self.result is not None
        seg = self.result.segmentation
        return (seg.cells, seg.nuclei) if seg.cells is not None else (seg.nuclei, None)
    def start_editing(self, on: bool) -> None:
        """修改轮廓 on: a copy of the result's labels to edit; off without applying: the edits are dropped."""
        if on and (self.result is None or self.result.dims != 2):
            self.edit_btn.setChecked(False)
            return
        if on:
            if self.side_by_side_act.isChecked():
                self.side_by_side_act.setChecked(False)
            cells, nuclei = self._result_labels()
            self._edit = {"cells": np.array(cells), "nuclei": None if nuclei is None else np.array(nuclei), "history": [], "first": 0}
            self.side_by_side_act.setEnabled(False)  # tools work on the single picture
            self.edit_tools.show()
            self.set_edit_tool("delete")
        else:
            self._edit = None
            self.side_by_side_act.setEnabled(True)
            self.edit_tools.hide()
            self.view.set_edit_tool(None)
            self.view.set_selection(None)
            self._show_result_labels()
        self._edit_status()
    def set_edit_tool(self, tool: str) -> None:
        if self._edit is None:
            return
        self._edit["first"] = 0
        self.view.set_selection(None)
        self.edit_tool_buttons[tool].setChecked(True)
        self.view.set_edit_tool(tool)
        self.edit_hint.setText(tr(dict((k, t) for k, _l, t in self.EDIT_TOOLS)[tool]))
    def _edit_status(self) -> None:
        n = len(self._edit["history"]) if self._edit else 0
        self.edit_status.setText(tr(f"{n} 处修改，未应用") if n else "")
        set_tone(self.edit_status, "warn" if n else None)
        self.edit_undo.setEnabled(n > 0)
        self.edit_apply.setEnabled(n > 0)
    def _edit_push(self, cells: np.ndarray, nuclei: np.ndarray | None) -> None:
        assert self._edit is not None
        self._edit["history"].append((self._edit["cells"], self._edit["nuclei"]))
        self._edit["cells"], self._edit["nuclei"] = cells, nuclei
        self.view.set_outlines(cells, nuclei)
        self._edit_status()
    def undo_edit(self) -> None:
        if self._edit and self._edit["history"]:
            self._edit["cells"], self._edit["nuclei"] = self._edit["history"].pop()
            self._edit["first"] = 0
            self.view.set_selection(None)
            self.view.set_outlines(self._edit["cells"], self._edit["nuclei"])
            self._edit_status()
    def _edit_click(self, y: int, x: int) -> None:
        from vexel.packs.fluo import edit

        if self._edit is None:
            return
        cells, nuclei = self._edit["cells"], self._edit["nuclei"]
        k = edit.cell_at(cells, y, x)
        tool = self.view.edit_tool
        if not k:
            return
        if tool == "delete":
            self._edit_push(*edit.delete(cells, nuclei, [k]))
        elif tool == "merge":
            first = self._edit["first"]
            if not first or first == k:
                self._edit["first"] = k
                self.view.set_selection(cells == k)
                self.edit_hint.setText(tr(f"已选细胞 {k}：再点要并进来的细胞"))
                return
            self._edit["first"] = 0
            self.view.set_selection(None)
            self._edit_push(*edit.merge(cells, nuclei, first, k))
            self.edit_hint.setText(tr(f"细胞 {k} 已并入细胞 {first}"))
    def _edit_split(self, y0: float, x0: float, y1: float, x1: float) -> None:
        from vexel.packs.fluo import edit

        if self._edit is None:
            return
        cells, nuclei = self._edit["cells"], self._edit["nuclei"]
        t = np.linspace(0, 1, 64)
        ys = np.clip(np.round(y0 + t * (y1 - y0)).astype(int), 0, cells.shape[0] - 1)
        xs = np.clip(np.round(x0 + t * (x1 - x0)).astype(int), 0, cells.shape[1] - 1)
        under = cells[ys, xs]
        under = under[under > 0]
        if not under.size:
            self.edit_hint.setText(tr("这条线没有经过细胞"))
            return
        k = int(np.bincount(under).argmax())
        c2, n2, new = edit.split(cells, nuclei, k, (y0, x0), (y1, x1))
        if not new:
            self.edit_hint.setText(tr("这条线没有把细胞切成两块：从细胞外拖到细胞外"))
            return
        self._edit_push(c2, n2)
        self.edit_hint.setText(tr(f"细胞 {k} 已切开"))
    def _edit_add(self, pts: list) -> None:
        from vexel.packs.fluo import edit

        if self._edit is None:
            return
        c2, n2, new = edit.add(self._edit["cells"], self._edit["nuclei"], pts)
        if not new:
            self.edit_hint.setText(tr("轮廓里没有空白处：新细胞不能盖住已有的细胞"))
            return
        self._edit_push(c2, n2)
        self.edit_hint.setText(tr(f"已添加细胞 {new}"))
    def apply_edits(self) -> bool:
        """The edited labels measured again (same image, settings and corrections)."""
        if self._edit is None or not self._edit["history"] or self.result is None:
            return False
        before = int(self.result.summary.get("cells") or 0)
        n = len(self._edit["history"])
        res = an.remeasure(self.result, self._edit["cells"], self._edit["nuclei"], note=f"labels edited by hand: {n} changes")
        self.result = res
        self._result_serial += 1
        self._stale = False
        self.edit_btn.setChecked(False)  # leaves editing and shows the new labels
        self._show_summary(res)
        self._show_cells(res)
        self._audit("edit_labels", reason=f"{n} changes", before={"cells": before}, after={"cells": res.summary.get("cells")})
        self.statusBar().showMessage(tr(f"已应用 {n} 处修改：{res.summary['cells']} 个细胞"))
        self._update_step_summaries()
        return True
    def _active_label_plane(self, target: str = "cells") -> tuple[np.ndarray, int | None]:
        if self.result is None:
            raise RuntimeError("No analysis result loaded for mask editing")
        seg = self.result.segmentation
        arr = seg.cells if (target == "cells" and seg.cells is not None) else seg.nuclei
        if arr is None:
            raise RuntimeError(f"Segmentation target {target!r} is empty")
        if arr.ndim == 3:
            z = int(self.z_slider.value()) if hasattr(self, "z_slider") else 0
            z = min(max(0, z), arr.shape[0] - 1)
            return arr[z], z
        return arr, None
    def _after_mask_edit_refresh(self) -> None:
        if self.result is None:
            return
        seg = self.result.segmentation
        lab = seg.cells if seg.cells is not None else seg.nuclei
        if lab is not None:
            n_ids = int(len(np.unique(lab)) - (1 if 0 in lab else 0))
            self.result.summary["cells"] = n_ids
        self._result_serial += 1
        self._refresh_display()
    def edit_mask_paint(self, rr: Any, cc: Any, label_id: int | None = None, *, target: str = "cells") -> int:
        """Paint pixels (rr, cc) onto the active 2D or Z-slice segmentation mask (undoable + audited)."""
        self.push_undo("mask_paint")
        plane, z = self._active_label_plane(target)
        seg = self.result.segmentation  # type: ignore[union-attr]
        full = seg.cells if (target == "cells" and seg.cells is not None) else seg.nuclei
        lid = int(label_id) if label_id is not None else int(full.max()) + 1
        plane[rr, cc] = lid
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "paint", "target": target, "label_id": lid, "z": z, "n_pixels": int(np.asarray(rr).size)})
        return lid
    def edit_mask_erase(self, rr: Any, cc: Any, *, target: str = "cells") -> None:
        """Erase pixels (rr, cc) to background (0) on the active 2D or Z-slice mask."""
        self.push_undo("mask_erase")
        plane, z = self._active_label_plane(target)
        plane[rr, cc] = 0
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "erase", "target": target, "z": z, "n_pixels": int(np.asarray(rr).size)})
    def edit_mask_delete(self, label_id: int, *, target: str = "cells", remeasure: bool = False) -> None:
        """Delete an entire cell/nucleus instance via canonical ``packs.fluo.edit.delete``."""
        from vexel.packs.fluo import edit as fluo_edit

        self.push_undo("mask_delete")
        seg = self.result.segmentation  # type: ignore[union-attr]
        if target == "cells" and seg.cells is not None:
            c2, n2 = fluo_edit.delete(seg.cells, seg.nuclei, [int(label_id)])
            seg.cells = c2
            if seg.nuclei is not None:
                seg.nuclei = n2
        else:
            assert seg.nuclei is not None
            seg.nuclei, _ = fluo_edit.delete(seg.nuclei, None, [int(label_id)])
        if remeasure and self.result is not None and self.result.dims == 2:
            self.result = an.remeasure(self.result, seg.cells if seg.cells is not None else seg.nuclei, seg.nuclei if seg.cells is not None else None, note=f"deleted cell {label_id}")
            self._show_summary(self.result)
            self._show_cells(self.result)
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "delete", "target": target, "label_id": int(label_id), "remeasure": remeasure})
    def edit_mask_merge(self, label_ids: list[int], *, target: str = "cells", remeasure: bool = False) -> int:
        """Merge multiple instance IDs via canonical ``packs.fluo.edit.merge`` (preserves nucleus invariant)."""
        from vexel.packs.fluo import edit as fluo_edit

        ids = sorted({int(i) for i in label_ids if int(i) > 0})
        if len(ids) < 2:
            raise ValueError("edit_mask_merge requires at least 2 positive label IDs")
        self.push_undo("mask_merge")
        seg = self.result.segmentation  # type: ignore[union-attr]
        keep = ids[0]
        if target == "cells" and seg.cells is not None:
            c2, n2 = seg.cells, seg.nuclei
            for other in ids[1:]:
                c2, n2 = fluo_edit.merge(c2, n2, keep, other)
            seg.cells = c2
            if seg.nuclei is not None:
                seg.nuclei = n2
        else:
            assert seg.nuclei is not None
            n2 = seg.nuclei
            for other in ids[1:]:
                n2, _ = fluo_edit.merge(n2, None, keep, other)
            seg.nuclei = n2
        if remeasure and self.result is not None and self.result.dims == 2:
            self.result = an.remeasure(self.result, seg.cells if seg.cells is not None else seg.nuclei, seg.nuclei if seg.cells is not None else None, note=f"merged cells {ids}")
            self._show_summary(self.result)
            self._show_cells(self.result)
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "merge", "target": target, "merged": ids, "kept": keep, "remeasure": remeasure})
        return keep
    def edit_mask_split(self, label_id: int, split_mask: np.ndarray, *, target: str = "cells") -> int:
        """Split ``label_id`` on the active plane where boolean ``split_mask`` is True into a new ID."""
        self.push_undo("mask_split")
        plane, z = self._active_label_plane(target)
        seg = self.result.segmentation  # type: ignore[union-attr]
        full = seg.cells if (target == "cells" and seg.cells is not None) else seg.nuclei
        assert full is not None
        new_id = int(full.max()) + 1
        plane[(plane == int(label_id)) & np.asarray(split_mask, dtype=bool)] = new_id
        self._after_mask_edit_refresh()
        self._audit("manual_edit_cell", after={"op": "split", "target": target, "from_id": int(label_id), "new_id": new_id, "z": z})
        return new_id

