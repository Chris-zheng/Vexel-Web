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
        ("pick", "点选", "在没有轮廓的细胞里点一下，自动勾出它（导入了 Segment Anything 时用它，否则用魔棒）"),
        ("delete", "删除", "点击一个细胞，连同它的核删掉"),
        ("merge", "合并", "先点要保留的细胞，再点要并进来的细胞"),
        ("split", "切开", "在细胞上拖一条线，沿这条线切成两个"),
        ("add", "添加", "逐点点击新细胞的轮廓，双击或回车闭合"),
    )

    def _build_analysis_pages(self, v: QVBoxLayout) -> QVBoxLayout:
        """The 分析 | 标注与训练 switch at the top of ③ 分析 (UI5) and its two sub-pages; returns the
        分析 page's layout. 标注与训练 is where outlines are corrected on the image (it was a box under
        ④ 结果); training a fluorescence model from them is not there yet."""
        from vexel.ui.info import with_info
        from vexel.ui.shell.annotate import ANALYZE, AnnotatePage, PageSwitch, ToolGrid, TrainRow

        self.page_switch = PageSwitch(with_info(heading(tr("分析")), "选工作流程和分割模型，再运行。轮廓不对时，到“标注与训练”在图上删除、合并、"
                                                                   "切开或添加细胞，再重新测量。")[0])  # fmt: skip
        self.page_switch.switched.connect(self.show_analysis_page)
        v.addWidget(self.page_switch)
        self.analyze_page = QWidget()
        inner = QVBoxLayout(self.analyze_page)
        inner.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.analyze_page)
        train = TrainRow("开始训练")
        page = AnnotatePage(
            ("范围", "修改的是整张图（二维）上分割出的细胞；z-stack 还不能改。"),
            ("标注", "删除、合并、切开或添加细胞；改完点“应用并重新测量”，只重新测量，不重新分割。撤销 / 重做 也可以用 Ctrl+Z / Ctrl+Shift+Z。"),
            ("训练", "荧光的模型训练还没做：改好的轮廓先用来重新测量，并随结果一起导出。"),
            train,
        )  # fmt: skip
        train.unavailable("荧光的模型训练还没做：改好的轮廓先用来重新测量")
        self.annotate_page = page
        page.back.connect(lambda: self.show_analysis_page(ANALYZE))
        self.edit_scope = muted("")
        page.scope_box.addWidget(self.edit_scope)
        self.edit_btn = QPushButton(tr("在图上修改轮廓"))  # on while an editor is open (not shown: the page is the switch)
        self.edit_btn.setCheckable(True)
        self.edit_btn.toggled.connect(self.start_editing)
        self.edit_btn.hide()
        page.scope_box.addWidget(self.edit_btn)
        self.edit_tools = QWidget()
        tv = QVBoxLayout(self.edit_tools)
        tv.setContentsMargins(0, 0, 0, 0)
        self.edit_grid = ToolGrid([(k, label, tip) for k, label, tip in self.EDIT_TOOLS], columns=5)
        self.edit_grid.toggled.connect(lambda k, on: self.set_edit_tool(k) if on else None)
        self.edit_tool_buttons: dict[str, QPushButton] = self.edit_grid.buttons
        tv.addWidget(self.edit_grid)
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
        self.edit_cancel.clicked.connect(self.discard_edits)
        for b in (self.edit_undo, self.edit_apply, self.edit_cancel):
            ar.addWidget(b)
        tv.addLayout(ar)
        self.edit_status = muted("")
        tv.addWidget(self.edit_status)
        self.edit_tools.hide()
        page.mark_box.addWidget(self.edit_tools)
        page.hide()
        v.addWidget(page)
        self._edit = None  # FluoSession.editor
        self.view.clicked.connect(self._edit_click)
        self.view.line_drawn.connect(self._edit_split)
        self.view.polygon_drawn.connect(self._edit_add)
        return inner

    def _build_edit_box(self) -> QWidget:
        """Under ④ 结果: 修改轮廓… leads to ③ 分析 → 标注与训练 (shown for a two-dimensional result)."""
        from vexel.ui.shell.annotate import ANNOTATE

        self.edit_box = QWidget()
        row = QHBoxLayout(self.edit_box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(muted(tr("轮廓不对？")), 1)
        self.edit_link = QPushButton(tr("修改轮廓…"))
        self.edit_link.setToolTip(tr("到 ③ 分析 → 标注与训练，在图上删除、合并、切开或添加细胞，再重新测量"))
        self.edit_link.clicked.connect(lambda: self.show_analysis_page(ANNOTATE))
        row.addWidget(self.edit_link)
        self.edit_box.hide()
        return self.edit_box

    def on_annotate(self) -> bool:
        from vexel.ui.shell.annotate import ANNOTATE

        return hasattr(self, "page_switch") and self.page_switch.page() == ANNOTATE

    def show_analysis_page(self, key: str) -> None:
        """分析 or 标注与训练. On 标注与训练 an editor opens on the result's outlines (two-dimensional
        results); back on 分析 the tools stop, and changes not applied yet wait for the return."""
        from vexel.ui.shell.annotate import ANNOTATE

        self.page_switch.show_page(key)
        annotate = key == ANNOTATE
        self.analyze_page.setVisible(not annotate)
        self.annotate_page.setVisible(annotate)
        if annotate:
            if self.img is not None:
                self.open_step("analysis")
            if self._edit is None and self.result is not None and self.result.dims == 2:
                self.edit_btn.setChecked(True)
            elif self._edit is not None:
                self.set_edit_tool(self.edit_grid.current() or "delete")
        elif self._edit is not None:
            self.view.set_edit_tool(None)
            self.edit_grid.none()
        self._edit_scope()

    def _edit_scope(self) -> None:
        if not hasattr(self, "edit_scope"):
            return
        if self.result is None:
            text = tr("先运行分析，再在图上修改轮廓")
        elif self.result.dims != 2:
            text = tr("z-stack 还不能修改轮廓")
        else:
            text = tr(f"整张图 · {int(self.result.summary.get('cells') or 0)} 个细胞")
        self.edit_scope.setText(text)

    def discard_edits(self) -> None:
        """放弃修改: back to the result's outlines (the editor starts again on 标注与训练)."""
        self.edit_btn.setChecked(False)
        if self.on_annotate() and self.result is not None and self.result.dims == 2:
            self.edit_btn.setChecked(True)

    def _result_labels(self) -> tuple[np.ndarray, np.ndarray | None]:
        assert self.result is not None
        seg = self.result.segmentation
        return (seg.cells, seg.nuclei) if seg.cells is not None else (seg.nuclei, None)
    def start_editing(self, on: bool) -> None:
        """修改轮廓 on: a copy of the result's labels to edit (``packs.fluo.edit.OutlineEditor``);
        off without applying: the edits are dropped."""
        if on and (self.result is None or self.result.dims != 2):
            self.edit_btn.setChecked(False)
            return
        if on:
            from vexel.packs.fluo.edit import OutlineEditor

            if self.side_by_side_act.isChecked():
                self.side_by_side_act.setChecked(False)
            self._edit = OutlineEditor(*self._result_labels())
            self.side_by_side_act.setEnabled(False)  # tools work on the single picture
            self.edit_tools.show()
            self.set_edit_tool("delete")
        else:
            self._edit = None
            self.side_by_side_act.setEnabled(True)
            self.edit_tools.hide()
            self.view.set_edit_tool(None)
            self.view.set_selection(None)
            self.edit_grid.none()
            self._show_result_labels()
        self._edit_status()
        self._edit_scope()
    def set_edit_tool(self, tool: str) -> None:
        if self._edit is None:
            return
        self._edit.first = 0
        self.view.set_selection(None)
        self.edit_grid.check(tool)
        self.view.set_edit_tool(tool)
        self.edit_hint.setText(tr(dict((k, t) for k, _l, t in self.EDIT_TOOLS)[tool]))
    def _edit_status(self) -> None:
        n = self._edit.n_changes if self._edit else 0
        self.edit_status.setText(tr(f"{n} 处修改，未应用") if n else "")
        set_tone(self.edit_status, "warn" if n else None)
        self.edit_undo.setEnabled(n > 0)
        self.edit_apply.setEnabled(n > 0)
    def _edit_shown(self, changed: bool) -> None:
        """The editor's labels and message on screen after a change (or an attempt)."""
        assert self._edit is not None
        if self._edit.message:
            self.edit_hint.setText(tr(self._edit.message))
            self._edit.message = ""
        self.view.set_selection(None if not self._edit.first else self._edit.cells == self._edit.first)
        if changed:
            self.view.set_outlines(self._edit.cells, self._edit.nuclei)
        self._edit_status()
    def undo_edit(self) -> bool:
        """Undo the last unapplied outline change."""
        if self._edit is None or not self._edit.undo():
            return False
        self._edit_shown(True)
        return True
    def redo_edit(self) -> bool:
        """Redo the last undone outline change."""
        if self._edit is None or not self._edit.redo():
            return False
        self._edit_shown(True)
        return True
    def _edit_click(self, y: int, x: int) -> None:
        if self._edit is not None:
            self._edit_shown(self._edit.click(self.view.edit_tool or "", y, x))
    def _edit_split(self, y0: float, x0: float, y1: float, x1: float) -> None:
        if self._edit is not None:
            self._edit_shown(self._edit.cut(y0, x0, y1, x1))
    def _edit_add(self, pts: list) -> None:
        if self._edit is not None:
            self._edit_shown(self._edit.draw(pts))
    def apply_edits(self) -> bool:
        """The edited labels measured again (same image, settings and corrections)."""
        if self._edit is None or not self._edit.n_changes or self.result is None:
            return False
        before = int(self.result.summary.get("cells") or 0)
        n = self._edit.n_changes
        self.push_undo("edit_labels")  # 撤销 after applying brings back the previous labels and measurements
        res = self._edit.apply(self.result)
        self.result = res
        self._result_serial += 1
        self._stale = False
        self.edit_btn.setChecked(False)  # leaves editing and shows the new labels
        from vexel.ui.shell.annotate import ANALYZE

        self.show_analysis_page(ANALYZE)  # the new numbers are under ④ 结果
        self._show_summary(res)
        self._show_cells(res)
        self._audit("edit_labels", reason=f"{n} changes", before={"cells": before}, after={"cells": res.summary.get("cells")})
        self.statusBar().showMessage(tr(f"已应用 {n} 处修改：{res.summary['cells']} 个细胞"))
        self._update_step_summaries()
        self.open_step("results")
        self._keep_last_result()  # the edited outlines too (workflow_panel)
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
    def _after_mask_edit_refresh(self, mark: bool = True) -> None:
        if self.result is None:
            return
        if mark:  # the edited outlines are saved with the result and put back on replay
            from vexel.packs.fluo.record import mark_edited

            mark_edited(self.result)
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

