"""SEM manual measurement, prompt/SAM outline, brush, and undo/redo controller mixin (extracted in P2 M2.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QAction, QActionGroup, QGuiApplication, QKeySequence
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.theme import colors
from vexel.ui.info import InfoButton, with_info
from vexel.ui.quick_prep import PreprocessSummaryBar, QuickPrepStrip
from vexel.ui.sem.common import (
    BACKGROUND_PIXELS,
    BRUSH_STEP,
    CORE_TOOLS,
    EDGE_METHODS,
    EXTRA_STEPS,
    FIX_TOOLS,
    PREVIEW_RECIPES,
    ROI_OTHER,
    ROI_SELECTED,
    SAM_STEP,
    SLOW,
    SOURCES,
    STATE_COLOURS,
    STEPS,
    SYNTHETIC_ONLY,
    TOOLS,
    VENDORS,
    WAND_STEP,
    _area,
    _AutoJob,
    _CalibrateJob,
    _config,
    _framed,
    _hide_when_empty,
    _inside,
    _PanelScroll,
    _param_value,
    _param_widget,
    _PlanJob,
    _PreviewJob,
    _ProcessJob,
    _RecommendJob,
    _set_config,
    _slow,
    _spec_name,
    _TiltJob,
    background_pixels,
    plan_preview,
)
from vexel.ui.sem_canvas import BRUSH_TOOLS, TOOL_HINTS
from vexel.ui.widgets import heading, muted
from vexel.ui.workflow import (
    PREP_SUBTABS,
    SKIPPABLE_STEPS,
    TAB_3D,
    TAB_AUTO,
    TAB_CALIBRATION,
    TAB_DATABAR,
    TAB_MEASURE,
    TAB_PROCESSING,
    TAB_REPORT,
    WorkflowBar,
    WorkflowState,
    WorkflowStep,
    tab_to_workflow,
)


class SemManualMeasureMixin:
    def _tool_chosen(self, act: QAction) -> None:
        """The "更多工具" button names the tool in use when it is one of its tools."""
        tool = next((t for t, a in self.tool_actions.items() if a is act), None)
        more = tool is not None and tool not in CORE_TOOLS
        self.more_btn.setText(act.text() if more else tr("更多工具"))
        self.more_btn.setProperty("active", more)  # pressed look while one of its tools is in use
        self.more_btn.style().unpolish(self.more_btn)
        self.more_btn.style().polish(self.more_btn)
        self.more_btn.setDown(False)

    def set_tool(self, tool: str) -> None:
        if tool == "calibrate":
            self.tabs.setCurrentIndex(TAB_CALIBRATION)
        elif tool == "crop":
            self.tabs.setCurrentIndex(TAB_DATABAR)
        elif tool in ("example",) or tool.startswith("fix_"):
            if self.tabs.currentIndex() not in (TAB_AUTO, TAB_MEASURE):  # 修正 on ④ 结果, 标注 on ③ 分析
                self.tabs.setCurrentIndex(TAB_MEASURE)
        elif tool in ("region", "train_roi"):
            self.tabs.setCurrentIndex(TAB_AUTO)
        elif tool in ("hprofile", "box_lower", "box_upper"):
            self._update_3d_tab()
            self.tabs.setCurrentIndex(TAB_3D)
        elif tool != "pan":
            self.tabs.setCurrentIndex(TAB_MEASURE)  # the results appear there
        if self._prompt is not None and tool != self.view.tool:
            self._prompt_discard()
        if self._brush is not None and tool != self._brush.get("tool"):
            self._brush_confirm()
        for b, t in ((self.area_sam_btn, "outline"), (self.area_brush_btn, "brush"), (self.bar_adjust_btn, "crop")):
            if b.isChecked() != (t == tool):
                b.blockSignals(True)
                b.setChecked(t == tool)
                b.blockSignals(False)
        self._update_databar_panel()
        for t, b in list(getattr(self, "fix_buttons", {}).items()) + list(getattr(self, "annot_buttons", {}).items()):
            if b.isChecked() != (t == tool):
                b.blockSignals(True)
                b.setChecked(t == tool)
                b.blockSignals(False)
        self.view.set_tool(tool)
        if tool in self.tool_actions:
            self.tool_actions[tool].setChecked(True)
            self._tool_chosen(self.tool_actions[tool])
        else:
            for act in self.tool_actions.values():
                act.setChecked(False)
        self._update_tool_settings(tool)
        if tool in BRUSH_TOOLS:
            self.view.brush_radius = self._brush_radius()
        if tool in ("outline", "brush"):
            self.area_info.setText(self._area_text(tool))
        self.view.setFocus()
        self.say(TOOL_HINTS.get(tool, ""))

    def _sam_engine(self) -> Any:
        if self._sam is None:
            from vexel.runtime import prompt

            try:
                self._sam = prompt.load() or False
            except Exception as e:  # noqa: BLE001 - fall back to the magic wand, say why
                self._sam = False
                self.say(tr(f"Segment Anything 无法加载（{type(e).__name__}），改用魔棒"))
        return self._sam or None

    def _prompt_image(self) -> Any:
        res = self._processed()
        return res.seg if res is not None else self.image  # what segmentation sees (and the picture shows)

    def prompt_click(self, x: float, y: float, label: int = 1, add: bool = False) -> None:
        """A click with the outline tool: a new outline (the one waiting is confirmed first), or,
        with ``add``, one more point for it (``label`` 0: "not this")."""
        if self.ms is None or self.image is None:
            return
        if self._prompt is not None and not add:
            self._prompt_confirm()
        if self._prompt is None:
            if label == 0:
                self.say(tr("先点击要勾出的颗粒"))
                return
            sam = None if self.view.tool == "wand" else self._sam_engine()
            img = self._prompt_image()
            crop = None
            if sam is not None:
                from vexel.runtime.prompt import square_crop

                crop = square_crop(self.view.visible_rect(), img.shape[:2], (x, y))
            mode = {"fix_outline": "fix", "wand": "wand"}.get(self.view.tool, "measure")
            self._prompt = {"mode": mode, "sam": sam is not None, "crop": crop,
                            "points": [], "labels": [], "threshold": 0.0, "tolerance": 0.5, "index": None, "result": None}  # fmt: skip
        pr = self._prompt
        if not pr["sam"] and label == 0:
            self.say(tr("魔棒不支持“不是这里”：导入 Segment Anything 模型后可用（文件 → 模型）"))
            return
        if not pr["sam"] and pr["points"]:
            pr["points"], pr["labels"] = [], []  # the wand has one seed: the newest click
        pr["points"].append((float(x), float(y)))
        pr["labels"].append(int(label))
        self._prompt_run()

    def _prompt_run(self) -> None:
        pr = self._prompt
        if pr is None:
            return
        if not pr["points"]:
            self._prompt_discard()
            return
        if pr["sam"]:
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                pr["result"] = self._sam_engine().predict(self._prompt_image(), pr["points"], pr["labels"], crop=pr["crop"])
            finally:
                QGuiApplication.restoreOverrideCursor()
        self._prompt_show()

    def _prompt_mask(self) -> Any:
        pr = self._prompt
        img = self._prompt_image()
        if pr is None or img is None:
            return None
        if pr["sam"]:
            return pr["result"].mask(img.shape[:2], pr["threshold"], pr["index"]) if pr["result"] is not None else None
        from vexel.packs.sem.measure import wand_region

        try:
            return wand_region(img, pr["points"][0], pr["tolerance"])
        except ValueError:
            return None

    def _prompt_outline(self, mask: Any) -> list[list[float]]:
        from skimage.measure import approximate_polygon

        from vexel.packs.sem.measure import mask_outline

        if mask is None or not mask.any():
            return []
        poly = mask_outline(mask)
        if len(poly) > 8:
            poly = approximate_polygon(poly, tolerance=0.4)[:-1]
        return poly.tolist()

    def _prompt_show(self) -> None:
        pr = self._prompt
        if pr is None:
            self.view.show_prompt(None)
            return
        self.view.show_prompt(self._prompt_outline(self._prompt_mask()), pr["points"], pr["labels"])
        self.statusBar().showMessage(self._prompt_text())

    def _prompt_text(self) -> str:
        pr = self._prompt
        if pr is None:
            return ""
        m = self._prompt_mask()
        area = int(m.sum()) if m is not None else 0
        if pr["sam"]:
            k = pr["result"].best if pr["index"] is None and pr["result"] is not None else (pr["index"] or 0)
            how = tr(f"Segment Anything：轮廓阈值 {pr['threshold']:+.1f}，候选 {k + 1}/3")
        else:
            how = tr(f"魔棒：容差 {pr['tolerance']:.2f}")
        return tr(f"{how}，{area} 像素 — 滚轮放大或缩小，回车确认，Esc 放弃")

    def prompt_wheel(self, steps: int) -> None:
        """Wheel up: a larger outline (a lower SAM threshold, a wider wand tolerance), or a larger brush."""
        if self.view.tool in BRUSH_TOOLS:
            self._brush_size = float(np.clip(self._brush_radius() * BRUSH_STEP**steps, 1.0, 500.0))
            self.view.brush_radius = self._brush_size
            self.statusBar().showMessage(tr(f"笔刷半径 {self._brush_size:.0f} 像素"))
            return
        pr = self._prompt
        if pr is None:
            return
        if pr["sam"]:
            pr["threshold"] = float(np.clip(pr["threshold"] - steps * SAM_STEP, -12.0, 12.0))
        else:
            pr["tolerance"] = float(np.clip(pr["tolerance"] + steps * WAND_STEP, 0.05, 1.5))
        self._prompt_show()

    def _prompt_key(self, what: str) -> None:
        if self.view.tool in BRUSH_TOOLS:
            {"confirm": self._brush_confirm, "discard": self._brush_discard, "undo": self._brush_undo}.get(what, lambda: None)()
            return
        pr = self._prompt
        if pr is None:
            return
        if what == "confirm":
            self._prompt_confirm()
        elif what == "discard":
            self._prompt_discard()
        elif what == "next" and pr["sam"] and pr["result"] is not None:
            current = pr["result"].best if pr["index"] is None else pr["index"]
            pr["index"] = (current + 1) % len(pr["result"].iou)
            self._prompt_show()
        elif what == "undo":
            pr["points"].pop()
            pr["labels"].pop()
            self._prompt_run()

    def _prompt_discard(self) -> None:
        self._prompt = None
        self.view.show_prompt(None)

    def _prompt_confirm(self) -> Any:
        """The outline becomes an area measurement, or (correcting particles) an added particle."""
        pr = self._prompt
        if pr is None:
            return None
        outline = self._prompt_outline(self._prompt_mask())
        self._prompt_discard()
        if pr["mode"] == "wand" and len(outline) >= 3:  # recomputable from the seed and the tolerance
            return self.add_measurement("wand", [list(pr["points"][0])], params={"tolerance": round(pr["tolerance"], 3)})
        if len(outline) < 3:
            self.say(tr("轮廓是空的：滚轮放大一些，或换个位置点击"))
            return None
        if pr["sam"]:
            source = f"sam:{self._sam_engine().ref} threshold={pr['threshold']:+.1f}"
        else:
            source = f"wand@tolerance={pr['tolerance']:.2f}"
        if pr["mode"] == "fix":
            return self.add_particle_edit({"kind": "add", "polygon": [tuple(p) for p in outline], "source": source})
        return self.add_measurement("polygon", outline, params={"source": source})

    def _brush_radius(self) -> float:
        if self._brush_size is None:
            h, w = self.image.shape[:2] if self.image is not None else (1000, 1000)
            return max(3.0, round(min(h, w) / 120))
        return self._brush_size

    def _area_text(self, tool: str) -> str:
        if tool == "brush":
            return tr("画笔：按住涂满区域，滚轮调大小，Alt 或右键擦除，回车测量")
        from vexel.runtime.model_store import prompt_models, supported

        models = prompt_models() if supported() is None else []
        if models:
            return tr(f"点击对象自动勾出轮廓（{models[-1][0].ref}），滚轮放大或缩小，回车测量")
        return tr("没有导入 Segment Anything 模型：点击使用魔棒（文件 → 模型 可导入）")

    def brush_paint(self, x: float, y: float, erase: bool = False, start: bool = False) -> None:
        """One brush dab at (x, y), joined to the stroke's last dab (``start``: a new stroke)."""
        if self.image is None or self.ms is None:
            return
        h, w = self.image.shape[:2]
        if self._brush is None:
            self._brush = {"mask": np.zeros((h, w), bool), "strokes": [], "box": None, "tool": self.view.tool}
        b = self._brush
        r = self._brush_radius()
        if start or not b["strokes"]:
            b["strokes"].append({"r": r, "erase": bool(erase), "points": []})
        stroke = b["strokes"][-1]
        pts = stroke["points"]
        last = pts[-1] if pts else (x, y)
        pts.append((float(x), float(y)))
        self._dab(b, last, (x, y), stroke["r"], stroke["erase"])
        self.view.show_brush(b["mask"], b["box"])

    @staticmethod
    def _dab(b: dict[str, Any], a: tuple[float, float], c: tuple[float, float], r: float, erase: bool) -> None:
        from skimage.draw import disk

        mask = b["mask"]
        h, w = mask.shape
        n = max(1, int(np.hypot(c[0] - a[0], c[1] - a[1]) / max(r / 3, 0.5)))
        for t in np.linspace(0, 1, n + 1):
            px, py = a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t
            rr, cc = disk((py, px), r, shape=(h, w))
            mask[rr, cc] = not erase
        if not erase:
            box = (max(int(min(a[0], c[0]) - r - 1), 0), max(int(min(a[1], c[1]) - r - 1), 0),
                   min(int(max(a[0], c[0]) + r + 2), w), min(int(max(a[1], c[1]) + r + 2), h))  # fmt: skip
            old = b["box"]
            b["box"] = box if old is None else (min(old[0], box[0]), min(old[1], box[1]), max(old[2], box[2]), max(old[3], box[3]))

    def _brush_undo(self) -> None:
        b = self._brush
        if b is None or not b["strokes"]:
            return
        b["strokes"].pop()
        b["mask"][:] = False
        b["box"] = None
        for st in b["strokes"]:
            pts = st["points"]
            for a, c in zip([pts[0]] + pts[:-1], pts):
                self._dab(b, a, c, st["r"], st["erase"])
        self.view.show_brush(b["mask"], b["box"])

    def _brush_discard(self) -> None:
        self._brush = None
        self.view.show_brush(None)

    def _brush_confirm(self) -> list[Any]:
        """Each painted piece becomes an area measurement (area, perimeter, equivalent diameter); with
        the correction brushes, a particle added to (画笔添加) or erased from (画笔擦除) the selected
        particle measurement."""
        from scipy import ndimage as ndi

        b = self._brush
        self._brush_discard()
        if b is None or not b["mask"].any():
            return []
        if b.get("tool") in ("fix_brush", "fix_brush_erase", "fix_background"):
            mask = ndi.binary_fill_holes(b["mask"]) if b["tool"] == "fix_brush" else b["mask"]
            lab, n = ndi.label(mask)
            done = []
            for k in range(1, n + 1):
                piece = lab == k
                if piece.sum() < 9:
                    continue
                outline = self._prompt_outline(piece)
                if len(outline) >= 3:
                    kind = {"fix_brush": "add", "fix_brush_erase": "erase", "fix_background": "background"}[b["tool"]]
                    edit = {"kind": kind, "polygon": [tuple(q) for q in outline]} | ({"source": "brush"} if kind == "add" else {})
                    if kind == "background":  # a ring painted around a particle leaves the particle alone
                        inner, nh = ndi.label(ndi.binary_fill_holes(piece) & ~piece)
                        holes = [self._prompt_outline(inner == j) for j in range(1, nh + 1)]
                        holes = [[tuple(q) for q in h] for h in holes if len(h) >= 3]
                        if holes:
                            edit["holes"] = holes
                    done.append(self.add_particle_edit(edit))
            if not done:
                self.say(tr("涂的区域太小"))
            return done
        mask = ndi.binary_fill_holes(b["mask"])
        lab, n = ndi.label(mask)
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        out = []
        for k in np.argsort(-np.asarray(sizes)):
            if sizes[k] < 9:
                continue
            outline = self._prompt_outline(lab == k + 1)
            if len(outline) >= 3:
                item = self.add_measurement("polygon", outline, params={"source": "brush"})
                if item is not None:
                    out.append(item)
        if not out:
            self.say(tr("涂的区域太小"))
        return out

    def _update_tool_settings(self, tool: str) -> None:
        """Only the settings of the tool in use: the count category for counting, width and edge
        definition for line profiles."""
        form = self.meas_form
        form.setRowVisible(self.category, tool == "point")
        for w in (self.profile_width, self.edge_method, self.edge_level):
            form.setRowVisible(w, tool == "profile")

    def _update_tabs(self, show_processing: bool | None = None) -> None:
        """Image processing shows when it is asked for (视图 → 图像处理) or the record has
        processing steps; 3D as a preview (``_update_3d_tab``)."""
        ms = getattr(self, "ms", None)
        has_steps = ms is not None and bool(ms.processing.steps)
        want = self.processing_act.isChecked() if show_processing is None else show_processing
        if has_steps and not self.processing_act.isChecked():
            self.processing_act.blockSignals(True)
            self.processing_act.setChecked(True)
            self.processing_act.blockSignals(False)
            want = True
        self.tabs.setTabVisible(TAB_PROCESSING, bool(want or has_steps))
        if not (want or has_steps) and self.tabs.currentIndex() == TAB_PROCESSING:
            self.tabs.setCurrentIndex(TAB_MEASURE)
        if show_processing:
            self.tabs.setCurrentIndex(TAB_PROCESSING)
        self._update_3d_tab()

    def _profile_params(self) -> dict[str, Any]:
        return {"width": int(self.profile_width.value()), "method": self.edge_method.currentData(), "level": self.edge_level.value() / 100}

    def _shape_done(self, tool: str, points: list[list[float]]) -> None:
        if tool in ("hprofile", "box_lower", "box_upper"):
            self._tilt_shape(tool, points)
            return
        if tool in ("example_yes", "example_no"):
            self.add_example(points[0], tool == "example_yes")
            return
        if tool.startswith("fix_"):
            pts = [(float(x), float(y)) for x, y in points]
            edit = {"fix_delete": {"kind": "delete", "at": pts[0]}, "fix_merge": {"kind": "merge", "points": pts},
                    "fix_split": {"kind": "split", "line": pts}, "fix_draw": {"kind": "add", "polygon": pts, "source": "drawn"},
                    "fix_erase": {"kind": "erase", "polygon": pts}, "fix_classify": {"kind": "classify", "at": pts[0], "cls": self.current_class()},
                    "fix_confirm": {"kind": "confirm", "at": pts[0]}}[tool]  # fmt: skip
            self.add_particle_edit(edit)
            if tool == "fix_confirm":
                self.show_unreviewed()
            return
        if tool == "crop":
            self.set_tool("pan")
            self.set_databar(points[0][1])
            return
        if tool == "region":
            self.set_tool("pan")
            (x0, y0), (x1, y1) = points
            self.set_region([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
            return
        if tool == "train_roi":
            (x0, y0), (x1, y1) = points
            if abs(x1 - x0) < 16 or abs(y1 - y0) < 16:
                self.say(tr("区域太小：至少 16 × 16 像素"))
                return
            self.add_training_roi([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
            return
        if tool == "calibrate":
            self.set_tool("pan")
            length_px = float(np.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]))
            if length_px < 2:
                return
            text, ok = QInputDialog.getText(self, tr("比例尺长度"), tr(f"两点相距 {length_px:.1f} 像素。它代表的长度（例如 500 nm、2 µm）："))
            if ok and text.strip():
                (ax, ay), (bx, by) = points
                if abs(by - ay) <= max(2.0, 0.02 * length_px):  # along a horizontal bar: keep its ends, to drag later
                    self.apply_manual(bar_length=text, bar_ends=(min(ax, bx), max(ax, bx), (ay + by) / 2))
                else:
                    self.apply_manual(bar_length=text, bar_px=length_px)
            return
        self.add_measurement(tool, points)

    def add_measurement(self, kind: str, points: list[list[float]], **kw: Any) -> Any:
        """Add one measurement (also used by tests and scripts); returns the item, or None if refused."""
        if self.ms is None:
            return None
        params: dict[str, Any] = dict(kw.pop("params", {}))
        if kind == "profile":
            params = {**self._profile_params(), **params}
        if kind == "point":
            kw.setdefault("category", self.category.currentText().strip())
        self._push_undo()
        try:
            item = self.ms.add(kind, points, params=params, **kw)
            from vexel.packs.sem.measure import compute

            res = self._processed()
            compute(item, self.ms.scale, res.analysis if res is not None else self.image, res.mask if res is not None else None)
        except ValueError as e:
            self._pop_undo()
            self.say(tr(f"无法测量：{e}"))
            return None
        self.tabs.setCurrentIndex(TAB_MEASURE)
        self._changed(select=item.id)
        return item

    def _point_moved(self, item_id: int, index: int, x: float, y: float) -> None:
        if self.ms is None:
            return
        self._push_undo()
        item = self.ms.get(item_id)
        pts = list(item.points)
        pts[index] = (float(x), float(y))
        item.points = pts
        self._changed(select=item_id)

    def _profile_settings_changed(self) -> None:
        """New profile settings apply to the selected profile (and to the next ones drawn)."""
        if self.ms is None or self.view.selected is None:
            return
        item = self.ms.get(self.view.selected)
        if item.kind != "profile":
            return
        self._push_undo()
        item.params = {**item.params, **self._profile_params()}
        self._changed(select=item.id)

    def delete_selected(self) -> None:
        if self.ms is None or self.view.selected is None:
            return
        self.delete_item(self.view.selected)

    def delete_item(self, item_id: int) -> None:
        """Delete one manual measurement (the ✕ on its row)."""
        if self.ms is None or item_id not in [i.id for i in self.ms.items]:
            return
        self._push_undo()
        self.ms.remove(item_id)
        self._changed(select=None)
        self.say(tr(f"已删除 #{item_id}"))

    def delete_all(self) -> None:
        """Delete every manual measurement of this image (undo brings them back)."""
        if self.ms is None or not self.ms.items:
            return
        n = len(self.ms.items)
        self._push_undo()
        for item_id in [i.id for i in self.ms.items]:
            self.ms.remove(item_id)
        self._changed(select=None)
        msg = tr(f"已删除全部 {n} 项测量")
        self.say(msg + tr("（可撤销）"))
        self.view.toast.show_message(msg, action_text=tr("撤销 (Ctrl+Z)"), on_action=self.undo)

    def clear_analyses(self) -> None:
        """One-click clear all segmentation results, live preview, examples and highlights."""
        if self.ms is None:
            return
        had_saved = bool(self.ms.analyses)
        had_temp = bool(self._preview_shapes or self._examples.get("yes") or self._examples.get("no") or self._pending_region)
        if not had_saved and not had_temp:
            return
        n = len(self.ms.analyses)
        self.clear_live_preview()
        self.clear_examples()
        self._clear_object_selection()
        self.set_region(None)
        if had_saved:
            self._push_undo()
            self.ms.analyses.clear()
            self._auto_key = None
            self._changed(select=None)
            msg = tr(f"已清空全部 {n} 项分割结果")
            self.say(msg + tr("（可撤销）"))
            self.view.toast.show_message(msg, action_text=tr("撤销 (Ctrl+Z)"), on_action=self.undo)
        else:
            self._set_buttons()
            self.view.toast.show_message(tr("已清除分割预览与标注"))

    def clear_all_results(self) -> None:
        """One-click clear EVERY measurement, segmentation result, prompt, ROI and overlay on this
        image while preserving the image itself and its calibration (single undo snapshot)."""
        if self.ms is None:
            return
        n_items = len(self.ms.items)
        n_auto = len(self.ms.analyses)
        had_temp = bool(
            self._preview_shapes
            or self._pending_region
            or self._examples.get("yes")
            or self._examples.get("no")
            or self._prompt is not None
            or self._brush is not None
        )
        if not n_items and not n_auto and not had_temp:
            return
        self.clear_live_preview()
        self.clear_examples()
        self._clear_object_selection()
        if self._prompt is not None:
            self._prompt = None
            self.view.show_prompt(None)
        if self._brush is not None:
            self._brush = None
            self.view.show_brush(None)
        self.set_region(None)
        self.view.cancel()
        if n_items or n_auto:
            self._push_undo()
            for item_id in [i.id for i in self.ms.items]:
                self.ms.remove(item_id)
            self.ms.analyses.clear()
            self._auto_key = None
            self._changed(select=None)
            msg = tr(f"已清空本图全部结果与标注（测量 {n_items} 项、分割 {n_auto} 项）")
            self.say(msg + tr("（可撤销）"))
            self.view.toast.show_message(msg, action_text=tr("撤销 (Ctrl+Z)"), on_action=self.undo)
        else:
            self.view.highlight(None)
            self._set_buttons()
            self.view.toast.show_message(tr("已清空本图全部临时叠加层"))

    def _name_edited(self, cell: QTableWidgetItem) -> None:
        if self.ms is None or cell.column() != 3 or self._filling:
            return
        item_id = int(self.table.item(cell.row(), 0).text())
        item = self.ms.get(item_id)
        if item.name != cell.text():
            self._push_undo()
            item.name = cell.text()
            self._changed(select=item_id)

    def _push_undo(self, label: str = "") -> None:
        if self.ms is not None:
            self._cmd_stack.push(self.ms.model_dump_json(), label=label)

    def _pop_undo(self) -> None:
        self._cmd_stack.pop_last()

    def undo(self) -> None:
        if self.ms is None:
            return
        prev = self._cmd_stack.undo(self.ms.model_dump_json())
        if prev is not None:
            self._restore_snapshot(prev)

    def redo(self) -> None:
        if self.ms is None:
            return
        nxt = self._cmd_stack.redo(self.ms.model_dump_json())
        if nxt is not None:
            self._restore_snapshot(nxt)

    def _restore_snapshot(self, raw_json: str) -> None:
        from vexel.packs.sem.measure import MeasurementSet

        self.ms = MeasurementSet.model_validate_json(raw_json)
        self.tilt_on.blockSignals(True)
        self.tilt.blockSignals(True)
        self.tilt_on.setChecked(bool(self.ms.scale.tilt))
        self.tilt.setEnabled(bool(self.ms.scale.tilt))
        if self.ms.scale.tilt:
            self.tilt.setValue(self.ms.scale.tilt)
        self.tilt_on.blockSignals(False)
        self.tilt.blockSignals(False)
        self._changed(select=None, record=False)

    def _changed(self, select: int | None = -1, record: bool = True) -> None:
        from vexel.packs.sem import measure_io

        if self.ms is not None:
            measure_io.autosave(self.ms)
        self._refresh(select)

    def _refresh(self, select: int | None = -1) -> None:
        if self.ms is not None:  # particle models trained at a fixed pixel size resample this image (Q6)
            from vexel.packs.sem.analysis import PIXEL_SIZE

            PIXEL_SIZE.set(getattr(self.ms.scale, "pixel_size", None))
        self._image_layer_note()
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.measure import KIND_NAMES, compute_all

        if select == -1:
            select = self.view.selected
        if self.ms is None:
            self.table.setRowCount(0)
            self.view.draw([], None)
            self._set_buttons()
            return
        if select is not None and select not in [i.id for i in self.ms.items]:
            select = None
        res = self._processed()
        values = compute_all(self.ms, res.analysis if res is not None else self.image, res.mask if res is not None else None)
        self.values = {v["id"]: v for v in values}
        shapes = measure_io._shapes(self.ms, values)
        self.view.draw([(item.id, *shape) for item, shape in zip(self.ms.items, shapes)], select)
        picked = next((shape for item, shape in zip(self.ms.items, shapes) if item.id == select), None)
        if picked is not None:
            self.view.highlight((picked[0], picked[1]), "measure")
        elif self.view._highlight_layer == "measure":
            self.view.highlight(None)
        sel_item = self.ms.get(select) if select is not None else None
        self.view.show_handles(select, list(sel_item.points) if sel_item is not None else None)
        unit, f = measure_io.display_unit(self.ms)
        self._filling = True
        self.table.setRowCount(len(self.ms.items))
        for row, item in enumerate(self.ms.items):
            v = self.values[item.id]
            label = measure_io.label_of(v, unit, f).split(" ", 1)
            result = v.get("error") or (label[1] if len(label) > 1 else "")
            if "error" not in v and v.get("circularity") is not None and item.kind in ("polygon", "wand"):
                result += " · " + tr(f"圆度 {v['circularity']:.2f}")
            cells = [str(item.id), tr(KIND_NAMES.get(item.kind, item.kind)), result, item.name]
            for col, text in enumerate(cells):
                cell = QTableWidgetItem(text)
                if col != 3:
                    cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, col, cell)
            self.table.setCellWidget(row, 4, self._row_delete(lambda _c=False, i=item.id: self.delete_item(i), tr(f"删除 #{item.id}")))
            if item.id == select:
                self.table.selectRow(row)
        if select is None:
            self.table.clearSelection()
        self._filling = False
        n = len(self.ms.items)
        unit_note = "" if self.ms.scale.pixel_size else " · " + tr("未标定，以像素为单位")
        tilt_note = tr(f"；倾斜校正 {self.ms.scale.tilt:.1f}°") if self.ms.scale.tilt else ""
        self.summary.setText(tr(f"{n} 项测量{unit_note}{tilt_note}。自动保存，重新打开这张图时恢复。") if n else tr(f"还没有测量{unit_note}。"))
        self._show_item_detail(self.values.get(select) if select is not None else None, unit, f)
        self._show_profile(self.values.get(select) if select is not None else None, unit, f)
        self._refresh_auto(res, unit, f)
        self._refresh_tilt()
        self._fill_steps()
        self._set_buttons()

    @staticmethod
    def _row_delete(slot: Any, tip: str) -> Any:
        from qtpy.QtWidgets import QToolButton

        b = QToolButton()
        b.setObjectName("rowDelete")
        b.setText("✕")
        b.setToolTip(tip)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(slot)
        return b

    def _show_item_detail(self, v: dict[str, Any] | None, unit: str, f: float) -> None:
        """The selected measurement's common values: for an outline its area, perimeter,
        circularity and equivalent diameter; for a line its length and angle; and so on."""
        from vexel.packs.sem.measure_io import num

        if not v or "error" in v:
            self.item_detail.hide()
            return
        rows: list[tuple[str, str]] = []
        L = lambda key: f"{num(v[key] / f)} {unit}"  # noqa: E731
        if v.get("area") is not None:
            rows.append((tr("面积"), f"{num(v['area'] / f**2)} {unit}²"))
        if v.get("perimeter") is not None:
            rows.append((tr("周长"), L("perimeter")))
        if v.get("circularity") is not None:
            rows.append((tr("圆形度"), f"{v['circularity']:.3f}"))
        if v.get("eq_diameter") is not None:
            rows.append((tr("等效圆直径"), L("eq_diameter")))
        if v.get("diameter") is not None:
            rows.append((tr("直径"), L("diameter")))
        if v.get("major") is not None:
            rows += [(tr("长轴"), L("major")), (tr("短轴"), L("minor")), (tr("长短轴比"), f"{v['major'] / max(v['minor'], 1e-30):.3f}")]
        if v.get("length") is not None:
            rows.append((tr("长度"), L("length")))
        if v.get("angle") is not None:
            rows.append((tr("角度"), f"{v['angle']:.2f}°"))
        if v.get("count") is not None:
            rows.append((tr("数量"), str(v["count"])))
        if v.get("cx") is not None and v.get("cy") is not None:
            rows.append((tr("中心"), f"({num(v['cx'] / f)}, {num(v['cy'] / f)}) {unit}"))
        if not rows:
            self.item_detail.hide()
            return
        head = f"<b>#{v['id']}</b>" + (f" {v['name']}" if v.get("name") else "")
        body = "".join(f"<tr><td style='color:{colors()['muted']}; padding-right:12px'>{k}</td><td><b>{val}</b></td></tr>" for k, val in rows)
        self.item_detail.setText(f"{head}<table>{body}</table>")
        self.item_detail.show()

    def _show_profile(self, v: dict[str, Any] | None, unit: str, f: float) -> None:
        if not v or v.get("kind") != "profile" or "error" in v:
            self.profile_plot.hide()
            self.profile_info.setText("")
            return
        self.profile_plot.show()
        self.profile_plot.show_profile(v)
        num = __import__("vexel.packs.sem.measure_io", fromlist=["num"]).num
        definition = tr(f"阈值 {v['level']:.0%}") if v["method"] == "threshold" else dict(EDGE_METHODS)[v["method"]]
        lines = [tr(f"边缘定义：{definition}；找到 {len(v['edges'])} 个边缘")]
        if v.get("width_mean") is not None:
            lines.append(tr(f"线宽 {num(v['width_mean'] / f)} ± {num((v['width_sd'] or 0) / f)} {unit}（{len(v['widths'])} 条）"))
        if v.get("space_mean") is not None:
            lines.append(tr(f"间隔 {num(v['space_mean'] / f)} {unit}"))
        if v.get("pitch") is not None:
            lines.append(tr(f"周期 {num(v['pitch'] / f)} {unit}（自相关）") + (tr(f"；按边缘 {num(v['pitch_edges'] / f)} {unit}") if v.get("pitch_edges") else ""))
        if v.get("peak_spacing") is not None:
            lines.append(tr(f"峰间距 {num(v['peak_spacing'] / f)} {unit}"))
        self.profile_info.setText("\n".join(lines))

    def _select(self, item_id: int) -> None:
        if item_id >= 0:
            self.tabs.setCurrentIndex(TAB_MEASURE)
        self._refresh(None if item_id < 0 else item_id)

    def _table_selected(self) -> None:
        if self._filling:
            return
        rows = self.table.selectionModel().selectedRows()
        if rows:
            item_id = int(self.table.item(rows[0].row(), 0).text())
            if item_id != self.view.selected:
                self._refresh(item_id)

