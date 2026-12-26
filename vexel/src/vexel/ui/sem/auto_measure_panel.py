"""SEM automatic segmentation, recipe preview, auto-planning, and pooling controller mixin (extracted in P2 M2.1)."""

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

from vexel.ui.shared import threads
from vexel.i18n import tr
from vexel.ui.theme import colors, set_tone
from vexel.ui.info import InfoButton, with_info
from vexel.ui.quick_prep import PreprocessSummaryBar, QuickPrepStrip
from vexel.ui.sem.common import (
    BACKGROUND_PIXELS,
    param_label,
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
from vexel.ui.sem_canvas import BRUSH_TOOLS, TOOL_HINTS, TRAIN_GROUP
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


class SemAutoMeasureMixin:
    def _recipe_changed(self, _i: int = 0) -> None:
        """The method shown changed. Choosing it (a tile, a plan, code) makes it the workflow; a
        record's earlier result shown while an image opens does not (nothing previews or runs
        until the person picks a method on ④)."""
        if not (getattr(self, "_loading_params", False) and self._opening):
            self._method_chosen = True
        self._show_recipe()

    def _build_variant_row(self, v: Any) -> None:
        """方法: the chosen tile's methods (颗粒: 灰度阈值, 亮边屏障, 环形, 球形匹配; 截面层厚; 嵌套区域),
        shown only for a tile that has more than one. Each is a workflow of its own (settings and
        preprocessing); picking one here is picking that workflow."""
        self.variant_row = QWidget()
        h = QHBoxLayout(self.variant_row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QLabel(tr("方法")))
        self.variant_combo = QComboBox()
        self.variant_combo.currentIndexChanged.connect(lambda _i: self._variant_picked())
        h.addWidget(self.variant_combo, 1)
        self.variant_row.hide()
        v.addWidget(self.variant_row)

    def _sync_variants(self, key: str | None) -> None:
        """方法 lists the methods of ``key``'s tile, with ``key`` selected; hidden for a tile with one."""
        from vexel.packs.sem.analysis import PRESETS, tile_of, variants

        if not hasattr(self, "variant_combo"):
            return
        keys = variants(tile_of(key)) if key and self._method_chosen else []
        self.variant_combo.blockSignals(True)
        self.variant_combo.clear()
        for k in keys:
            pr = PRESETS[k]
            self.variant_combo.addItem(tr(pr.variant or pr.label), k)
            self.variant_combo.setItemData(self.variant_combo.count() - 1, self._preset_help(pr), Qt.ItemDataRole.ToolTipRole)
        if key in keys:
            self.variant_combo.setCurrentIndex(keys.index(key))
        self.variant_combo.blockSignals(False)
        self.variant_row.setVisible(len(keys) > 1)

    def _variant_picked(self) -> None:
        key = self.variant_combo.currentData()
        if key and key != self.recipe.currentData() and not self.choose_method(key):
            self._sync_variants(self.recipe.currentData())  # "no" to removing the old results: back to it

    def tile_choice(self, tile: str) -> str:
        """The workflow a click on ``tile`` picks: for 颗粒 the method the particles' appearance
        points to (the 推荐 tag's, else this image's appearance), otherwise the tile's own."""
        from vexel.packs.sem.analysis import PRESETS, tile_of

        if tile == "particles":
            pick = self._consensus_tile_pick()  # 候选: the method the others agree with most (sem/consensus_panel)
            if pick:
                return pick
        rec = getattr(self, "recommended", None)
        if rec in PRESETS and tile_of(rec) == tile:
            return rec
        if tile == "particles":
            from vexel.packs.sem.appearance import recommendation

            app = self._image_appearance()
            r = recommendation(app) if app else None
            if r is not None and tile_of(r[0]) == tile:
                return r[0]
        return tile

    def _add_ai_tile(self) -> None:
        """The last tile: up to three suggestions from the image, or describe the measurement in
        words and AI generates the workflow."""
        self.ai_tile = self.recipe_tiles.add_describe(tr("按这张图给出最多 3 个建议，或用一句话描述要测什么，由 AI 生成工作流（方法、设置、预处理和区域）"))
        self.recipe_tiles.describe_toggled.connect(lambda on: self._ai_tile_toggled(on))

    def _ai_tile_toggled(self, on: bool) -> None:
        self._describe_toggled(on)  # the box and the suggestions (sem/suggest_panel)

    def set_seg_mode(self, mode: str) -> None:
        """Kept for scripts: the segmentation page is now always the methods side ("ai" is ignored)."""
        mode = "preset"
        self.seg_ai.setVisible(False)
        self.seg_preset.setVisible(True)
        if mode == "preset":
            self._want_preview()
        else:
            self.clear_live_preview()
        if not self.analyses and self.ms is not None:
            self.auto_summary.setText("")  # how to start is in the 分割 heading's ⓘ
        b = self.seg_ai_btn if mode == "ai" else self.seg_preset_btn
        if not b.isChecked():
            b.setChecked(True)
        _set_config("sem_seg_mode", mode)

    def _particle_model(self) -> str | None:
        """我的模型 when the person made one, else the standard model (``vexel.runtime.defaults``)."""
        if self._pmodel is False:
            from vexel.ui.train_panel import model_in_use

            self._pmodel = model_in_use()
        return self._pmodel

    def run_model_particles(self) -> Any:
        """Particles found by the model in use (the particles recipe, kind "model")."""
        ref = self._particle_model()
        if ref is None or self.ms is None:
            self.say(tr("还没有导入颗粒模型：文件 → 模型"))
            return None
        i = self.recipe.findData("particles")
        if i >= 0:
            self.recipe.setCurrentIndex(i)
        params = {**self._recipe_params(), "model": ref}
        an = self.run_analysis("particles", **params)
        if an is not None:
            self.start_correcting(an.spec.id)
        return an

    def start_correcting(self, spec_id: int) -> None:
        """After an AI result (an accepted plan, or particles found by a model): the correction tools
        open on it with click-to-add (SAM) ready, and training follows once particles are corrected."""
        row = next((i for i, a in enumerate(self.ms.analyses) if a.id == spec_id), -1) if self.ms is not None else -1
        if row < 0:
            return
        if self.auto_list.currentRow() != row:
            self.auto_list.setCurrentRow(row)
        self._train_hint = True
        self._update_fix_box()
        spec = self.ms.analyses[row]
        if spec.purpose == "train":
            self.set_tool("fix_outline")
            return
        if spec.recipe != "particles" or self.fix_box.isHidden() or not self._advanced():
            return
        self.tabs.setCurrentIndex(TAB_MEASURE)  # 修正与纠错 is on ④ 结果
        self.fix_section.set_open(True)
        self.set_tool("fix_outline")
        self.say(tr("核对颗粒：点选添加（SAM）漏掉的，画笔添加或擦除，删除误检，合并、切开粘连的；修正后在“训练模型”里训练"))

    def start_finetune(self, spec_id: int | None = None) -> Any:
        """微调这个结果: 标注与训练 with the automatic particle result kept on the image; each new
        training region starts from that result (same method and settings), the person deletes
        wrong particles and adds missed ones, and the untouched ones are training labels too."""
        if self.ms is None:
            return None
        cands = [a for a in self.ms.analyses if a.recipe == "particles" and a.purpose != "train"]
        src = next((a for a in cands if a.id == spec_id), None) if spec_id is not None else (cands[-1] if cands else None)
        if src is None:
            self.say(tr("先运行一个颗粒工作流，再微调它的结果"))
            return None
        self._finetune_source = src.id
        self.set_seg_page("train", mode="finetune")
        return src

    def _finetune_spec(self) -> Any:
        if self.train_mode != "finetune" or self.ms is None:
            return None
        return next((a for a in self.ms.analyses if a.id == self._finetune_source), None)

    def set_seg_page(self, page: str, *, mode: str = "scratch") -> None:
        """分割 or 标注与训练. 标注与训练 from the tab starts from scratch: the segmentation results are
        hidden (only the training regions show) and new regions start empty. ``mode="finetune"``
        (微调这个结果) keeps the automatic result on the image and new regions start from it.
        A first region is asked for when there is none."""
        if page not in ("segment", "train"):
            raise ValueError(page)
        if page == "train":
            self.train_mode = mode if mode in ("scratch", "finetune") else "scratch"
            if self.train_mode == "scratch":
                self._finetune_source = None
            elif self._finetune_spec() is None:
                self.train_mode = "scratch"
        if self.tabs.currentIndex() != TAB_AUTO:
            self.tabs.setCurrentIndex(TAB_AUTO)
        self.seg_page_name = page
        train = page == "train"
        self.seg_page.setVisible(not train)
        self.train_page.setVisible(train)
        (self.train_page_btn if train else self.seg_page_btn).setChecked(True)
        if train:
            self.clear_live_preview()
            self._train_hint = True
            self._adopt_shared_classes()
        elif self.view.tool in ("train_roi",) or self.view.tool.startswith("fix_"):
            self.set_tool("pan")
        self._redraw_auto()
        self._update_train_section()
        if hasattr(self, "nav_bar"):
            self._update_nav()  # 下一步 waits for training on 标注与训练
        if train and self.ms is not None and not self._rois() and self.view.tool != "train_roi":
            self.set_tool("train_roi")
            self.say(tr("框选一个有 10–30 个颗粒的训练区域：在图上点两个对角"))

    def _adopt_shared_classes(self) -> None:
        """A record without its own classes starts from the list last used on this computer (so
        images annotated one after another name the same classes)."""
        from vexel.packs.sem.classes import shared

        if self.ms is not None and not self.ms.classes:
            got = shared()
            if len(got) >= 2:
                self.ms.classes = list(got)
                for a in self.ms.analyses:
                    if a.recipe == "particles" and a.purpose == "train":
                        a.classes = list(got)
                self._changed()
        self._sync_class_pick()

    def _auto_shapes(self) -> list[Any]:
        """The automatic measurements drawn on the image: on 标注与训练 only the training regions,
        on 分割 everything else."""
        train = self.seg_page_name == "train"
        sel = self._selected_roi() if train else None
        out: list[Any] = []
        groups: list[str] = []  # per shape: its run ("A1" ...) or the training regions (TRAIN_GROUP), for the 图层 panel
        src = self._finetune_spec() if train else None
        if src is not None:  # 微调: the automatic result stays on the image outside the training regions
            boxes = [r.region for r in self._rois() if r.region]
            inside = lambda pt: any(b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3] for b in boxes)  # noqa: E731
            an = next((a for a in self.analyses if a.spec.id == src.id and not a.error), None)
            if an is not None:
                kept = [sh for sh in _framed(an) if sh[0] != "polygon" or not inside(sh[3])]
                out += kept
                groups += [f"A{an.spec.id}"] * len(kept)
        for an in self.analyses:
            if an.error or (an.spec.purpose == "train") != train:
                continue
            shapes = _framed(an)
            if sel is not None:  # the selected region: its frame and its particles stand out (in their class colours); the others step back
                mine = an.spec.id == sel.id
                colour = ROI_SELECTED if mine else ROI_OTHER
                shapes = [(kind, geom, c if mine and kind in ("classed", "polyline") else colour, anchor, label)
                          for kind, geom, c, anchor, label in shapes]  # fmt: skip
            out += shapes
            groups += [TRAIN_GROUP if an.spec.purpose == "train" else f"A{an.spec.id}"] * len(shapes)
        self._auto_shape_groups = groups
        return out

    def _show_auto(self, extra: list[Any] | None = None) -> None:
        """The automatic shapes (and ``extra``: a preview, a tilt picture) on the image, each run
        a layer of its own in the 图层 panel."""
        shapes = self._auto_shapes()
        groups = list(self._auto_shape_groups) + ["preview"] * len(extra or [])
        self.view.show_analysis(shapes + list(extra or []), groups)
        self._sync_run_layers()

    def _sync_run_layers(self) -> None:
        """One row per segmentation run under 分割结果 in the 图层 panel, with its own eye."""
        dock = getattr(self, "layer_dock", None)
        if dock is None:
            return
        runs = {f"A{an.spec.id}": _spec_name(an.spec) for an in self.analyses if not an.error and an.spec.purpose != "train"}
        for key in [k for k in dock.rows if k.startswith("run:") and k[4:] not in runs]:
            dock.remove(key)
            self.view.hidden_groups.discard(key[4:])
        for gid, name in runs.items():
            key = f"run:{gid}"
            if key in dock.rows:
                dock.rows[key].name.setText(name)
            else:
                dock.add(key, name, visible=gid not in self.view.hidden_groups, under="auto",
                         on_visible=lambda on, g=gid: self.view.set_group_visible(g, on))  # fmt: skip

    def _redraw_auto(self) -> None:
        self._show_auto(self._preview_shapes if self.seg_page_name == "segment" else [])

    def _sync_seg_model(self) -> None:
        """② shows the method's ``model`` setting (no model = the classical method); hidden for
        methods that cannot use a model."""
        item = getattr(self, "_auto_widgets", {}).get("model")
        self.model_step.setVisible(item is not None and self._method_chosen)
        if item is None:
            return
        w = item[1]
        self.seg_model.blockSignals(True)
        self.seg_model.clear()
        for i in range(w.count()):
            data = w.itemData(i)
            self.seg_model.addItem(tr("经典方法") if not data else w.itemText(i), data)
        self.seg_model.setCurrentIndex(w.currentIndex())
        self.seg_model.setToolTip(w.toolTip())
        self.seg_model.blockSignals(False)

    def _seg_model_chosen(self) -> None:
        item = getattr(self, "_auto_widgets", {}).get("model")
        if item is not None and item[1].currentIndex() != self.seg_model.currentIndex():
            item[1].setCurrentIndex(self.seg_model.currentIndex())  # its own signal updates the preview

    def select_seg_model(self, ref: str | None) -> bool:
        """Choose a model in ② (None: the classical method)."""
        i = self.seg_model.findData(ref or "")
        if i < 0:
            return False
        self.seg_model.setCurrentIndex(i)
        return True

    def generate_workflow(self, goal: str | None = None, *, wait: bool | None = None) -> Any:
        """用文字描述: the description (and the image) planned into a workflow - method, settings,
        preprocessing and region - which is filled into the steps below, ready to run."""
        text = (self.goal.text() if goal is None else goal).strip()
        if goal is not None:
            self.goal.setText(goal)
        if self.ms is None:
            return None
        s = self.suggest_workflows(text)  # the card follows the sentence too (sem/suggest_panel)
        if not text:
            if s is not None:
                self._say_suggested(s)
            else:
                self.ai_status.setText(tr("先用一句话描述要测什么"))
                self.ai_status_row.show()
            return None
        self._ai_generate = True
        self.ai_status.setText(tr("正在生成工作流…"))
        self.ai_status_row.show()
        return self.auto_plan(text, wait=wait)

    def _ai_workflow_ready(self, plan: Any) -> Any:
        from vexel.packs.sem.analysis import RECIPES

        self._ai_generate = False
        self.plan_card.hide()
        if plan.recipe is None or plan.status == "needs_user":
            self.ai_status.setText(tr("没能从描述生成工作流：换一种说法，或直接点一个图标"))
            self.ai_info.set_text("\n".join(tr(r) for r in plan.reasons))
            return plan
        who = tr("离线规则") if plan.planner == "rules" else (plan.model or plan.planner)
        self._decide_plan("adjust")
        self._picked = True
        self._suggestion_followed(self.recipe.currentData(), via="words")  # the suggestion log (sem/suggest_panel)
        self.ai_status.setText(tr("已生成：") + tr(RECIPES[plan.recipe].label) + " · " + tr(who))
        self.ai_info.set_text("\n".join(tr(r) for r in plan.reasons))
        return plan

    def show_model_lineage(self, ref: str | None = None, *, show: bool = True) -> str:
        """模型履历: where the model came from (parent, training set, held-back scores)."""
        from vexel.ui.train_panel import lineage_text

        ref = ref or self._particle_model()
        if not ref:
            return ""
        text = lineage_text(ref)
        if show:
            QMessageBox.information(self, tr("模型履历"), tr(text))
        return text

    def disable_my_model(self, *, ask: bool = True) -> str | None:
        """停用: 我的模型 is switched off; the person's model before it (still installed) is used again,
        or the standard one (the classical method when that is not installed). Returns the model now in use."""
        from vexel.ui.train_panel import disable, model_in_use, my_model

        ref = my_model()
        if ref is None:
            return None
        if ask and QMessageBox.question(self, tr("停用模型"), tr(f"停用 {ref.split('@')[-1]}？模型仍保留在 文件 → 模型 里，可以再启用。")) != QMessageBox.StandardButton.Yes:
            return ref
        disable(ref)
        now = model_in_use()
        self._pmodel = False
        self._models_changed()
        if now:
            self.select_seg_model(now)
        self.say(tr(f"已停用，现在用 {now.split('@')[-1]}") if now else tr("已停用，现在用经典方法"))
        self._update_my_model_card()
        return now

    def suggest_regions(self, k: int = 3) -> list[Any]:
        """建议标哪里 (Q5): boxes on this image where the particle model and the classical method
        disagree most, or the model is least sure (``vexel.train.suggest``), away from the training
        regions already drawn; shown as dashed boxes. ``add_suggested_region`` makes one a region."""
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.annotate import classical_labels, classical_params
        from vexel.train.suggest import suggest

        from qtpy.QtWidgets import QApplication

        if self.ms is None or self.image is None:
            return []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = measure_io.processed(self.ms, self.image)
            img = np.asarray(res.seg, np.float32)
            crop = self.ms.image.get("crop_rows")
            if crop:
                img = img[:crop]
            roi = next((r for r in self._rois()), None)
            base = classical_labels(img, classical_params(roi) if roi is not None else self._recipe_params())
            ref = self.seg_model.currentData() or self._particle_model()
            other = prob = None
            how = "model"
            if ref:
                from vexel.plugins import load_model
                from vexel.train.evaluate import model_instances

                m = load_model(ref)
                other = model_instances(m, img, pixel_size=getattr(self.ms.scale, "pixel_size", None))
                if hasattr(m, "predict") and other.shape == img.shape[-2:]:
                    prob = m.predict(img)[0]
            else:  # no model yet: a second classical opinion (the plain grey threshold, as 检查漏圈 uses)
                from vexel.packs.sem.analysis import RECIPES
                from vexel.packs.sem.objects import particles

                cp = RECIPES["particles"].resolve({k: v for k, v in (roi.params if roi is not None else self._recipe_params()).items() if k != "model"})
                other = particles(img, feature=cp["feature"], split=True, min_diameter=cp["min_diameter"])["labels"]
                how = "threshold"
            avoid = [tuple(int(v) for v in (r.region or [])) for r in self._rois() if r.region]
            self.suggestions = suggest(base, other, prob=prob, k=k, avoid=avoid)
        finally:
            QApplication.restoreOverrideCursor()
        self.view.show_suggestions([list(b[:4]) for b in self.suggestions])
        if not self.suggestions:
            self.say(tr("没有找到明显值得标注的地方：模型和经典方法在这张图上基本一致"))
        else:
            who = tr("模型和经典方法") if how == "model" else tr("两种经典方法")
            self.say(tr(f"虚线框是建议标注的 {len(self.suggestions)} 个区域（{who}分歧最大的地方）：点“加为训练区域”或自己框选"))
        self._suggest_add_btn_update()
        return self.suggestions

    def add_suggested_region(self, i: int = 0) -> Any:
        """The ``i``-th suggested box becomes a training region."""
        if not self.suggestions or i >= len(self.suggestions):
            return None
        x0, y0, x1, y1 = self.suggestions[i][:4]
        self.suggestions = self.suggestions[:i] + self.suggestions[i + 1 :]
        self.view.show_suggestions([list(b[:4]) for b in self.suggestions])
        self._suggest_add_btn_update()
        if self.seg_page_name != "train":
            self.set_seg_page("train")
        return self.add_training_roi([float(x0), float(y0), float(x1), float(y1)])

    def _suggest_add_btn_update(self) -> None:
        if hasattr(self, "roi_suggest_add_btn"):
            self.roi_suggest_add_btn.setVisible(bool(self.suggestions))
            self.roi_suggest_add_btn.setText(tr("加为训练区域") + f" · {len(self.suggestions)}")

    def keep_trained_model(self) -> str | None:
        """设为我的模型: the newest trained model becomes the one this window starts with (even when it did
        not beat the classical method on the held-back regions: the person looked at the result and
        wants it). The standard model stays as it is; 停用 goes back to it."""
        from vexel.ui.train_panel import enable

        res = self.last_training
        if not res:
            return None
        res["enabled"] = enable(res["ref"])
        self._pmodel = False
        self._models_changed()
        self.select_seg_model(res["ref"])
        self.train_outcome_text.setText(self.train_outcome_text.text() + "<br>" + tr("已保存为我的模型"))
        self.keep_model_btn.setEnabled(False)
        self.say(tr("已保存为我的模型"))
        return res["ref"]

    def _rois(self) -> list[Any]:
        from vexel.packs.sem.annotate import train_rois

        return train_rois(self.ms) if self.ms is not None else []

    def _has_training_data(self) -> bool:
        """At least MIN_TRAIN_ROIS usable training regions (complete, or partial: some particles
        and some painted background), one of them complete (only complete ones are held back)."""
        from vexel.packs.sem.annotate import usable

        if self.ms is None:
            return False
        use = [usable(r) for r in self._rois()]
        return sum(bool(u) for u in use) >= self.MIN_TRAIN_ROIS and "complete" in use

    def _add_recipe_tile(self, name: str) -> None:
        """A method as a tile: an icon of the image it is for and what it measures, and its short name."""
        from vexel.ui.recipe_icons import recipe_icon

        pr = self._preset(name)
        label = tr(pr.label)
        short = tr(pr.short) if pr.short else label.split("（")[0].split(" (")[0]
        self.recipe_tiles.add(name, short, recipe_icon(name, pr.recipe), f"<b>{label}</b><br>" + self._preset_help(pr).replace("\n", "<br>"))

    def _preset(self, key: str | None = None) -> Any:
        """The preset shown in the panel (or ``key``): a recipe with its settings and preprocessing."""
        from vexel.packs.sem.analysis import PRESETS, RECIPES, Preset

        key = key if key is not None else self.recipe.currentData()
        if key in PRESETS:
            ad = self._adaptation(key)
            return ad.preset if ad is not None else PRESETS[key]
        return Preset(key, RECIPES[key].label, key)  # a preview method in a record made with it

    @staticmethod
    def _advanced() -> bool:
        """专家模式: every step's settings shown and editable (off: models, adjusted workflows, corrections)."""
        return bool(_config().get("sem_advanced", False))

    @staticmethod
    def _auto_adapt() -> bool:
        return bool(_config().get("sem_auto_adapt", True))

    def _apply_advanced(self) -> None:
        adv = self._advanced()
        if hasattr(self, "train_quality"):
            self.train_quality.setVisible(adv)
        if hasattr(self, "proc_expert"):
            self.proc_expert.setVisible(adv)
        if hasattr(self, "quick_prep"):
            self.quick_prep.set_form_enabled(not adv)  # 专家模式: the step's full form in the list below instead
        if getattr(self, "_auto_widgets", None) is not None and hasattr(self, "advanced_btn"):
            self._mark_params()

    def _image_profile(self) -> Any:
        """Brightness, contrast and noise of the image segmentation works on (cached per result)."""
        from vexel.packs.sem.adapt import profile

        res = self.result
        if res is None or self.ms is None:
            return None
        key = ("image-profile", self._result_key)
        if key not in self._adapt_cache:
            crop = self.ms.image.get("crop_rows")
            seg, m = res.seg, res.mask
            self._adapt_cache[key] = profile(seg[:crop] if crop else seg, (m[:crop] if crop else m) if m is not None else None)
        return self._adapt_cache[key]

    def _image_appearance(self) -> Any:
        """How the particles look (``appearance.Appearance``) on the micrograph segmentation works
        on (without the data bar; cached per result), or None."""
        from vexel.packs.sem.appearance import appearance

        res = self.result
        if res is None or self.ms is None:
            return None
        key = ("image-appearance", self._result_key)
        if key not in self._adapt_cache:
            crop = self.ms.image.get("crop_rows")
            seg, m = res.seg, res.mask
            try:
                self._adapt_cache[key] = appearance(seg[:crop] if crop else seg, mask=(m[:crop] if crop else m) if m is not None else None)
            except Exception:  # noqa: BLE001 - the appearance is optional
                self._adapt_cache[key] = None
        return self._adapt_cache[key]

    def _adaptation(self, key: str) -> Any:
        """The preset ``key`` adjusted to this image (``adapt.Adapted``), or None (switched off, no image)."""
        from vexel.packs.sem.adapt import adapt
        from vexel.packs.sem.analysis import PRESETS

        if not self._auto_adapt() or self.result is None or self.ms is None:
            return None
        ck = ("preset", key, self._result_key)
        if ck not in self._adapt_cache:
            if len(self._adapt_cache) > 64:
                self._adapt_cache.clear()
            try:
                app = (self._image_appearance() or False) if PRESETS[key].recipe == "particles" else None
                self._adapt_cache[ck] = adapt(PRESETS[key], self.result.seg, prof=self._image_profile(), app=app)
            except ValueError:
                self._adapt_cache[ck] = None
        return self._adapt_cache[ck]

    def _show_workflow(self, pr: Any) -> None:
        """One line: the workflow's steps in order, and how many settings were adjusted to the image
        (the changes and the image's measurements behind the ⓘ)."""
        from vexel.packs.sem.analysis import RECIPES
        from vexel.packs.sem.process import OPS

        if pr is None or not hasattr(self, "workflow_label"):
            return
        if not self._method_chosen:
            self.workflow_label.setText(tr("工作流：先在上面选择一种方法"))
            self.workflow_info.set_text(tr("打开图片时不预选方法，也不在图上预览：点一个方法图标后才显示它的工作流和实时预览。"))
            return
        whole = [tr(OPS[s.op].label) for s in self.ms.processing.active() if s.op in OPS and OPS[s.op].role != "display"] if self.ms else []
        own = [tr(OPS[s.op].label) for s in self._prep_steps() if s.enabled and s.op in OPS]
        from vexel.packs.sem.analysis import PRESETS, tile_of, variants

        key = self.recipe.currentData()
        method = tr(PRESETS[key].variant) if key in PRESETS and len(variants(tile_of(key))) > 1 and PRESETS[key].variant else ""
        steps = ([tr("整图：") + " + ".join(whole)] if whole else []) + own + [tr(RECIPES[pr.recipe].label) + (f" · {method}" if method else "")]
        ad = self._adaptation(self.recipe.currentData()) if self.recipe.currentData() else None
        n = len(ad.changes) if ad is not None else 0
        self.workflow_label.setText(tr("工作流：") + " → ".join(steps) + (tr(f" · 已按这张图调整 {n} 项") if n else ""))
        lines = []
        if ad is not None:
            lines.append(tr("这张图：") + tr(ad.profile.describe()))
            lines += ["• " + tr(c.text()) for c in ad.changes] or [tr("预设的参数已适合这张图，没有调整。")]
        elif not self._auto_adapt():
            lines.append(tr("按图像自动调整已关闭（视图菜单）。"))
        lines.append(tr("分割在“预处理”这一步处理后的图上进行，再依次执行这个方法自己的预处理。")
                     + ("" if self._advanced() else tr("要查看或修改每一步的参数，打开 视图 → 专家模式。")))  # fmt: skip
        self.workflow_info.set_text("\n".join(lines))

    def _unchoose_method(self) -> None:
        """A newly opened image: no method selected, no preview on the picture."""
        self._method_chosen = False
        self._picked = False
        if hasattr(self, "_tile_group"):
            self._tile_group.setExclusive(False)
            for b in self.recipe_tile.values():
                b.setChecked(False)
            self._tile_group.setExclusive(True)
        self._sync_variants(None)
        self.clear_live_preview()
        self._consensus_forget()
        if hasattr(self, "run_btn"):
            self.run_btn.setEnabled(False)
        if hasattr(self, "workflow_label"):
            self.workflow_label.setText(tr("工作流：先在上面选择一种方法"))
        if hasattr(self, "train_outcome"):
            self.train_outcome.hide()
            self.model_step.hide()
            self.seg_page_name = "segment"
            self.seg_page.show()
            self.train_page.hide()
            self.seg_page_btn.setChecked(True)

    def _ask(self, title: str, text: str) -> bool:
        """A yes/no question (tests replace it)."""
        return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes

    def _results_of(self, key: str) -> list[Any]:
        """Automatic measurements made with workflow ``key`` (training regions are not results)."""
        if self.ms is None:
            return []
        return [a for a in self.ms.analyses if a.preset == key and a.purpose != "train"]

    def choose_method(self, key: str) -> bool:
        """The person picks workflow ``key`` (a tile). Switching away from a workflow that has
        results - its preview on the picture, or measurements already run with it - first asks
        whether to remove them; "no" keeps the old workflow selected."""
        from vexel.packs.sem.analysis import PRESETS

        old = self.recipe.currentData() if self._method_chosen else None
        had_results = bool(old is not None and old != key and self._results_of(old))
        if old is not None and old != key:
            done = self._results_of(old)
            preview = bool(self._preview_shapes or self.live_result is not None)
            if done or preview:
                what = ([tr("图上的实时预览")] if preview else []) + ([tr(f"{len(done)} 项已运行的分割")] if done else [])
                name_old = tr(PRESETS[old].label) if old in PRESETS else old
                name_new = tr(PRESETS[key].label) if key in PRESETS else key
                if not self._ask(tr("切换工作流"), tr(f"切换到“{name_new}”会移除“{name_old}”的结果：") + tr("、").join(what) + tr("。继续吗？可以撤销。")):
                    from vexel.packs.sem.analysis import tile_of

                    if tile_of(old) in self.recipe_tile:
                        self.recipe_tile[tile_of(old)].setChecked(True)
                    return False
                self.clear_live_preview()
                if done:
                    self._push_undo()
                    ids = {a.id for a in done}
                    self.ms.analyses = [a for a in self.ms.analyses if a.id not in ids]
                    self._shown_spec = None
                    self._changed()
                self.say(tr(f"已移除“{name_old}”的结果，可以撤销"))
        self._picked = True
        self._method_chosen = True
        i = self.recipe.findData(key)
        if i == self.recipe.currentIndex():
            self._show_recipe()  # the same method as shown before nothing was chosen: show it and preview
        else:
            self.recipe.setCurrentIndex(i)
        if hasattr(self, "nav_bar"):
            self._update_nav()  # 下一步 now runs this method
        self._suggestion_followed(key, had_results)  # the suggestion log (sem/suggest_panel)
        self._consensus_after_choose(key)  # 候选 for a particle method (sem/consensus_panel)
        return True

    def _cur_recipe(self) -> str:
        return self._preset().recipe

    @staticmethod
    def _preset_help(pr: Any) -> str:
        """What the preset measures and, when it has any, what it does to the image first (translated)."""
        from vexel.packs.sem.analysis import RECIPES

        return tr(RECIPES[pr.recipe].help) + (("\n" + tr(pr.help)) if pr.help else "")

    def _show_recipe(self) -> None:
        from vexel.packs.sem.analysis import RECIPES

        from vexel.packs.sem.analysis import tile_of

        name = self.recipe.currentData()
        tile = tile_of(name)  # a method of 颗粒 (环形, …) checks the 颗粒 tile
        if tile not in self.recipe_tile and hasattr(self, "_tile_grid"):
            self._add_recipe_tile(tile)  # a preview method in a record made with it
        if self._method_chosen and tile in self.recipe_tile and not self.recipe_tile[tile].isChecked():
            self.recipe_tile[tile].setChecked(True)
        self._sync_variants(name)
        self.run_btn.setEnabled(self._method_chosen)
        pr = self._preset()
        self._shown_preset = pr
        rec = RECIPES[pr.recipe]
        self._want_preview()
        self.recipe_info.set_text(self._preset_help(pr))
        while self.auto_form.rowCount():
            self.auto_form.removeRow(0)
        self._auto_widgets = {}
        self._auto_labels: dict[str, QLabel] = {}
        for prm in rec.params:
            w = _param_widget(prm, pr.params.get(prm.name, prm.default))
            self._auto_widgets[prm.name] = (prm, w)
            lab = QLabel(param_label(prm)[0])
            lab.setWordWrap(True)
            self._auto_labels[prm.name] = lab
            self.auto_form.addRow(with_info(lab, prm.help)[0] if prm.help else lab, w)
            for sig in ("currentIndexChanged", "toggled", "valueChanged"):
                if hasattr(w, sig):
                    getattr(w, sig).connect(lambda *_a: self._param_edited())
                    break
        self._build_prep(pr.steps())
        self._mark_params()
        self._sync_sam_refine()
        self._sync_seg_model()

    def _sync_sam_refine(self) -> None:
        """The “SAM 精修轮廓” box: shown for the particle methods when a SAM is imported, mirroring
        the method's ``refine_sam`` setting (also in expert mode's settings)."""
        from vexel.runtime.model_store import prompt_models, supported

        if not hasattr(self, "sam_refine"):
            return
        item = getattr(self, "_auto_widgets", {}).get("refine_sam")
        show = item is not None and supported() is None and bool(prompt_models())
        self.sam_refine.setVisible(show)
        if item is not None:
            self.sam_refine.blockSignals(True)
            self.sam_refine.setChecked(bool(item[1].isChecked()))
            self.sam_refine.blockSignals(False)

    def _sam_refine_toggled(self, on: bool) -> None:
        item = getattr(self, "_auto_widgets", {}).get("refine_sam")
        if item is not None and item[1].isChecked() != on:
            item[1].setChecked(on)  # the setting's own signal updates the preview

    def _show_relevant_params(self) -> None:
        """Only the settings that matter for the chosen mode (the ring settings only for the ring
        mode, and so on)."""
        from vexel.packs.sem.analysis import relevant

        if not getattr(self, "_auto_widgets", None):
            return
        rec = self._cur_recipe()
        values = {n: _param_value(prm, w) for n, (prm, w) in self._auto_widgets.items()}
        for n, (_prm, w) in self._auto_widgets.items():
            self.auto_form.setRowVisible(w, relevant(rec, n, values))

    def _build_prep(self, steps: list[Any]) -> None:
        """One row per preprocessing step: on/off, its settings, ✕; then a list to add one."""
        from qtpy.QtWidgets import QToolButton

        from vexel.packs.sem.process import OPS

        while self.prep_list.count():
            w = self.prep_list.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._prep_rows = []
        self._prep_hidden: list[dict[str, Any]] = []  # per row: settings without a widget (implementation version)
        for i, st in enumerate(steps):
            op = OPS.get(st.op)
            if op is None:
                continue
            box = QFrame()
            box.setObjectName("prepStep")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(2)
            head = QHBoxLayout()
            cb = QCheckBox(f"{i + 1}. {tr(op.label)}")
            cb.setChecked(st.enabled)
            step_info = InfoButton()
            rm = QToolButton()
            rm.setObjectName("rowDelete")
            rm.setText("✕")
            rm.setToolTip(tr("去掉这一步"))
            rm.setAutoRaise(True)
            rm.clicked.connect(lambda _c=False, j=i: QTimer.singleShot(0, self, lambda: self._remove_prep(j)))
            head.addWidget(cb)
            head.addWidget(step_info)
            head.addStretch(1)
            head.addWidget(rm)
            bl.addLayout(head)
            step_info.inline_label = muted("")
            bl.addWidget(step_info.inline_label)
            step_info.set_text(tr(op.help) + (("\n" + tr(op.caution)) if op.caution else ""))
            form = QFormLayout()
            form.setContentsMargins(18, 0, 0, 0)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            widgets: dict[str, Any] = {}
            vals = op.resolve(st.params)
            for prm in op.params:
                if prm.hidden:
                    continue
                w = _param_widget(prm, vals[prm.name])
                lab = QLabel(param_label(prm)[0])
                lab.setWordWrap(True)
                form.addRow(with_info(lab, prm.help)[0] if prm.help else lab, w)
                widgets[prm.name] = (prm, w)
                for sig in ("currentIndexChanged", "toggled", "valueChanged"):
                    if hasattr(w, sig):
                        getattr(w, sig).connect(lambda *_a: self._param_edited())
                        break
            bl.addLayout(form)
            cb.toggled.connect(lambda on, ws=widgets: ([w.setEnabled(on) for _p, w in ws.values()], self._param_edited()))
            for _p, w in widgets.values():
                w.setEnabled(st.enabled)
            self.prep_list.addWidget(box)
            self._prep_rows.append((st.op, cb, widgets))
            self._prep_hidden.append({p.name: st.params[p.name] for p in op.params if p.hidden and p.name in st.params})
        self.prep_empty.setVisible(not self._prep_rows)
        self.prep_add.blockSignals(True)
        self.prep_add.clear()
        self.prep_add.addItem(tr("＋ 添加预处理步骤…"), None)
        for name, op in OPS.items():
            if op.role in ("correct", "prep"):
                self.prep_add.addItem(tr(op.label), name)
        self.prep_add.setCurrentIndex(0)
        self.prep_add.blockSignals(False)

    def _prep_steps(self) -> list[Any]:
        """The panel's preprocessing (settings that differ from the step's defaults)."""
        from vexel.packs.sem.process import OPS, Step

        out = []
        hidden = getattr(self, "_prep_hidden", [])
        for i, (name, cb, widgets) in enumerate(getattr(self, "_prep_rows", [])):
            d = OPS[name].defaults()
            vals = {k: _param_value(prm, w) for k, (prm, w) in widgets.items()}
            vals.update(hidden[i] if i < len(hidden) else {})
            out.append(Step(op=name, params={k: v for k, v in vals.items() if v != d[k]}, enabled=cb.isChecked()))
        return out

    @staticmethod
    def _prep_key(steps: list[Any]) -> list[Any]:
        from vexel.packs.sem.process import OPS

        return [(s.op, s.enabled, OPS[s.op].resolve(s.params) if s.op in OPS else s.params) for s in steps]

    def _prep_add_chosen(self, index: int) -> None:
        from vexel.packs.sem.process import step

        name = self.prep_add.itemData(index)
        if not name:
            return
        self._build_prep(self._prep_steps() + [step(name)])  # a new step: records the current implementation
        self._param_edited()

    def _remove_prep(self, index: int) -> None:
        steps = self._prep_steps()
        if 0 <= index < len(steps):
            steps.pop(index)
            self._build_prep(steps)
            self._param_edited()

    def _default_text(self, prm: Any, value: Any = None) -> str:
        v = prm.default if value is None else value
        if prm.kind == "model":
            return tr("阈值")
        if prm.kind == "choice":
            return tr(dict(prm.choices).get(v, str(v)))
        if prm.kind == "bool":
            return tr("是") if v else tr("否")
        return f"{v:g}"

    def _mark_params(self) -> None:
        """Changed settings in bold with their default in the tooltip; the drawer's button
        says how many are changed."""
        self._show_relevant_params()
        pr = self._preset() if self._auto_widgets else None
        changed = {name for name, (prm, w) in self._auto_widgets.items() if _param_value(prm, w) != pr.params.get(name, prm.default)}
        prep_changed = pr is not None and self._prep_key(self._prep_steps()) != self._prep_key(pr.steps())
        self.prep_title.setText(tr("预处理") + (" · " + tr("已改") if prep_changed else ""))
        from vexel.ui.theme import colors

        self.prep_title.setStyleSheet("font-weight: 600;")
        set_tone(self.prep_title, "accent" if prep_changed else None)
        for name, (prm, _w) in self._auto_widgets.items():
            lab = self._auto_labels[name]
            on = name in changed
            lab.setText(("● " if on else "") + param_label(prm)[0])
            lab.setStyleSheet("font-weight: 600;" if on else "")
            set_tone(lab, "accent" if on else None)
            lab.setToolTip(tr(f"默认：{self._default_text(prm, pr.params.get(name, prm.default))}"))
        n = len(changed) + int(prep_changed)
        adv = self._advanced()
        opened = self.advanced_btn.isChecked() and adv
        self.advanced_btn.setVisible(adv)
        self.auto_box.setVisible(opened)
        self._params_changed = n
        self._show_workflow(pr)
        self.advanced_btn.setText(("▾ " if opened else "▸ ") + tr("参数") + (" · " + tr(f"{n} 项已改") if n else ""))
        self.reset_params_btn.setEnabled(bool(n))
        self._update_prep_summary()  # the 分割 page's summary names this method's own preprocessing

    def _param_edited(self) -> None:
        self._mark_params()
        self._sync_sam_refine()
        self._sync_seg_model()
        if not getattr(self, "_loading_params", False):
            self._live_timer.start()

    def _previewing(self, anywhere: bool = False) -> bool:
        """Previews run on the preset side of the segmentation step, with 实时预览 on, and no
        recorded measurement selected (changes to that one recompute it instead). ``anywhere``:
        on any step (a preview made on ③ stays on the picture after it, see ``pause_live_preview``)."""
        here = anywhere or (self.seg_preset.isVisibleTo(self) and self.tabs.currentIndex() == TAB_AUTO)
        return (self.ms is not None and self.image is not None and self.live_on.isChecked() and here
                and not getattr(self, "_loading_params", False) and self._method_chosen)  # fmt: skip

    def _want_preview(self) -> None:
        if hasattr(self, "live_on") and self._previewing():
            self._live_timer.start()

    def _live_update(self) -> None:
        if not self._live_apply():
            self.live_preview()

    def live_preview(self, wait: bool | None = None) -> Any:
        """Compute the panel's method, settings and region on this image (on a copy of the record)
        and draw the result over the picture; nothing enters the record."""
        if not self._previewing():
            return None
        from vexel.packs.sem import measure_io

        m = self.ms.model_copy(deep=True)
        m.analyses = []
        try:
            m.add_analysis(self._cur_recipe(), self._pending_region, prep=self._prep_steps(), preset=self.recipe.currentData(),
                           **self._recipe_params())  # type: ignore[arg-type]
        except ValueError as e:
            self._show_preview(None, str(e))
            return None
        self._preview_rev += 1
        rev = self._preview_rev
        if wait if wait is not None else self._sync:
            res = measure_io.analyses_of(m, self.image)
            return self._preview_ready(res[-1] if res else None, rev=rev)
        if self._preview_thread is not None:
            self._preview_again = True  # settings changed while computing: preempt when done
            return None
        self.preview_info.setText(tr("预览计算中…"))
        self.preview_info.show()
        self.task_bar.begin("preview", tr("正在预览：") + tr(self._preset().label) + (tr("（框选区域）") if self._pending_region else tr("（整张图）")))
        self._preview_thread = QThread()
        self._preview_job = _PreviewJob(m, self.image, rev)
        self._preview_job.moveToThread(self._preview_thread)
        self._preview_thread.started.connect(self._preview_job.run)
        # a bound method of the window, never a lambda: Qt then runs it in the window's thread (a
        # lambda would run in the worker's, where waiting for the worker aborts the program)
        self._preview_job.done.connect(self._preview_ready)
        threads.start(self._preview_thread, self._preview_job)
        return None

    def _preview_ready(self, res: Any, rev: int | None = None) -> Any:
        self.task_bar.end("preview")
        if self._preview_thread is not None:
            self._preview_thread.quit()
            self._preview_thread.wait()
            self._preview_thread, self._preview_job = None, None
        if self._preview_again:
            self._preview_again = False
            self.live_preview()
            return None
        if rev is not None and rev != self._preview_rev:
            return None  # stale superseded preview: discard
        if not self._previewing() and not (self.tabs.currentIndex() != TAB_AUTO and self._previewing(anywhere=True)):
            self.clear_live_preview()  # (one finished after leaving ③ is still this method's: it is shown)
            return None
        if isinstance(res, Exception):
            self._show_preview(None, str(res))
            return None
        self._show_preview(res, res.error if res is not None and res.error else "")
        return res

    def _show_preview(self, res: Any, error: str) -> None:
        from vexel.packs.sem import measure_io

        self.live_result = None if error else res
        self._preview_shapes = list(res.shapes) if res is not None and not error else []
        self._show_auto(self._preview_shapes)
        if error:
            self.preview_info.setText(tr("预览：") + tr(error))
        elif res is not None:
            unit, f = measure_io.display_unit(self.ms)
            vals = [(lab, v, kind) for k, lab, v, kind in res.summary if v is not None and k != "at_border" and not k.startswith("class_")]
            picked = [x for x in vals if x[2] == "count"][:1] + [x for x in vals if x[2] in ("length", "angle")][:2]
            nums = " · ".join(f"{tr(lab)} {self._fmt(v, kind, unit, f)}" for lab, v, kind in picked)
            self.preview_info.setText(tr("预览（未加入记录，点“运行”加入）：") + (nums or tr("没有结果")))
        self.preview_info.setVisible(bool(self.preview_info.text()))

    def pause_live_preview(self) -> None:
        """Leaving ③ 分析 (2026-12-24): the segmentation preview stays on the picture, under the
        叠加层 switch, until 运行, another method, another image or 标注与训练 takes it away; it is
        not computed again while another step is open."""
        self._preview_again = False
        if hasattr(self, "_live_timer"):
            self._live_timer.stop()

    def clear_live_preview(self) -> None:
        """Take the preview off the picture (after 运行, or when leaving the preset side)."""
        self._preview_again = False
        self.live_result = None
        if hasattr(self, "preview_info"):
            self.preview_info.hide()
            self.preview_info.setText("")
        if self._preview_shapes:
            self._preview_shapes = []
            self._show_auto()

    def _live_apply(self, refresh: bool = True) -> bool:
        """Changed settings apply at once to the automatic measurement shown in the panel (the
        selected one) when it uses the same method."""
        if self.ms is None or self._shown_spec is None:
            return False
        spec = next((a for a in self.ms.analyses if a.id == self._shown_spec), None)
        new = self._recipe_params()
        prep = self._prep_steps()
        if spec is None or spec.recipe != self._cur_recipe() or (spec.params == new and self._prep_key(spec.prep) == self._prep_key(prep)):
            return False
        self._push_undo()
        spec.params = new
        spec.prep = prep
        spec.preset = self.recipe.currentData()
        if refresh:
            self._auto_select = spec.id
            self._changed()
        return True

    def reset_params(self) -> None:
        """The preset's own settings and preprocessing."""
        self._load_params(dict(self._preset().params))
        self._live_apply()

    def _load_params(self, params: dict[str, Any], recipe: str | None = None, prep: list[Any] | None = None, preset: str | None = None) -> None:
        """Show a method, its settings (those that differ from the recipe's defaults) and its
        preprocessing (None: the preset's) in the panel, without re-running anything."""
        from vexel.packs.sem.analysis import RECIPES

        self._loading_params = True
        try:
            target = None
            if preset and self.recipe.findData(preset) >= 0 and (recipe is None or self._preset(preset).recipe == recipe):
                target = preset
            elif recipe and recipe != self._cur_recipe():
                target = recipe
            if target and target != self.recipe.currentData():
                if self.recipe.findData(target) < 0 and target in RECIPES:  # a preview method in a record made with it
                    self.recipe.addItem(tr(RECIPES[target].label) + " · " + tr("预览"), target)
                self.recipe.setCurrentIndex(self.recipe.findData(target))
            for name, (prm, w) in self._auto_widgets.items():
                v = params.get(name, prm.default)
                if prm.kind in ("choice", "model"):
                    w.setCurrentIndex(max(0, w.findData(v)))
                elif prm.kind == "bool":
                    w.setChecked(bool(v))
                else:
                    w.setValue(v)
            self._build_prep(list(prep) if prep is not None else self._preset().steps())
        finally:
            self._loading_params = False
        self._mark_params()

    def _recipe_params(self) -> dict[str, Any]:
        out = {}
        for name, (prm, w) in self._auto_widgets.items():
            v = _param_value(prm, w)
            if v != prm.default:
                out[name] = v
        return out

    def set_region(self, region: list[float] | None) -> None:
        self._pending_region = region
        self.view.show_region(region)
        self._want_preview()
        if region:
            x0, y0, x1, y1 = region
            self.region_label.setText(tr(f"区域：x {x0:.0f}–{x1:.0f}，y {y0:.0f}–{y1:.0f}（{x1 - x0:.0f}×{y1 - y0:.0f} 像素）"))
        else:
            self.region_label.setText(tr("区域：信息栏以上的整张图"))

    def run_analysis(self, recipe: str | None = None, region: list[float] | None | str = "pending", **params: Any) -> Any:
        """Add an automatic measurement (the panel's recipe, region and settings unless given) and run it."""
        if self.ms is None:
            return None
        recipe = recipe or self._cur_recipe()
        region = self._pending_region if region == "pending" else region
        panel = recipe == self._cur_recipe()  # the panel's preprocessing goes with its method
        params = params or (self._recipe_params() if panel else {})
        self.clear_live_preview()
        self._push_undo()
        try:
            spec = self.ms.add_analysis(recipe, region, prep=self._prep_steps() if panel else [], preset=self.recipe.currentData() if panel else "",
                                        **params)  # type: ignore[arg-type]
        except ValueError as e:
            self._pop_undo()
            if hasattr(self, "run_row"):
                self.run_row.set_status("refused", tr("无法测量：") + str(e))
            QMessageBox.warning(self, tr("无法测量"), str(e))
            return None
        self.tabs.setCurrentIndex(TAB_AUTO)
        self._auto_select = spec.id
        self.set_region(None)
        self._changed()
        done = next((a for a in self.analyses if a.spec.id == spec.id), None)
        if done is not None and hasattr(self, "run_row"):  # under 运行: how it went
            if done.error:
                self.run_row.set_status("failed", tr("失败：") + f"{tr(done.error).splitlines()[0][:160]}", tr(done.error))
            else:
                self.run_row.set_status("ok", tr("完成") + " · " + tr(f"{len(done.objects)} 个对象"))
        return done

    def auto_plan(self, goal: str | None = None, *, accept: bool | None = None, wait: bool | None = None) -> Any:
        """Recognise the image and plan its measurement (tried first). The plan is shown with its
        reasons; it enters the record only when accepted (``accept``: decide without asking)."""
        from vexel.packs.sem.plan import memory_store

        if self.ms is None or self.image is None:
            return None
        if not self.seg_ai_btn.isChecked():
            self.set_seg_mode("ai")  # the plan card shows on the AI side
        kwargs = {"image": self.image, "cal": self.cal, "goal": self.goal.text().strip() if goal is None else goal, "scale": self.ms.scale,
                  "crop_rows": self.ms.image.get("crop_rows"), "base_steps": list(self.ms.processing.steps), "memory": memory_store()}  # fmt: skip
        self._plan_accept = accept
        if wait if wait is not None else self._sync:
            from vexel.packs.sem.plan import make_plan

            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                plan = make_plan(**kwargs)
                preview = plan_preview(plan, self.ms, self.image) if accept is None else None
            finally:
                QGuiApplication.restoreOverrideCursor()
            return self._plan_ready((plan, preview))
        if self._plan_thread is not None:
            return None
        self.plan_card.busy(tr("正在识别图像并试运行…"))
        self._plan_thread = QThread()
        self._plan_job = _PlanJob(kwargs, self.ms.model_copy(deep=True))
        self._plan_job.moveToThread(self._plan_thread)
        self._plan_thread.started.connect(self._plan_job.run)
        self._plan_job.done.connect(self._plan_ready)
        self._plan_job.failed.connect(self._plan_failed)  # a method: queued to the window's thread
        threads.start(self._plan_thread, self._plan_job)
        self._set_buttons()
        return None

    def _plan_failed(self, msg: str) -> None:
        self._end_plan()
        self.plan_card.set_plan(f"<b>{tr('自动规划')}</b>", "needs_user", [], [("✗", tr(f"规划失败：{msg}"))], [], False)

    def _calibration_failed(self, msg: str) -> None:
        self.state.setText(tr(f"标定失败：{msg}"))

    def _tilt_failed(self, msg: str, _key: str) -> None:
        self._end_tilt()
        self.tilt_info.setText(tr(f"无法重建：{msg}"))

    def _end_plan(self) -> None:
        if self._plan_thread is not None:
            self._plan_thread.quit()
            self._plan_thread.wait()
            self._plan_thread, self._plan_job = None, None
        self._set_buttons()

    def _plan_ready(self, result: Any) -> Any:
        """Show the plan on its card and its trial on the image; it enters the record only
        when accepted (``auto_plan(accept=...)`` decides without asking)."""
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import RECIPES
        from vexel.packs.sem.recognize import KIND_NAMES

        plan, preview = result if isinstance(result, tuple) else (result, None)
        self._end_plan()
        self.last_plan = plan
        self.plan_preview = preview
        if self._ai_generate:
            return self._ai_workflow_ready(plan)
        fp = plan.fingerprint
        usable = plan.recipe is not None and plan.status != "needs_user"
        who = tr("离线规则") if plan.planner == "rules" else (plan.model or plan.planner)
        what = tr(RECIPES[plan.recipe].label) if plan.recipe else tr("无")
        title = f"<b>{tr(KIND_NAMES.get(fp.kind, fp.kind))}</b> → <b>{what}</b><br><span style='color:{colors()['muted']}'>" + tr(
            f"识别置信度 {fp.confidence:.2f} · 规划：{who}") + "</span>"
        numbers = []
        if preview is not None and not preview.error and self.ms is not None:
            unit, f = measure_io.display_unit(self.ms)
            # the main count first, then the first two lengths or angles
            vals = [(lab, v, kind) for k, lab, v, kind in preview.summary if v is not None and k != "at_border" and not k.startswith("class_")]
            picked = [x for x in vals if x[2] == "count"][:1] + [x for x in vals if x[2] in ("length", "angle")][:2]
            numbers = [f"{tr(lab)} <b>{self._fmt(v, kind, unit, f)}</b>" for lab, v, kind in picked]
        best = plan.best
        checks: list[tuple[str, str]] = []
        if best is not None:
            checks += [("✗", tr(t)) for t in ([best.error] if best.error else []) + best.problems]
            checks += [("!", tr(t)) for t in best.warnings[:3]]
            if not checks:
                checks.append(("✓", tr("试运行通过全部检查")))
        reasons = [tr(r) for r in plan.reasons if not r.startswith("试运行通过")]
        self.plan_card.set_plan(title, plan.status, numbers, checks, reasons, usable)
        if preview is not None and not preview.error:
            self._show_auto(preview.shapes)
        self.tabs.setCurrentIndex(TAB_AUTO)
        accept = self._plan_accept
        self._plan_accept = None
        if accept is not None:
            return self._decide_plan("accept" if accept else "dismiss")
        return plan

    def _decide_plan(self, choice: str) -> Any:
        """accept: into the record; adjust: method, settings and region into the panel;
        dismiss: neither (remembered as not accepted)."""
        from vexel.packs.sem.plan import memory_store, remember

        plan = self.last_plan
        self.plan_card.hide()
        if plan is None or self.ms is None:
            return plan
        usable = plan.recipe is not None and plan.status != "needs_user"
        if choice == "accept" and usable:
            self._push_undo()
            spec = plan.apply(self.ms)
            remember(memory_store(), plan, True, str(self.path) if self.path else None)
            self.tabs.setCurrentIndex(TAB_AUTO)
            self._auto_select = spec.id
            self._changed()
            self.start_correcting(spec.id)
            return plan
        if choice == "adjust" and plan.recipe:
            from vexel.packs.sem.process import Step

            self.auto_list.setCurrentRow(-1)
            plan_prep = [s if isinstance(s, Step) else Step(**s) for s in plan.prep] if getattr(plan, "prep", None) else None
            self._load_params(plan.params, plan.recipe, prep=plan_prep)
            self.set_region(plan.region)
            self.advanced_btn.setChecked(True)
            self.set_seg_mode("preset")  # the plan's method and settings, ready to change
            self._train_hint = True
        elif usable:
            remember(memory_store(), plan, False)
        if choice == "dismiss":
            self.set_seg_mode("preset")  # the person picks the method themselves
            self._train_hint = True
        if self._train_hint:
            self.say(tr("运行后结果不满意，可以在“标注与训练”里标注颗粒、训练模型"))
            self._update_train_section()
        self._show_auto()
        return plan

    def add_example(self, point: list[float], positive: bool) -> None:
        self._examples["yes" if positive else "no"].append([float(point[0]), float(point[1])])
        self.view.show_examples(self._examples["yes"], self._examples["no"])
        self.example_info.setText(tr(f"例子：这个 {len(self._examples['yes'])} 个，不是这个 {len(self._examples['no'])} 个"))
        self._set_buttons()

    def clear_examples(self) -> None:
        self._examples = {"yes": [], "no": []}
        self.view.show_examples([], [])
        self.example_info.setText("")
        self._set_buttons()

    def tune_examples(self, choose: int | None = None) -> list[Any]:
        """Search the selected measurement's settings for the clicked examples; show the best
        candidates side by side (``choose``: take that one without asking)."""
        from vexel.packs.sem.examples import tune

        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return []
        spec = self.ms.analyses[row]
        res = self._processed(block=True)
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cands = tune(res.seg, spec, self.ms.scale, [tuple(p) for p in self._examples["yes"]], [tuple(p) for p in self._examples["no"]],
                         mask=res.mask, crop_rows=self.ms.image.get("crop_rows"))  # fmt: skip
        except ValueError as e:
            QMessageBox.warning(self, tr("无法调整"), str(e))
            return []
        finally:
            QGuiApplication.restoreOverrideCursor()
        if choose is not None:
            if 0 <= choose < len(cands):
                self.choose_candidate(cands[choose])
            return cands
        self._candidates_dialog(cands, res)
        return cands

    def choose_candidate(self, cand: Any) -> None:
        from vexel.packs.sem.analysis import RECIPES

        row = self.auto_list.currentRow()
        spec = self.ms.analyses[row]
        defaults = {p.name: p.default for p in RECIPES[spec.recipe].params}
        self._push_undo()
        spec.params = {k: v for k, v in cand.params.items() if defaults.get(k) != v}
        self._shown_spec = None  # the panel shows the new settings
        self._auto_select = spec.id
        self.clear_examples()
        if self.example_btn.isChecked():
            self.example_btn.setChecked(False)
        self._changed()

    def _thumbnail(self, cand: Any, res: Any, width: int = 300) -> Any:
        from PIL import Image, ImageDraw
        from qtpy.QtGui import QImage, QPixmap

        img = Image.fromarray(res.display).convert("RGB")
        x0, y0, x1, y1 = cand.analysis.extra.get("region") or [0, 0, img.width, img.height]
        dr = ImageDraw.Draw(img)
        lw = max(1, img.width // 400)
        for kind, geom, colour, _a, label in cand.analysis.shapes:
            if kind in ("polygon", "polyline") and len(geom) >= 2 and not str(label).startswith("A"):
                dr.line([tuple(p) for p in geom] + ([tuple(geom[0])] if kind == "polygon" else []), fill=colour, width=lw)
        for x, y in self._examples["yes"]:
            dr.ellipse([x - 8, y - 8, x + 8, y + 8], outline="#16a34a", width=lw + 1)
        for x, y in self._examples["no"]:
            dr.line([x - 7, y - 7, x + 7, y + 7], fill="#dc2626", width=lw + 1)
            dr.line([x - 7, y + 7, x + 7, y - 7], fill="#dc2626", width=lw + 1)
        img = img.crop((int(x0), int(y0), int(x1), int(y1)))
        img.thumbnail((width, width))
        data = img.tobytes()
        q = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(q)

    def _candidates_dialog(self, cands: list[Any], res: Any) -> None:
        from qtpy.QtWidgets import QDialog, QDialogButtonBox

        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import RECIPES

        if not cands:
            QMessageBox.information(self, tr("按例子调整"), tr("没有找到符合例子的设置：再多点几个例子，或换一种方法"))
            return
        unit, f = measure_io.display_unit(self.ms)
        n_ex = len(self._examples["yes"]) + len(self._examples["no"])
        labels = {p.name: tr(p.label) for p in RECIPES[cands[0].analysis.spec.recipe].params}
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("按例子调整：选一个"))
        lay = QHBoxLayout(dlg)
        for i, c in enumerate(cands):
            col = QVBoxLayout()
            pic = QLabel()
            pic.setPixmap(self._thumbnail(c, res))
            col.addWidget(pic)
            main = next(((lab, v, kind) for _k, lab, v, kind in c.analysis.summary if kind in ("length", "ratio") and v is not None), None)
            lines = [tr(f"<b>符合 {c.satisfied}/{n_ex} 个例子</b>"), tr(f"对象 {len(c.analysis.objects)} 个")]
            if main:
                lines.append(f"{tr(main[0])}：{self._fmt(main[1], main[2], unit, f)}")
            changes = [f"{labels.get(k, k)} = {tr(str(c.params[k]))}" for k in c.changes]
            lines.append(tr("改动：") + ("，".join(changes) if changes else tr("无")))
            text = QLabel("<br>".join(lines))
            text.setWordWrap(True)
            col.addWidget(text)
            pick = QPushButton(tr("用这个"))
            if i == 0:
                pick.setObjectName("primary")
            pick.clicked.connect(lambda _c=False, cand=c: (self.choose_candidate(cand), dlg.accept()))
            col.addWidget(pick)
            lay.addLayout(col)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        close.rejected.connect(dlg.reject)
        lay.addWidget(close)
        self._candidates = dlg
        dlg.exec()

    def _rerun_selected(self) -> None:
        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return
        spec = self.ms.analyses[row]
        if spec.recipe != self._cur_recipe():
            self.say(tr("所选自动测量用的是另一种方法：先在上方选同一方法"))
            return
        self._push_undo()
        spec.params = self._recipe_params()
        spec.prep = self._prep_steps()
        spec.preset = self.recipe.currentData()
        if self._pending_region:
            spec.region = self._pending_region
            self.set_region(None)
        self._auto_select = spec.id
        self._changed()

    def _delete_analysis(self) -> None:
        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return
        self._push_undo()
        self.ms.analyses.pop(row)
        self._changed()

    def _refresh_auto(self, res: Any, unit: str, f: float) -> None:
        from vexel.packs.sem.analysis import RECIPES, run

        if self.ms is None:
            return
        key = json.dumps([[a.model_dump() for a in self.ms.analyses], self._result_key, self.ms.scale.model_dump()], sort_keys=True, default=str)
        if key != self._auto_key:
            img = res.seg if res is not None else self.image  # the corrections plus the whole-image segmentation preprocessing
            mask = res.mask if res is not None else None
            # each measurement is recomputed only when its own settings, the processed image or the
            # scale changed: adding a measurement does not redo the others (on a 50 MP image each
            # takes seconds)
            crop = self.ms.image.get("crop_rows")
            base = json.dumps([self._result_key, self.ms.scale.model_dump(), crop], sort_keys=True, default=str)
            cache = getattr(self, "_an_cache", {})
            keys = [(base + json.dumps(spec.model_dump(), sort_keys=True, default=str), spec) for spec in self.ms.analyses]
            todo = [(k, spec) for k, spec in keys if k not in cache]
            pending = False
            if todo and not self._sync and img is not None and img.size > background_pixels():
                self._start_auto(todo, img, mask, crop)  # the list says "计算中…" until it is done
                pending = True
            else:
                QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    for i, (k, spec) in enumerate(todo):
                        if not self._sync:  # a test's synchronous run does not repaint
                            self.task_bar.begin("auto", tr("正在分割：") + _spec_name(spec), len(todo), repaint=True)
                            self.task_bar.progress("auto", i, len(todo))
                        cache[k] = run(spec, img, self.ms.scale, mask, crop)
                finally:
                    self.task_bar.end("auto")
                    QGuiApplication.restoreOverrideCursor()
            from vexel.packs.sem.analysis import Analysis

            self.analyses = [cache.get(k) or Analysis(spec=spec, extra={"pending": True}) for k, spec in keys]
            self._an_cache = {k: cache[k] for k, _ in keys if k in cache}
            if pending:
                key = None  # computed again when the job is done
            self._auto_key = key
            self._show_auto()
        want = self._auto_select
        row = self.auto_list.currentRow()
        self.auto_list.blockSignals(True)
        self.auto_list.clear()
        for an in self.analyses:
            text = f"A{an.spec.id} {tr(RECIPES[an.spec.recipe].label) if an.spec.recipe in RECIPES else an.spec.recipe}"
            if an.spec.purpose == "train":
                text = f"A{an.spec.id} {tr(an.spec.name) or tr('训练区域')}" + (" ✓" if an.spec.checked else "")
            main = next(((lab, v, kind) for k, lab, v, kind in an.summary if kind in ("length", "angle") and v is not None), None)
            if an.error:
                text += tr(f"：{an.error}")
            elif an.extra.get("pending"):
                text += tr("：计算中…")
            elif main:
                text += tr(f"：{tr(main[0])} {self._fmt(main[1], main[2], unit, f)}")
            self.auto_list.addItem(text)
        if want is not None:
            row = next((i for i, a in enumerate(self.analyses) if a.spec.id == want), row)
            self._auto_select = None
        self.auto_list.setCurrentRow(min(row, self.auto_list.count() - 1) if row >= 0 or want is not None else -1)
        self.auto_list.blockSignals(False)
        self._show_auto_detail(unit, f)

    @staticmethod
    def _fmt(v: Any, kind: str, unit: str, f: float) -> str:
        from vexel.packs.sem.measure_io import num

        if v is None:
            return "–"
        if kind == "length":
            return f"{num(v / f)} {unit}"
        if kind == "area":
            return f"{num(v / f**2)} {unit}²"
        if kind == "angle":
            return f"{v:.2f}°"
        if kind == "ratio":
            return f"{v:.3f}"
        return tr(str(v))

    def _show_auto_detail(self, unit: str | None = None, f: float | None = None) -> None:
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import objects_table

        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.analyses):
            self._shown_spec = None
            self.auto_summary.setText("")
            self.auto_notes.hide()
            self.auto_table.setRowCount(0)
            self.auto_table.setColumnCount(0)
            self.chart_page.set_cards([])
            self._charts_for(None)
            self._update_fix_box()
            self._set_buttons()
            return
        if unit is None or f is None:
            unit, f = measure_io.display_unit(self.ms)
        an = self.analyses[row]
        if self._shown_spec != an.spec.id and self._live_timer.isActive():  # a setting was just changed: keep it
            self._live_timer.stop()
            if self._live_apply(refresh=False):
                QTimer.singleShot(0, self, self._changed)  # tied to the window: never runs after it is deleted
        if self._shown_spec != an.spec.id:  # the panel shows the selected measurement's method and settings
            self._shown_spec = an.spec.id
            self._load_params(an.spec.params, an.spec.recipe, prep=list(an.spec.prep), preset=an.spec.preset)
        if an.error:
            self.auto_summary.setText(tr(f"无法测量：{an.error}"))
        else:
            head = f"<b>A{an.spec.id}</b>" + (tr(f"（区域 {an.extra.get('region')}）") if an.spec.region else tr("（整张图）"))
            values = [tr(f"{tr(lab)}：<b>{self._fmt(v, kind, unit, f)}</b>") for k, lab, v, kind in an.summary if v is not None]
            self.auto_summary_full.setText("<br>".join(values))  # every number under 详细结果
            lines = [head + "&nbsp; " + " · ".join(values[:3])]  # the panel: the first three on one line
            if an.spec.recipe in SYNTHETIC_ONLY:
                lines.append(f"<span style='color:{colors()['warn']}'>{tr('这种测量只在合成图像上验收过：请与你们现有的测量结果对照后再使用')}</span>")
            elif an.spec.recipe in PREVIEW_RECIPES:
                lines.append(f"<span style='color:{colors()['warn']}'>{tr('预览：新的测量，还没有在真实图像上验收')}</span>")
            self.auto_summary.setText("<br>".join(lines))
        said = [*an.warnings, *an.extra.get("notes", [])]
        self.auto_notes.setText("\n".join(f"• {tr(w)}" for w in said))
        self.auto_notes.setVisible(bool(said))
        df = objects_table([an], unit, f).drop(columns=["analysis", "recipe"], errors="ignore").head(500)
        deletable = an.spec.recipe == "particles" and not an.error
        if self.view._highlight_layer == "auto":
            self.view.highlight(None)
        self.auto_table.blockSignals(True)
        self.auto_table.clearSelection()
        self.auto_table.setRowCount(len(df))
        self.auto_table.setColumnCount(len(df.columns) + (1 if deletable else 0))
        self.auto_table.setHorizontalHeaderLabels([str(c) for c in df.columns] + ([""] if deletable else []))
        for i, r in enumerate(df.itertuples(index=False)):
            for j, val in enumerate(r):
                text = f"{val:.4g}" if isinstance(val, float) else str(val)
                self.auto_table.setItem(i, j, QTableWidgetItem(text))
            if deletable:
                self.auto_table.setCellWidget(i, len(df.columns), self._row_delete(lambda _c=False, k=i: self.delete_object(k), tr("删除这个颗粒")))
        if deletable:
            self.auto_table.horizontalHeader().setSectionResizeMode(len(df.columns), QHeaderView.ResizeMode.Fixed)
            self.auto_table.horizontalHeader().resizeSection(len(df.columns), 28)
        self.auto_table.blockSignals(False)
        self._fill_chart(an, unit, f)
        self._update_fix_box()
        self._set_buttons()

    def _shown_result(self) -> Any:
        row = self.auto_list.currentRow()
        an = self.analyses[row] if self.ms is not None and 0 <= row < len(self.analyses) else None
        return None if an is None or an.error or an.objects.empty else an

    def _object_pixel(self, an: Any, row: int) -> tuple[float, float] | None:
        obj = an.objects.iloc[row]
        if "x" not in obj or "y" not in obj:
            return None
        return float(obj["x"]) / self.ms.scale.sx, float(obj["y"]) / self.ms.scale.sy

    def _object_shape(self, an: Any, row: int) -> tuple[str, Any] | None:
        """The outline drawn for object ``row`` (the one whose label point is its centre)."""
        at = self._object_pixel(an, row)
        if at is None:
            return None
        best, dist = None, 3.0
        for kind, geom, _colour, anchor, _label in an.shapes:
            d = float(np.hypot(anchor[0] - at[0], anchor[1] - at[1]))
            if kind in ("polygon", "ellipse", "points") and d <= dist:
                best, dist = (kind, geom), d
        return best

    def _object_badge(self, an: Any, row: int) -> str:
        """Short callout badge for a segmented object (index + primary size)."""
        from vexel.packs.sem import measure_io

        if an is None or row < 0 or row >= len(an.objects):
            return ""
        obj = an.objects.iloc[row]
        parts = [f"#{row + 1}"]
        if self.ms is not None:
            unit, f = measure_io.display_unit(self.ms)
            for col, label in (("diameter", "直径"), ("equiv_diameter", "直径"), ("width", "宽"), ("thickness", "厚")):
                if col in obj and obj[col] is not None and not np.isnan(float(obj[col])):
                    parts.append(f"{tr(label)} {self._fmt(float(obj[col]), 'length', unit, f)}")
                    break
            if "circularity" in obj and obj["circularity"] is not None and not np.isnan(float(obj["circularity"])):
                parts.append(f"{tr('圆度')} {float(obj['circularity']):.2f}")
        return " · ".join(parts)

    def _object_at(self, x: float, y: float, *, max_shapes: int | None = None) -> int | None:
        """Return the object row index whose polygon contains (x, y), or None."""
        from skimage.measure import points_in_poly

        an = self._shown_result()
        if an is None or self.ms is None or "x" not in an.objects or "y" not in an.objects:
            return None
        if max_shapes is not None and len(an.shapes) > max_shapes:
            return None
        xs = an.objects["x"].to_numpy(float) / self.ms.scale.sx
        ys = an.objects["y"].to_numpy(float) / self.ms.scale.sy
        best: tuple[float, int] | None = None
        for kind, geom, _c, (ax, ay), _l in an.shapes:
            if kind != "polygon" or len(geom) < 3:
                continue
            pts = np.asarray(geom, float)
            if x < pts[:, 0].min() or x > pts[:, 0].max() or y < pts[:, 1].min() or y > pts[:, 1].max():
                continue
            if not points_in_poly([(x, y)], geom)[0]:
                continue
            d = np.hypot(xs - ax, ys - ay)
            i = int(np.argmin(d))
            if d[i] <= 3 and (best is None or _area(geom) < best[0]):
                best = (_area(geom), i)
        return best[1] if best is not None else None

    def _clear_object_selection(self) -> None:
        self._selected_objects.clear()
        self._hover_row = None
        self.view.show_hover_shape(None)
        if self.view._highlight_layer == "auto":
            self.view.highlight(None)
        if hasattr(self, "auto_table"):
            self.auto_table.blockSignals(True)
            self.auto_table.clearSelection()
            self.auto_table.blockSignals(False)

    def _highlight_selected_objects(self, *, centre: bool = False) -> None:
        an = self._shown_result()
        if an is None or not self._selected_objects:
            if self.view._highlight_layer == "auto":
                self.view.highlight(None)
            self._set_buttons()
            return
        ordered = sorted(r for r in self._selected_objects if 0 <= r < len(an.objects))
        shapes = [s for r in ordered if (s := self._object_shape(an, r)) is not None]
        if not shapes:
            self.view.highlight(None)
            self._set_buttons()
            return
        badge = (
            self._object_badge(an, ordered[0])
            if len(ordered) == 1
            else tr(f"已选 {len(ordered)} 个目标（M 合并 / Delete 删除）")
        )
        self.view.highlight(shapes[0], "auto", centre=centre, spotlight=True, extra_shapes=shapes[1:], badge=badge)
        self._set_buttons()

    def _object_picked(self) -> None:
        an = self._shown_result()
        rows = self.auto_table.selectionModel().selectedRows()
        if an is None or not rows or rows[0].row() >= len(an.objects):
            self._selected_objects.clear()
            if self.view._highlight_layer == "auto":
                self.view.highlight(None)
            self._set_buttons()
            return
        row = rows[0].row()
        if row not in self._selected_objects or len(self._selected_objects) <= 1:
            self._selected_objects = {row}
        self._highlight_selected_objects(centre=True)

    def _pick_object_at(self, x: float, y: float, multi: bool = False) -> None:
        """Click on a segmented object on the image: spotlight-highlight it (dimming others) and
        select its row in the results table. Shift+click toggles multi-selection."""
        an = self._shown_result()
        if an is None or self.tabs.currentIndex() not in (TAB_AUTO, TAB_MEASURE):
            return
        row = self._object_at(x, y)
        if row is None:
            if not multi and self._selected_objects:
                self._clear_object_selection()
                self._set_buttons()
            return
        if multi:
            if row in self._selected_objects:
                self._selected_objects.discard(row)
            else:
                self._selected_objects.add(row)
            self._highlight_selected_objects(centre=False)
            if row in self._selected_objects and row < self.auto_table.rowCount():
                self.auto_table.blockSignals(True)
                self.auto_table.selectRow(row)
                self.auto_table.scrollToItem(self.auto_table.item(row, 0))
                self.auto_table.blockSignals(False)
            return
        self._selected_objects = {row}
        if row < self.auto_table.rowCount():
            self.auto_table.selectRow(row)
            self.auto_table.scrollToItem(self.auto_table.item(row, 0))
        self._highlight_selected_objects(centre=False)

    def merge_selected_objects(self) -> Any:
        """Merge multi-selected segmented particle objects (shortcut M)."""
        an = self._shown_result()
        if an is None or an.spec.recipe != "particles" or len(self._selected_objects) < 2:
            return None
        pts: list[list[float]] = []
        for row in sorted(self._selected_objects):
            if not 0 <= row < len(an.objects):
                continue
            at = self._object_pixel(an, row)
            shape = self._object_shape(an, row)
            if at is not None and shape is not None and shape[0] == "polygon":
                at = _inside(shape[1], at)
            if at is not None:
                pts.append([float(at[0]), float(at[1])])
        if len(pts) < 2:
            return None
        self._selected_objects.clear()
        res = self.add_particle_edit({"kind": "merge", "points": pts})
        if res is not None:
            self.view.toast.show_message(tr(f"已合并 {len(pts)} 个目标"), action_text=tr("撤销 (Ctrl+Z)"), on_action=self.undo)
        return res

    def delete_object(self, row: int) -> Any:
        """Delete one particle of the shown segmentation (the ✕ on its row): recorded as a
        correction, so it can be undone and the corrected particles can become training data."""
        an = self._shown_result()
        if an is None or an.spec.recipe != "particles" or not 0 <= row < len(an.objects):
            return None
        at = self._object_pixel(an, row)
        shape = self._object_shape(an, row)
        if at is not None and shape is not None and shape[0] == "polygon":
            at = _inside(shape[1], at)  # the centre of a crescent is outside it: a point of the particle itself
        if at is None:
            return None
        self._selected_objects.discard(row)
        return self.add_particle_edit({"kind": "delete", "at": (float(at[0]), float(at[1]))})

    def _fill_chart(self, an: Any, unit: str, f: float) -> None:
        import pandas as pd

        from vexel.packs.sem.analysis import objects_table
        from vexel.packs.sem.population import SIZE

        if an.error:
            self.chart_page.set_cards([])
            self._charts_for(None)
            return
        self.chart_page.set_cards(self._summary_cards(an, unit, f))
        if an.spec.recipe == "fibres" and an.extra.get("samples"):
            s = an.extra["samples"]
            d = f"diameter ({unit})"
            self.auto_chart.set_columns({d: np.asarray(s["diameter"]) / f, "angle (°)": np.asarray(s["angle"])}, d, np.asarray(s["length"]))
            self._charts_for(an, len(s["diameter"]))
            return
        df = objects_table([an], unit, f)
        skip = {"analysis", "recipe", "particle", "pore", "hole", "line", "layer", "segment", "touching", "x (" + unit + ")", "y (" + unit + ")"}
        cols = {c: df[c].to_numpy(float) for c in df.columns if c not in skip and c.split(" (")[0] not in ("x", "y") and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])}
        size = SIZE.get(an.spec.recipe, "")
        prefer = next((c for c in cols if c.split(" (")[0] == size), next(iter(cols), ""))
        if len(df) < 2 or not cols:
            self._charts_for(None, why="这个测量的对象少于两个，没有分布图" if not an.objects.empty else "这个测量没有逐个对象的结果")
            return
        self.auto_chart.set_columns(cols, prefer)
        self.auto_chart.weight.setVisible(an.spec.recipe == "particles")  # 按体积: diameter³, particles only
        self._charts_for(an, len(df))

    def _summary_cards(self, an: Any, unit: str, f: float) -> list[tuple[str, str, str]]:
        """图表's cards (UI8, as the droplet dashboard's): the measurement's first four numbers."""
        vals = [(tr(lab), self._fmt(v, kind, unit, f)) for k, lab, v, kind in an.summary
                if v is not None and k != "at_border" and not k.startswith("class_")]  # fmt: skip
        at_border = next((v for k, _lab, v, _kind in an.summary if k == "at_border" and v), None)
        cards = [(t, v, "") for t, v in vals[:4]]
        if cards and at_border:
            cards[0] = (cards[0][0], cards[0][1], tr(f"{at_border} 个碰到图像边缘"))
        return cards

    def _charts_for(self, an: Any, n: int = 0, why: str = "先在 ③ 分析 运行一次自动测量") -> None:
        """图表 in the image area: the selected measurement (``an``), or greyed out saying why (UI8)."""
        from vexel.packs.sem.analysis import RECIPES

        if an is not None:
            name = tr(RECIPES[an.spec.recipe].label) if an.spec.recipe in RECIPES else an.spec.recipe
            where = tr(f"区域 {an.extra.get('region')}") if an.spec.region else tr("整张图")
            self.chart_page.set_info(tr(f"A{an.spec.id} {name}的分布"), tr(f"{where} · {n} 个对象 · 在左侧 ③ 分析 选别的测量，这里跟着换"))
            self.chart_page.empty.hide()
            self.auto_chart.show()
        else:
            self.chart_page.set_info(tr("分布"), "")
            self.chart_page.empty.setText(tr(why))
            self.chart_page.empty.show()
            self.auto_chart.hide()
        self.charts_link.setVisible(an is not None)
        self.set_charts_ready(an is not None, why)

    def pool_files(self, paths: list[str | Path], row: int | None = None) -> tuple[Any, list[Any]]:
        """Measure ``paths`` with the selected automatic measurement's recipe, settings and
        region (and this image's processing), each with its own calibration; with this
        image's result, pooled. Returns (pooled table, [(path, Analysis, calibrated)])."""
        from vexel.packs.sem import calibrate as semcal
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import AnalysisSpec, run
        from vexel.packs.sem.measure import scale_from
        from vexel.packs.sem.population import pooled

        row = self.auto_list.currentRow() if row is None else row
        if self.ms is None or not 0 <= row < len(self.analyses):
            raise ValueError("select an automatic measurement first")
        base = self.analyses[row]
        unit, f = measure_io.display_unit(self.ms)
        out = [(self.path, base, bool(self.ms.scale.pixel_size))]
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for p in paths:
                p = Path(p)
                if self.path is not None and p.resolve() == self.path.resolve():
                    continue
                try:
                    cal = semcal.for_file(p)
                    img = semcal.load_image(p)
                    ms = measure_io.load_record(cal.sha256) or measure_io.new_set(p, cal)
                    ms.scale = scale_from(cal, ms.scale.tilt)
                    ms.processing = self.ms.processing.model_copy(deep=True)
                    res = measure_io.processed(ms, img)
                    spec = AnalysisSpec(id=1, recipe=base.spec.recipe, region=base.spec.region, params=dict(base.spec.params))
                    an = run(spec, res.seg, ms.scale, res.mask, cal.crop_rows)
                except (ValueError, OSError) as e:
                    an = type(base)(spec=base.spec, error=f"{type(e).__name__}: {e}")
                    cal = None
                out.append((p, an, bool(cal is not None and cal.ok)))
        finally:
            QGuiApplication.restoreOverrideCursor()
        table = pooled([(str(Path(p).parent.name), an, ok) for p, an, ok in out], unit, f)
        return table, out

    def _pool_dialog(self) -> None:
        from qtpy.QtWidgets import QDialog, QDialogButtonBox

        from vexel.packs.sem import measure_io
        from vexel.packs.sem.population import sizes
        from vexel.ui.sem_charts import DistributionChart

        files, _ = QFileDialog.getOpenFileNames(self, tr("选择要合并统计的其他图片"), str(self.path.parent if self.path else ""),
                                                tr("图像 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"))  # fmt: skip
        if not files:
            return
        try:
            table, per = self.pool_files(files)
        except ValueError as e:
            QMessageBox.warning(self, tr("无法合并"), str(e))
            return
        unit, f = measure_io.display_unit(self.ms)
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("多张图合并统计"))
        lay = QVBoxLayout(dlg)
        lines = []
        for p, an, ok in per:
            n = len(sizes(an)[0])
            state = tr(f"错误：{an.error}") if an.error else tr(f"{n} 个对象") + ("" if ok else tr("（未标定，不计入）"))
            lines.append(f"{Path(p).name}：{state}")
        info = QLabel("<br>".join(lines))
        info.setWordWrap(True)
        lay.addWidget(info)
        if len(table):
            r = table.iloc[0]
            count = r.get("objects", r.get("samples"))
            lay.addWidget(QLabel(tr(f"合并：{int(r['images'])} 张图，{int(count)} 个；平均 {r['mean']:.4g} {r['unit']}，标准差 {r['sd']:.4g}，"
                                    f"d10 / d50 / d90 = {r['d10']:.4g} / {r['d50']:.4g} / {r['d90']:.4g} {r['unit']}")))  # fmt: skip
            vals, wts = [], []
            for _, an, ok in per:
                if ok or not any(o for _, _, o in per):
                    v, w = sizes(an)
                    vals.append(v)
                    wts.append(w)
            chart = DistributionChart()
            k = f if any(o for _, _, o in per) else 1.0
            name = f"size ({r['unit']})"
            chart.set_columns({name: np.concatenate(vals) / k}, name, np.concatenate(wts))
            lay.addWidget(chart)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        save = buttons.addButton(tr("保存 Excel…"), QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(dlg.reject)

        def _save() -> None:
            path, _ = QFileDialog.getSaveFileName(dlg, tr("保存合并统计"), str(self.path.with_name(self.path.stem + "_pooled.xlsx")), "Excel (*.xlsx)")
            if path:
                self.save_pool(path, table, per)
                self.say(tr(f"已导出：{Path(path).name}"))

        save.clicked.connect(_save)
        lay.addWidget(buttons)
        dlg.resize(560, 480)
        dlg.exec()

    def save_pool(self, path: str | Path, table: Any, per: list[Any]) -> Path:
        import pandas as pd

        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import objects_table

        unit, f = measure_io.display_unit(self.ms)
        objs = []
        for p, an, _ok in per:
            df = objects_table([an], unit, f)
            if len(df):
                df.insert(0, "file", Path(p).name)
                objs.append(df)
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            (table if len(table) else pd.DataFrame({"": []})).to_excel(xw, sheet_name="合并统计", index=False)
            pd.DataFrame([{"file": Path(p).name, "error": an.error, "calibrated": ok} for p, an, ok in per]).to_excel(xw, sheet_name="图片", index=False)
            (pd.concat(objs, ignore_index=True) if objs else pd.DataFrame({"": []})).to_excel(xw, sheet_name="对象", index=False)
        return Path(path)

