"""The droplet window's data and settings: opening a recording (calibration read from the file),
the recipe the window builds (one of the four built-in droplet recipes, the chosen segmentation —
circles, brush training or an imported model — and every setting that differs from the recipe's
default), and the channel and advanced-settings controls. With default settings a window run and
``vexel run -r <that recipe>`` produce the same recipe digest."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

from vexel.engine import Recipe
from vexel.i18n import tr
from vexel.readers import open_volume
from vexel.ui.droplet.common import _TO_UM, AUTO_KEYS, RECIPE, RECIPE_CELLS, RECIPE_FLUO, RECIPE_FLUO_CELLS, WORKFLOWS, open_error, parse_positive


class SettingsMixin:
    """Mixed into ``DropletWindow``."""

    def open_path(self, path: str | Path) -> bool:
        if self.is_running():
            return False
        path = Path(path)
        try:
            volume = open_volume(path)
        except Exception as e:
            self.warn(tr("无法打开"), f"{path.name}\n\n{tr(open_error(e))}")
            return False
        self.path = path
        self.volume = volume
        self._shell_remember(path)
        self.settings.setValue("last_dir", str(path.parent))
        self.brush = None  # trained on other data
        self.reset_brush()
        self.plan_extra = {}
        self.brush_btn.setText(tr("训练…"))
        self.seg_combo.setCurrentIndex(0)
        self.run_dir = None
        sizes = volume.sizes
        channels = " · " + tr(f"{sizes['C']} 通道") if sizes["C"] > 1 else ""
        self.file_label.setText(path.name)
        self.file_label.setToolTip(str(path))
        self.info_label.setText(tr(f"{sizes['T']} 帧") + f" · {sizes['X']}×{sizes['Y']} " + tr("像素") + f" · {volume.dtype}{channels}")

        self._fill_channels(sizes["C"], volume.channel_names)
        has_px = volume.space_unit in _TO_UM
        has_dt = volume.time_unit == "s"
        self.pixel_edit.setText(f"{volume.spacing['x'] * _TO_UM[volume.space_unit]:.6g}" if has_px else "")
        self.interval_edit.setText(f"{volume.spacing['t'] * 1000:.6g}" if has_dt else "")
        notes = []
        if has_px or has_dt:
            notes.append(tr("已从文件读取标定，请核对。"))
        if volume.metadata.get("reader") == "video":
            notes.append(tr("视频里记录的通常是回放帧率，不是相机采集帧率，请填写实际的帧间隔。"))
        if not has_px:
            notes.append(tr("不填像素尺寸时，粒径以像素为单位。"))
        self.calib_note.setText(" ".join(notes))
        self.status.setText("")
        self._previewed = self._has_results = self._reported = False
        self._skipped = set()
        self.report_step.set_ready(False)
        px = volume.spacing["x"] * _TO_UM[volume.space_unit] if has_px else None
        self.frame_view.set_volume(volume, int(self.channel_combo.currentData() or 0), px)
        self.frame_bar.reset()
        self._sync_layers()
        self._shell_show_image(True)
        self.show_page("image")
        self.statusBar().showMessage(tr("核对标定，然后在 ③ 分析 里选择分析，先预览检查红线"))
        self._set_ready(True)
        self._audit("open_recording", after={"file": path.name, "shape": list(volume.data.shape)})
        self.open_step("prep")
        self._update_step_summaries()
        self._suggest_new_recording()  # earlier suggestions were for another recording (droplet/suggest)
        self._offer_earlier(path)
        return True

    def _offer_earlier(self, path: Path) -> None:
        """A saved run of this recording beside it (``<name>_vexel/<time>/``, the newest whose
        input digest is this file's): 载入上次分析结果 shows it, 从头开始 leaves it."""
        import json

        from vexel.engine.provenance import content_sha256

        folder = path.parent / f"{path.name.split('.')[0] or 'run'}_vexel"
        if getattr(self, "_opening_results", False) or not folder.is_dir():
            return
        runs = sorted((p for p in folder.iterdir() if (p / "summary.json").exists() and (p / "provenance.json").exists()), reverse=True)
        if not runs:
            return
        try:
            sha = content_sha256(path)
            run = next(r for r in runs if json.loads((r / "provenance.json").read_text(encoding="utf-8"))["input"].get("sha256") == sha)
        except (StopIteration, OSError, ValueError, KeyError):
            return
        when = run.name.replace("-", " ", 1) if run.name[:8].isdigit() else run.name
        if self._ask_load_earlier(tr(f"这个录像以前分析过（{when}）。载入上次分析结果，还是从头开始？")):
            self.load_results(run)

    def _fill_models(self) -> None:
        """Imported models that find droplets, as choices after the built-in methods."""
        from vexel.runtime.defaults import is_standard, is_user_model
        from vexel.runtime.model_store import supported, with_head

        current = self.seg_combo.currentData()
        while self.seg_combo.count() > 2:
            self.seg_combo.removeItem(2)
        if supported() is None:
            for card in sorted(with_head("droplets"), key=lambda c: not is_standard(c.ref)):
                cells = " · " + tr("含细胞计数") if "cells" in (card.output.get("heads") or []) else ""
                name = tr("标准模型") if is_standard(card.ref) else tr(f"自己训练的 {card.version}") if is_user_model(card.ref) else tr("模型") + f" {card.id}（{card.version}）"
                self.seg_combo.addItem(name + cells, f"model:{card.ref}")
        self.seg_combo.setCurrentIndex(max(0, self.seg_combo.findData(current)))

    def open_models(self) -> None:
        from vexel.ui.models_dialog import ModelsDialog

        dlg = ModelsDialog(self)
        dlg.changed.connect(self._fill_models)
        dlg.exec()

    def model_ref(self) -> str | None:
        data = self.seg_combo.currentData() or ""
        return data[len("model:") :] if data.startswith("model:") else None

    def build_recipe(self) -> Recipe:
        """The built-in recipe for the chosen analyses, with the settings applied and, when
        brush training or a model is chosen, its segmentation replaced by it (a model with a
        'cells' output also counts brightfield cells)."""
        overrides = self.overrides()
        if (ref := self.model_ref()) is not None:
            from vexel.packs.droplet.ops import use_model_in_recipe

            return use_model_in_recipe(Recipe.load(self.recipe_name()).with_overrides(overrides), ref)
        if self.seg_combo.currentData() == "brush" and self.brush is not None:
            from vexel.ops.classify import use_in_recipe

            seg_free = {k: v for k, v in overrides.items() if not k.startswith("seg.")}  # those settings are for circle detection
            return use_in_recipe(Recipe.load(self.recipe_name()), *self.brush).with_overrides(seg_free)
        return Recipe.load(self.recipe_name()).with_overrides(overrides)

    def _seg_mode_changed(self, _index: int = 0) -> None:
        brush = self.seg_combo.currentData() == "brush"
        for key in ("seg.min_diameter_px", "seg.max_diameter_px", "seg.min_score", "seg.motion_threshold"):
            spin, _ = self.spins[key]
            spin.setEnabled(not brush and self.model_ref() is None)
        self.brush_btn.setVisible(brush)
        if brush and self.brush is None and self.path is not None:
            self.open_brush()
        self._update_step_summaries()

    def _on_brush_trained(self, path: str, sha: str, n_frames: int) -> None:
        self.brush = (path, sha)
        self.brush_trained.emit(path, sha, n_frames)
        if self.seg_combo.currentData() != "brush":
            self.seg_combo.setCurrentIndex(self.seg_combo.findData("brush"))
        self.brush_btn.setText(tr("重新训练…"))
        self.status.setText(tr(f"画笔训练已完成（{n_frames} 帧上的笔画），分析将用它识别液滴。"))

    def recipe_name(self) -> str:
        cells, fluo = self.cells_check.isChecked(), self.fluo_check.isChecked()
        return {(False, False): RECIPE, (True, False): RECIPE_CELLS, (False, True): RECIPE_FLUO, (True, True): RECIPE_FLUO_CELLS}[(cells, fluo)]

    def workflow(self) -> str:
        """The chosen tile's key (size, cells, fluo or fluo_cells)."""
        want = (self.cells_check.isChecked(), self.fluo_check.isChecked())
        return next(k for k, _n, flags, _t in WORKFLOWS if flags == want)

    def choose_workflow(self, key: str) -> None:
        """A tile: what to measure (the cell-counting and fluorescence options behind it)."""
        cells, fluo = next(flags for k, _n, flags, _t in WORKFLOWS if k == key)
        old = self.workflow() if self._workflow_chosen else None
        self.cells_check.setChecked(cells)
        self.fluo_check.setChecked(fluo)
        self._workflow_chosen = True
        self._sync_tiles()
        self._reset_results_if_changed(old)
        self._suggestion_followed(key)  # the suggestion log (droplet/suggest)

    def _reset_results_if_changed(self, old: str | None) -> bool:
        """Another workflow than the shown results were made with (2026-12-24): their outlines come
        off the frames and ④ / ⑤ wait for a new run, so nothing stale is shown. A saved run stays
        where it is (文件 → 载入记录… shows it again); a preview was temporary anyway."""
        if old is None or old == self.workflow() or not self._has_results:
            return False
        saved = None if self._preview else self.run_dir
        self.frame_view.set_run(None)
        self.run_dir = None
        self._has_results = self._previewed = self._preview = self._reported = False
        self.report_step.set_ready(False)
        self._layer_notes()
        self._sync_layers()
        self.show_page("image")
        self._update_step_summaries()
        self.statusBar().showMessage(tr("换了工作流：上次的结果已从图上移除") + (tr(f"（仍保存在 {saved.parent.name}/{saved.name}）") if saved else ""), 10000)
        return True

    def _sync_tiles(self) -> None:
        from vexel.ui.launcher import preview_enabled

        key = self.workflow()
        self.workflow_tiles.select(key if self._workflow_chosen else None)
        for k, b in self.workflow_tiles.tiles.items():
            if k.startswith("fluo"):
                b.setVisible(preview_enabled() or self.fluo_check.isChecked())
        self._toggle_cells()
        self._update_step_summaries()

    def _fill_channels(self, n: int, names: list[str] | None) -> None:
        """Offer channels 1..n (shown 1-based; recipes count from 0)."""
        for combo, default in (
            (self.channel_combo, self.defaults["input.channel"]),
            (self.cells_channel_combo, self.defaults["input.channels.cells"]),
            (self.fluo_channel_combo, self.defaults["input.channels.fluo"]),
        ):
            combo.clear()
            for i in range(n):
                name = names[i] if names and i < len(names) and names[i] else ""
                combo.addItem(tr(f"通道 {i + 1}") + (f" · {name}" if name else ""), i)
            combo.setCurrentIndex(min(default, n - 1))
        self.n_channels = n
        self._toggle_cells()

    def overrides(self) -> dict[str, Any]:
        """Recipe overrides for every setting that differs from the selected built-in recipe."""
        defaults = self.recipe_defaults[self.recipe_name()]
        out: dict[str, Any] = {}
        for key, (spin, scale) in self.spins.items():
            if key not in defaults:
                continue
            default = defaults[key]
            value: Any = spin.value() / scale
            if key in AUTO_KEYS and spin.value() == spin.minimum():
                value = None
            elif isinstance(default, int) and not isinstance(default, bool):
                value = int(round(value))
            if value is None or default is None:
                if value != default:
                    out[key] = value
            elif abs(value - default) > 1e-9:
                out[key] = value
        if out.get("positivity.threshold") is not None:  # a fixed threshold switches the method
            out["positivity.method"] = "fixed"
        for key, combo in (
            ("input.channel", self.channel_combo),
            ("input.channels.cells", self.cells_channel_combo),
            ("input.channels.fluo", self.fluo_channel_combo),
        ):
            if key in defaults and combo.currentData() is not None and combo.currentData() != defaults[key]:
                out[key] = combo.currentData()
        try:
            height = parse_positive(self.height_edit.text())
        except ValueError:
            height = None  # start() reports the bad value
        if height is not None and "droplets.channel_height_um" in defaults:
            out["droplets.channel_height_um"] = height
        flow = self.flow_combo.currentData()
        if flow != defaults["droplets.flow_axis"]:
            out["droplets.flow_axis"] = flow
        if "inclusions.polarity" in defaults and self.polarity_combo.currentData() != defaults["inclusions.polarity"]:
            out["inclusions.polarity"] = self.polarity_combo.currentData()
        for key, value in self.plan_extra.items():
            step = key.split(".", 1)[0]
            if any(k.startswith(step + ".") for k in defaults) and key not in out:
                out[key] = value
        return out

    def reset_advanced(self) -> None:
        for key, (spin, scale) in self.spins.items():
            default = self.defaults[key]
            spin.setValue(spin.minimum() if default is None else default * scale)

    def _toggle_cells(self, _checked: bool = False) -> None:
        cells, fluo = self.cells_check.isChecked(), self.fluo_check.isChecked()
        multi = getattr(self, "n_channels", 1) > 1
        self.prep_form.setRowVisible(self.channel_combo, multi)
        self.options_form.setRowVisible(self.polarity_combo, cells)
        self.options_form.setRowVisible(self.cells_channel_combo, cells and multi)
        self.options_form.setRowVisible(self.fluo_channel_combo, fluo and multi)
        self.options_box.setVisible(cells or (fluo and multi))
        for key, (spin, _) in self.spins.items():
            visible = (cells or not key.startswith("inclusions.")) and (fluo or not key.startswith("positivity."))
            spin.setVisible(visible)
            self.spin_labels[key].setVisible(visible)

    def _toggle_advanced(self, on: bool) -> None:
        from qtpy.QtCore import Qt

        self.adv_box.setVisible(on)
        self.adv_toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)

    def _default_out_dir(self) -> Path:
        assert self.path is not None
        stem = self.path.name.split(".")[0] or "run"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = self.path.parent if os.access(self.path.parent, os.W_OK) else Path.home() / "Vexel"
        return base / f"{stem}_vexel" / stamp


__all__ = ["SettingsMixin"]
