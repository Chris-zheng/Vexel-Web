"""The droplet window's runs: 预览 (the first frames, kept in a temporary folder) and 运行 (every
frame, saved beside the data) in a worker thread, cancelling, 用文字描述 (the planner drafts the
settings, tries them on the first few hundred frames and asks before filling them in), and the
windows opened from here (复核与纠错, 批量分析, 在线监控)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from qtpy.QtCore import QThread

from vexel.ui.shared import threads
from vexel.i18n import tr
from vexel.ui.droplet.common import PREVIEW_FRAMES, parse_positive
from vexel.ui.worker import RunWorker


class RunMixin:
    """Mixed into ``DropletWindow``."""

    _thread: QThread | None
    _worker: RunWorker | None

    def is_running(self) -> bool:
        return self._thread is not None

    def busy(self) -> str:
        """What runs that the other steps wait for ("" when nothing)."""
        if self.is_running():
            return tr("预览") if self._preview else tr("分析")
        return tr("规划") if self.planning() else ""

    def start(self, preview: bool = False) -> bool:
        if self.path is None or self.is_running():
            return False
        try:
            pixel = parse_positive(self.pixel_edit.text())
            interval = parse_positive(self.interval_edit.text())
            parse_positive(self.height_edit.text())
        except ValueError:
            self.warn(tr("标定有误"), tr("像素尺寸、帧间隔和流道高度必须是正数，或留空。"))
            return False
        if self.seg_combo.currentData() == "brush" and self.brush is None:
            self.warn(tr("还没有训练"), tr("选择了“画笔训练”，请先在“标注与训练”里用画笔标出液滴和背景，再点“用于分析”。"))
            return False
        recipe = self.build_recipe()
        try:
            recipe.resolve()
        except Exception as e:
            self.warn(tr("设置有误"), str(e))
            return False
        if preview:
            out_dir = Path(tempfile.mkdtemp(prefix="vexel-preview-"))
            self._preview_dirs.append(out_dir)
        else:
            out_dir = self._default_out_dir()
        self._preview = preview
        self._workflow_chosen = True
        self._sync_tiles()
        first, count = self.frame_range() or (0, None)  # 帧范围 (③ 分析)
        if preview:
            count = min(PREVIEW_FRAMES, count) if count else PREVIEW_FRAMES
        self._worker = RunWorker(recipe, self.path, pixel, interval / 1000.0 if interval else None, out_dir,
                                 max_frames=count, first_frame=first, hash_input=not preview)  # fmt: skip
        self._thread = QThread()  # released in _stop_thread
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._set_running(True)
        self.run_status("running", tr("预览中…") if preview else tr("运行中…"))
        self.status.setText(tr("准备中…"))
        threads.start(self._thread, self._worker)
        return True

    def cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.status.setText(tr("正在取消…"))
            self.cancel_btn.setEnabled(False)

    def _stop_thread(self) -> None:
        # Called from the worker's own signals: neither object may be destroyed while that
        # signal is still being delivered, so both are handed to Qt (parented to the window,
        # which also ends Python's ownership) and deleted by the event loop afterwards. The
        # worker moved itself back to this thread when it finished.
        thread, worker = self._thread, self._worker
        self._thread = None
        self._worker = None
        if thread is not None:
            thread.quit()
            thread.wait()
        for obj in (worker, thread):
            if obj is not None and obj.thread() is self.thread():
                obj.setParent(self)
                obj.deleteLater()
        self._set_running(False)

    def _on_progress(self, percent: int, message: str) -> None:
        import re

        self.progress.setValue(percent)
        m = re.fullmatch(r"(.+)（(\d+)/(\d+)）", message)  # a step: "识别液滴（2/6）"
        self.status.setText(f"{tr(m.group(1))} ({m.group(2)}/{m.group(3)})" if m else tr(message))

    def _on_finished(self, out_dir: str) -> None:
        self._stop_thread()
        done = tr("预览完成") if self._preview else tr("分析完成，结果已保存")
        self.statusBar().showMessage(done)  # the status bar follows the work, as in every module
        self.status.setText("")
        self._audit("run_recipe", after={"recipe": self.recipe_name(), "preview": self._preview, "out_dir": str(out_dir)})
        self.load_results(Path(out_dir), preview=self._preview)
        n = _droplet_count(Path(out_dir))
        self.run_status("ok", done + (" · " + tr(f"{n} 个液滴") if n is not None else ""))

    def _on_failed(self, message: str, out_dir: str) -> None:
        self._stop_thread()
        self.status.setText("")
        self.statusBar().showMessage(tr("分析未完成"))
        self.run_status("failed", tr("失败：") + f"{tr(message).splitlines()[0][:160]}", tr(message))
        if out_dir:
            self.load_results(Path(out_dir), preview=self._preview)
        self.warn(tr("分析未完成"), tr(message))

    def _on_cancelled(self) -> None:
        self._stop_thread()
        self.status.setText("")
        self.statusBar().showMessage(tr("已取消"))
        self.run_status("stopped", tr("已取消"))

    def _set_running(self, running: bool) -> None:
        for w in (
            self.pixel_edit, self.interval_edit, self.height_edit, self.flow_combo, self.channel_combo, self.workflow_tiles,
            self.cells_channel_combo, self.polarity_combo, self.fluo_channel_combo, self.adv_box, self.seg_combo, self.brush_btn,
            self.describe_box, self.open_act,
        ):  # fmt: skip
            w.setEnabled(not running)
        self.preview_btn.setVisible(not running)
        self.run_btn.setVisible(not running)
        self.cancel_btn.setVisible(running)
        self.cancel_btn.setEnabled(running)
        self.progress.setVisible(running)
        self.progress.setValue(0)
        self._update_steps()

    # -- 用文字描述: the planner ---------------------------------------------------------------------

    def auto_plan(self) -> bool:
        from vexel.ui.plan import PlanWorker

        if self.path is None or self.is_running() or self.planning():
            return False
        try:
            pixel = parse_positive(self.pixel_edit.text())
            interval = parse_positive(self.interval_edit.text())
        except ValueError:
            self.warn(tr("标定有误"), tr("像素尺寸和帧间隔必须是正数，或留空。"))
            return False
        self._plan_worker = PlanWorker(self.path, self.goal_edit.text(), {"pixel": pixel, "interval": interval / 1000.0 if interval else None})
        self._plan_thread = QThread()
        self._plan_worker.moveToThread(self._plan_thread)
        self._plan_thread.started.connect(self._plan_worker.run)
        self._plan_worker.finished.connect(self._on_plan)
        self._plan_worker.failed.connect(self._on_plan_failed)
        self.plan_btn.setEnabled(False)
        self.status.setText(tr("正在规划：看数据、起草设置、试运行…"))
        self.describe_box.say(tr("正在规划：看数据、起草设置、试运行…"))
        threads.start(self._plan_thread, self._plan_worker)
        self._update_steps()
        return True

    def planning(self) -> bool:
        return getattr(self, "_plan_thread", None) is not None

    def _release_plan(self) -> None:
        thread, worker = self._plan_thread, self._plan_worker
        self._plan_thread = self._plan_worker = None
        thread.quit()
        thread.wait()
        for obj in (worker, thread):
            if obj.thread() is self.thread():
                obj.setParent(self)
                obj.deleteLater()
        self.plan_btn.setEnabled(True)
        self._update_steps()

    def _on_plan(self, plan: Any) -> None:
        from vexel.ui.plan import PlanDialog

        self._release_plan()
        self.last_plan = plan
        self.status.setText("")
        self._planned(plan)  # the suggestions for this sentence, from the planner's look at the data (droplet/suggest)
        dialog = PlanDialog(plan, self)
        self.plan_dialog = dialog
        if self.confirm_plan(dialog):
            self.apply_plan(plan)
            self._suggestion_followed(self.workflow(), via="words")
        else:
            self.describe_box.say(tr("没有采用规划"))

    def confirm_plan(self, dialog: Any) -> bool:
        return dialog.exec() == dialog.DialogCode.Accepted

    def _on_plan_failed(self, message: str) -> None:
        self._release_plan()
        self.status.setText(tr("规划未完成。"))
        self.describe_box.say(tr("规划未完成。"), tr(message))
        self.warn(tr("规划未完成"), tr(message))

    def apply_plan(self, plan: Any, text: str | None = None) -> None:
        """Put a plan's choices into the window's settings (``text``: what to say instead of
        "已采用自动规划")."""
        old = self.workflow() if self._workflow_chosen else None
        self.cells_check.setChecked("encapsulation" in plan.base)
        self.fluo_check.setChecked("fluorescence" in plan.base)
        self._reset_results_if_changed(old)  # a plan with another workflow: the old results come off the frames
        self._workflow_chosen = True
        o = dict(plan.overrides)
        for key, combo in (("input.channel", self.channel_combo), ("input.channels.cells", self.cells_channel_combo),
                           ("input.channels.fluo", self.fluo_channel_combo)):  # fmt: skip
            if key in o:
                i = combo.findData(o.pop(key))
                if i >= 0:
                    combo.setCurrentIndex(i)
        if "droplets.flow_axis" in o:
            self.flow_combo.setCurrentIndex(self.flow_combo.findData(o.pop("droplets.flow_axis")))
        if "inclusions.polarity" in o:
            self.polarity_combo.setCurrentIndex(self.polarity_combo.findData(o.pop("inclusions.polarity")))
        if "droplets.channel_height_um" in o:
            self.height_edit.setText(f"{o.pop('droplets.channel_height_um'):g}")
        for key in list(o):
            if key in self.spins:
                spin, scale = self.spins[key]
                spin.setValue(float(o.pop(key)) * scale)
        self.plan_extra = o
        self._sync_tiles()
        text = text or tr(f"已采用自动规划（{plan.base}）。可以直接“运行”，或先预览。")
        self.status.setText(text)
        self.describe_box.say(text, "\n".join(tr(r) for r in getattr(plan, "reasons", []) or []))

    # -- windows opened from here ----------------------------------------------------------------

    def open_review(self) -> None:
        """复核与纠错 for the saved run, in the image area (图像 | 图表 | 复核)."""
        from qtpy.QtCore import Qt

        from vexel.ui.review import ReviewWindow

        if self.run_dir is None:
            return
        try:
            rw = ReviewWindow(self.run_dir)
        except Exception as e:  # noqa: BLE001 - e.g. the input file was moved
            self.warn(tr("无法复核"), f"{type(e).__name__}: {e}")
            return
        from qtpy.QtWidgets import QFrame, QScrollArea

        old, old_page = getattr(self, "review_window", None), getattr(self, "review_page", None)
        if old is not None:
            old.close()  # stops its rerun and training threads
            self.stack.removeWidget(old_page)
            old_page.deleteLater()
        rw.setWindowFlags(Qt.WindowType.Widget)  # a page of the image area, not a window of its own
        rw.model_trained.connect(self._on_model_trained)
        page = QScrollArea()  # its tool row and columns are wider than the image area may be: scroll, do not widen the window
        page.setWidgetResizable(True)
        page.setFrameShape(QFrame.Shape.NoFrame)
        page.setWidget(rw)
        self.review_window, self.review_page = rw, page
        self.stack.addWidget(page)
        self.show_page("review")

    def _on_model_trained(self, ref: str) -> None:
        """A model trained in 复核: offered among the segmentation methods (not switched in)."""
        self._fill_models()
        self.status.setText(tr(f"新模型 {ref} 已加入分割方法：选它重新分析，与原来的结果比较。"))

    def open_batch(self) -> bool:
        from vexel.ui.batch import BatchWindow

        if getattr(self, "batch_window", None) is not None and self.batch_window.is_running():
            self.batch_window.show()
            self.batch_window.raise_()
            return True
        try:
            pixel = parse_positive(self.pixel_edit.text())
            interval = parse_positive(self.interval_edit.text())
            recipe = self.build_recipe()
            recipe.resolve()
        except Exception as e:  # noqa: BLE001
            self.warn(tr("设置有误"), str(e))
            return False
        changed = self.overrides()
        label = tr(f"配方 {recipe.name}") + (tr(f"，改动的设置 {len(changed)} 项") if changed else tr("，默认设置")) + tr("（来自主窗口当前的选择）")
        self.batch_window = BatchWindow(recipe, label, pixel, interval / 1000.0 if interval else None)
        self.batch_window.show()
        return True

    def open_live(self) -> None:
        from vexel.ui.live import LiveWindow

        if getattr(self, "live_window", None) is None:
            self.live_window = LiveWindow()
        self.live_window.show()
        self.live_window.raise_()


__all__ = ["RunMixin"]


def _droplet_count(run_dir: Path) -> int | None:
    """How many droplets a finished run found (its summary.json), for the line under 运行."""
    import json

    from vexel.report.notes import pick_summaries

    try:
        n = (pick_summaries(json.loads((run_dir / "summary.json").read_text(encoding="utf-8")))["droplets"] or {}).get("n_droplets")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return int(n) if isinstance(n, (int, float)) else None
