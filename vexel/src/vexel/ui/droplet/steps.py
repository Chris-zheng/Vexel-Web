"""The droplet window's five steps (UI4, ``docs/plan_ui_unification.md``): what each folded row
says, which steps wait for which, and 上一步 / 跳过此步 / 下一步 — the same rules as the SEM and
fluorescence windows. The panel itself is the shared ``vexel.ui.shell.steps.StepPanel``."""

from __future__ import annotations

from typing import Any

from vexel.i18n import tr

PAGES: tuple[str, ...] = ("prep", "analysis", "results", "report")  # ① 导入 has no page: it opens a file
SKIPPABLE = frozenset({"prep", "results"})
TIPS = {
    "import": "打开一段液滴录像（TIFF / OME-TIFF、AVI / MP4 / MOV）或图像序列文件夹",
    "prep": "标定（像素尺寸、帧间隔）、流动方向和液滴所在的通道，可跳过",
    "analysis": "选要测什么和液滴识别方法，预览前几百帧，然后运行全部帧",
    "results": "汇总、分布图和可疑液滴；复核与纠错，可跳过",
    "report": "预览或导出 HTML 报告、表格和标注图",
}


class DropletStepsMixin:
    """Mixed into ``DropletWindow``; uses its ``steps``, ``step_pages``, ``nav_bar``."""

    path: Any
    _has_results: bool
    _preview: bool
    _reported: bool
    _skipped: set[str]
    _workflow_chosen: bool

    def _build_steps(self) -> tuple[Any, dict[str, Any]]:
        """The side panel: the shared step panel with a page per step and 上一步 / 跳过此步 / 下一步
        under it, at the width every module uses. Returns the panel and each page's layout."""
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QFrame, QScrollArea, QStackedWidget, QVBoxLayout, QWidget

        from vexel.i18n import language
        from vexel.ui.shell.steps import NavBar, StepPanel

        side = QWidget()
        side.setFixedWidth(390 if language() == "zh" else 450)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(0)
        self.steps = StepPanel(TIPS)
        self.steps.step_clicked.connect(self._step_row_clicked)
        self.step_pages = QStackedWidget()
        pages: dict[str, Any] = {}
        for key in PAGES:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            page = QFrame()
            page.setObjectName("sidebar")
            lay = QVBoxLayout(page)
            lay.setSpacing(6)
            scroll.setWidget(page)
            self.step_pages.addWidget(scroll)
            pages[key] = lay
        self.steps.set_body(self.step_pages)
        sv.addWidget(self.steps, 1)
        self.nav_bar = NavBar()
        self.prev_btn, self.skip_btn, self.next_btn = self.nav_bar.prev_btn, self.nav_bar.skip_btn, self.nav_bar.next_btn
        self.prev_btn.clicked.connect(lambda: self.go_step(-1))
        self.next_btn.clicked.connect(lambda: self.go_step(1))
        self.skip_btn.clicked.connect(lambda: self.skip_step())
        sv.addWidget(self.nav_bar)
        return side, pages

    def _update_step_summaries(self) -> None:
        """One line per folded step: the recording, the calibration, the analysis, the counts."""
        if not hasattr(self, "steps") or not hasattr(self, "result_line"):
            return
        if self.path is None:
            for key in ("import", "prep", "analysis", "results", "report"):
                self.steps.set_summary(key, "")
            self._update_steps()
            return
        self.steps.set_summary("import", f"{self.path.name} · {self.info_label.text()}")
        px, dt = self.pixel_edit.text().strip(), self.interval_edit.text().strip()
        prep = [f"{px} µm/" + tr("像素") if px else tr("像素尺寸未填"), f"{dt} ms" if dt else tr("帧间隔未填")]
        self.steps.set_summary("prep", " · ".join(prep))
        wf = ""
        if self._workflow_chosen:
            wf = self.workflow_tiles.tiles[self.workflow()].text() + " · " + self.seg_combo.currentText().split("（")[0].split(" (")[0]
        self.steps.set_summary("analysis", wf)
        res = self.result_line.text() if self._has_results else ""
        if res and self._preview:
            res = tr("预览") + " · " + res
        self.steps.set_summary("results", res)
        self.steps.set_summary("report", tr("已导出") if self._reported else "")
        self._update_steps()

    def _step_status(self) -> dict[str, str]:
        has, done = self.path is not None, self._has_results and not self._preview
        return {
            "import": "done" if has else "idle",
            "prep": "done" if has and self.pixel_edit.text().strip() else ("skipped" if "prep" in self._skipped else "idle"),
            "analysis": "done" if done else ("auto" if self._has_results else "idle"),
            "results": "done" if done else ("skipped" if "results" in self._skipped else "idle"),
            "report": "done" if self._reported else "idle",
        }

    def open_step(self, key: str) -> None:
        """Show a step's page under its row (``prep``, ``analysis``, ``results`` or ``report``)."""
        if key not in PAGES or not hasattr(self, "step_pages"):
            return
        self._skipped.discard(key)
        self.step_pages.setCurrentIndex(PAGES.index(key))
        self._update_steps(key)

    def _update_steps(self, active: str | None = None) -> None:
        if not hasattr(self, "nav_bar"):
            return
        active = active or PAGES[self.step_pages.currentIndex()]
        shown = self.path is not None or self._has_results  # saved results without their recording still show
        self.steps.show_state(self._step_status(), active, has_image=shown)
        self.step_pages.setVisible(shown)
        self._update_step_locks()

    def _step_row_clicked(self, key: str) -> None:
        if key == "import":
            if not self._refuse_while_busy():
                self.open_act.trigger()
            return
        if not self.steps.is_locked(key):
            self.open_step(key)

    def _refuse_while_busy(self) -> bool:
        b = self.busy()
        if b:
            self.statusBar().showMessage(tr(f"{b}还在进行：完成或取消后再继续"))
        return bool(b)

    def _pending_here(self) -> str | None:
        """What 下一步 does first on ③ 分析: "choose" (nothing chosen) or "run" (not run yet)."""
        if self.steps.current() == "analysis" and self.path is not None:
            if not self._workflow_chosen:
                return "choose"
            if not self._has_results or self._preview:
                return "run"
        return None

    def _next_blocked(self) -> str:
        if self.busy():
            return tr(f"{self.busy()}还在进行：完成或取消后再继续")
        if self._pending_here() == "choose":
            return tr("先选择要测什么（点一个图标）")
        cur = self.steps.current()
        if cur in PAGES and PAGES.index(cur) + 1 < len(PAGES):
            nxt = PAGES[PAGES.index(cur) + 1]
            if self.steps.is_locked(nxt) and self._pending_here() != "run":
                return self.steps.button(nxt).toolTip()
        return ""

    def go_step(self, delta: int) -> None:
        """上一步 (-1) or 下一步 (+1). On ③ 分析 with something chosen and not yet run over every
        frame, 下一步 runs it (④ 结果 opens when it is done)."""
        cur = self.steps.current()
        if cur not in PAGES or self._refuse_while_busy():
            return
        if delta > 0:
            why = self._next_blocked()
            if why:
                self.statusBar().showMessage(why)
                return
            if self._pending_here() == "run":
                self.start(preview=False)
                return
        i = PAGES.index(cur) + delta
        if 0 <= i < len(PAGES) and not self.steps.is_locked(PAGES[i]):
            self.open_step(PAGES[i])

    def skip_step(self) -> str | None:
        """Skip ② 预处理 or ④ 结果 and go on."""
        cur = self.steps.current()
        if self.path is None or cur not in SKIPPABLE or self._refuse_while_busy():
            return None
        nxt = PAGES[PAGES.index(cur) + 1]
        if self.steps.is_locked(nxt):
            self.statusBar().showMessage(self.steps.button(nxt).toolTip())
            return None
        self.open_step(nxt)
        self._skipped.add(cur)
        self._update_steps()
        return nxt

    def _update_step_locks(self) -> None:
        """② … ⑤ wait for a recording, ④ 结果 for a run (a preview counts), ⑤ 报告 for a saved run;
        every other step while something runs. Then 上一步 / 跳过此步 / 下一步."""
        busy = self.busy()
        wait = tr(f"{busy}还在进行：完成或取消后再切换") if busy else ""
        no_data = tr("先打开一个录像或图像序列") if self.path is None and not self._has_results else ""
        no_run = tr("先在 ③ 分析 里预览或运行一次") if not self._has_results else ""
        no_saved = tr("预览的结果不保存：先在 ③ 分析 里运行全部帧") if self._has_results and self._preview else ""
        self.steps.set_locked("import", wait)
        self.steps.set_locked("prep", wait or no_data)
        self.steps.set_locked("analysis", wait or no_data)
        self.steps.set_locked("results", wait or no_data or no_run)
        self.steps.set_locked("report", wait or no_data or no_run or no_saved)
        cur = self.steps.current()
        i = PAGES.index(cur) if cur in PAGES else -1
        why = self._next_blocked()
        self.nav_bar.setVisible(self.path is not None or self._has_results)
        self.prev_btn.setEnabled(i > 0 and not busy)
        self.prev_btn.setToolTip(wait)
        self.next_btn.setEnabled(0 <= i < len(PAGES) - 1 and not why)
        self.next_btn.setToolTip(why)
        self.next_btn.setText(tr("运行 ›") if self._pending_here() == "run" else tr("下一步 ›"))
        self.skip_btn.setVisible(cur in SKIPPABLE)
        nxt_locked = cur in SKIPPABLE and self.steps.is_locked(PAGES[i + 1])
        self.skip_btn.setEnabled(not busy and not nxt_locked)
        self.skip_btn.setToolTip(wait or (self.steps.button(PAGES[i + 1]).toolTip() if nxt_locked else tr("跳过当前步骤直接进入下一步，不强制确认（Alt+S）")))


__all__ = ["PAGES", "SKIPPABLE", "TIPS", "DropletStepsMixin"]
