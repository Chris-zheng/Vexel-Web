"""The fluorescence window's five steps (UI1, ``docs/plan_ui_unification.md``): what each folded
row says, which steps wait for which, and 上一步 / 跳过此步 / 下一步. The panel itself is the
shared ``vexel.ui.shell.steps.StepPanel``; the window builds it (``FluoWindow._build``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vexel.i18n import tr
from vexel.packs.fluo import analysis as an

FLUO_PAGES: tuple[str, ...] = ("prep", "analysis", "results", "report")  # ① 导入 has no page: it opens a file
FLUO_SKIPPABLE = frozenset({"prep", "results"})
FLUO_TIPS = {
    "import": "打开一张多通道荧光图像（OME-TIFF、TIFF、CZI、ND2、LIF）",
    "prep": "通道用途、相机位深、串扰校正，可跳过",
    "analysis": "选工作流程和分割模型，然后运行",
    "results": "每个细胞的结果；在图上修改轮廓，可跳过",
    "report": "导出结果表、HTML 报告或现在显示的图",
}


class FluoStepsMixin:
    """Mixed into ``FluoWindow``; uses its ``steps``, ``step_pages``, ``nav_bar`` and session state."""

    img: Any
    result: Any
    workflow: Any
    path: Any
    _stale: bool
    _reported: bool  # the session's (FluoSession.reported)
    _skipped: set[str]  # the session's (FluoSession.skipped)

    def _build_steps(self) -> tuple[Any, dict[str, Any]]:
        """The side panel: the shared step panel with a page per step (② … ⑤; ① 导入 opens a
        file) and 上一步 / 跳过此步 / 下一步 under it, at the width every module uses. Returns the
        panel and each page's layout for the window to fill."""
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QFrame, QScrollArea, QStackedWidget, QVBoxLayout, QWidget

        from vexel.i18n import language
        from vexel.ui.shell.steps import NavBar, StepPanel

        side = QWidget()
        side.setFixedWidth(390 if language() == "zh" else 450)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(0)
        self.steps = StepPanel(FLUO_TIPS)
        self.steps.step_clicked.connect(self._step_row_clicked)
        self.step_pages = QStackedWidget()
        pages: dict[str, Any] = {}
        for key in FLUO_PAGES:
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
        self.steps.set_footer(self.task_bar)  # the progress, under the open step
        sv.addWidget(self.steps, 1)
        self.nav_bar = NavBar()
        self.prev_btn, self.skip_btn, self.next_btn = self.nav_bar.prev_btn, self.nav_bar.skip_btn, self.nav_bar.next_btn
        self.prev_btn.clicked.connect(lambda: self.go_step(-1))
        self.next_btn.clicked.connect(lambda: self.go_step(1))
        self.skip_btn.clicked.connect(lambda: self.skip_step())
        sv.addWidget(self.nav_bar)
        return side, pages

    def _update_step_summaries(self) -> None:
        """One line per folded step: the file, the bit depth, the workflow and method, the counts."""
        if not hasattr(self, "steps"):
            return
        img = self.img
        if img is None:
            for key in ("import", "prep", "analysis", "results", "report"):
                self.steps.set_summary(key, "")
            self._update_steps()
            return
        parts = [f"{Path(self.path).name if self.path else ''} · {img.shape[1]} × {img.shape[0]}", tr(f"{img.n_channels} 通道")]
        if img.stack is not None:
            parts.append(tr(f"{img.z_planes} 层"))
        self.steps.set_summary("import", " · ".join(parts))
        prep: list[str] = []
        if not self.bit_hint.isHidden():
            prep.append(tr("⚠ 位深待选"))
        elif not self.bit_row.isHidden() and self.bit_combo.currentData():
            prep.append(tr(f"{self.bit_combo.currentData()} 位"))
        m = self._mixing()
        if m.size and not np.allclose(m, np.eye(len(m))):
            prep.append(tr("串扰已校正"))
        self.steps.set_summary("prep", " · ".join(prep))
        res = self.result
        wf = tr(an.WORKFLOWS[self.workflow].name) if self.workflow else ""
        if wf and res is not None:
            wf += " · " + self._method_name(res.segmentation.used)
        self.steps.set_summary("analysis", wf)
        text = ""
        if res is not None:
            sm = res.summary
            n, cut = int(sm.get("cells") or 0), int(sm.get("at_border") or 0)
            text = tr(f"{n} 个细胞 · {n - cut} 个完整 · {cut} 个被边缘截断") if cut else tr(f"{n} 个细胞")
            via = sm.get("viability")
            if via and via["viability"] == via["viability"]:
                text += " · " + tr(f"存活率 {via['viability']:.0%}")
            if self._stale:
                text += " · " + tr("设置已改，需重新运行")
        self.steps.set_summary("results", text)
        self.steps.set_summary("report", tr("已导出") if self._reported else "")
        self._update_steps()

    # -- the steps (the same rules as every module) ----------------------------------------------

    def _step_status(self) -> dict[str, str]:
        has, res = self.img is not None, self.result is not None
        prep_ok = has and self.bit_hint.isHidden()
        return {
            "import": "done" if has else "idle",
            "prep": "done" if prep_ok else ("skipped" if "prep" in self._skipped else "idle"),
            "analysis": "done" if res else "idle",
            "results": "done" if res else ("skipped" if "results" in self._skipped else "idle"),
            "report": "done" if self._reported else "idle",
        }

    def open_step(self, key: str) -> None:
        """Show a step's page under its row (``prep``, ``analysis``, ``results`` or ``report``)."""
        if key not in FLUO_PAGES:
            return
        self._skipped.discard(key)
        self.step_pages.setCurrentIndex(FLUO_PAGES.index(key))
        self._update_steps(key)

    def _update_steps(self, active: str | None = None) -> None:
        if not hasattr(self, "step_pages"):
            return
        active = active or FLUO_PAGES[self.step_pages.currentIndex()]
        self.steps.show_state(self._step_status(), active, has_image=self.img is not None)
        self.step_pages.setVisible(self.img is not None)  # no image: no step page under ① 导入
        self._update_step_locks()

    def _step_row_clicked(self, key: str) -> None:
        if key == "import":
            if not self._refuse_while_busy():
                self._open_dialog()
            return
        if not self.steps.is_locked(key):
            self.open_step(key)

    def busy(self) -> str:
        """What runs that the other steps wait for ("" when nothing)."""
        return tr("分析") if "analyze" in self.task_bar.running() else ""

    def _refuse_while_busy(self) -> bool:
        b = self.busy()
        if b:
            self.statusBar().showMessage(tr(f"{b}还在进行：完成或取消后再继续"))
        return bool(b)

    def _pending_here(self) -> str | None:
        """What 下一步 does first: "choose" (no workflow) or "run" (chosen, not run or settings changed)."""
        if self.steps.current() == "analysis" and self.img is not None:
            if self.workflow is None:
                return "choose"
            if self.result is None or self._stale:
                return "run"
        return None

    def _next_blocked(self) -> str:
        if self.busy():
            return tr(f"{self.busy()}还在进行：完成或取消后再继续")
        if self._pending_here() == "choose":
            return tr("先选择一个工作流程")
        order = FLUO_PAGES
        cur = self.steps.current()
        if cur in order and order.index(cur) + 1 < len(order):
            nxt = order[order.index(cur) + 1]
            if self.steps.is_locked(nxt) and self._pending_here() != "run":
                return self.steps.button(nxt).toolTip()
        return ""

    def go_step(self, delta: int) -> None:
        """上一步 (-1) or 下一步 (+1). On ③ 分析 with a workflow chosen and not yet run, 下一步 runs
        it (the results open when it is done)."""
        cur = self.steps.current()
        if cur not in FLUO_PAGES or self._refuse_while_busy():
            return
        if delta > 0:
            why = self._next_blocked()
            if why:
                self.statusBar().showMessage(why)
                return
            if self._pending_here() == "run":
                self.run()
                return
        i = FLUO_PAGES.index(cur) + delta
        if 0 <= i < len(FLUO_PAGES) and not self.steps.is_locked(FLUO_PAGES[i]):
            self.open_step(FLUO_PAGES[i])

    def skip_step(self) -> str | None:
        """Skip ② 预处理 or ④ 结果 and go on."""
        cur = self.steps.current()
        if self.img is None or cur not in FLUO_SKIPPABLE or self._refuse_while_busy():
            return None
        nxt = FLUO_PAGES[FLUO_PAGES.index(cur) + 1]
        if self.steps.is_locked(nxt):
            self.statusBar().showMessage(self.steps.button(nxt).toolTip())
            return None
        self.open_step(nxt)
        self._skipped.add(cur)  # after open_step, which clears the mark of the step it opens
        self._update_steps()
        return nxt

    def _update_step_locks(self) -> None:
        """Steps that wait for another: ② … ⑤ for an image, ④ 结果 and ⑤ 报告 for a run; every
        other step while one runs. Then 上一步 / 跳过此步 / 下一步."""
        if not hasattr(self, "steps"):
            return
        wait = tr("分析还在进行：完成或停止后再切换") if self.busy() else ""
        no_image = tr("先打开一张图像") if self.img is None else ""
        no_run = tr("先在 ③ 分析 里运行一次") if self.result is None else ""
        self.steps.set_locked("import", wait)
        self.steps.set_locked("prep", wait or no_image)
        self.steps.set_locked("analysis", wait or no_image)
        self.steps.set_locked("results", wait or no_image or no_run)
        self.steps.set_locked("report", wait or no_image or no_run)
        if not hasattr(self, "nav_bar"):
            return
        cur = self.steps.current()
        i = FLUO_PAGES.index(cur) if cur in FLUO_PAGES else -1
        busy = bool(wait)
        why = self._next_blocked()
        self.nav_bar.setVisible(self.img is not None)
        self.prev_btn.setEnabled(i > 0 and not busy)
        self.prev_btn.setToolTip(wait)
        self.next_btn.setEnabled(0 <= i < len(FLUO_PAGES) - 1 and not why)
        self.next_btn.setToolTip(why)
        self.next_btn.setText(tr("运行 ›") if self._pending_here() == "run" else tr("下一步 ›"))
        self.skip_btn.setVisible(cur in FLUO_SKIPPABLE)
        nxt_locked = cur in FLUO_SKIPPABLE and self.steps.is_locked(FLUO_PAGES[i + 1])
        self.skip_btn.setEnabled(not busy and not nxt_locked)
        self.skip_btn.setToolTip(wait or (self.steps.button(FLUO_PAGES[i + 1]).toolTip() if nxt_locked else tr("跳过当前步骤直接进入下一步，不强制确认（Alt+S）")))


__all__ = ["FLUO_PAGES", "FLUO_SKIPPABLE", "FLUO_TIPS", "FluoStepsMixin"]
