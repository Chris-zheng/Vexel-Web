"""Five-step non-blocking workflow model and stepper widget for the SEM window.

Workflow order:
    1. Import (导入)
    2. Preprocess (预处理: calibration, databar crop, smoothing, denoising, flattening, fusion)
    3. Measure (测量)
    4. Segment (分割)
    5. Report (报告)

Steps 2–5 are all optional and can be skipped or jumped to in any order without blocking.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from vexel.i18n import tr


class WorkflowStep(IntEnum):
    IMPORT = 0
    PREPROCESS = 1
    MEASURE = 2
    SEGMENT = 3
    REPORT = 4


WORKFLOW_ORDER: tuple[WorkflowStep, ...] = (
    WorkflowStep.IMPORT,
    WorkflowStep.PREPROCESS,
    WorkflowStep.MEASURE,
    WorkflowStep.SEGMENT,
    WorkflowStep.REPORT,
)

SKIPPABLE_STEPS: frozenset[WorkflowStep] = frozenset(
    {
        WorkflowStep.PREPROCESS,
        WorkflowStep.MEASURE,
        WorkflowStep.SEGMENT,
        WorkflowStep.REPORT,
    }
)

WORKFLOW_LABELS: dict[WorkflowStep, str] = {
    WorkflowStep.IMPORT: "① 导入",
    WorkflowStep.PREPROCESS: "② 预处理",
    WorkflowStep.MEASURE: "③ 测量",
    WorkflowStep.SEGMENT: "④ 分割",
    WorkflowStep.REPORT: "⑤ 报告",
}

WORKFLOW_TIPS: dict[WorkflowStep, str] = {
    WorkflowStep.IMPORT: "打开或切换 SEM 图像（1）",
    WorkflowStep.PREPROCESS: "标定、信息栏裁切、去条纹、平滑降噪、均一化，可跳过（2）",
    WorkflowStep.MEASURE: "手动长度、面积、角度、剖面测量，可跳过（3）",
    WorkflowStep.SEGMENT: "自动分割与统计（智能规划、模型或规则预设），可跳过（4）",
    WorkflowStep.REPORT: "按实际完成的步骤动态生成并导出报告，可跳过（5）",
}

# Tab indices matching sem_window.py (kept decoupled from circular imports)
TAB_CALIBRATION, TAB_DATABAR, TAB_PROCESSING, TAB_MEASURE, TAB_AUTO, TAB_REPORT, TAB_3D = range(7)

PREP_SUBTABS: tuple[tuple[int, str, str], ...] = (
    (TAB_CALIBRATION, "标定", "像素尺寸与比例尺标定（可跳过以像素为单位）"),
    (TAB_DATABAR, "信息栏", "裁切底部仪器信息栏（可跳过保留全图）"),
    (TAB_PROCESSING, "图像增强", "去条纹、去背景/均一化、平滑降噪、多尺度特征融合增强"),
)


def tab_to_workflow(tab_index: int) -> WorkflowStep:
    """Map an internal stacked-tab index to its unified 5-step workflow stage."""
    if tab_index in (TAB_CALIBRATION, TAB_DATABAR, TAB_PROCESSING):
        return WorkflowStep.PREPROCESS
    if tab_index == TAB_MEASURE:
        return WorkflowStep.MEASURE
    if tab_index in (TAB_AUTO, TAB_3D):
        return WorkflowStep.SEGMENT
    if tab_index == TAB_REPORT:
        return WorkflowStep.REPORT
    return WorkflowStep.PREPROCESS


class WorkflowState:
    """Tracks done / auto-ready / skipped state for the 5-step skippable workflow."""

    def __init__(self) -> None:
        self.skipped: set[WorkflowStep] = set()
        self.done: dict[WorkflowStep, bool] = {s: False for s in WORKFLOW_ORDER}
        self.auto_ready: dict[WorkflowStep, bool] = {s: False for s in WORKFLOW_ORDER}

    def reset(self) -> None:
        self.skipped.clear()
        for s in WORKFLOW_ORDER:
            self.done[s] = False
            self.auto_ready[s] = False

    def mark_skipped(self, step: WorkflowStep) -> bool:
        if step not in SKIPPABLE_STEPS:
            return False
        self.skipped.add(step)
        return True

    def clear_skipped(self, step: WorkflowStep) -> None:
        self.skipped.discard(step)

    def is_skipped(self, step: WorkflowStep) -> bool:
        return step in self.skipped

    def status_of(self, step: WorkflowStep) -> str:
        """Return 'done' | 'skipped' | 'auto' | 'idle'."""
        if self.done.get(step, False):
            return "done"
        if step in self.skipped:
            return "skipped"
        if self.auto_ready.get(step, False):
            return "auto"
        return "idle"

    @staticmethod
    def next_step(step: WorkflowStep) -> WorkflowStep | None:
        idx = WORKFLOW_ORDER.index(step)
        return WORKFLOW_ORDER[idx + 1] if idx + 1 < len(WORKFLOW_ORDER) else None

    @staticmethod
    def prev_step(step: WorkflowStep) -> WorkflowStep | None:
        idx = WORKFLOW_ORDER.index(step)
        return WORKFLOW_ORDER[idx - 1] if idx > 0 else None


class WorkflowBar(QFrame):
    """The SEM side panel as an accordion (U4): one row per step, only the current step open.

        ① 导入 ✓        a.tif · 800 × 600 像素
        ② 预处理 ✓      4.96 nm/像素 · 信息栏已确认
        ③ 测量          ← the current step: its page (``set_body``) opens under its row
          [page]
        ④ 分割          检测到 22 个 · 21 个完整 · 1 个被边缘截断
        ⑤ 报告

    A folded row shows one line of what the step did (``set_summary``). While ② 预处理 is open,
    a second line under its row switches between 标定 · 信息栏 · 图像增强.
    """

    step_clicked = Signal(int)  # WorkflowStep value
    substep_clicked = Signal(int)  # internal TAB_* index

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("workflowBar")
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(0)

        self.buttons: dict[WorkflowStep, QPushButton] = {}
        self.rows: dict[WorkflowStep, QFrame] = {}
        self.summaries: dict[WorkflowStep, QLabel] = {}
        self._extras: dict[WorkflowStep, QHBoxLayout] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._body: Any = None
        self._footer: Any = None  # what is being computed (TaskBar): under the current step's page
        self._active = WorkflowStep.IMPORT

        # Step ① Import is a link (opening is the toolbar's 打开…; the link opens another image)
        self.import_link = QLabel()
        self.import_link.setObjectName("importStep")
        self.import_link.setTextFormat(Qt.TextFormat.RichText)
        self.import_link.setOpenExternalLinks(False)
        self.import_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_link.setToolTip(tr(WORKFLOW_TIPS[WorkflowStep.IMPORT]))
        self.import_link.linkActivated.connect(lambda _href: self.step_clicked.emit(int(WorkflowStep.IMPORT)))

        self.prep_subbar = QFrame()
        self.prep_subbar.setObjectName("prepSubbar")
        sub = QHBoxLayout(self.prep_subbar)
        sub.setContentsMargins(22, 0, 8, 4)
        sub.setSpacing(4)
        self.prep_links = QLabel()
        self.prep_links.setObjectName("prepLinks")
        self.prep_links.setTextFormat(Qt.TextFormat.RichText)
        self.prep_links.setOpenExternalLinks(False)
        self.prep_links.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prep_links.setToolTip(tr("点击切换预处理子项：标定、信息栏裁切、图像增强"))
        self.prep_links.linkActivated.connect(lambda href: self.substep_clicked.emit(int(href)))
        sub.addWidget(self.prep_links)
        sub.addStretch(1)

        for step in WORKFLOW_ORDER:
            row = QFrame()
            row.setObjectName("stepRow")
            rv = QVBoxLayout(row)
            rv.setContentsMargins(0, 0, 0, 0)
            rv.setSpacing(0)
            head = QHBoxLayout()
            head.setContentsMargins(8, 2, 8, 2)
            head.setSpacing(6)
            if step == WorkflowStep.IMPORT:
                head.addWidget(self.import_link)
            else:
                btn = QPushButton(tr(WORKFLOW_LABELS[step]))
                btn.setObjectName("step")
                btn.setCheckable(True)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setToolTip(tr(WORKFLOW_TIPS[step]))
                btn.setProperty("done", False)
                btn.setProperty("skipped", False)
                btn.clicked.connect(lambda _c=False, s=int(step): self.step_clicked.emit(s))
                self._group.addButton(btn)
                self.buttons[step] = btn
                head.addWidget(btn)
            extra = QHBoxLayout()
            extra.setSpacing(4)
            head.addLayout(extra)
            self._extras[step] = extra
            summary = QLabel("")
            summary.setObjectName("stepSummary")
            summary.setMinimumWidth(1)  # long summaries are cut, the panel keeps its width
            summary.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            head.addWidget(summary, 1)
            self.summaries[step] = summary
            rv.addLayout(head)
            if step == WorkflowStep.PREPROCESS:
                rv.addWidget(self.prep_subbar)
            self.rows[step] = row
            self._lay.addWidget(row)
        self._lay.addStretch(0)

    def header_extra(self, step: WorkflowStep) -> QHBoxLayout:
        """A place for small buttons in ``step``'s row, after its name (e.g. 三维 under 分割)."""
        return self._extras[step]

    def set_body(self, widget: Any) -> None:
        """The pages of the steps (a stack): shown under the current step's row."""
        self._body = widget
        self._place_body()

    def set_footer(self, widget: Any) -> None:
        """A strip kept right under the current step's page (the progress of what is running)."""
        self._footer = widget
        self._place_body()

    def _place_body(self) -> None:
        if self._body is None:
            return
        self._lay.removeWidget(self._body)
        if self._footer is not None:
            self._lay.removeWidget(self._footer)
        at = self._lay.indexOf(self.rows[self._active]) + 1
        self._lay.insertWidget(at, self._body, 1)
        if self._footer is not None:
            self._lay.insertWidget(at + 1, self._footer)

    def set_summary(self, step: WorkflowStep, text: str) -> None:
        """One line of what ``step`` did, shown while its row is folded (full text on hover)."""
        lab = self.summaries[step]
        lab.setToolTip(text)
        lab.setProperty("full", text)
        self._elide(step)

    def _elide(self, step: WorkflowStep) -> None:
        lab = self.summaries[step]
        text = lab.property("full") or ""
        head = self.import_link if step == WorkflowStep.IMPORT else self.buttons[step]
        used = head.sizeHint().width() + 16 + 12  # margins and spacing of the row
        extra = self._extras[step]
        for i in range(extra.count()):
            w = extra.itemAt(i).widget()
            if w is not None and not w.isHidden():
                used += w.sizeHint().width() + extra.spacing()
        room = max(40, self.width() - used)
        lab.setText(lab.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, room))
        lab.setVisible(bool(text) and step != self._active)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        for step in WORKFLOW_ORDER:
            self._elide(step)

    def sync(
        self,
        state: WorkflowState,
        active_tab: int,
        sub_done: dict[int, bool],
        *,
        has_image: bool,
    ) -> None:
        """Refresh marks, the open step and the preprocess sub-line."""
        from vexel.ui.theme import colors

        c = colors()
        active_step = tab_to_workflow(active_tab) if has_image else WorkflowStep.IMPORT
        badges = {"done": " ✓", "skipped": " ↷", "auto": " ●", "idle": ""}

        imp_status = state.status_of(WorkflowStep.IMPORT)
        imp_colour = c["good"] if imp_status == "done" else c["muted"]
        imp_text = tr(WORKFLOW_LABELS[WorkflowStep.IMPORT]) + badges[imp_status]
        self.import_link.setText(
            f'<a href="import" style="color:{imp_colour};text-decoration:none;font-weight:600;">{imp_text}</a>'
        )

        for step, btn in self.buttons.items():
            status = state.status_of(step)
            btn.setText(tr(WORKFLOW_LABELS[step]) + badges[status])
            changed = False
            for prop, val in (("done", status == "done"), ("skipped", status == "skipped")):
                if btn.property(prop) != val:
                    btn.setProperty(prop, val)
                    changed = True
            if changed:
                btn.style().unpolish(btn)
                btn.style().polish(btn)
            if step == active_step and not btn.isChecked():
                btn.setChecked(True)

        for step, row in self.rows.items():
            open_ = step == active_step and has_image
            if row.property("open") != open_:
                row.setProperty("open", open_)
                row.style().unpolish(row)
                row.style().polish(row)
        if active_step != self._active:
            self._active = active_step
            self._place_body()
        for step in WORKFLOW_ORDER:
            self._elide(step)

        show_sub = has_image and active_step == WorkflowStep.PREPROCESS
        self.prep_subbar.setVisible(show_sub)
        parts: list[str] = []
        for tab, label, _tip in PREP_SUBTABS:
            done = bool(sub_done.get(tab, False))
            text = tr(label) + (" ✓" if done else "")
            if tab == active_tab:
                parts.append(f'<a href="{tab}" style="color:{c["accent"]};text-decoration:underline;font-weight:700;">{text}</a>')
            else:
                colour = c["good"] if done else c["muted"]
                parts.append(f'<a href="{tab}" style="color:{colour};text-decoration:none;">{text}</a>')
        self.prep_links.setText(" &nbsp;·&nbsp; ".join(parts))


__all__ = [
    "PREP_SUBTABS",
    "SKIPPABLE_STEPS",
    "TAB_3D",
    "TAB_AUTO",
    "TAB_CALIBRATION",
    "TAB_DATABAR",
    "TAB_MEASURE",
    "TAB_PROCESSING",
    "TAB_REPORT",
    "WORKFLOW_LABELS",
    "WORKFLOW_ORDER",
    "WorkflowBar",
    "WorkflowState",
    "WorkflowStep",
    "tab_to_workflow",
]
