"""The SEM window's five steps on the shared step panel (``ui/shell/steps.py``).

Workflow order (the same names in every module, 12-21):
    1. Import (导入)
    2. Preprocess (预处理: calibration, databar crop, image enhancement)
    3. Analyse (分析: workflows, models, regions, 标注与训练; 三维)
    4. Results (结果: the segmentation results, their corrections, manual measurements)
    5. Report (报告)

Steps 2–5 can be skipped or jumped to in any order without blocking. ``SEGMENT`` and ``MEASURE``
are the former names of 分析 and 结果 (kept for scripts).
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any

from vexel.ui.shell.steps import STEP_LABELS, StepPanel


class WorkflowStep(IntEnum):
    IMPORT = 0
    PREPROCESS = 1
    ANALYZE = 2
    RESULTS = 3
    REPORT = 4
    SEGMENT = 2  # former name of 分析
    MEASURE = 3  # former name of 结果 (manual measurements are listed there)


WORKFLOW_ORDER: tuple[WorkflowStep, ...] = (
    WorkflowStep.IMPORT,
    WorkflowStep.PREPROCESS,
    WorkflowStep.ANALYZE,
    WorkflowStep.RESULTS,
    WorkflowStep.REPORT,
)

STEP_KEY: dict[WorkflowStep, str] = {
    WorkflowStep.IMPORT: "import",
    WorkflowStep.PREPROCESS: "prep",
    WorkflowStep.ANALYZE: "analysis",
    WorkflowStep.RESULTS: "results",
    WorkflowStep.REPORT: "report",
}
KEY_STEP: dict[str, WorkflowStep] = {k: s for s, k in STEP_KEY.items()}

SKIPPABLE_STEPS: frozenset[WorkflowStep] = frozenset(
    {
        WorkflowStep.PREPROCESS,
        WorkflowStep.ANALYZE,
        WorkflowStep.RESULTS,
        WorkflowStep.REPORT,
    }
)

WORKFLOW_LABELS: dict[WorkflowStep, str] = {s: STEP_LABELS[STEP_KEY[s]] for s in WORKFLOW_ORDER}

WORKFLOW_TIPS: dict[WorkflowStep, str] = {
    WorkflowStep.IMPORT: "打开或切换 SEM 图像（1）",
    WorkflowStep.PREPROCESS: "标定、信息栏裁切、图像增强，可跳过（2）",
    WorkflowStep.ANALYZE: "自动分割与统计：选工作流、模型和区域后运行；标注与训练；三维，可跳过（3）",
    WorkflowStep.RESULTS: "分割结果、修正与手动测量，可跳过（4）",
    WorkflowStep.REPORT: "按实际完成的步骤生成并导出报告，可跳过（5）",
}

# Tab indices matching sem_window.py (kept decoupled from circular imports). TAB_MEASURE is the
# 结果 page (it lists the manual measurements too); the indices are kept for scripts.
TAB_CALIBRATION, TAB_DATABAR, TAB_PROCESSING, TAB_MEASURE, TAB_AUTO, TAB_REPORT, TAB_3D = range(7)
TAB_RESULTS = TAB_MEASURE

PREP_SUBTABS: tuple[tuple[int, str, str], ...] = (
    (TAB_CALIBRATION, "标定", "像素尺寸与比例尺标定（可跳过以像素为单位）"),
    (TAB_DATABAR, "信息栏", "裁切底部仪器信息栏（可跳过保留全图）"),
    (TAB_PROCESSING, "图像增强", "去条纹、去背景/均一化、平滑降噪、多尺度特征融合增强"),
)


def tab_to_workflow(tab_index: int) -> WorkflowStep:
    """Map an internal stacked-tab index to its unified 5-step workflow stage."""
    if tab_index in (TAB_CALIBRATION, TAB_DATABAR, TAB_PROCESSING):
        return WorkflowStep.PREPROCESS
    if tab_index in (TAB_AUTO, TAB_3D):
        return WorkflowStep.ANALYZE
    if tab_index == TAB_MEASURE:
        return WorkflowStep.RESULTS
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


class WorkflowBar(StepPanel):
    """The shared step panel addressed by ``WorkflowStep`` (and the SEM pages by tab index).

    ``step_clicked`` / ``sub_clicked`` come from ``StepPanel`` (a step key, a sub-link href);
    ``buttons``, ``rows`` and ``summaries`` are keyed by ``WorkflowStep`` for scripts.
    """

    def __init__(self, parent: Any = None) -> None:
        super().__init__({STEP_KEY[s]: WORKFLOW_TIPS[s] for s in WORKFLOW_ORDER}, parent)
        self.buttons = {s: self._buttons[STEP_KEY[s]] for s in WORKFLOW_ORDER if s != WorkflowStep.IMPORT}
        self.rows = {s: self._rows[STEP_KEY[s]] for s in WORKFLOW_ORDER}
        self.summaries = {s: self._summaries[STEP_KEY[s]] for s in WORKFLOW_ORDER}
        self.prep_subbar = self._subbars["prep"]
        self.prep_links = self._sublinks["prep"]

    @staticmethod
    def _key(step: Any) -> str:
        return step if isinstance(step, str) else STEP_KEY[WorkflowStep(step)]

    def header_extra(self, step: Any) -> Any:  # type: ignore[override]
        return super().header_extra(self._key(step))

    def set_summary(self, step: Any, text: str) -> None:  # type: ignore[override]
        super().set_summary(self._key(step), text)

    def sync(self, state: WorkflowState, active_tab: int, sub_done: dict[int, bool], *, has_image: bool) -> None:
        """Refresh marks, the open step and the 预处理 sub-line."""
        active = tab_to_workflow(active_tab) if has_image else WorkflowStep.IMPORT
        items = [(str(tab), label, bool(sub_done.get(tab, False)), tab == active_tab) for tab, label, _tip in PREP_SUBTABS]
        self.set_sublinks("prep", items, "点击切换预处理子项：标定、信息栏裁切、图像增强")
        self.show_state({STEP_KEY[s]: state.status_of(s) for s in WORKFLOW_ORDER}, STEP_KEY[active], has_image=has_image)


__all__ = [
    "KEY_STEP",
    "PREP_SUBTABS",
    "STEP_KEY",
    "SKIPPABLE_STEPS",
    "TAB_3D",
    "TAB_AUTO",
    "TAB_CALIBRATION",
    "TAB_DATABAR",
    "TAB_MEASURE",
    "TAB_PROCESSING",
    "TAB_REPORT",
    "TAB_RESULTS",
    "WORKFLOW_LABELS",
    "WORKFLOW_ORDER",
    "WorkflowBar",
    "WorkflowState",
    "WorkflowStep",
    "tab_to_workflow",
]
