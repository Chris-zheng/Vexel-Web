"""The step panel every module window uses (UI1, ``docs/plan_ui_unification.md``).

Five steps with the same names and order in every module::

    ① 导入 ✓        a.tif · 800 × 600 像素        <- a link: opens another file
    ② 预处理 ✓      4.96 nm/像素 · 信息栏已确认
    ③ 分析          <- the current step: its page (``set_body``) opens under its row
      [page]
      [progress]                                  <- ``set_footer`` (the task bar)
    ④ 结果          检测到 22 个 · 21 个完整
    ⑤ 报告
    ‹ 上一步                 跳过此步 ↷  下一步 ›   <- ``NavBar``

Only the current step is open; a folded row shows one line of what its step did. A step can carry
a line of sub-links under its row while it is open (SEM: 标定 · 信息栏 · 图像增强) and small
buttons after its name (SEM: 三维). A step that cannot be opened yet is greyed out and its tooltip
says what to do first (``set_locked``). What the steps do, and which may be skipped, is the
module's.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from vexel.i18n import tr
from vexel.ui.shared.side_panel import INSET

STEP_KEYS: tuple[str, ...] = ("import", "prep", "analysis", "results", "report")
STEP_NAMES: dict[str, str] = {"import": "导入", "prep": "预处理", "analysis": "分析", "results": "结果", "report": "报告"}
STEP_LABELS: dict[str, str] = {
    "import": "① 导入",
    "prep": "② 预处理",
    "analysis": "③ 分析",
    "results": "④ 结果",
    "report": "⑤ 报告",
}
BADGES = {"done": " ✓", "skipped": " ↷", "auto": " ●", "idle": ""}


def step_name(key: str) -> str:
    """导入, 预处理, 分析, 结果 or 报告 (translated)."""
    return tr(STEP_NAMES[key])


class StepPanel(QFrame):
    """The five step rows, the current step's page under its row (see the module docstring)."""

    step_clicked = Signal(str)  # a step key; "import" asks for a file
    sub_clicked = Signal(str)  # the href of a sub-link

    def __init__(self, tips: dict[str, str] | None = None, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("workflowBar")
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(0)
        self.tips = {k: tr(t) for k, t in (tips or {}).items()}
        self._rows: dict[str, QFrame] = {}
        self._buttons: dict[str, QPushButton] = {}
        self._summaries: dict[str, QLabel] = {}
        self._extras: dict[str, QHBoxLayout] = {}
        self._subbars: dict[str, QFrame] = {}
        self._sublinks: dict[str, QLabel] = {}
        self._locked: dict[str, str] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._body: Any = None
        self._footer: Any = None
        self._active = "import"
        self._status: dict[str, str] = dict.fromkeys(STEP_KEYS, "idle")

        # ① 导入 is a link: opening another file (the toolbar's 打开 does the same)
        self.import_link = QLabel()
        self.import_link.setObjectName("importStep")
        self.import_link.setTextFormat(Qt.TextFormat.RichText)
        self.import_link.setOpenExternalLinks(False)
        self.import_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_link.setToolTip(self.tips.get("import", ""))
        self.import_link.linkActivated.connect(lambda _href: self.step_clicked.emit("import"))

        for key in STEP_KEYS:
            row = QFrame()
            row.setObjectName("stepRow")
            rv = QVBoxLayout(row)
            rv.setContentsMargins(0, 0, 0, 0)
            rv.setSpacing(0)
            head = QHBoxLayout()
            head.setContentsMargins(INSET - 2, 2, INSET, 2)  # the names' 2 px padding: text at INSET, as on the pages
            head.setSpacing(6)
            if key == "import":
                head.addWidget(self.import_link)
            else:
                btn = QPushButton(tr(STEP_LABELS[key]))
                btn.setObjectName("step")
                btn.setCheckable(True)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setToolTip(self.tips.get(key, ""))
                btn.setProperty("done", False)
                btn.setProperty("skipped", False)
                btn.clicked.connect(lambda _c=False, k=key: self.step_clicked.emit(k))
                self._group.addButton(btn)
                self._buttons[key] = btn
                head.addWidget(btn)
            extra = QHBoxLayout()
            extra.setSpacing(4)
            head.addLayout(extra)
            self._extras[key] = extra
            summary = QLabel("")
            summary.setObjectName("stepSummary")
            summary.setMinimumWidth(1)  # long summaries are cut, the panel keeps its width
            summary.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            head.addWidget(summary, 1)
            self._summaries[key] = summary
            rv.addLayout(head)
            sub = QFrame()
            sub.setObjectName("prepSubbar")
            sl = QHBoxLayout(sub)
            sl.setContentsMargins(INSET + 12, 0, INSET, 4)
            sl.setSpacing(4)
            links = QLabel()
            links.setObjectName("prepLinks")
            links.setTextFormat(Qt.TextFormat.RichText)
            links.setOpenExternalLinks(False)
            links.setCursor(Qt.CursorShape.PointingHandCursor)
            links.linkActivated.connect(self.sub_clicked.emit)
            sl.addWidget(links)
            sl.addStretch(1)
            sub.hide()
            rv.addWidget(sub)
            self._subbars[key] = sub
            self._sublinks[key] = links
            self._rows[key] = row
            self._lay.addWidget(row)
        self._lay.addStretch(0)
        self._show_import()

    # -- what the module puts in --------------------------------------------------------------------

    def header_extra(self, key: str) -> QHBoxLayout:
        """A place for small buttons in a step's row, after its name (SEM: 三维 under 分析)."""
        return self._extras[key]

    def set_body(self, widget: Any) -> None:
        """The pages of the steps (a stack the module switches): shown under the current row."""
        self._body = widget
        self._place_body()

    def set_footer(self, widget: Any) -> None:
        """A strip kept right under the current step's page (the progress of what is running)."""
        self._footer = widget
        self._place_body()

    def set_summary(self, key: str, text: str) -> None:
        """One line of what the step did, shown while its row is folded (full text on hover)."""
        lab = self._summaries[key]
        lab.setToolTip(text)
        lab.setProperty("full", text)
        self._elide(key)

    def summary(self, key: str) -> str:
        return str(self._summaries[key].property("full") or "")

    def set_sublinks(self, key: str, items: list[tuple[str, str, bool, bool]], tip: str = "") -> None:
        """Sub-pages under a step's row while it is open: ``(href, label, done, current)``."""
        from vexel.ui.theme import colors

        c = colors()
        parts: list[str] = []
        for href, label, done, current in items:
            text = tr(label) + (" ✓" if done else "")
            if current:
                parts.append(f'<a href="{href}" style="color:{c["accent"]};text-decoration:underline;font-weight:700;">{text}</a>')
            else:
                colour = c["good"] if done else c["muted"]
                parts.append(f'<a href="{href}" style="color:{colour};text-decoration:none;">{text}</a>')
        self._sublinks[key].setText(" &nbsp;·&nbsp; ".join(parts))
        if tip:
            self._sublinks[key].setToolTip(tr(tip))
        self._subbars[key].setVisible(bool(parts) and key == self._active and self._has_image)

    def set_locked(self, key: str, why: str = "") -> None:
        """A step that cannot be opened now: greyed out, ``why`` (what to do first) on hover.
        "" unlocks it. The open step is never locked."""
        self._locked[key] = why
        locked = bool(why) and key != self._active
        w = self.import_link if key == "import" else self._buttons[key]
        w.setEnabled(not locked)
        w.setToolTip(why if locked else self.tips.get(key, ""))

    def is_locked(self, key: str) -> bool:
        w = self.import_link if key == "import" else self._buttons[key]
        return not w.isEnabled()

    def current(self) -> str:
        return self._active

    def button(self, key: str) -> Any:
        return self.import_link if key == "import" else self._buttons[key]

    # -- state -----------------------------------------------------------------------------------

    _has_image = False

    def show_state(self, status: dict[str, str], active: str | None, *, has_image: bool) -> None:
        """Marks (✓ done, ↷ skipped, ● ready), the open step and its row's colour."""
        self._has_image = has_image
        self._status.update(status)
        active = active if has_image and active else "import"
        self._show_import()
        for key, btn in self._buttons.items():
            st = self._status.get(key, "idle")
            btn.setText(tr(STEP_LABELS[key]) + BADGES[st])
            changed = False
            for prop, val in (("done", st == "done"), ("skipped", st == "skipped")):
                if btn.property(prop) != val:
                    btn.setProperty(prop, val)
                    changed = True
            if changed:
                btn.style().unpolish(btn)
                btn.style().polish(btn)
            if key == active and not btn.isChecked():
                btn.setChecked(True)
        for key, row in self._rows.items():
            open_ = key == active and has_image
            if row.property("open") != open_:
                row.setProperty("open", open_)
                row.style().unpolish(row)
                row.style().polish(row)
        if active != self._active:
            self._active = active
            self._place_body()
        for key in STEP_KEYS:
            self._subbars[key].setVisible(key == active and has_image and bool(self._sublinks[key].text()))
            self.set_locked(key, self._locked.get(key, ""))
            self._elide(key)

    def _show_import(self) -> None:
        from vexel.ui.theme import colors

        c = colors()
        st = self._status.get("import", "idle")
        colour = c["good"] if st == "done" else c["muted"]
        text = tr(STEP_LABELS["import"]) + BADGES[st]
        self.import_link.setText(f'<a href="import" style="color:{colour};text-decoration:none;font-weight:600;">{text}</a>')

    def _place_body(self) -> None:
        if self._body is None:
            return
        self._lay.removeWidget(self._body)
        if self._footer is not None:
            self._lay.removeWidget(self._footer)
        at = self._lay.indexOf(self._rows[self._active]) + 1
        self._lay.insertWidget(at, self._body, 1)
        if self._footer is not None:
            self._lay.insertWidget(at + 1, self._footer)

    def _elide(self, key: str) -> None:
        lab = self._summaries[key]
        text = lab.property("full") or ""
        head = self.import_link if key == "import" else self._buttons[key]
        used = head.sizeHint().width() + 2 * INSET + 10  # margins and spacing of the row
        extra = self._extras[key]
        for i in range(extra.count()):
            w = extra.itemAt(i).widget()
            if w is not None and not w.isHidden():
                used += w.sizeHint().width() + extra.spacing()
        room = max(40, self.width() - used)
        lab.setText(lab.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, room))
        lab.setVisible(bool(text) and key != self._active)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        super().resizeEvent(event)
        for key in STEP_KEYS:
            self._elide(key)


class NavBar(QWidget):
    """‹ 上一步 · 跳过此步 ↷ · 下一步 › under the step panel; the window decides what they do and
    when they are greyed out (with a tooltip saying what to do first)."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(INSET, 6, INSET, 8)  # the buttons line up with the pages' buttons
        lay.setSpacing(6)
        self.prev_btn = QPushButton(tr("‹ 上一步"))
        self.skip_btn = QPushButton(tr("跳过此步 ↷"))
        self.skip_btn.setToolTip(tr("跳过当前步骤直接进入下一步，不强制确认（Alt+S）"))
        self.next_btn = QPushButton(tr("下一步 ›"))
        self.next_btn.setObjectName("primary")
        lay.addWidget(self.prev_btn)
        lay.addStretch(1)
        lay.addWidget(self.skip_btn)
        lay.addWidget(self.next_btn)


__all__ = ["BADGES", "STEP_KEYS", "STEP_LABELS", "STEP_NAMES", "NavBar", "StepPanel", "step_name"]
