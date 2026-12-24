"""The suggestion card under the 用文字描述 box (③ 分析), the same in every module.

It shows what the metadata settles (one line), at most three workflows with the reasons the
rules found, a warning when the sentence or the data needs one, the workflows not recommended
and why, and, when the rules cannot tell, one question (its options are the suggestions,
written in the person's words). Clicking a suggestion emits ``picked``; the window fills in its
settings and runs nothing. The suggestions come from ``packs/<module>/suggest.py``
(``core.suggestions.Suggestions``).
"""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from vexel.core.suggestions import Suggestions
from vexel.i18n import tr
from vexel.ui.theme import set_tone
from vexel.ui.widgets import muted


class SuggestionCard(QFrame):
    """Facts, up to three clickable suggestions with reasons, and at most one question."""

    picked = Signal(str)  # a workflow key
    other = Signal()  # 其他（写一句）: back to the sentence

    # the question when nothing can be suggested (each module says what to do instead)
    EMPTY = "这张图的通道不够任何工作流程：请在“通道”里指定用途，或直接点一个图标"

    def __init__(self, parent: QWidget | None = None, empty: str | None = None) -> None:
        super().__init__(parent)
        self.empty = empty if empty is not None else self.EMPTY
        self.setObjectName("card")
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 6, 8, 8)
        v.setSpacing(4)
        self.facts = muted("")
        self.facts.setWordWrap(True)
        v.addWidget(self.facts)
        self.conflict = QLabel("")
        self.conflict.setWordWrap(True)
        set_tone(self.conflict, "warn")
        v.addWidget(self.conflict)
        self.question = QLabel("")
        self.question.setWordWrap(True)
        self.question.setStyleSheet("font-weight: 600;")
        v.addWidget(self.question)
        self.buttons_box = QVBoxLayout()
        self.buttons_box.setSpacing(4)
        v.addLayout(self.buttons_box)
        self.buttons: dict[str, QPushButton] = {}
        row = QHBoxLayout()
        row.addStretch(1)
        self.other_btn = QPushButton(tr("其他（写一句）"))
        self.other_btn.setFlat(True)
        self.other_btn.clicked.connect(self.other.emit)
        row.addWidget(self.other_btn)
        v.addLayout(row)
        self.excluded = muted("")
        self.excluded.setWordWrap(True)
        v.addWidget(self.excluded)
        self.hide()

    def show_suggestions(self, s: Suggestions, chosen: str | None = None) -> None:
        self.facts.setText(" · ".join(tr(f) for f in s.facts))
        warn = "\n".join(tr(t) for t in (s.conflict, s.warning) if t)
        self.conflict.setText(warn)
        self.conflict.setVisible(bool(warn))
        self.question.setText(tr(s.question.text) if s.question else "")
        self.question.setVisible(s.question is not None)
        options = dict(s.question.options) if s.question else {}
        for b in self.buttons.values():
            self.buttons_box.removeWidget(b)
            b.deleteLater()
        self.buttons = {}
        for item in s.items:
            title = tr(options[item.workflow]) if item.workflow in options else tr(item.name)
            b = QPushButton(title + "\n" + " · ".join(tr(r) for r in item.reasons))
            b.setObjectName("suggestion")
            b.setCheckable(True)
            b.setChecked(item.workflow == chosen)
            b.setToolTip(tr(f"填入“{tr(item.name)}”的设置，还不运行") + f" ({item.score:.2f})")
            b.setStyleSheet("text-align: left; padding: 6px 8px;")
            b.clicked.connect(lambda _on=False, k=item.workflow: self.picked.emit(k))
            self.buttons_box.addWidget(b)
            self.buttons[item.workflow] = b
        self.other_btn.setVisible(s.question is not None)
        why: dict[str, list[str]] = {}  # the same reason once, with every workflow it rules out
        for e in s.excluded:
            why.setdefault(e.missing, []).append(tr(e.name))
        lines = ["· " + tr(f"{tr('、').join(names)}：{tr(missing)}") for missing, names in why.items()]
        self.excluded.setText("\n".join([tr("不推荐（仍可点上面的图标）")] + lines) if lines else "")
        self.excluded.setVisible(bool(lines))
        if not s.items:
            self.question.setText(tr(self.empty))
            self.question.show()
        self.show()

    def busy(self, text: str) -> None:
        """While the data is still being looked at: one line, no suggestions yet."""
        for b in self.buttons.values():
            self.buttons_box.removeWidget(b)
            b.deleteLater()
        self.buttons = {}
        self.facts.setText(text)
        for w in (self.conflict, self.question, self.other_btn, self.excluded):
            w.hide()
        self.show()

    def mark(self, key: str | None) -> None:
        for k, b in self.buttons.items():
            b.setChecked(k == key)


__all__ = ["SuggestionCard"]
