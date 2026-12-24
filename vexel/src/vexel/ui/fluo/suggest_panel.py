"""Workflow suggestions on ③ 分析 (用文字描述 with or without a sentence).

``SuggestionCard`` shows what the metadata settles (one line), at most three workflows with
the reasons from the channels, the workflows this image cannot run and what they lack, and,
when the rules cannot tell, one question. Clicking a suggestion fills in its settings; nothing
runs. ``FluoSuggestMixin`` computes them (``packs.fluo.suggest``) and logs each suggestion with
the workflow finally chosen (``core.suggestion_log``; no pixels, no paths).
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from vexel.core import suggestion_log
from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import suggest as sg
from vexel.ui.theme import set_tone
from vexel.ui.widgets import muted


class SuggestionCard(QFrame):
    """Facts, up to three clickable suggestions with reasons, and at most one question."""

    picked = Signal(str)  # a workflow key
    other = Signal()  # 其他（写一句）: back to the sentence

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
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

    def show_suggestions(self, s: sg.Suggestions, chosen: str | None = None) -> None:
        self.facts.setText(" · ".join(tr(f) for f in s.facts))
        self.conflict.setText(tr(s.conflict))
        self.conflict.setVisible(bool(s.conflict))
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
        lines = ["· " + tr(f"{tr(e.name)}：{tr(e.missing)}") for e in s.excluded]
        self.excluded.setText("\n".join([tr("不推荐（仍可点上面的图标）")] + lines) if lines else "")
        self.excluded.setVisible(bool(lines))
        if not s.items:
            self.question.setText(tr("这张图的通道不够任何工作流程：请在“通道”里指定用途，或直接点一个图标"))
            self.question.show()
        self.show()

    def mark(self, key: str | None) -> None:
        for k, b in self.buttons.items():
            b.setChecked(k == key)


class FluoSuggestMixin:
    """Suggestions for the open image, and the log of what was suggested and chosen."""

    suggestion: sg.Suggestions | None = None
    _suggest_pending: dict[str, Any] | None = None  # the suggestion not yet followed by a choice
    _suggest_last: dict[str, Any] | None = None  # the last logged choice (to log a later change)
    _choice_via = "tile"

    def suggest_workflows(self, text: str = "") -> sg.Suggestions | None:
        """Suggest workflows for the open image (and sentence) and show them; nothing is chosen."""
        if self.img is None:
            return None
        s = sg.suggest(self.img, text, three_d=self._analyse_3d())  # 分析用 → 三维: no spots, coloc, live/dead
        self.suggestion = s
        self.suggest_card.show_suggestions(s, self.workflow)
        img = self.img
        self._suggest_pending = {
            "image": id(img),
            "record": {
                "channels": img.n_channels, "names": list(img.names), "z": int(img.z_planes),
                "pixel_size_known": img.pixel_size is not None, "with_words": bool(s.words), **s.to_log(),
            },
        }  # fmt: skip
        return s

    def _describe_toggled(self, on: bool) -> None:
        """The 用文字描述 tile: the sentence box and, for an open image, its suggestions at once."""
        self.describe_box.setVisible(on)
        if on:
            self.describe_box.goal.setFocus()
            if self.img is not None:
                self.describe_workflow("")
        else:
            self.suggest_card.hide()

    def _suggest_new_image(self) -> None:
        """A new image: earlier suggestions no longer apply (shown again when the box is open)."""
        self._suggest_pending = self._suggest_last = None
        self.suggestion = None
        self.suggest_card.hide()
        if not self.describe_box.isHidden():
            self.describe_workflow("")

    def _suggest_analysis_changed(self) -> None:
        """分析用 changed (projection, plane or 3D): what can run changed, so suggest again."""
        if not self.suggest_card.isHidden():
            self.describe_workflow("")

    def _add_suggest_card(self, layout: Any) -> SuggestionCard:
        """The card under the 用文字描述 box (③ 分析)."""
        self.suggest_card = SuggestionCard()
        self.suggest_card.picked.connect(self.pick_suggestion)
        self.suggest_card.other.connect(self.describe_box.goal.setFocus)
        layout.addWidget(self.suggest_card)
        return self.suggest_card

    def _choose_via(self, key: str, via: str) -> bool:
        """``choose_workflow``, logged as chosen from a suggestion ("suggestion") or a sentence ("words")."""
        self._choice_via = via
        try:
            return self.choose_workflow(key)
        finally:
            self._choice_via = "tile"

    def pick_suggestion(self, key: str) -> bool:
        """A suggestion clicked: fill in its settings (not run)."""
        ok = self._choose_via(key, "suggestion")
        self.suggest_card.mark(self.workflow)
        if ok:
            self.describe_box.say(tr(f"已填入：{tr(an.WORKFLOWS[key].name)}，还没有运行"))
        return ok

    def _suggestion_followed(self, key: str, after_run: bool = False) -> None:
        """Called whenever a workflow is chosen: logs it against the pending suggestion, or as a
        change of the last logged choice (``after_run``: the old workflow had results)."""
        if getattr(self, "suggest_card", None) is not None:
            self.suggest_card.mark(key)
        img_id = id(self.img)
        pending = self._suggest_pending
        if pending is not None and pending["image"] == img_id:
            rec = dict(pending["record"])
            suggested = [d["workflow"] for d in rec.get("suggested", [])]
            rec.update(chosen=key, via=self._choice_via, rank=(suggested.index(key) + 1) if key in suggested else None)
            suggestion_log.append("fluo", rec)
            self._suggest_pending = None
            self._suggest_last = {"image": img_id, "chosen": key}
        elif self._suggest_last is not None and self._suggest_last["image"] == img_id and self._suggest_last["chosen"] != key:
            suggestion_log.append("fluo", {"event": "changed", "from": self._suggest_last["chosen"], "to": key,
                                           "after_run": after_run})  # fmt: skip
            self._suggest_last["chosen"] = key


__all__ = ["FluoSuggestMixin", "SuggestionCard"]
