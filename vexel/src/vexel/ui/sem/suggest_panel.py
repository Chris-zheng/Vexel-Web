"""Workflow suggestions on ③ 分析 → ① 工作流 → ✦ 用文字描述 (with or without a sentence).

Opening the 用文字描述 tile shows, under the sentence box, the shared suggestion card
(``ui/suggest_card.py``): what the metadata settles, at most three workflows with the probe's
evidence, the types the evidence speaks against, and one question when the probe cannot tell.
They come from ``packs.sem.suggest`` on the same offline recognition the tiles' 推荐 tag runs
(``recommend``: ``make_plan`` without trial or models), so nothing is recognised twice. A click
picks the workflow as its tile would (settings filled in, nothing run); 生成 with a sentence
still plans and tries it (``generate_workflow``). Each suggestion is logged with the workflow
finally chosen (``core.suggestion_log``; no pixels, no paths).
"""

from __future__ import annotations

from typing import Any

from vexel.core import suggestion_log
from vexel.i18n import tr
from vexel.packs.sem import suggest as sg
from vexel.ui.suggest_card import SuggestionCard

EMPTY = "看不出这张图属于哪种测量：请直接点一个图标，或写一句要测什么"


class SemSuggestMixin:
    """Suggestions for the open image, and the log of what was suggested and chosen."""

    suggestion: Any = None  # core.suggestions.Suggestions shown on the card
    _rec_plan: Any = None  # the 推荐 tag's plan for this image (its fingerprint and appearance)
    _suggest_log: suggestion_log.Tracker | None = None
    _suggest_waiting: str | None = None  # the sentence to suggest for once the recognition is done
    _choice_via = "tile"

    def _suggest_tracker(self) -> suggestion_log.Tracker:
        if self._suggest_log is None:
            self._suggest_log = suggestion_log.Tracker("sem")
        return self._suggest_log

    def _add_suggest_card(self, layout: Any) -> SuggestionCard:
        """The card under the 用文字描述 box."""
        self.suggest_card = SuggestionCard(empty=EMPTY)
        self.suggest_card.picked.connect(self.pick_suggestion)
        self.suggest_card.other.connect(self.goal.setFocus)
        layout.addWidget(self.suggest_card)
        return self.suggest_card

    def _offered_workflows(self) -> list[str]:
        """Every workflow the window offers: its tiles' and their methods (颗粒's 环形, …)."""
        from vexel.packs.sem.analysis import tile_of

        keys = [self.recipe.itemData(i) for i in range(self.recipe.count())]
        return [k for k in keys if tile_of(k) in self.recipe_tile]

    def _recognising(self) -> bool:
        return any(t.isRunning() and j.token == self._rec_token for t, j in getattr(self, "_rec_jobs", ()))

    def suggest_workflows(self, text: str = "") -> Any:
        """Suggest workflows for the open image (and sentence) and show them; nothing is chosen.
        While the image is still being recognised the card says so and fills in when it is done."""
        if self.image is None or getattr(self, "suggest_card", None) is None:
            return None
        if self._rec_plan is None:
            self._suggest_waiting = None  # (a synchronous recommend calls back into _recognised)
            if not self._recognising():
                self.recommend()  # synchronous windows (tests, scripts) come back with the plan
            if self._rec_plan is None and self._recognising():
                self._suggest_waiting = text
                self.suggest_card.busy(tr("正在识别这张图…"))
                return None
        self._suggest_waiting = None
        meta = (getattr(self.cal, "metadata", None) or {}) if self.cal is not None else {}
        s = sg.from_plan(self._rec_plan, text, available=self._offered_workflows(), cal=self.cal, meta=meta)
        self.suggestion = s
        self.suggest_card.show_suggestions(s, self.recipe.currentData() if self._method_chosen else None)
        self._suggest_tracker().offered(id(self.image), sg.log_record(s, getattr(self._rec_plan, "fingerprint", None), self.cal, meta))
        return s

    def _recognised(self, plan: Any) -> None:
        """The 推荐 tag's recognition is done (``_show_recommendation``): kept for the suggestions."""
        self._rec_plan = plan
        if plan is not None and self._suggest_waiting is not None and getattr(self, "suggest_card", None) is not None:
            s = self.suggest_workflows(self._suggest_waiting)
            if s is not None and not s.words:
                self._say_suggested(s)

    def _suggest_new_image(self) -> None:
        """A new image: earlier suggestions no longer apply (shown again when the box is open)."""
        self._suggest_tracker().reset()
        self._rec_plan = self.suggestion = None
        box_open = getattr(self, "ai_box", None) is not None and not self.ai_box.isHidden()
        self._suggest_waiting = self.goal.text().strip() if box_open else None  # shown once this image is recognised
        if getattr(self, "suggest_card", None) is not None:
            self.suggest_card.hide()

    def _describe_toggled(self, on: bool) -> None:
        """The 用文字描述 tile: the sentence box and, for an open image, its suggestions at once."""
        self.ai_box.setVisible(on)
        if on:
            self.goal.setFocus()
            if self.image is not None:
                s = self.suggest_workflows(self.goal.text().strip())
                if s is not None:
                    self._say_suggested(s)
        else:
            self.suggest_card.hide()

    def _say_suggested(self, s: Any) -> None:
        self.ai_status.setText(tr(s.question.text) if s.question else tr("按这张图给出的建议：点一个填入设置，不会运行；或写一句话再点“生成”"))
        self.ai_status_row.show()

    def _choose_via(self, key: str, via: str) -> bool:
        """``choose_method``, logged as chosen from a suggestion ("suggestion") or a sentence ("words")."""
        self._choice_via = via
        try:
            return self.choose_method(key)
        finally:
            self._choice_via = "tile"

    def pick_suggestion(self, key: str) -> bool:
        """A suggestion clicked: its workflow, as its tile would pick it (filled in, not run)."""
        from vexel.packs.sem.analysis import PRESETS

        ok = self._choose_via(key, "suggestion")
        self.suggest_card.mark(self.recipe.currentData() if self._method_chosen else None)
        if ok:
            self.ai_status.setText(tr(f"已填入：{tr(PRESETS[key].label)}，还没有运行"))
            self.ai_status_row.show()
        return ok

    def _suggestion_followed(self, key: str | None, after_run: bool = False, via: str | None = None) -> None:
        """Whenever a workflow is chosen: logged against the suggestion shown for this image, or
        as a change of the last logged choice (``after_run``: the old workflow had results)."""
        if not key:
            return
        if getattr(self, "suggest_card", None) is not None:
            self.suggest_card.mark(key)
        self._suggest_tracker().chosen(id(self.image), key, via or self._choice_via, after_run)


__all__ = ["SemSuggestMixin"]
