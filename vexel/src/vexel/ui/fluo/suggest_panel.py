"""Workflow suggestions on ③ 分析 (用文字描述 with or without a sentence).

``SuggestionCard`` (shared by the modules, ``ui/suggest_card.py``) shows what the metadata
settles (one line), at most three workflows with the reasons from the channels, the workflows
this image cannot run and what they lack, and, when the rules cannot tell, one question. Clicking a suggestion fills in its settings; nothing
runs. ``FluoSuggestMixin`` computes them (``packs.fluo.suggest``) and logs each suggestion with
the workflow finally chosen (``core.suggestion_log.Tracker``; no pixels, no paths).
"""

from __future__ import annotations

from typing import Any

from vexel.core import suggestion_log
from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import suggest as sg
from vexel.ui.suggest_card import SuggestionCard


class FluoSuggestMixin:
    """Suggestions for the open image, and the log of what was suggested and chosen."""

    suggestion: sg.Suggestions | None = None
    _suggest_log: suggestion_log.Tracker | None = None  # the suggestion shown and what followed it
    _choice_via = "tile"

    def _suggest_tracker(self) -> suggestion_log.Tracker:
        if self._suggest_log is None:
            self._suggest_log = suggestion_log.Tracker("fluo")
        return self._suggest_log

    def suggest_workflows(self, text: str = "") -> sg.Suggestions | None:
        """Suggest workflows for the open image (and sentence) and show them; nothing is chosen."""
        if self.img is None:
            return None
        s = sg.suggest(self.img, text, three_d=self._analyse_3d())  # 分析用 → 三维: no spots, coloc, live/dead
        self.suggestion = s
        self.suggest_card.show_suggestions(s, self.workflow)
        img = self.img
        self._suggest_tracker().offered(id(img), {
            "channels": img.n_channels, "names": list(img.names), "z": int(img.z_planes),
            "pixel_size_known": img.pixel_size is not None, "with_words": bool(s.words), **s.to_log(),
        })  # fmt: skip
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
        self._suggest_tracker().reset()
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
        self._suggest_tracker().chosen(id(self.img), key, self._choice_via, after_run)


__all__ = ["FluoSuggestMixin", "SuggestionCard"]
