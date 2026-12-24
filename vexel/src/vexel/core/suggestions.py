"""What a workflow suggestion is, for every module (``docs/eval_ai_workflow_suggestion.md`` §4).

Each module's rule layer (``packs/<module>/suggest.py``) returns a ``Suggestions``: what the
file's metadata settles (``facts``), at most three workflows with reasons that can be checked,
the workflows the data cannot run (or that the evidence speaks against) with what they lack,
and, when the rules cannot tell, one multiple-choice question. The window shows them on one
card (``ui/suggest_card.py``); a click fills in the settings and runs nothing.

Shared code: imports no pack and no UI. Text is Chinese; the window translates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

MAX_SUGGESTIONS = 3


@dataclass
class Suggestion:
    workflow: str
    name: str
    score: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class Excluded:
    workflow: str
    name: str
    missing: str  # what the data lacks, or the evidence against it, in words


@dataclass
class Question:
    text: str
    options: list[tuple[str, str]]  # (workflow, option text); the window adds "其他（写一句）"


@dataclass
class Suggestions:
    facts: list[str]
    items: list[Suggestion]
    excluded: list[Excluded]
    question: Question | None = None
    words: str = ""  # the sentence used ("" for none)
    words_workflow: str | None = None  # the workflow the sentence asks for, when understood
    conflict: str = ""  # the sentence asks for something the data does not show
    warning: str = ""  # something about the data the person should know before choosing

    def to_log(self) -> dict[str, Any]:
        """What the suggestion log keeps (no pixels, no paths)."""
        return {
            "suggested": [asdict(s) for s in self.items],
            "excluded": [e.workflow for e in self.excluded],
            "asked": self.question is not None,
            "words_workflow": self.words_workflow,
        }


__all__ = ["MAX_SUGGESTIONS", "Excluded", "Question", "Suggestion", "Suggestions"]
