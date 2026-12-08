"""Particle classes for annotation and training (标注与训练).

Class 0 is always the background. Classes 1.. are named by the person: a record keeps its list
(``MeasurementSet.classes``, names in order), and new records start from the list last used on
this computer (``shared()``), so images annotated one after another use the same names and a
model trained on several of them learns the same classes. With one class (the default, "颗粒")
nothing changes: a model with one class has no class output.

Colours come from the class's place in the list (``colour``), so they stay the same on every
image and need not be stored.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT = ["颗粒"]
BACKGROUND = "背景"
BACKGROUND_COLOUR = "#38bdf8"
PALETTE = ["#a3e635", "#f472b6", "#22d3ee", "#f59e0b", "#a78bfa", "#ef4444", "#2dd4bf", "#fb923c", "#e879f9", "#facc15"]
MAX_CLASSES = 16


def colour(k: int) -> str:
    """The colour of class ``k`` (1..); 0 is the background."""
    return BACKGROUND_COLOUR if k <= 0 else PALETTE[(k - 1) % len(PALETTE)]


def names(ms: Any) -> list[str]:
    """The record's particle classes (at least one)."""
    got = [str(n) for n in (getattr(ms, "classes", None) or []) if str(n).strip()]
    return got or list(DEFAULT)


def check(new: list[str]) -> list[str]:
    """Clean names: stripped, unique, 1..MAX_CLASSES of them."""
    out: list[str] = []
    for n in new:
        n = str(n).strip()
        if not n:
            raise ValueError("a class needs a name")
        if n == BACKGROUND:
            raise ValueError(f"“{BACKGROUND}” is always there (class 0)")
        if n in out:
            raise ValueError(f"two classes named “{n}”")
        out.append(n)
    if not 1 <= len(out) <= MAX_CLASSES:
        raise ValueError(f"1–{MAX_CLASSES} classes")
    return out


def _shared_path() -> Path:
    return Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "classes.json"


def shared() -> list[str]:
    """The class list last used on this computer (new records start from it)."""
    try:
        return check(json.loads(_shared_path().read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return list(DEFAULT)


def set_shared(new: list[str]) -> None:
    path = _shared_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(check(new), ensure_ascii=False), encoding="utf-8")


__all__ = ["BACKGROUND", "BACKGROUND_COLOUR", "DEFAULT", "MAX_CLASSES", "PALETTE", "check", "colour", "names", "set_shared", "shared"]
