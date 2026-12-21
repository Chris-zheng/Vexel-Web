"""Generic bounded Undo / Redo command stack shared across SEM, Fluorescence and Droplet windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class SnapshotEntry(Generic[T]):
    state: T
    label: str = ""


class CommandStack(Generic[T]):
    """Bounded snapshot Undo/Redo stack with optional change listener.

    Maintains ``undo_stack`` and ``redo_stack`` as plain lists of raw states (for easy inspection
    and backward compatibility) alongside human-readable labels for audit/UI display.
    """

    def __init__(self, max_depth: int = 100, on_change: Callable[[bool, bool], None] | None = None) -> None:
        self.max_depth = max(1, int(max_depth))
        self._on_change = on_change
        self.undo_stack: list[T] = []
        self.redo_stack: list[T] = []
        self._undo_labels: list[str] = []
        self._redo_labels: list[str] = []

    @property
    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    @property
    def undo_label(self) -> str:
        return self._undo_labels[-1] if self._undo_labels else ""

    @property
    def redo_label(self) -> str:
        return self._redo_labels[-1] if self._redo_labels else ""

    def _notify(self) -> None:
        if self._on_change is not None:
            self._on_change(self.can_undo, self.can_redo)

    def push(self, state: T, label: str = "") -> None:
        """Save ``state`` prior to a mutation and clear any redo history."""
        self.undo_stack.append(state)
        self._undo_labels.append(label)
        if len(self.undo_stack) > self.max_depth:
            self.undo_stack.pop(0)
            self._undo_labels.pop(0)
        self.redo_stack.clear()
        self._redo_labels.clear()
        self._notify()

    def pop_last(self) -> T | None:
        """Discard the most recently pushed undo snapshot (e.g. cancelled edit)."""
        if not self.undo_stack:
            return None
        val = self.undo_stack.pop()
        if self._undo_labels:
            self._undo_labels.pop()
        self._notify()
        return val

    def undo(self, current: T) -> T | None:
        """Push ``current`` onto redo and return the previous state, or ``None`` if empty."""
        if not self.undo_stack:
            return None
        prev = self.undo_stack.pop()
        label = self._undo_labels.pop() if self._undo_labels else ""
        self.redo_stack.append(current)
        self._redo_labels.append(label)
        self._notify()
        return prev

    def redo(self, current: T) -> T | None:
        """Push ``current`` onto undo and return the redone state, or ``None`` if empty."""
        if not self.redo_stack:
            return None
        nxt = self.redo_stack.pop()
        label = self._redo_labels.pop() if self._redo_labels else ""
        self.undo_stack.append(current)
        self._undo_labels.append(label)
        self._notify()
        return nxt

    def clear(self) -> None:
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._undo_labels.clear()
        self._redo_labels.clear()
        self._notify()
