"""Structured session state snapshot for the SEM window (P2 M2.1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SemSessionState:
    """Read-only view of the active SEM window session for controllers, panels, and tests."""

    path: Path | None
    image_shape: tuple[int, ...] | None
    calibrated: bool
    pixel_size_m: float | None
    pyramid_active: bool
    pyramid_levels: int
    n_manual_items: int
    n_analyses: int
    display_lut: tuple[float, float, float] | None
    audit_path: Path | None

    @classmethod
    def from_window(cls, win: Any) -> "SemSessionState":
        img = getattr(win, "image", None)
        ms = getattr(win, "ms", None)
        cal = getattr(win, "cal", None)
        px = getattr(getattr(ms, "scale", None), "pixel_size", None) if ms is not None else None
        pyr = getattr(win, "_pyramid", None)
        trail = win.audit_trail() if hasattr(win, "audit_trail") else None
        return cls(
            path=getattr(win, "path", None),
            image_shape=tuple(img.shape) if img is not None else None,
            calibrated=bool(cal is not None and getattr(cal, "ok", False) and not getattr(cal, "needs_confirmation", True)),
            pixel_size_m=float(px) if px is not None else None,
            pyramid_active=pyr is not None,
            pyramid_levels=int(getattr(pyr, "n_levels", 0)) if pyr is not None else 0,
            n_manual_items=len(ms.items) if ms is not None else 0,
            n_analyses=len(ms.analyses) if ms is not None else 0,
            display_lut=getattr(win, "_display_lut", None),
            audit_path=trail.path if trail is not None else None,
        )
