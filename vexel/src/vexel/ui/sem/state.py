"""Structured session state snapshot for the SEM window (P2 M2.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass
class SemSession:
    """What the SEM window knows about the open image (docs/review_modularity.md, M3): the window's
    old attribute names (``path``, ``image``, ``cal``, ``ms`` ...) read and write it (``SEM_FIELDS``).
    ``SemSessionState`` above is a frozen snapshot of it plus the window's view state."""

    path: Path | None = None
    image: Any = None  # np.ndarray, the image as read
    cal: Any = None  # packs.sem.calibrate.Calibration
    ms: Any = None  # packs.sem.measure.MeasurementSet, the record saved next to the image
    values: dict[int, dict[str, Any]] = field(default_factory=dict)  # manual measurements' values, by item id
    processor: Any = None  # packs.sem.process.Processor of this image
    result: Any = None  # process.Result for the chain in force
    result_key: str | None = None
    analyses: list[Any] = field(default_factory=list)  # analysis.Analysis for each spec of the record
    auto_key: str | None = None
    tilt_result: Any = None  # tilt3d.Tilt3DResult of the record's spec
    tilt_key: str | None = None
    method_chosen: bool = False  # the person picked the method (do not replace it with a guess)
    undo: Any = None  # CommandStack of record snapshots
    # automatic measurements: what is selected, shown and cached
    pending_region: list[float] | None = None  # the region drawn for the next measurement (x0, y0, x1, y1)
    auto_select: int | None = None  # id of the measurement to select once the table is rebuilt
    shown_spec: int | None = None  # id of the measurement whose method and settings the panel shows
    selected_objects: set[int] = field(default_factory=set)  # rows of the segmented objects picked on the image
    an_cache: dict[Any, Any] = field(default_factory=dict)  # analysis results by (spec, processing) key
    adapt_cache: dict[Any, Any] = field(default_factory=dict)  # image profile and adjusted presets, per processed image
    picked: bool = False  # a method tile was clicked since the image was opened (the recommendation does not override it)
    display_lut: tuple[float, float, float] | None = None  # display-only (low, high, gamma); never changes the analysis
    # annotating and training
    examples: dict[str, list[list[float]]] = field(default_factory=lambda: {"yes": [], "no": []})  # 是/不是 clicks for the classifier
    brush: dict[str, Any] | None = None  # the area being painted with the brush
    prompt: dict[str, Any] | None = None  # the outline being made by clicks
    suggestions: list[tuple[int, int, int, int, float, str]] = field(default_factory=list)  # 建议标哪里: boxes, score, reason
    sam: Any = None  # Segment Anything (loaded on first use; False: not available)
    pmodel: Any = False  # the particle model in use (False: not looked up yet)
    train_mode: str = "scratch"  # "scratch" or "finetune"
    last_training: Any = None  # the last finished training ({"ref", "scores", ...})
    # opening
    opening: bool = False  # an image is being opened and calibrated
    after_open: Any = None  # called once the image being opened is calibrated and its record loaded
    reported: bool = False  # the calibration of this image was reported in the status bar

    def __post_init__(self) -> None:
        if self.undo is None:
            from vexel.core.command_stack import CommandStack

            self.undo = CommandStack(max_depth=100)


SEM_FIELDS = {
    "path": "path", "image": "image", "cal": "cal", "ms": "ms", "values": "values", "processor": "processor",
    "result": "result", "_result_key": "result_key", "analyses": "analyses", "_auto_key": "auto_key",
    "tilt_result": "tilt_result", "_tilt_key": "tilt_key", "_method_chosen": "method_chosen", "_cmd_stack": "undo",
    "_pending_region": "pending_region", "_auto_select": "auto_select", "_shown_spec": "shown_spec",
    "_selected_objects": "selected_objects", "_an_cache": "an_cache", "_adapt_cache": "adapt_cache", "_picked": "picked",
    "_display_lut": "display_lut", "_examples": "examples", "_brush": "brush", "_prompt": "prompt", "suggestions": "suggestions",
    "_sam": "sam", "_pmodel": "pmodel", "train_mode": "train_mode", "last_training": "last_training", "_opening": "opening",
    "_after_open": "after_open", "_reported": "reported",
}  # fmt: skip
