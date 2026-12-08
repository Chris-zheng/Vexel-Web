"""Shared UI visual tokens loader (single source of truth with Web frontend).

Loads ``shared/ui_contract/visual_tokens.json`` when running from the unified monorepo,
falling back to the identical embedded defaults when installed as a standalone Python wheel.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_FALLBACK_TOKENS: dict[str, Any] = {
    "schema_version": "vexel-ui-visual-tokens/1",
    "instance_palette": [
        "#06B6D4",
        "#F59E0B",
        "#F43F5E",
        "#10B981",
        "#A855F7",
        "#F97316",
        "#3B82F6",
        "#84CC16",
        "#EC4899",
        "#14B8A6",
        "#EAB308",
        "#6366F1",
    ],
    "defaults": {
        "overlay_style": "pseudocolor",
        "mask_fill_opacity": 0.6,
        "mask_fill_opacity_min": 0.0,
        "mask_fill_opacity_max": 0.95,
        "overlay_opacity": 0.85,
    },
    "outline": {
        "halo_rgba": [2, 6, 23, 185],
        "halo_width_px": 3.0,
        "stroke_width_px": 1.9,
    },
    "roi": {
        "analysis_accent": "#22d3ee",
        "analysis_corner": "#67e8f9",
        "analysis_badge_text": "#ecfeff",
        "train_accent": "#fde047",
        "train_fill_rgba": [245, 158, 11, 28],
        "analysis_fill_rgba": [34, 211, 238, 24],
        "halo_rgba": [2, 6, 23, 240],
        "scrim_rgba": [4, 7, 15, 130],
        "halo_width_px": 5.6,
        "stroke_width_px": 3.0,
    },
}


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _load_tokens() -> dict[str, Any]:
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "shared" / "ui_contract" / "visual_tokens.json"
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("instance_palette"), list):
                    return data
            except (OSError, ValueError):
                break
    return dict(_FALLBACK_TOKENS)


TOKENS: dict[str, Any] = _load_tokens()
INSTANCE_PALETTE_HEX: tuple[str, ...] = tuple(str(c) for c in TOKENS.get("instance_palette", _FALLBACK_TOKENS["instance_palette"]))
INSTANCE_PALETTE_RGB: tuple[tuple[int, int, int], ...] = tuple(_hex_to_rgb(c) for c in INSTANCE_PALETTE_HEX)

_DEFAULTS = TOKENS.get("defaults", _FALLBACK_TOKENS["defaults"])
DEFAULT_OVERLAY_STYLE: str = str(_DEFAULTS.get("overlay_style", "pseudocolor"))
DEFAULT_MASK_FILL_OPACITY: float = float(_DEFAULTS.get("mask_fill_opacity", 0.6))
DEFAULT_FILL_ALPHA: int = int(round(max(0.0, min(1.0, DEFAULT_MASK_FILL_OPACITY)) * 255))
DEFAULT_OVERLAY_OPACITY: float = float(_DEFAULTS.get("overlay_opacity", 0.85))
OUTLINE_TOKENS: dict[str, Any] = dict(TOKENS.get("outline", _FALLBACK_TOKENS["outline"]))
ROI_TOKENS: dict[str, Any] = dict(TOKENS.get("roi", _FALLBACK_TOKENS["roi"]))


def fill_opacity_to_alpha(opacity: float) -> int:
    """Convert a 0.0..1.0 fill opacity fraction to an 8-bit alpha channel value (0..255)."""
    return int(round(max(0.0, min(1.0, float(opacity))) * 255))


__all__ = [
    "DEFAULT_FILL_ALPHA",
    "DEFAULT_MASK_FILL_OPACITY",
    "DEFAULT_OVERLAY_OPACITY",
    "DEFAULT_OVERLAY_STYLE",
    "INSTANCE_PALETTE_HEX",
    "INSTANCE_PALETTE_RGB",
    "OUTLINE_TOKENS",
    "ROI_TOKENS",
    "TOKENS",
    "fill_opacity_to_alpha",
]
