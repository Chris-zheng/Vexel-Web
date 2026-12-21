"""Canonical 2D/3D morphometry formulas shared across SEM, Fluorescence, and Droplet modules.

Centralising these definitions prevents formula drift and boundary-clamping inconsistencies
between packs (e.g. circularity, equivalent diameter, 3D sphericity, border detection).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def circularity(area: Any, perimeter: Any) -> Any:
    """Isoperimetric circularity ``4*pi*A / P^2`` clamped to ``[0, 1]`` (scalar or ndarray)."""
    if np.ndim(area) == 0 and np.ndim(perimeter) == 0:
        a, p = float(area), float(perimeter)
        if p <= 0.0 or a <= 0.0 or not (math.isfinite(a) and math.isfinite(p)):
            return 0.0
        return float(min(1.0, max(0.0, 4.0 * math.pi * a / (p * p))))
    a_arr = np.asarray(area, dtype=np.float64)
    p_arr = np.asarray(perimeter, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where((p_arr > 0.0) & (a_arr > 0.0), 4.0 * np.pi * a_arr / np.maximum(p_arr, 1e-12) ** 2, 0.0)
    return np.clip(val, 0.0, 1.0)


def equivalent_diameter(area: Any) -> Any:
    """2D area-equivalent circle diameter ``2 * sqrt(A / pi)`` (scalar or ndarray)."""
    if np.ndim(area) == 0:
        a = float(area)
        return float(2.0 * math.sqrt(a / math.pi)) if a > 0.0 and math.isfinite(a) else 0.0
    a_arr = np.maximum(np.asarray(area, dtype=np.float64), 0.0)
    return 2.0 * np.sqrt(a_arr / np.pi)


def equivalent_diameter_3d(volume: Any) -> Any:
    """3D volume-equivalent sphere diameter ``2 * (3*V / (4*pi))^(1/3)`` (scalar or ndarray)."""
    if np.ndim(volume) == 0:
        v = float(volume)
        return float(2.0 * (3.0 * v / (4.0 * math.pi)) ** (1.0 / 3.0)) if v > 0.0 and math.isfinite(v) else 0.0
    v_arr = np.maximum(np.asarray(volume, dtype=np.float64), 0.0)
    return 2.0 * np.cbrt(3.0 * v_arr / (4.0 * np.pi))


def sphericity(volume: Any, surface_area: Any) -> Any:
    """Wadell 3D sphericity ``pi^(1/3) * (6*V)^(2/3) / S`` clamped to ``[0, 1]``."""
    if np.ndim(volume) == 0 and np.ndim(surface_area) == 0:
        v, s = float(volume), float(surface_area)
        if v <= 0.0 or s <= 0.0 or not (math.isfinite(v) and math.isfinite(s)):
            return 0.0
        return float(min(1.0, max(0.0, (math.pi ** (1.0 / 3.0)) * ((6.0 * v) ** (2.0 / 3.0)) / s)))
    v_arr = np.maximum(np.asarray(volume, dtype=np.float64), 0.0)
    s_arr = np.asarray(surface_area, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where((v_arr > 0.0) & (s_arr > 0.0), (np.pi ** (1.0 / 3.0)) * ((6.0 * v_arr) ** (2.0 / 3.0)) / np.maximum(s_arr, 1e-12), 0.0)
    return np.clip(val, 0.0, 1.0)


def border_label_ids(labels: np.ndarray) -> set[int]:
    """Positive instance IDs touching any outer edge of a 2D ``(Y, X)`` or 3D ``(Z, Y, X)`` label array."""
    lab = np.asarray(labels)
    if lab.size == 0:
        return set()
    edges: list[np.ndarray] = []
    for axis in range(lab.ndim):
        edges.append(np.take(lab, 0, axis=axis).ravel())
        edges.append(np.take(lab, -1, axis=axis).ravel())
    ids = np.unique(np.concatenate(edges))
    return {int(i) for i in ids if int(i) > 0}


__all__ = [
    "border_label_ids",
    "circularity",
    "equivalent_diameter",
    "equivalent_diameter_3d",
    "sphericity",
]
