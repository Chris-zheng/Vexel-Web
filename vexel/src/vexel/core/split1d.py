"""Splitting one-dimensional values into two groups: Otsu's threshold and Ashman's D (how well
two groups separate). Used by the droplet module's positive/negative calls and by the agent's
image probe; shared here so neither imports the other."""

from __future__ import annotations

import math

import numpy as np


def ashman_d(a: np.ndarray, b: np.ndarray) -> float | None:
    """Ashman's D between two groups: above 2 the groups separate cleanly."""
    if a.size < 2 or b.size < 2:
        return None
    spread = math.sqrt(float(a.var(ddof=1)) + float(b.var(ddof=1)))
    return math.sqrt(2.0) * abs(float(a.mean()) - float(b.mean())) / spread if spread > 0 else float("inf")


def otsu_1d(values: np.ndarray) -> float | None:
    """Exact Otsu split of 1-D values: the gap between consecutive sorted values that
    maximises the between-class variance; returns the middle of that gap."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    if v.size < 2 or v[0] == v[-1]:
        return None
    n = v.size
    k = np.arange(1, n)  # sizes of the lower class
    csum = np.cumsum(v)[:-1]
    mean_low = csum / k
    mean_high = (v.sum() - csum) / (n - k)
    between = k * (n - k) * (mean_low - mean_high) ** 2
    between[v[1:] == v[:-1]] = -1.0  # cannot split between equal values
    i = int(np.argmax(between))
    return float((v[i] + v[i + 1]) / 2.0)


__all__ = ["ashman_d", "otsu_1d"]
