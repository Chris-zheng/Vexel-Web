"""What each training task learns: its synthetic data, its output heads and its model card.

A model has one instance head per object kind (three maps each, ``vexel.runtime.instances.CHANNELS``):
SEM particles have one head; droplets with cells have two (droplets, cells). Output channel
``3 * k + c`` is channel ``c`` of head ``k``. numpy only (the desktop reads ``TASKS`` too).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class Task:
    name: str
    model_id: str
    heads: tuple[str, ...]
    min_area: tuple[int, ...]  # post-processing: smallest object per head, pixels
    title: str
    input: dict[str, Any] = field(default_factory=dict)

    @property
    def out_channels(self) -> int:
        return 3 * len(self.heads)

    def sample(self, size: int, seed: int, **opts: Any) -> tuple[np.ndarray, list[np.ndarray]]:
        """One synthetic sample; ``opts``: the job's generator settings this task uses (others ignored)."""
        return _SAMPLERS[self.name](size, seed, **opts)


def _sem(size: int, seed: int, se_fraction: float = 0.0, **_: Any) -> tuple[np.ndarray, list[np.ndarray]]:
    from vexel.synthetic.particles import sample

    img, lab, _ = sample(size, seed=seed, se_fraction=se_fraction)
    return img, [lab]


def _droplets(size: int, seed: int, **_: Any) -> tuple[np.ndarray, list[np.ndarray]]:
    from vexel.synthetic.droplet_frames import sample

    img, drops, cells, _ = sample(size, seed=seed)
    return img, [drops, cells]


_SAMPLERS: dict[str, Callable[..., tuple[np.ndarray, list[np.ndarray]]]] = {"sem_particles": _sem, "droplet_cells": _droplets}

TASKS: dict[str, Task] = {
    "sem_particles": Task("sem_particles", "vexel-sem-particles", ("particles",), (12,), "SEM particles, touching and overlapping ones split",
                          {"particle_diameter_px": [6, 60], "polarity": "bright or dark particles"}),
    "droplet_cells": Task("droplet_cells", "vexel-droplet-cells", ("droplets", "cells"), (40, 6),
                          "brightfield droplets and the cells (or beads) inside them",
                          {"droplet_diameter_px": [16, 130], "cell_diameter_px": [4, 16], "polarity": "brightfield (bright background)"}),
}  # fmt: skip

__all__ = ["TASKS", "Task"]
