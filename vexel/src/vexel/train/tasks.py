"""What each training task learns: its input channels, its synthetic data, its output heads and
its model card. **The one list of tasks**: the job format, training, fine-tuning, bundles, model
cards and the import check all read ``TASKS``; a module adds its own with ``register_task``.

A model has one instance head per object kind (three maps each, ``vexel.runtime.instances.CHANNELS``):
SEM particles have one head; droplets with cells have two (droplets, cells). Output channel
``3 * k + c`` is channel ``c`` of head ``k``.

Input: ``channels`` grey levels per pixel. A one-channel image is 2-D (H, W); a task with more
channels (fluorescence: nuclei, membrane, ...) takes (C, H, W), each channel normalised on its own
(``vexel.runtime.instances.normalise``). A sampler returns its image in that layout.

numpy only (the desktop reads ``TASKS`` too).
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
    channels: int = 1  # input channels: 1 -> (H, W) images, more -> (C, H, W)
    data_name: str = ""  # what the synthetic data shows, for the model card ("SEM particles")
    invert: float = 0.0  # share of training batches with inverted grey levels (polarity varies: SEM)
    # fine-tuning from outlined regions (docs/plan_dl_platform.md 6.2): "regions" (crops of the regions
    # only, fast) or "mixed" (synthetic images plus the regions: no forgetting of what the regions lack);
    # crops of ``finetune_patch`` px (about twice the largest object)
    finetune: str = "regions"
    finetune_patch: int = 192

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


Sampler = Callable[..., tuple[np.ndarray, list[np.ndarray]]]
_SAMPLERS: dict[str, Sampler] = {}
TASKS: dict[str, Task] = {}


def register_task(task: Task, sampler: Sampler, *, replace: bool = False) -> Task:
    """Add a task (a module's own model kind). ``sampler(size, seed, **opts)`` returns
    ``(image, [labels per head])``: image (H, W) for one channel or (C, H, W), labels (H, W) int."""
    import re

    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", task.name):
        raise ValueError(f"task name {task.name!r}: lower-case letters, digits and '_'")
    if task.name in TASKS and not replace:
        raise ValueError(f"task {task.name!r} is already registered")
    if not task.heads or len(task.min_area) != len(task.heads):
        raise ValueError(f"task {task.name!r}: one min_area per head")
    if not 1 <= task.channels <= 16:
        raise ValueError(f"task {task.name!r}: 1-16 input channels")
    if task.finetune not in ("regions", "mixed") or task.finetune_patch % 16 or not 64 <= task.finetune_patch <= 512:
        raise ValueError(f"task {task.name!r}: finetune 'regions' or 'mixed', finetune_patch a multiple of 16 in 64-512")
    TASKS[task.name] = task
    _SAMPLERS[task.name] = sampler
    return task


def unregister_task(name: str) -> None:
    TASKS.pop(name, None)
    _SAMPLERS.pop(name, None)


register_task(Task("sem_particles", "vexel-sem-particles", ("particles",), (12,), "SEM particles, touching and overlapping ones split",
                   {"particle_diameter_px": [6, 60], "polarity": "bright or dark particles"}, data_name="SEM particles", invert=0.3), _sem)
register_task(Task("droplet_cells", "vexel-droplet-cells", ("droplets", "cells"), (40, 6),
                   "brightfield droplets and the cells (or beads) inside them",
                   {"droplet_diameter_px": [16, 130], "cell_diameter_px": [4, 16], "polarity": "brightfield (bright background)"},
                   data_name="brightfield droplets with cells", finetune="mixed", finetune_patch=256), _droplets)  # fmt: skip

__all__ = ["TASKS", "Task", "register_task", "unregister_task"]
