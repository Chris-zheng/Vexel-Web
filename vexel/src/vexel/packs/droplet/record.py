"""The droplet module's contract parts (docs/review_modularity.md, M2): a sample recording and
the settings schema. Its runs replay with :func:`vexel.engine.rerun.replay_run`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vexel.engine.rerun import Replay, replay_run

replay = replay_run


def sample(folder: str | Path) -> Path:
    """A small synthetic droplet recording (calibrated OME-TIFF) to try the module on."""
    from vexel.synthetic.droplets import DropletSynthConfig, write_dataset

    return write_dataset(Path(folder), DropletSynthConfig(n_frames=40, seed=3))


def settings_schema() -> dict[str, Any]:
    from vexel.engine.recipe import Recipe

    return Recipe.model_json_schema()


__all__ = ["Replay", "replay", "sample", "settings_schema"]
