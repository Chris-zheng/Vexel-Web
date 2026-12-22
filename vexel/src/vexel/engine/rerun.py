"""Running a recipe run again from its record and comparing the result (any module).

A run directory holds ``recipe.json`` (resolved) and ``provenance.json`` (input digest, software,
``result_digest`` over every output file). :func:`replay_run` runs the same recipe on the same
input, with the run's corrections if it has any, and compares the result digest. This is the
``replay`` of the droplet module, and works for SEM and fluorescence recipe runs as well.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vexel.engine import provenance as prov


@dataclass
class Replay:
    record: dict[str, Any]
    image_matches: bool
    differs: list[str]

    @property
    def reproduced(self) -> bool:
        return self.image_matches and not self.differs


def replay_run(record_path: str | Path, *, image: str | Path | None = None) -> Replay:
    """``record_path``: a run directory or its ``provenance.json``."""
    from vexel.engine.batch_executor import run_recipe
    from vexel.engine.recipe import Recipe
    from vexel.engine.review import CORRECTIONS_FILE, load_corrections
    from vexel.readers import open_volume

    run_dir = Path(record_path)
    run_dir = run_dir.parent if run_dir.is_file() else run_dir
    rec = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    src = Path(image) if image else Path(rec["inputs"][0]["file"])
    if not src.exists():
        raise FileNotFoundError(f"{src}: the input of this run (give its new place with image=)")
    recipe = Recipe.from_json((run_dir / "recipe.json").read_text(encoding="utf-8"))
    corrections = load_corrections(run_dir) if (run_dir / CORRECTIONS_FILE).exists() else None
    frames = rec.get("input", {}).get("frames_used")
    with tempfile.TemporaryDirectory(prefix="vexel-replay-") as tmp:
        again = run_recipe(recipe, open_volume(src), Path(tmp) / "run", hash_input=False, report=False,
                           corrections=corrections, max_frames=frames,
                           first_frame=int(rec.get("input", {}).get("frames_start") or 0))  # fmt: skip
        digest = again.result_digest
    want = rec.get("inputs", [{}])[0].get("sha256")
    matches = want is None or prov.content_sha256(src) == want
    return Replay(rec, matches, [] if digest == rec.get("result_digest") else ["result"])


__all__ = ["Replay", "replay_run"]
