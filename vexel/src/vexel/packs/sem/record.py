"""The run record of an SEM measurement export (docs/review_modularity.md, M1).

Exporting the measurement tables (CSV or Excel) writes ``<name>.run.json`` beside them, in the
shape every module uses (:func:`vexel.engine.provenance.run_record`): the image's SHA-256, the
whole measurement set as the settings (calibration, measurements drawn by hand, processing,
automatic measurements with their settings), the software, and a digest of every table.

``replay(record)`` loads the same image, recomputes the tables from the recorded measurement set
and says whether they came out the same (``vexel sem rerun``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from vexel.engine import provenance as prov
from vexel.packs.sem.measure import MeasurementSet

TABLES = ("measurements", "summary", "profile_edges", "auto", "auto_objects")


def record_path(table_path: str | Path) -> Path:
    p = Path(table_path)
    return p.with_name(p.stem + ".run.json")


def digests(t: dict[str, pd.DataFrame]) -> dict[str, str]:
    return {k: prov.table_digest(t[k]) for k in TABLES if k in t and len(t[k])}


def _models(ms: MeasurementSet) -> list[dict[str, Any]]:
    """The models the automatic measurements used (their ids, as chosen in the settings)."""
    out = []
    for a in ms.analyses:
        for key in ("model", "model_id", "checkpoint"):
            if a.params.get(key):
                out.append({"analysis": a.id, "recipe": a.recipe, key: a.params[key]})
    return out


def save(ms: MeasurementSet, t: dict[str, pd.DataFrame], table_path: str | Path, *, image_path: str | Path | None = None) -> Path:
    """Write the run record beside an export whose tables are ``t``."""
    entry = prov.input_entry("image", image_path) if image_path else {"name": "image", "file": ms.image.get("file", "")}
    entry["sha256"] = entry.get("sha256") or ms.image.get("sha256")  # the calibration's digest of the file
    rec = prov.run_record(
        "sem",
        inputs=[entry],
        settings=ms.model_dump(mode="json", exclude={"modified", "author"}),
        outputs=digests(t),
        models=_models(ms),
        read={"crop_rows": ms.image.get("crop_rows"), "shape": ms.image.get("shape")},
        extra={"tables": [k for k in TABLES if k in t and len(t[k])]},
    )
    out = record_path(table_path)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=prov.json_default), encoding="utf-8")
    return out


@dataclass
class Replay:
    tables: dict[str, pd.DataFrame]
    record: dict[str, Any]
    image_matches: bool
    differs: list[str]

    @property
    def reproduced(self) -> bool:
        return self.image_matches and not self.differs


def load(path: str | Path) -> dict[str, Any]:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    if rec.get("schema") != prov.RUN_RECORD_SCHEMA or rec.get("module") != "sem":
        raise ValueError(f"{path}: not an SEM run record")
    return rec


def replay(path: str | Path, *, image: str | Path | None = None) -> Replay:
    """Recompute an exported SEM measurement from its run record."""
    from vexel.packs.sem import measure_io
    from vexel.packs.sem.calibrate import load_image

    rp = Path(path)
    rec = load(rp)
    entry = rec["inputs"][0]
    img_path = Path(image) if image else Path(entry.get("file") or "")
    if not img_path.is_absolute() and not img_path.exists():
        img_path = rp.parent / img_path
    if not img_path.is_file():
        raise FileNotFoundError(f"{img_path}: the image of this record (give its new place with --image)")
    ms = MeasurementSet.model_validate(rec["settings"])
    t = measure_io.tables(ms, load_image(img_path))
    return Replay(t, rec, prov.content_sha256(img_path) == entry.get("sha256"), prov.compare_outputs(rec, digests(t)))


def sample(folder: str | Path) -> Path:
    """A synthetic SEM image with a data bar (Thermo style) to try the module on."""
    from vexel.synthetic.sem import write_sem

    path = Path(folder) / "sample_sem.tif"
    write_sem(path, "thermo", seed=1)
    return path


def settings_schema() -> dict[str, Any]:
    return MeasurementSet.model_json_schema()


__all__ = ["Replay", "TABLES", "digests", "load", "record_path", "replay", "sample", "save", "settings_schema"]
