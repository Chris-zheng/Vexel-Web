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


def open_batch_volume(
    path: str | Path,
    *,
    pixel_size: float | None = None,
    frame_interval: float | None = None,
) -> Any:
    """Open an SEM image for a batch run: honours explicit ``pixel_size`` / sidecar / OME calibration
    first, then falls back to SEM vendor metadata and saved calibrations (``packs.sem.calibrate``)
    and attaches detected ``crop_rows`` so the instrument data bar is excluded from measurements."""
    from vexel.packs.sem import calibrate as semcal
    from vexel.readers import open_volume

    p = Path(path)
    volume = open_volume(p, pixel_size=pixel_size, frame_interval=frame_interval)
    try:
        cal = semcal.for_file(p, use_ocr=False)
    except Exception:  # noqa: BLE001 - unreadable/non-SEM header falls back cleanly
        return volume
    if volume.space_unit == "px" and cal.ok and cal.pixel_size:
        volume.spacing["x"] = float(cal.pixel_size) * 1e6
        volume.spacing["y"] = float(cal.pixel_size_y or cal.pixel_size) * 1e6
        volume.space_unit = "um"
    if cal.crop_rows is not None and cal.crop_rows > 0:
        volume.metadata["crop_rows"] = int(cal.crop_rows)
    return volume


def batch_recipe(
    recipe_name: str,
    params: dict[str, Any] | None = None,
    *,
    steps: list[dict[str, Any]] | None = None,
    name: str | None = None,
) -> Any:
    """A ``Recipe`` for ``文件 → 批量分析`` (``vexel.batch``) built from an SEM saved method or
    automatic measurement. Chains enabled correction processing steps (``sem.<op>``), computes
    ``sem.saturation_mask``, and runs ``sem.<recipe_name>`` as step ``measure`` (matching
    ``SEM_METRICS``), with the enabled segmentation-only steps (role ``prep``: deconvolution,
    local contrast, ...) as its own ``prep``, as the window segments. Drops any single-image
    ``region`` box."""
    from vexel.engine import Recipe
    from vexel.ops.registry import get_op
    from vexel.packs.sem import analysis as sem_analysis
    from vexel.packs.sem import ops as _sem_ops  # noqa: F401 - ensures sem.* ops are registered
    from vexel.packs.sem import process as sem_process

    if recipe_name not in sem_analysis.RECIPES:
        raise ValueError(f"unknown SEM recipe {recipe_name!r}")
    recipe_steps: list[dict[str, Any]] = []
    prep: list[dict[str, Any]] = []
    cur = "source"
    for i, st in enumerate(steps or ()):
        if not st.get("enabled", True):
            continue
        op_key = str(st.get("op") or "")
        op_def = sem_process.OPS.get(op_key)
        if op_def is not None and op_def.role == "prep":
            prep.append({"op": op_key, "params": dict(st.get("params") or {})})
            continue
        if op_def is None or op_def.role != "correct":
            continue
        full_op = f"sem.{op_key}"
        spec = get_op(full_op)
        allowed = set(spec.params.model_fields)
        clean_p = {k: v for k, v in (st.get("params") or {}).items() if k in allowed}
        sid = f"prep_{i}"
        recipe_steps.append({"id": sid, "op": full_op, "inputs": {"image": cur}, "params": clean_p})
        cur = f"{sid}.image"
    recipe_steps.append({"id": "sat", "op": "sem.saturation_mask", "inputs": {"image": "source"}, "params": {}})
    meas_op = f"sem.{recipe_name}"
    meas_spec = get_op(meas_op)
    allowed_m = set(meas_spec.params.model_fields) - {"region"}
    clean_m = {k: v for k, v in (params or {}).items() if k in allowed_m}
    if prep:
        clean_m["prep"] = prep
    recipe_steps.append({
        "id": "measure",
        "op": meas_op,
        "inputs": {"image": cur, "mask": "sat.mask"},
        "params": clean_m,
        "qc": [{"metric": "has_error.max", "max": 0, "on_fail": "warn"}],
    })
    return Recipe.model_validate({
        "schema_version": 1,
        "name": name or f"sem_{recipe_name}",
        "description": "SEM: the SEM window's method or measurement on every image (文件 → 批量分析).",
        "seed": 0,
        "input": {"channel": 0, "z": 0, "channels": {}},
        "steps": recipe_steps,
    })


__all__ = ["Replay", "TABLES", "batch_recipe", "digests", "load", "open_batch_volume", "record_path", "replay", "sample", "save", "settings_schema"]
