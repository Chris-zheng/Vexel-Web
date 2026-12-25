"""Saving a fluorescence result so it can be checked and run again (docs/review_modularity.md, M1).

``save(res, csv, image_path=...)`` writes the per-cell table (``x.cells.csv``) and next to it the
run record (``x.cells.summary.json``, shape :func:`vexel.engine.provenance.run_record`):

- the image file's SHA-256 and how it was opened (projection, scene, time point, pixel size, channel names);
- the settings as run (after adapting to the image), the models used, the software;
- the outlines edited by hand, saved as label images (``x.cells.labels.tif``, ``x.cells.nuclei.tif``);
- the digest of the table.

``replay(record)`` opens the same image the same way, runs the same settings (no adapting), puts
back the edited outlines and measures again; ``check(record)`` says whether the table came out the same.
Older summaries (before the record) keep working: their extra keys are ignored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vexel.engine import provenance as prov
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo.io import FluoImage

EDITED = " + edited"


def is_edited(res: an.Result) -> bool:
    return "edited" in (res.segmentation.used or "")


def mark_edited(res: an.Result) -> None:
    """Outlines changed by hand: saved with the result, put back on replay."""
    if not is_edited(res):
        res.segmentation.used = f"{res.segmentation.used}{EDITED}"


def read_info(img: FluoImage) -> dict[str, Any]:
    """How the image was opened, enough to open it the same way again."""
    meta = img.meta or {}
    return {
        "projection": img.projection or "max",
        "scene": meta.get("scene") or None,
        "series": int(meta.get("series") or 0),
        "timepoint": int(img.timepoint),
        "pixel_size": img.pixel_size,
        "z_step": img.z_step,
        "names": list(img.names),
    }


def _labels_path(csv: Path, which: str) -> Path:
    return csv.with_suffix(".labels.tif" if which == "cells" else ".nuclei.tif")


def _write_labels(path: Path, lab: np.ndarray) -> dict[str, Any]:
    import tifffile

    dt = np.uint16 if lab.max() < 65536 else np.uint32
    axes = "ZYX" if lab.ndim == 3 else "YX"
    tifffile.imwrite(path, lab.astype(dt), imagej=dt == np.uint16, metadata={"axes": axes})
    return {"file": path.name, "sha256": prov.sha256_file(path)}


def save(res: an.Result, csv_path: str | Path, *, image_path: str | Path | None = None, workflow: str = "",
         changes: list[str] | None = None) -> Path:  # fmt: skip
    """Write the table and the run record; returns the record's path."""
    p = Path(csv_path)
    res.cells.to_csv(p, index=False)
    seg = res.segmentation
    edits = None
    if res.dims == 3:  # the 3D objects, for Fiji, napari or another program
        lab = seg.cells if seg.cells is not None else seg.nuclei
        _write_labels(_labels_path(p, "cells"), lab)
    elif is_edited(res):
        files = {}
        if seg.cells is not None:
            files["cells"] = _write_labels(_labels_path(p, "cells"), seg.cells)
        if seg.nuclei is not None:
            files["nuclei"] = _write_labels(_labels_path(p, "nuclei"), seg.nuclei)
        edits = {"labels": files, "note": seg.note}
    inputs = [prov.input_entry("image", image_path, None if image_path else res.image.channels)]
    if res.settings.flat_path and Path(res.settings.flat_path).is_file():
        inputs.append(prov.input_entry("flat_field", res.settings.flat_path))
    if res.settings.psf_source == "file" and res.settings.psf_path and Path(res.settings.psf_path).is_file():
        inputs.append(prov.input_entry("psf", res.settings.psf_path))
    record = prov.run_record(
        "fluo",
        inputs=inputs,
        settings=res.settings.to_dict(),
        outputs={"cells": prov.table_digest(res.cells)},
        models=res.summary.get("models"),
        edits=edits,
        read=read_info(res.image),
        extra={
            "workflow": workflow,
            "dims": res.dims,
            "segmentation": seg.used,
            "image": str(image_path or ""),  # the keys summaries had before the record
            "summary": res.summary,
            "adjusted": list(changes if changes is not None else (c.text() for c in res.changes)),
            "corrections": res.prep_log,
        },
    )
    out = p.with_suffix(".summary.json")
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=_json), encoding="utf-8")
    return out


def _json(v: Any) -> Any:
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return float(v)


def load(path: str | Path) -> dict[str, Any]:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    if rec.get("schema") != prov.RUN_RECORD_SCHEMA:
        raise ValueError(f"{path}: not a run record (saved before Vexel recorded runs); analyse the image again")
    if rec.get("module") != "fluo":
        raise ValueError(f"{path}: a {rec.get('module')} record, not fluorescence")
    return rec


@dataclass
class Replay:
    result: an.Result
    record: dict[str, Any]
    image_matches: bool  # the image file has the recorded contents
    differs: list[str]  # outputs whose digest differs from the record (empty: reproduced)

    @property
    def reproduced(self) -> bool:
        return self.image_matches and not self.differs


_AUX = {"flat_field": ("flat_path", "--flat", "flat-field image"), "psf": ("psf_path", "--psf", "PSF file")}


def _aux_file(rec: dict[str, Any], rp: Path, name: str, recorded: str | None, override: str | Path | None) -> Path:
    """Where a record's extra input (flat field, PSF) is now: ``override``, the recorded path, or a
    file of the same name next to the record; raises ``FileNotFoundError`` saying how to give it."""
    _key, flag, what = _AUX[name]
    if override:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(f"{p}: the {what} given for this record does not exist")
        return p
    entry = next((e for e in rec.get("inputs", [])[1:] if e.get("name") == name), {})
    candidates = [Path(recorded)] if recorded else []
    if entry.get("file"):
        candidates.append(Path(entry["file"]))
    candidates += [rp.parent / c.name for c in candidates]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"{recorded}: the {what} of this record (give its new place with {flag})")


def replay(record_path: str | Path, *, image: str | Path | None = None, flat: str | Path | None = None,
           psf: str | Path | None = None, run_model=None) -> Replay:  # fmt: skip
    """Run a saved fluorescence result again. ``image``, ``flat``, ``psf``: the image, flat-field
    image and PSF file if they have moved (otherwise also looked for next to the record)."""
    from vexel.packs.fluo.io import read

    rp = Path(record_path)
    rec = load(rp)
    entry = rec["inputs"][0]
    path = Path(image) if image else Path(entry["file"])
    if not path.is_absolute() and not path.exists():
        path = rp.parent / path
    if not path.exists():
        raise FileNotFoundError(f"{path}: the image of this record (give its new place with --image)")
    r = rec.get("read") or {}
    img = read(path, projection=r.get("projection") or "max", pixel_size=r.get("pixel_size"), z_step=r.get("z_step"),
               series=int(r.get("series") or 0), scene=r.get("scene"), timepoint=int(r.get("timepoint") or 0))  # fmt: skip
    names = r.get("names")
    if names and len(names) == img.n_channels:
        img.names = list(names)  # renamed in the window: gates and colocalisation use the names
    settings = an.Settings.from_dict(rec["settings"])
    if flat and not settings.flat_path:  # replaying must run what was recorded, not add a correction
        raise ValueError(f"{rp.name}: this result was made without a flat-field image; --flat does not apply")
    uses_psf_file = settings.psf_source == "file" and settings.decon != "none" and bool(settings.psf_path)
    if psf and not uses_psf_file:
        raise ValueError(f"{rp.name}: this result did not deconvolve with a PSF file; --psf does not apply")
    aux: dict[str, Path] = {}  # the extra inputs, found before running (a missing one would fail inside the run)
    if settings.flat_path:
        aux["flat_field"] = found = _aux_file(rec, rp, "flat_field", settings.flat_path, flat)
        settings.flat_path = str(found)
    if uses_psf_file:
        aux["psf"] = found = _aux_file(rec, rp, "psf", settings.psf_path, psf)
        settings.psf_path = str(found)
    runner = an.run_3d if rec.get("dims") == 3 else an.run
    res = runner(img, settings, adapt_to_image=False, run_model=run_model)
    edits = rec.get("edits") or {}
    if edits.get("labels"):
        import tifffile

        lab = {k: tifffile.imread(rp.parent / v["file"]) for k, v in edits["labels"].items()}
        cells, nuclei = lab.get("cells"), lab.get("nuclei")
        if cells is None:  # nuclei only
            cells, nuclei = nuclei, None
        res = an.remeasure(res, cells, nuclei, note=edits.get("note") or "")
        mark_edited(res)
    got = {"cells": prov.table_digest(res.cells)}
    differs = prov.compare_outputs(rec, got)
    for entry_aux in rec["inputs"][1:]:
        name = entry_aux.get("name", "aux")
        if entry_aux.get("sha256") and (name in aux or (name not in _AUX and entry_aux.get("file"))):
            ap = aux.get(name) or Path(entry_aux["file"])
            if not ap.is_file() or prov.content_sha256(ap) != entry_aux["sha256"]:
                differs.append(f"input:{name}")
    return Replay(res, rec, prov.content_sha256(path) == entry.get("sha256"), differs)


def batch_recipe(
    settings: dict[str, Any],
    n_channels: int,
    workflow: str = "cells",
    name: str = "fluo_window",
    *,
    names: list[str] | tuple[str, ...] | None = None,
    z: int | str = 0,
) -> Any:
    """A recipe that runs ``fluo.analyze`` (or ``fluo.analyze_3d`` when ``z == "3d"``) with the
    window's ``settings`` (``Settings.to_dict()``) on every channel of each image (at most 8;
    ``workflow`` is recorded with the results), for 文件 → 批量分析 (``vexel.batch``).

    ``names`` carries renamed channel names from the window so gates and colocalisation match.
    ``z`` selects a single plane (int), ``"max"`` / ``"mean"`` projection across Z, or ``"3d"``
    for full 3D z-stack segmentation and measurement. A box chosen on one image (``region``) is
    dropped: it belongs to that image.
    """
    from vexel.engine import Recipe
    from vexel.packs.fluo.ops import EXTRA

    n = max(1, min(int(n_channels), len(EXTRA) + 1))
    extra = EXTRA[: n - 1]
    params = dict(settings)
    params.pop("region", None)
    step_params: dict[str, Any] = {"workflow": workflow, "settings": params}
    if names:
        clean_names = [str(x) for x in list(names)[:n]]
        if len(clean_names) == n:
            step_params["names"] = clean_names
    is_3d = z == "3d"
    return Recipe.model_validate({
        "schema_version": 1, "name": name, "seed": 0,
        "description": "Fluorescence: the fluorescence window's settings on every image (文件 → 批量分析).",
        "input": {"channel": 0, "z": 0 if is_3d else z, "channels": {c: i + 1 for i, c in enumerate(extra)}},
        "steps": [{"id": "fluo", "op": "fluo.analyze_3d" if is_3d else "fluo.analyze",
                   "inputs": {"image": "source", **{c: f"source.{c}" for c in extra}},
                   "params": step_params,
                   "qc": [{"metric": "n_cells" if is_3d else "n_cells.min", "min": 1, "on_fail": "warn"}]}],
    })  # fmt: skip


def sample(folder: str | Path) -> Path:
    """A synthetic four-channel image (DAPI, Actin, GFP, Cy5) to try the module on."""
    from vexel.packs.fluo.io import from_array, write_ome_tiff
    from vexel.synthetic.fluo import NAMES, cells_image

    arr, _ = cells_image(160, 10, seed=7)
    return write_ome_tiff(Path(folder) / "sample_fluo.ome.tif", from_array(arr, list(NAMES)))


def settings_schema() -> dict[str, Any]:
    from pydantic import TypeAdapter

    return TypeAdapter(an.Settings).json_schema()


__all__ = ["Replay", "batch_recipe", "is_edited", "load", "mark_edited", "read_info", "replay", "sample", "save", "settings_schema"]
