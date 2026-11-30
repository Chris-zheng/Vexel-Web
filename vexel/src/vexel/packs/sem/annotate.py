"""Particle annotations from SEM records, for training (``vexel.train.bundle``).

A particle measurement becomes an annotation when a person corrected its particles
(``AnalysisSpec.edits``) or marked it as checked (``AnalysisSpec.checked``): the image the
measurement ran on (after the record's processing) and its final particles, inside the
measurement's region. Particles cut by the region's edge are kept (the network learns that a
cut particle is still a particle); the region edge itself is the sample's edge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def annotated(ms: Any) -> list[Any]:
    """The record's particle measurements that are annotations."""
    return [a for a in ms.analyses if a.recipe == "particles" and (a.edits or a.checked)]


def particle_labels(spec: Any, image: np.ndarray, mask: np.ndarray | None = None, crop_rows: int | None = None) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Final particles (labels of the region) of a particle measurement, as its measurement
    sees them: the threshold or model, then the corrections."""
    from vexel.packs.sem.analysis import RECIPES, region_of
    from vexel.packs.sem.corrections import apply
    from vexel.packs.sem.objects import particles
    from vexel.packs.sem.process import IMAGE_DTYPE

    p = RECIPES["particles"].resolve(spec.params)
    X0, Y0, X1, Y1 = region_of(spec, image.shape, crop_rows)
    a = np.asarray(image[Y0:Y1, X0:X1], IMAGE_DTYPE)
    m = None if mask is None else mask[Y0:Y1, X0:X1]
    if p.get("model"):
        from vexel.plugins import load_model

        labels = load_model(p["model"]).instances(np.asarray(a, np.float32), 0)
        if m is not None:
            labels = np.where(m, 0, labels)
    else:
        labels = particles(a, feature=p["feature"], threshold=p["threshold"], split=p["split"], min_diameter=p["min_diameter"],
                           smooth=p["smooth"], mask=m)["labels"]  # fmt: skip
    if spec.edits:
        labels, _ = apply(labels, spec.edits, (X0, Y0))
    return np.asarray(labels, np.int32), (X0, Y0, X1, Y1)


def samples(ms: Any, image: np.ndarray, name: str = "") -> list[Any]:
    """Training samples from one record (its image already loaded)."""
    from vexel.packs.sem import measure_io
    from vexel.train.bundle import Sample

    res = measure_io.processed(ms, image)
    out = []
    for spec in annotated(ms):
        labels, (X0, Y0, X1, Y1) = particle_labels(spec, res.analysis, res.mask, ms.image.get("crop_rows"))
        note = f"{name} A{spec.id} region {[X0, Y0, X1, Y1]}, {len(spec.edits)} correction(s)" + (", checked" if spec.checked else "")
        out.append(Sample(np.asarray(res.analysis[Y0:Y1, X0:X1], np.float32), {"particles": labels}, note.strip()))
    return out


def bundle_from_files(paths: list[str | Path], out: str | Path, *, license: str, customer: bool, use_ocr: bool = True) -> tuple[str, int]:
    """A ``sem_particles`` bundle from the records of these images. Returns (SHA-256, samples)."""
    from vexel.packs.sem import calibrate as semcal
    from vexel.packs.sem import measure_io
    from vexel.train.bundle import Bundle, BundleError, write

    all_samples = []
    for f in paths:
        path = Path(f)
        cal = semcal.for_file(path, use_ocr=use_ocr)
        ms = measure_io.load_record(cal.sha256)
        if ms is None or not annotated(ms):
            continue
        all_samples += samples(ms, semcal.load_image(path), path.name)
    if not all_samples:
        raise BundleError("no corrected or checked particle measurements in these images' records")
    sha = write(out, Bundle("sem_particles", ["particles"], license, customer, all_samples, f"SEM records of {len(paths)} image(s)"))
    return sha, len(all_samples)


__all__ = ["annotated", "bundle_from_files", "particle_labels", "samples"]
