"""Training bundles: annotated images packed for a training job (``data.bundles``).

A bundle is a zip:

- ``bundle.json``: ``{"format": "vexel-train-bundle/1", "task", "heads", "license",
  "customer", "source", "samples": [{"file", "heads": [names annotated in it], "note"}]}``;
- ``samples/NNNN.npz``: ``image`` (float32, the recorded grey levels: (H, W), or (C, H, W) for a
  task with C input channels) and one
  ``labels_<head>`` (int32 instances, 0 = background) for each head annotated in that sample.

A head missing from a sample is "not annotated" (no loss for it there), not "no objects": a
person who corrected droplet outlines has said nothing about the cells. Bundles carry no
pixel-size requirement; the training data must simply be at the scale the model will see.

Sources: ``from_run`` takes the frames of a reviewed droplet run whose outlines a person
corrected (``corrections.json``; the corrected labels are the annotation), ``write`` takes any
images and label maps (for instance converted from another annotation tool).
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "vexel-train-bundle/1"


class BundleError(ValueError):
    pass


@dataclass
class Sample:
    image: np.ndarray
    labels: dict[str, np.ndarray]  # head -> instances; only the annotated heads
    note: str = ""


@dataclass
class Bundle:
    task: str
    heads: list[str]
    license: str
    customer: bool
    samples: list[Sample] = field(default_factory=list)
    source: str = ""


def write(path: str | Path, bundle: Bundle) -> str:
    """Write ``bundle`` as a zip; returns its SHA-256 (what a job's ``data.bundles`` needs)."""
    from vexel.train.tasks import TASKS

    if bundle.task not in TASKS:
        raise BundleError(f"task: one of {', '.join(TASKS)}")
    heads = list(TASKS[bundle.task].heads)
    channels = TASKS[bundle.task].channels
    if not bundle.license.strip():
        raise BundleError("license: required")
    if not bundle.samples:
        raise BundleError("no samples")
    meta: dict[str, Any] = {"format": FORMAT, "task": bundle.task, "heads": heads, "license": bundle.license, "customer": bundle.customer,
                            "source": bundle.source, "samples": []}  # fmt: skip
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, s in enumerate(bundle.samples, start=1):
            img = np.asarray(s.image, np.float32)
            if channels == 1 and img.ndim != 2:
                raise BundleError(f"sample {i}: the image must be 2-D (one grey channel)")
            if channels > 1 and (img.ndim != 3 or img.shape[0] != channels):
                raise BundleError(f"sample {i}: the image must be ({channels}, H, W): task {bundle.task} has {channels} channels")
            unknown = set(s.labels) - set(heads)
            if unknown or not s.labels:
                raise BundleError(f"sample {i}: heads must be some of {heads}" + (f", not {sorted(unknown)}" if unknown else ""))
            arrays = {"image": img}
            for h, lab in s.labels.items():
                if lab.shape != img.shape[-2:]:
                    raise BundleError(f"sample {i}: labels_{h} is {lab.shape}, the image {img.shape}")
                arrays[f"labels_{h}"] = np.asarray(lab, np.int32)
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            name = f"samples/{i:04d}.npz"
            zf.writestr(name, buf.getvalue())
            meta["samples"].append({"file": name, "heads": sorted(s.labels), "note": s.note})
        zf.writestr("bundle.json", json.dumps(meta, indent=1, ensure_ascii=False))
    return sha256(path)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: str | Path, expect_sha256: str | None = None, task: str | None = None) -> Bundle:
    path = Path(path)
    if expect_sha256 is not None and sha256(path) != expect_sha256:
        raise BundleError(f"{path.name}: SHA-256 does not match the job")
    with zipfile.ZipFile(path) as zf:
        meta = json.loads(zf.read("bundle.json"))
        if meta.get("format") != FORMAT:
            raise BundleError(f"{path.name}: not a {FORMAT} bundle")
        if task is not None and meta.get("task") != task:
            raise BundleError(f"{path.name}: a {meta.get('task')} bundle, the job trains {task}")
        samples = []
        for s in meta["samples"]:
            with np.load(io.BytesIO(zf.read(s["file"]))) as z:
                samples.append(Sample(z["image"].astype(np.float32), {h: z[f"labels_{h}"].astype(np.int32) for h in s["heads"]}, s.get("note", "")))
    return Bundle(meta["task"], meta["heads"], meta["license"], bool(meta.get("customer")), samples, meta.get("source", ""))


def from_run(run_dir: str | Path, *, license: str, customer: bool, frames: list[int] | None = None) -> Bundle:
    """The frames of a reviewed droplet run where a person corrected droplet outlines or cell
    positions (or ``frames``): the corrected outlines are the droplet annotation (a person
    looking at a frame checks its outlines); cells are annotated only in frames where their
    positions were corrected."""
    from vexel.engine.review import FrameInspector

    ins = FrameInspector(run_dir)
    rv = ins.review
    if rv is None:
        raise BundleError("the run's recipe has no review section")
    edits = ins.corrections.label_edits()
    marks_edited = set(edits.get(rv.marks, {})) if rv.marks else set()
    edited = sorted(set(edits.get(rv.labels, {})) | marks_edited)  # outlines or cell positions corrected
    frames = edited if frames is None else frames
    if not frames:
        raise BundleError("no corrected frames: correct the droplet outlines or cell positions of some frames in the review window first")
    samples = []
    for t in frames:
        image, labels, marks = ins.view(t)
        lab = {"droplets": np.asarray(labels, np.int32)}
        if marks is not None and t in marks_edited:
            lab["cells"] = np.asarray(marks, np.int32)
        samples.append(Sample(np.asarray(image, np.float32), lab, f"frame {t}"))
    recipe = json.loads((Path(run_dir) / "recipe.json").read_text(encoding="utf-8")).get("name", "")
    return Bundle("droplet_cells", ["droplets", "cells"], license, customer, samples, f"run {Path(run_dir).name} ({recipe}), corrected frames {frames}")


def crops(bundle: Bundle, size: int, rng: np.random.Generator, per_sample: int) -> list[tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Random ``size`` x ``size`` crops for training. Images smaller than that are mirrored at
    their edges, labels too (the mirrored objects are objects of their own: an image of a
    narrow channel stays consistent, mirrored droplets are not taught as background)."""
    out = []
    for s in bundle.samples:
        img = s.image  # (H, W) or (C, H, W)
        H, W = img.shape[-2:]
        ph, pw = max(0, size - H), max(0, size - W)
        labs = dict(s.labels)
        if ph or pw:
            img = np.pad(img, ((0, 0),) * (img.ndim - 2) + ((0, ph), (0, pw)), mode="symmetric")
            for h, lab in labs.items():
                big = np.pad(lab, ((0, ph), (0, pw)), mode="symmetric")
                copy = np.ones(big.shape, bool)
                copy[: lab.shape[0], : lab.shape[1]] = False
                big[copy & (big > 0)] += int(lab.max())  # mirrored copies get new numbers
                labs[h] = big
            # several mirror passes (an image under half the crop) repeat numbers: renumber connected pieces
            from scipy import ndimage as ndi

            for h, lab in labs.items():
                out_lab = np.zeros_like(lab)
                n = 0
                for i, sl in enumerate(ndi.find_objects(lab), start=1):
                    if sl is None:
                        continue
                    pieces, k = ndi.label(lab[sl] == i)
                    m = pieces > 0
                    out_lab[sl][m] = pieces[m] + n
                    n += k
                labs[h] = out_lab
        for _ in range(per_sample):
            y = int(rng.integers(0, img.shape[-2] - size + 1))
            x = int(rng.integers(0, img.shape[-1] - size + 1))
            out.append((img[..., y : y + size, x : x + size], {h: lab[y : y + size, x : x + size] for h, lab in labs.items()}))
    return out


__all__ = ["FORMAT", "Bundle", "BundleError", "Sample", "crops", "from_run", "read", "sha256", "write"]
