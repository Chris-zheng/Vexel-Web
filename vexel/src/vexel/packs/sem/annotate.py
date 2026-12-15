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
    sees them: on its preprocessed region (``analysis.analysis_input``), the threshold or model,
    then the corrections."""
    got = particle_annotation(spec, image, mask, crop_rows)
    return got[0], got[3]


def particle_annotation(spec: Any, image: np.ndarray, mask: np.ndarray | None = None,
                        crop_rows: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:  # fmt: skip
    """(labels, class of each particle (index = label), painted background (bool), region) of a
    particle measurement after its corrections (``particle_labels``)."""
    got, box = particle_review(spec, image, mask, crop_rows)
    return np.asarray(got.labels, np.int32), got.classes, got.background, box


def base_reviewed(spec: Any) -> bool:
    """The measurement's own outlines (before corrections) come from a person: imported ground
    truth, or an empty region outlined by hand (``label_source``)."""
    return bool(spec.outlines)


def particle_review(spec: Any, image: np.ndarray, mask: np.ndarray | None = None,
                    crop_rows: int | None = None) -> tuple[Any, tuple[int, int, int, int]]:  # fmt: skip
    """(``corrections.Applied`` with ``reviewed``: which particles a person drew, changed or
    confirmed, region) of a particle measurement after its corrections."""
    from vexel.packs.sem.analysis import RECIPES, analysis_input, particle_base_labels, particle_classes
    from vexel.packs.sem.corrections import apply_full
    from vexel.packs.sem.objects import particles

    p = RECIPES["particles"].resolve(spec.params)
    a, m, (X0, Y0, X1, Y1) = analysis_input(spec, image, mask, crop_rows)  # with the measurement's own preprocessing

    labels, _centres = particle_base_labels(a, m, p, outlines=spec.outlines, origin=(X0, Y0))  # the same way as the measurement (model, bright edge, ring)
    if labels is None:
        labels = particles(a, feature=p["feature"], threshold=p["threshold"], split=p["split"], min_diameter=p["min_diameter"],
                           smooth=p["smooth"], mask=m)["labels"]  # fmt: skip
    _names, cats, _bg = particle_classes(a, labels, p, spec)
    got = apply_full(labels, spec.edits, (X0, Y0), cats, base_reviewed=base_reviewed(spec))
    return got, (X0, Y0, X1, Y1)


UNREVIEWED_WEIGHT = 0.5  # training weight of particles found automatically that nobody changed or confirmed
REVIEW_MARGIN = 2  # px around an unreviewed particle that get its weight too (its outline is what is uncertain)


def unreviewed_ids(labels: np.ndarray, reviewed: np.ndarray | None) -> list[int]:
    """Labels of the particles nobody reviewed (``corrections.Applied.reviewed``)."""
    if reviewed is None:
        return []
    n = int(labels.max()) if labels.size else 0
    return [k for k in range(1, n + 1) if k < len(reviewed) and not reviewed[k]]


def weight_map(labels: np.ndarray, reviewed: np.ndarray | None) -> np.ndarray | None:
    """(H, W) float32 training weights: ``UNREVIEWED_WEIGHT`` on unreviewed particles and
    ``REVIEW_MARGIN`` px around them, 1 elsewhere; None when every particle was reviewed."""
    from scipy import ndimage as ndi

    ids = unreviewed_ids(labels, reviewed)
    if not ids:
        return None
    m = np.isin(labels, ids)
    if REVIEW_MARGIN:
        m = ndi.binary_dilation(m, iterations=REVIEW_MARGIN) & ~((labels > 0) & ~np.isin(labels, ids))
    w = np.ones(labels.shape, np.float32)
    w[m] = UNREVIEWED_WEIGHT
    return w


def review_counts(spec: Any, image: np.ndarray, mask: np.ndarray | None = None, crop_rows: int | None = None) -> tuple[int, int]:
    """(particles in the measurement, of them reviewed by a person)."""
    got, _box = particle_review(spec, image, mask, crop_rows)
    n = int(got.labels.max()) if got.labels.size else 0
    rev = got.reviewed if got.reviewed is not None else np.zeros(n + 1, bool)
    return n, int(rev[1 : n + 1].sum())


UNKNOWN = -1  # class maps: not annotated (no loss there)


def class_map(labels: np.ndarray, classes: np.ndarray, background: np.ndarray, complete: bool) -> np.ndarray:
    """(H, W) int16: 0 background, k the class of the particle there, ``UNKNOWN`` where nobody
    said (only in a region not marked complete: in a complete one everything else is background)."""
    out = np.full(labels.shape, 0 if complete else UNKNOWN, np.int16)
    out[background] = 0
    inside = labels > 0
    out[inside] = np.asarray(classes, np.int16)[np.clip(labels[inside], 0, len(classes) - 1)]
    return out


def usable(spec: Any) -> str:
    """How a training region can be used: "complete" (every particle outlined: trains and can be
    held back for testing), "partial" (background painted somewhere: its particles and the painted
    background train, the rest of it is unknown; never held back) or "" (not yet)."""
    if spec.checked:
        return "complete"
    if any(e.get("kind") == "background" for e in spec.edits or []):
        return "partial"
    return ""


def _region_image(spec: Any, res: Any, ms: Any) -> np.ndarray:
    """A measurement's region as it segments it (the image a model trained on it will be given)."""
    from vexel.packs.sem.analysis import analysis_input

    return np.asarray(analysis_input(spec, res.seg, res.mask, ms.image.get("crop_rows"))[0], np.float32)


def samples(ms: Any, image: np.ndarray, name: str = "") -> list[Any]:
    """Training samples from one record (its image already loaded)."""
    from vexel.packs.sem import measure_io
    from vexel.train.bundle import Sample

    res = measure_io.processed(ms, image)
    out = []
    for spec in annotated(ms):
        labels, (X0, Y0, X1, Y1) = particle_labels(spec, res.seg, res.mask, ms.image.get("crop_rows"))
        note = f"{name} A{spec.id} region {[X0, Y0, X1, Y1]}, {len(spec.edits)} correction(s)" + (", checked" if spec.checked else "")
        out.append(Sample(_region_image(spec, res, ms), {"particles": labels}, note.strip()))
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




# -- training regions (ROIs): every particle inside outlined ------------------------------------
#
# A training region is a particle measurement limited to a box (``AnalysisSpec.purpose ==
# "train"``): pre-filled by the current method or model, corrected with the correction tools,
# and marked complete (``checked``) once every particle inside is outlined. Inside a complete
# region, whatever is not a particle is background - so the region is a full answer, unlike a
# few particles outlined here and there in a large image.


def train_rois(ms: Any) -> list[Any]:
    """The record's training regions, in the order they were drawn."""
    return [a for a in ms.analyses if a.recipe == "particles" and a.purpose == "train"]


TEST_FRACTION = 0.25  # with fewer than three regions, the right quarter of each is held back for testing


def label_source(spec: Any) -> str:
    """Where a region's particle labels come from (written into each training sample's note):
    outlined by hand from an empty region, imported outlines plus corrections, or the automatic
    result of a workflow kept where it was not corrected plus the person's corrections."""
    from vexel.packs.sem import outlines as O

    n = len(spec.edits)
    if spec.outlines:
        try:
            empty = int(np.asarray(O.load(spec.outlines)).max()) == 0
        except (OSError, ValueError):
            empty = False
        return f"outlined by hand ({n} outlines)" if empty else f"imported outlines + {n} corrections"
    how = spec.params.get("model") or spec.preset or spec.recipe
    return f"automatic ({how}) kept where not corrected + {n} corrections"


def _split_samples(ms: Any, image: np.ndarray, name: str = "") -> tuple[list[Any], list[Any], list[str]]:
    """(training samples, held-back test samples, notes) from the record's training regions and
    its corrected or checked particle measurements.

    Held back, never trained on (complete regions only): with three or more complete regions, the
    one in the middle by particle count; with one or two, the right quarter of each region (when it
    is at least 96 px wide). Partial regions (some particles and painted background, the rest
    unknown) and corrected measurements of the whole image train only.

    With two or more classes (``ms.classes``), or a partial region, each sample also has a class
    map (``class_map``: -1 unknown, 0 background, k a class)."""
    from vexel.packs.sem import classes as C
    from vexel.packs.sem import measure_io
    from vexel.train.bundle import Sample

    res = measure_io.processed(ms, image)
    crop = ms.image.get("crop_rows")
    multi = len(C.names(ms)) >= 2
    rois = [a for a in train_rois(ms) if usable(a)]
    train, test, notes = [], [], []
    per, partial = [], []
    review: dict[int, Any] = {}
    for spec in rois:
        got, _box = particle_review(spec, res.seg, res.mask, crop)
        labels, cls, bg = np.asarray(got.labels, np.int32), got.classes, got.background
        review[id(labels)] = got.reviewed
        img = _region_image(spec, res, ms)
        complete = usable(spec) == "complete"
        cmap = class_map(labels, cls, bg, complete) if (multi or not complete) else None
        row = (spec, labels, img, int(len(np.unique(labels)) - 1), cmap)
        (per if complete else partial).append(row)

    def sample(img: np.ndarray, labels: np.ndarray, cmap: np.ndarray | None, note: str, reviewed: Any = None, held: bool = False) -> Any:
        """A training sample (unreviewed particles weighted down), or a held-back one (``held``:
        its unreviewed particles are left out of the scores)."""
        smp = Sample(img, {"particles": labels}, note, {"particles": cmap} if cmap is not None else {})
        if held:
            smp.ignore = {"particles": unreviewed_ids(labels, reviewed)}
        else:
            w = weight_map(labels, reviewed)
            if w is not None:
                smp.weights = {"particles": w}
        return smp

    if len(per) >= 3:
        order = sorted(range(len(per)), key=lambda i: per[i][3])
        held = order[len(order) // 2]
        for i, (spec, labels, img, n, cmap) in enumerate(per):
            smp = sample(img, labels, cmap, f"{name} 训练区域 A{spec.id} ({n} particles; labels: {label_source(spec)})".strip(),
                         review[id(labels)], held=i == held)  # fmt: skip
            (test if i == held else train).append(smp)
        notes.append(f"held back: training region A{per[held][0].id} ({per[held][3]} particles)")
    else:
        for spec, labels, img, n, cmap in per:
            w = labels.shape[1]
            cut = int(round(w * (1 - TEST_FRACTION))) if w >= 96 else w
            src = label_source(spec)
            rv = review[id(labels)]
            train.append(sample(img[:, :cut], labels[:, :cut], None if cmap is None else cmap[:, :cut], f"{name} 训练区域 A{spec.id} left (labels: {src})".strip(),
                                rv))  # fmt: skip
            if cut < w:
                test.append(sample(img[:, cut:], labels[:, cut:], None if cmap is None else cmap[:, cut:],
                                   f"{name} 训练区域 A{spec.id} right quarter (labels: {src})".strip(), rv, held=True))  # fmt: skip
        if per:
            notes.append("held back: the right quarter of each training region")
    for spec, labels, img, n, cmap in partial:
        known = int((cmap >= 0).sum()) if cmap is not None else labels.size
        train.append(sample(img, labels, cmap, f"{name} 训练区域 A{spec.id} partial ({n} particles, {known / labels.size:.0%} annotated; "
                                               f"labels: {label_source(spec)})".strip(), review[id(labels)]))  # fmt: skip
    if partial:
        notes.append(f"{len(partial)} partial region(s) train only: the unmarked part of them is left out")
    others = [a for a in annotated(ms) if a.purpose != "train"]
    for spec in others:
        got, _box = particle_review(spec, res.seg, res.mask, crop)
        labels = np.asarray(got.labels, np.int32)
        cmap = class_map(labels, got.classes, got.background, True) if multi else None
        train.append(sample(_region_image(spec, res, ms), labels, cmap, f"{name} A{spec.id} corrected".strip(), got.reviewed))
    unrev = sum(len(t.ignore.get("particles", [])) for t in test)
    if unrev:
        notes.append(f"{unrev} particle(s) in the held-back data were found automatically and not reviewed: left out of the test")
    if any(t.weights for t in train):
        notes.append(f"particles found automatically and not reviewed train with weight {UNREVIEWED_WEIGHT}")
    return train, test, notes


def classical_params(spec: Any) -> dict[str, Any]:
    """The classical way of finding a region's particles (its own method and settings, without a
    model): the baseline a new model is compared with."""
    from vexel.packs.sem.analysis import RECIPES

    return RECIPES["particles"].resolve({k: v for k, v in (spec.params if spec is not None else {}).items() if k != "model"})


def classical_labels(image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """The particles the classical method (``classical_params``) finds in ``image``."""
    from vexel.packs.sem.analysis import RECIPES, particle_base_labels
    from vexel.packs.sem.objects import particles

    cp = RECIPES["particles"].resolve({k: v for k, v in params.items() if k != "model"})
    lab, _c = particle_base_labels(np.asarray(image, np.float32), None, cp)
    if lab is None:
        lab = particles(np.asarray(image, np.float32), feature=cp["feature"], threshold=cp["threshold"], split=cp["split"],
                        min_diameter=cp["min_diameter"], smooth=cp["smooth"])["labels"]  # fmt: skip
    return np.asarray(lab, np.int32)


def _region_items(ms: Any, image: np.ndarray) -> list[dict[str, Any]]:
    """Every usable training region and corrected particle measurement of a record, whole (no
    held-back part), for the training set (``vexel.train.trainset``): ``id``, ``box`` (image
    pixels), ``image``, ``labels``, ``classes`` (class map or None; class numbers of ``ms``),
    ``reviewed`` (per label), ``complete`` (can be a test region), ``objects``, ``source`` and
    ``classical`` (the classical method's settings, for the baseline)."""
    from vexel.packs.sem import classes as C
    from vexel.packs.sem import measure_io

    res = measure_io.processed(ms, image)
    crop = ms.image.get("crop_rows")
    multi = len(C.names(ms)) >= 2
    out = []
    specs = [a for a in train_rois(ms) if usable(a)] + [a for a in annotated(ms) if a.purpose != "train"]
    for spec in specs:
        got, box = particle_review(spec, res.seg, res.mask, crop)
        labels = np.asarray(got.labels, np.int32)
        complete = spec.purpose != "train" or usable(spec) == "complete"
        cmap = class_map(labels, got.classes, got.background, complete) if (multi or not complete) else None
        out.append({"id": spec.id, "box": [int(v) for v in box], "image": _region_image(spec, res, ms), "labels": labels, "classes": cmap,
                    "reviewed": np.asarray(got.reviewed, bool), "complete": spec.purpose == "train" and complete,
                    "objects": int(len(np.unique(labels)) - 1), "source": label_source(spec) if spec.purpose == "train" else "corrected measurement",
                    "classical": {k: v for k, v in classical_params(spec).items() if isinstance(v, (int, float, str, bool)) or v is None}})  # fmt: skip
    return out


def region_items(ms: Any, image: np.ndarray) -> list[dict[str, Any]]:
    """``_region_items`` at the record's pixel size (``analysis.pixel_size_of``)."""
    from vexel.packs.sem.analysis import pixel_size_of

    with pixel_size_of(getattr(ms.scale, "pixel_size", None)):
        return _region_items(ms, image)


def split_samples(ms: Any, image: np.ndarray, name: str = "") -> tuple[list[Any], list[Any], list[str]]:
    """``_split_samples`` at the record's pixel size (``analysis.pixel_size_of``)."""
    from vexel.packs.sem.analysis import pixel_size_of

    with pixel_size_of(getattr(ms.scale, "pixel_size", None)):
        return _split_samples(ms, image, name)


def missing_candidates(spec: Any, image: np.ndarray, mask: np.ndarray | None = None, crop_rows: int | None = None,
                       min_diameter: float = 6.0) -> list[tuple[float, float]]:  # fmt: skip
    """Objects in a training region that an independent segmentation finds but nobody outlined
    (centres, image pixels): candidates for 可能漏圈. The second opinion is the plain grey
    threshold of both polarities and the bright-edge watershed, so a particle missed by the method
    that pre-filled the region still shows up."""
    import math

    from scipy import ndimage as ndi

    from vexel.packs.sem.objects import particles
    from vexel.packs.sem.segment import edge_labels

    from vexel.packs.sem.analysis import analysis_input

    labels, _region = particle_labels(spec, image, mask, crop_rows)
    a, m, (X0, Y0, X1, Y1) = analysis_input(spec, image, mask, crop_rows)  # the same image the measurement segments
    covered = ndi.binary_dilation(labels > 0, iterations=2)
    min_area = math.pi * (min_diameter / 2) ** 2
    found: list[tuple[float, float]] = []
    opinions = []
    for feature in ("bright", "dark"):
        try:
            opinions.append(particles(a, feature=feature, split=True, min_diameter=min_diameter, mask=m)["labels"])
        except ValueError:
            pass
    try:
        opinions.append(edge_labels(a, min_diameter=max(min_diameter, 8.0), mask=m))
    except ValueError:
        pass
    for lab in opinions:
        for k, sl in enumerate(ndi.find_objects(lab), start=1):
            if sl is None:
                continue
            obj = lab[sl] == k
            area = int(obj.sum())
            if area < min_area or area > 0.5 * lab.size:
                continue
            if float(covered[sl][obj].mean()) > 0.3:
                continue
            cy, cx = ndi.center_of_mass(obj)
            x, y = cx + sl[1].start + X0, cy + sl[0].start + Y0
            if all(math.hypot(x - fx, y - fy) > min_diameter for fx, fy in found):
                found.append((float(x), float(y)))
    return found


def evaluate(pred: np.ndarray, truth: np.ndarray, iou: float = 0.5, ignore: Any = None, detail: bool = False) -> dict[str, Any]:
    """Objects found against the outlined truth: matched when their overlap (IoU) is at least
    ``iou``. Precision, recall, F1, the mean IoU of the matches and the median relative error of
    the equivalent diameter of matched objects.

    ``ignore``: truth labels left out (particles nobody reviewed): they are not counted as missed,
    and a found object matching one, or lying mostly on them, is not counted as a false detection.
    ``detail``: also ``"truth_objects"`` [(y, x, matched)] and ``"found_objects"`` [(y, x, is_match)]
    of the counted objects (centres in pixels), for ``vexel.train.gate``."""
    import math

    pred = np.asarray(pred, np.int64)
    truth = np.asarray(truth, np.int64)
    ign = {int(k) for k in (ignore or []) if int(k) > 0}
    if ign:
        on_ignored = np.isin(truth, sorted(ign))
    np_, nt = int(pred.max()), int(truth.max())
    if nt == 0 and np_ == 0:
        out0: dict[str, Any] = {"precision": 1.0, "recall": 1.0, "f1": 1.0, "mean_iou": 1.0, "diameter_error": 0.0, "objects": 0}
        return out0 | ({"truth_objects": [], "found_objects": []} if detail else {})
    both = (pred > 0) & (truth > 0)
    pairs, counts = np.unique(pred[both] * (nt + 1) + truth[both], return_counts=True)
    area_p = np.bincount(pred.ravel(), minlength=np_ + 1)
    area_t = np.bincount(truth.ravel(), minlength=nt + 1)
    cand = []
    for key, inter in zip(pairs, counts):
        i, j = int(key // (nt + 1)), int(key % (nt + 1))
        union = area_p[i] + area_t[j] - inter
        cand.append((inter / union, i, j))
    cand.sort(reverse=True)
    used_p, used_t, ious, derr = set(), set(), [], []
    match_of_p: dict[int, int] = {}
    for v, i, j in cand:
        if v < iou or i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        match_of_p[i] = j
        if j in ign:
            continue
        ious.append(v)
        dp, dt = 2 * math.sqrt(area_p[i] / math.pi), 2 * math.sqrt(area_t[j] / math.pi)
        derr.append(abs(dp - dt) / dt)
    skip_p: set[int] = set()
    if ign:
        on = np.bincount(pred[on_ignored].ravel(), minlength=np_ + 1)
        skip_p = {i for i in range(1, np_ + 1) if area_p[i] and (match_of_p.get(i) in ign or (i not in match_of_p and on[i] * 2 > area_p[i]))}
    tp = len(ious)
    n_pred = int((area_p[1:] > 0).sum()) - len(skip_p)
    n_true = int(sum(1 for j in range(1, nt + 1) if area_t[j] > 0 and j not in ign))
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_true if n_true else 0.0
    out = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
           "mean_iou": float(np.mean(ious)) if ious else 0.0, "diameter_error": float(np.median(derr)) if derr else 0.0,
           "objects": n_true, "found": n_pred}  # fmt: skip
    if detail:
        from scipy import ndimage as ndi

        matched_t = {j for i, j in match_of_p.items()}
        t_ids = [j for j in range(1, nt + 1) if area_t[j] > 0 and j not in ign]
        p_ids = [i for i in range(1, np_ + 1) if area_p[i] > 0 and i not in skip_p]
        tc = ndi.center_of_mass(np.ones_like(truth), truth, t_ids) if t_ids else []
        pc = ndi.center_of_mass(np.ones_like(pred), pred, p_ids) if p_ids else []
        out["truth_objects"] = [(float(c[0]), float(c[1]), j in matched_t) for j, c in zip(t_ids, tc)]
        out["found_objects"] = [(float(c[0]), float(c[1]), i in match_of_p and match_of_p[i] not in ign) for i, c in zip(p_ids, pc)]
    return out


__all__ = ["classical_labels", "classical_params", "region_items", "REVIEW_MARGIN", "TEST_FRACTION", "UNKNOWN", "UNREVIEWED_WEIGHT", "annotated", "base_reviewed", "particle_review", "review_counts",
           "unreviewed_ids", "weight_map", "bundle_from_files", "class_map", "evaluate", "missing_candidates", "particle_annotation",
           "particle_labels", "samples", "split_samples", "train_rois", "usable"]
