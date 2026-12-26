"""Instance segmentation by a trained model: training targets, model output to particles, and
instance metrics. numpy / SciPy / scikit-image only (the desktop app runs this; PyTorch is only
needed to train).

The model sees a grey image and predicts three maps (``CHANNELS``):

- ``foreground``: the pixel belongs to a particle (probability);
- ``boundary``: the pixel is on a particle's outline, also where two particles touch;
- ``centre``: distance to the particle's own outline over its largest such distance (0 at the
  outline, 1 at its middle): touching particles have separate peaks even where their union has
  one.

``to_instances`` turns the maps into particles the way the threshold route splits touching ones
(seeds and a watershed), but the seeds are the predicted centres, so the split no longer depends
on the shape of the union. Everything after that (sizes, shapes, classes, distributions) is the
same deterministic code as the threshold route.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np

CHANNELS = ("foreground", "boundary", "centre")


def targets(labels: np.ndarray) -> np.ndarray:
    """(3, H, W) float32 training targets from an instance label map."""
    from scipy import ndimage as ndi
    from skimage.segmentation import find_boundaries

    fg = labels > 0
    boundary = find_boundaries(labels, mode="inner") & fg
    centre = np.zeros(labels.shape, np.float32)
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        m = labels[sl] == i
        d = ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        top = d.max()
        if top > 0:
            centre[sl][m] = (d[m] / top).astype(np.float32)
    return np.stack([fg.astype(np.float32), boundary.astype(np.float32), centre])


def to_instances(maps: np.ndarray, *, fg_threshold: float = 0.5, seed_threshold: float = 0.55,
                 min_area: int = 12, opening: int | None = None, peak_min: float = 0.75) -> np.ndarray:  # fmt: skip
    """Instance labels (int32) from predicted maps (3, H, W) in 0-1: seeds are the regions where
    the centre map is high and the boundary low; each foreground pixel goes to the seed it is
    reached from by the watershed on the centre map.

    Tiny objects (cells a few pixels wide) are outline almost everywhere: a part of the
    foreground without such a seed takes its seeds from the centre map alone, and only if that
    has none either, one seed at its centre-map maximum. A seed whose centre value never reaches
    ``peak_min`` is a dent in a larger object's centre map (a cell inside a droplet), not an object
    of its own, and is dropped. ``opening`` (iterations; default 1, 0 when ``min_area`` is under 12)
    removes one-pixel fringes."""
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    fg = maps[0] > fg_threshold
    if opening is None:
        opening = 1 if min_area >= 12 else 0
    if opening:
        fg = ndi.binary_opening(fg, iterations=opening)
    fg = ndi.binary_fill_holes(fg)
    centre = maps[2]
    markers, n = ndi.label((centre > seed_threshold) & (maps[1] < 0.5) & fg)
    if n:
        weak = _label_max(centre, markers, n) < peak_min
        weak[0] = False
        if weak.any():
            markers[weak[markers]] = 0
            markers, n = ndi.label(markers > 0)
    comp, nc = ndi.label(fg)
    if not nc:
        lab = comp
    else:
        on = markers > 0
        has = np.zeros(nc + 1, bool)
        has[comp[on]] = True
        missing = ~has
        missing[0] = False
        if missing.any():
            loose, _ = ndi.label((centre > seed_threshold) & missing[comp])
            sel = loose > 0
            markers[sel] = loose[sel] + n
            n += int(loose.max())
            has[comp[sel]] = True
            still = np.nonzero(~has[1:])[0] + 1
            if len(still):
                for k, (y, x) in enumerate(_label_argmax(centre, comp, still), start=n + 1):
                    markers[y, x] = k
                n += len(still)
            on = markers > 0
        # one seed in a blob: the blob is the object; the watershed only runs where seeds share a blob
        pairs = np.unique(comp[on].astype(np.int64) * (n + 1) + markers[on])
        seeds_per = np.bincount(pairs // (n + 1), minlength=nc + 1)
        seed_of = np.zeros(nc + 1, np.int64)
        single = seeds_per == 1
        seed_of[(pairs // (n + 1))[single[pairs // (n + 1)]]] = (pairs % (n + 1))[single[pairs // (n + 1)]]
        lab = seed_of[comp].astype(np.int32)
        shared = seeds_per > 1
        shared[0] = False
        if shared.any():
            m = shared[comp]
            boxes = ndi.find_objects(np.where(m, comp, 0))
            for c in np.nonzero(shared)[0]:
                sl = boxes[c - 1]
                region = comp[sl] == c
                sub = watershed(-centre[sl], np.where(region, markers[sl], 0), mask=region)
                lab[sl][region] = sub[region]
    if lab.any():
        area = np.bincount(lab.ravel())
        small = area < min_area
        small[0] = False
        lab[small[lab]] = 0
        keep = np.unique(lab)
        keep = keep[keep > 0]
        new = np.zeros(int(lab.max()) + 1, np.int32)
        new[keep] = np.arange(1, len(keep) + 1)
        lab = new[lab]
    return lab.astype(np.int32)


def _label_max(values: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """Largest value per label 0..n (only labelled pixels are read: fast on large images)."""
    on = labels > 0
    out = np.full(n + 1, -np.inf, np.float64)
    np.maximum.at(out, labels[on], values[on])
    return out


def _label_argmax(values: np.ndarray, labels: np.ndarray, which: np.ndarray) -> list[tuple[int, int]]:
    """(row, column) of the largest value in each of the labels ``which``."""
    keep = np.zeros(int(labels.max()) + 1, bool)
    keep[which] = True
    idx = np.flatnonzero(keep[labels])
    lab, val = labels.ravel()[idx], values.ravel()[idx]
    order = np.lexsort((-val, lab))
    first = order[np.r_[True, lab[order][1:] != lab[order][:-1]]]
    best = dict(zip(lab[first].tolist(), idx[first].tolist()))
    return [divmod(best[int(c)], labels.shape[1]) for c in which]


@dataclass(frozen=True)
class InstanceScore:
    """Object-level agreement of a label map with the truth (objects touching the image border
    are left out on both sides, as in the measurement: ISO 13322-1)."""

    truth: int
    found: int
    matched: int  # pairs with IoU >= 0.5 (each object at most once)
    precision: float
    recall: float
    f1: float
    mean_iou: float  # over matched pairs
    merged: int  # truth objects whose best match also best-matches another truth object
    split: int  # truth objects covered by two or more found objects (each >= 25 % of it)
    count_error: float  # (found - truth) / truth
    diameter_error: float  # median |d_found - d_truth| / d_truth over matched pairs

    def as_dict(self) -> dict[str, float]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _inside(labels: np.ndarray) -> np.ndarray:
    """Labels of objects that do not touch the image border."""
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ids = np.unique(labels)
    return np.setdiff1d(ids[ids > 0], edge)


def score(truth: np.ndarray, found: np.ndarray, iou: float = 0.5) -> InstanceScore:
    t_ids, f_ids = _inside(truth), _inside(found)
    # overlap table between all objects (border ones included, so a border object can still
    # explain a found one)
    nt, nf = int(truth.max()) + 1, int(found.max()) + 1
    both = (truth > 0) | (found > 0)
    inter = np.bincount(truth[both].astype(np.int64) * nf + found[both], minlength=nt * nf).reshape(nt, nf)
    at, af = np.bincount(truth.ravel(), minlength=nt), np.bincount(found.ravel(), minlength=nf)
    union = at[:, None] + af[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        ious = np.where(union > 0, inter / union, 0.0)
    ious[0, :] = 0
    ious[:, 0] = 0
    # greedy one-to-one matching by IoU (IoU >= 0.5 matches are unique anyway)
    pairs = []
    sub = ious[np.ix_(t_ids, f_ids)] if len(t_ids) and len(f_ids) else np.zeros((len(t_ids), len(f_ids)))
    order = np.argsort(sub, axis=None)[::-1]
    used_t, used_f = set(), set()
    for k in order:
        i, j = divmod(int(k), sub.shape[1])
        if sub[i, j] < iou:
            break
        if i in used_t or j in used_f:
            continue
        used_t.add(i)
        used_f.add(j)
        pairs.append((int(t_ids[i]), int(f_ids[j]), float(sub[i, j])))
    m = len(pairs)
    p = m / len(f_ids) if len(f_ids) else (1.0 if not len(t_ids) else 0.0)
    r = m / len(t_ids) if len(t_ids) else 1.0
    best_f = ious[t_ids].argmax(axis=1) if len(t_ids) else np.zeros(0, int)
    merged = int(sum(np.sum(best_f == b) > 1 for b in np.unique(best_f[best_f > 0]))) if len(t_ids) else 0
    frac = inter[t_ids] / np.maximum(at[t_ids][:, None], 1) if len(t_ids) else np.zeros((0, nf))
    if frac.size:
        frac[:, 0] = 0
    split = int(np.sum((frac >= 0.25).sum(axis=1) >= 2)) if len(t_ids) else 0
    derr = [abs(np.sqrt(af[j]) - np.sqrt(at[i])) / np.sqrt(at[i]) for i, j, _ in pairs]
    return InstanceScore(truth=len(t_ids), found=len(f_ids), matched=m, precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0,
                         mean_iou=float(np.mean([x for _, _, x in pairs])) if pairs else 0.0, merged=merged, split=split,
                         count_error=(len(f_ids) - len(t_ids)) / max(len(t_ids), 1),
                         diameter_error=float(np.median(derr)) if derr else 0.0)  # fmt: skip


def instance_classes(labels: np.ndarray, class_probs: np.ndarray) -> np.ndarray:
    """The class of each instance (index = label, 0 for the background) from a model's class
    maps ((C, H, W) sigmoid outputs of C class logits, trained with softmax cross-entropy on
    particle pixels): the class with the largest mean logit over the instance's pixels, 1..C."""
    from scipy import ndimage as ndi

    lab = np.asarray(labels, np.int64)
    n = int(lab.max()) if lab.size else 0
    out = np.zeros(n + 1, np.int32)
    if n == 0 or len(class_probs) == 0:
        out[1:] = 1
        return out
    p = np.clip(np.asarray(class_probs, np.float64), 1e-6, 1 - 1e-6)
    logits = np.log(p) - np.log1p(-p)
    idx = np.arange(1, n + 1)
    means = np.stack([np.asarray(ndi.mean(lg, labels=lab, index=idx)) for lg in logits])  # (C, n)
    out[1:] = np.nan_to_num(means, nan=-np.inf).argmax(0) + 1
    return out


def grey_levels(image: np.ndarray, sample: int = 1_000_000) -> tuple[float, float]:
    """The 0.5 and 99.5 % levels of a one-channel image (of at most about ``sample`` of its pixels)."""
    flat = np.asarray(image, np.float32).ravel()
    if flat.size > sample:
        flat = flat[:: flat.size // sample + 1]
    lo, hi = np.percentile(flat, (0.5, 99.5))
    return float(lo), float(hi)


LEVELS: ContextVar[tuple[float, float] | None] = ContextVar("vexel_grey_levels", default=None)


@contextmanager
def image_levels(levels: tuple[float, float] | None):  # noqa: ANN201
    """Within this block ``normalise`` scales one-channel images by these levels: a region cut out
    of an image then looks to a model as it does in the whole image. None: each by its own."""
    token = LEVELS.set(tuple(levels) if levels is not None else None)
    try:
        yield
    finally:
        LEVELS.reset(token)


def normalise(image: np.ndarray, sample: int = 1_000_000) -> np.ndarray:
    """The model's input: the whole image scaled by its 0.5 / 99.5 % levels (one scaling for the
    whole image, so tiles agree), float32 in about 0-1. A (C, H, W) image: each channel on its
    own (channels have unrelated units: DAPI and a membrane stain). ``image_levels`` gives the
    levels of the image a region was cut from."""
    a = np.asarray(image, np.float32)
    if a.ndim == 3:
        with image_levels(None):  # known levels are for one channel
            return np.stack([normalise(c, sample) for c in a])
    lo, hi = LEVELS.get() or grey_levels(a, sample)
    return np.clip((a - lo) / max(float(hi - lo), 1e-6), -0.5, 1.5).astype(np.float32)


class OnnxInstanceModel:
    """An instance model exported by ``vexel.train`` (ONNX: (N, C, H, W) -> (N, 3 k, H, W) logits
    for k heads, e.g. droplets and cells), run tile by tile with feathered overlaps on any image
    size. Images: (H, W) for a one-channel model, (C, H, W) for C channels."""

    MULTIPLE = 16  # the network halves the image four times

    def __init__(self, path: str, *, tile: int = 512, overlap: int = 48, device: str | None = None) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        from vexel.runtime.inference import select_onnx_providers

        self.session = ort.InferenceSession(str(path), providers=select_onnx_providers(device))
        inp = self.session.get_inputs()[0]
        self.input = inp.name
        self.channels = inp.shape[1] if len(inp.shape) == 4 and isinstance(inp.shape[1], int) else 1
        self.tile, self.overlap = tile, overlap

    def _tile(self, patch: np.ndarray) -> np.ndarray:
        """One tile, (h, w) or (h, w, C) (channels last while tiling) -> (3 k, h, w) probabilities."""
        h, w = patch.shape[:2]
        ph, pw = -h % self.MULTIPLE, -w % self.MULTIPLE
        pad = ((0, ph), (0, pw)) + ((0, 0),) * (patch.ndim - 2)
        x = np.pad(patch, pad, mode="reflect") if ph or pw else patch
        x = x[None, None] if x.ndim == 2 else np.moveaxis(x, -1, 0)[None]
        logits = self.session.run(None, {self.input: np.ascontiguousarray(x, np.float32)})[0][0]
        return (1 / (1 + np.exp(-logits[:, :h, :w]))).astype(np.float32)

    def maps(self, image: np.ndarray) -> np.ndarray:
        from vexel.runtime.inference import TileSpec, run_tiled_probability

        a = np.asarray(image)
        got = 1 if a.ndim == 2 else a.shape[0]
        if a.ndim not in (2, 3) or got != self.channels:
            raise ValueError(f"the model takes {self.channels} channel(s) per pixel; this image has "
                             f"{got if a.ndim in (2, 3) else 'shape ' + str(a.shape)}")  # fmt: skip
        x = normalise(a)
        if x.ndim == 3:
            x = np.moveaxis(x, 0, -1)  # the tiler cuts (H, W, ...) arrays
        return run_tiled_probability(x, self._tile, TileSpec(self.tile, self.overlap))

    def instances(self, image: np.ndarray, head: int = 0, *, maps: np.ndarray | None = None, **kw) -> np.ndarray:
        """Instance labels of one head (pass ``maps`` to reuse a ``maps()`` result for several heads)."""
        m = self.maps(image) if maps is None else maps
        return to_instances(m[3 * head : 3 * head + 3], **kw)


__all__ = ["CHANNELS", "InstanceScore", "LEVELS", "OnnxInstanceModel", "grey_levels", "image_levels", "instance_classes", "normalise", "score", "targets", "to_instances"]
