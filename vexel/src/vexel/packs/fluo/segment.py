"""Nuclei and cells in fluorescence images.

Classical routes (no model, always available):

- ``nuclei_classical``: smoothing, Otsu (or Li for dim nuclei) threshold, holes filled, touching
  nuclei split by a distance-transform watershed whose seeds are at least 0.35 nucleus
  diameters apart;
- ``cells_from_nuclei``: each nucleus grows into its cell: with a cytoplasm or membrane channel,
  each stained pixel goes to the nearest nucleus; without one, by expanding the nuclei a fixed
  distance (``expand``), never into a neighbour.

Models (``vexel.packs.fluo.models``) run in a separate process. ``segment`` chooses:
CellSAM by default (non-commercial: used only after the user has accepted that and given a
DeepCell token, and when the organisation policy allows non-commercial models), otherwise
StarDist for nuclei and InstanSeg for cells when installed, otherwise the classical route.
``Segmentation.used`` and ``.note`` say what ran and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi


def _relabel(labels: np.ndarray) -> np.ndarray:
    from skimage.segmentation import relabel_sequential

    return relabel_sequential(labels.astype(np.int32))[0]


def remove_small(labels_or_mask: np.ndarray, min_area: float) -> np.ndarray:
    """Objects (labels, or connected parts of a mask) smaller than ``min_area`` pixels removed."""
    a = np.asarray(labels_or_mask)
    lab = ndi.label(a)[0] if a.dtype == bool else a.astype(np.int32)
    sizes = np.bincount(lab.ravel())
    small = sizes < min_area
    small[0] = False
    out = np.where(small[lab], 0, lab)
    return out > 0 if a.dtype == bool else out.astype(np.int32)


def nucleus_diameter(mask: np.ndarray) -> float:
    """Typical nucleus diameter (pixels) from a foreground mask: the median equivalent diameter
    of the connected parts, ignoring tiny ones (the largest merged clumps pull it up a little;
    the median keeps that small)."""
    lab, n = ndi.label(mask)
    if n == 0:
        return 0.0
    areas = np.bincount(lab.ravel())[1:]
    areas = areas[areas >= max(9, 0.05 * np.median(areas))]
    return float(2 * np.sqrt(np.median(areas) / np.pi)) if areas.size else 0.0


def nuclei_classical(channel: np.ndarray, *, diameter: float | None = None, threshold: str | float = "otsu",
                     smooth: float = 1.0, split: bool = True, min_area: float | None = None) -> np.ndarray:  # fmt: skip
    """Nucleus labels from a nuclear stain (DAPI, Hoechst). ``diameter`` in pixels (estimated when
    None); ``threshold`` "otsu", "li", "triangle" or a number."""
    from skimage import filters, segmentation
    from skimage.feature import peak_local_max

    a = ndi.gaussian_filter(np.asarray(channel, np.float32), smooth) if smooth > 0 else np.asarray(channel, np.float32)
    if isinstance(threshold, str):
        fn = {"otsu": filters.threshold_otsu, "li": filters.threshold_li, "triangle": filters.threshold_triangle}.get(threshold)
        if fn is None:
            raise ValueError(f"threshold must be otsu, li, triangle or a number, not {threshold!r}")
        t = float(fn(a))
    else:
        t = float(threshold)
    mask = ndi.binary_fill_holes(a > t)
    d = float(diameter) if diameter else nucleus_diameter(mask)
    if d <= 0:
        return np.zeros(a.shape, np.int32)
    min_a = min_area if min_area is not None else 0.1 * np.pi * (d / 2) ** 2
    mask = remove_small(mask, min_a)
    if not split:
        return _relabel(ndi.label(mask)[0])
    dist = ndi.distance_transform_edt(mask)
    dist = ndi.gaussian_filter(dist, max(0.5, d * 0.06))
    lab_cc = ndi.label(mask)[0]
    peaks = peak_local_max(dist, min_distance=max(2, int(0.35 * d)), labels=lab_cc, exclude_border=False)
    markers = np.zeros(a.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # components without a peak (small, flat) keep one marker each
    missing = np.setdiff1d(np.unique(lab_cc[mask]), np.unique(lab_cc[markers > 0]))
    for k, comp in enumerate(missing, start=len(peaks) + 1):
        ys, xs = np.nonzero(lab_cc == comp)
        markers[ys[len(ys) // 2], xs[len(xs) // 2]] = k
    labels = segmentation.watershed(-dist, markers, mask=mask)
    labels = remove_small(labels, min_a)
    return _relabel(labels)


def cells_from_nuclei(nuclei: np.ndarray, cytoplasm: np.ndarray | None = None, *, expand: float = 10.0,
                      threshold: str | float = "li", smooth: float = 1.5, max_expand: float | None = None) -> np.ndarray:  # fmt: skip
    """Cell labels grown from nucleus labels (same numbers: cell i contains nucleus i).

    With ``cytoplasm`` (a cytoplasm or membrane channel): within its stained area (``threshold``),
    each pixel goes to the nearest nucleus (a watershed on the distance), at most ``max_expand``
    pixels from it (default: 3 x the nucleus diameter), as in 3D (``seg3d.cells_3d``). Without:
    nuclei expanded by ``expand`` pixels.

    Until 0.8.0b8 the watershed flooded the inverted intensity, which puts the border where the
    stain is dimmest: with a stain brightest at the border (actin, membranes) that is inside the
    cells. BBBC007 (16 images, outlined by hand): F1 0.26 then, 0.69 now."""
    from skimage import filters, segmentation

    nuc = np.asarray(nuclei, np.int32)
    if cytoplasm is None:
        return segmentation.expand_labels(nuc, distance=float(expand)).astype(np.int32)
    c = ndi.gaussian_filter(np.asarray(cytoplasm, np.float32), smooth)
    if isinstance(threshold, str):
        fn = {"otsu": filters.threshold_otsu, "li": filters.threshold_li, "triangle": filters.threshold_triangle}[threshold]
        t = float(fn(c))
    else:
        t = float(threshold)
    fg = (c > t) | (nuc > 0)
    if max_expand is None:
        areas = np.bincount(nuc.ravel())[1:]
        areas = areas[areas > 0]
        d = 2 * np.sqrt(np.median(areas) / np.pi) if areas.size else 20.0
        max_expand = 3.0 * d
    dist = ndi.distance_transform_edt(nuc == 0).astype(np.float32)
    return segmentation.watershed(dist, nuc, mask=fg & (dist <= max_expand)).astype(np.int32)


# -- choosing a route -----------------------------------------------------------------------------


@dataclass
class Segmentation:
    nuclei: np.ndarray | None  # labels, 0 background
    cells: np.ndarray | None  # labels; cell i contains nucleus i when both exist
    used: str  # "classical", "cellsam", "stardist", "instanseg", "stardist+classical", ...
    note: str = ""  # why this route (e.g. why CellSAM was not used)
    details: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        lab = self.cells if self.cells is not None else self.nuclei
        return 0 if lab is None else int(len(np.unique(lab[lab > 0])))


def match_nuclei_to_cells(nuclei: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Renumber nuclei so nucleus i lies in cell i (the cell holding most of its pixels); nuclei
    outside every cell are dropped, a cell with two nuclei keeps the larger."""
    nuc = np.asarray(nuclei, np.int32)
    cel = np.asarray(cells, np.int32)
    out = np.zeros_like(nuc)
    best: dict[int, tuple[int, int]] = {}
    for n in np.unique(nuc[nuc > 0]):
        m = nuc == n
        under = cel[m]
        under = under[under > 0]
        if under.size == 0:
            continue
        c = int(np.bincount(under).argmax())
        size = int(m.sum())
        if c not in best or best[c][1] < size:
            best[c] = (int(n), size)
    for c, (n, _) in best.items():
        out[(nuc == n) & (cel == c)] = c
    return out


def auto_order(nuclear: int | None, cytoplasm: int | None, pixel_size: float | None) -> list[str]:
    """Models "auto" tries, in order (docs/f0_results.md). Nuclei only with no pixel size: StarDist
    first, since InstanSeg rescales by pixel size and does poorly without the right one (BBBC039
    AP50 0.906 vs 0.683). Whole cells, or a known pixel size: InstanSeg first."""
    if nuclear is not None and cytoplasm is None and not pixel_size:
        return ["stardist", "instanseg", "cellsam"]
    return ["instanseg", "stardist", "cellsam"]


def segment(channels: np.ndarray, nuclear: int | None, cytoplasm: int | None = None, *, method: str = "auto",
            diameter: float | None = None, expand: float = 10.0, pixel_size: float | None = None,
            run_model=None) -> Segmentation:  # fmt: skip
    """Nuclei and cells. ``method``: "auto" (commercial-safe InstanSeg / StarDist first if installed,
    then non-commercial CellSAM only if explicitly accepted with a DeepCell token and allowed by policy,
    else classical), "classical", "instanseg", "stardist", "cellsam".
    ``run_model`` (tests) replaces :func:`vexel.packs.fluo.models.run`."""
    from vexel.packs.fluo import models

    c = np.asarray(channels, np.float32)
    if nuclear is None and cytoplasm is None:
        raise ValueError("choose a nuclear channel, a cytoplasm/membrane channel, or both")
    run = run_model or models.run
    notes: list[str] = []

    def classical(note: str = "") -> Segmentation:
        if nuclear is None:  # cytoplasm only: threshold and split it like nuclei, cells are the result
            cells = nuclei_classical(c[cytoplasm], diameter=diameter, threshold="li", smooth=2.0)
            return Segmentation(None, cells, "classical", note)
        nuc = nuclei_classical(c[nuclear], diameter=diameter)
        cells = cells_from_nuclei(nuc, c[cytoplasm] if cytoplasm is not None else None, expand=expand)
        return Segmentation(nuc, cells, "classical", note)

    order = {"auto": auto_order(nuclear, cytoplasm, pixel_size), "classical": []}.get(method, [method])
    if method not in ("auto", "classical") and method not in models.MODELS:
        raise ValueError(f"unknown method {method!r}; choose auto, classical or {', '.join(models.MODELS)}")
    for mid in order:
        ok, why = models.available(mid)
        if not ok:
            notes.append(f"{models.MODELS[mid].name}：{why}")
            if method != "auto":
                raise models.ModelUnavailable(why)
            continue
        try:
            out = run(mid, c, nuclear=nuclear, cytoplasm=cytoplasm, pixel_size=pixel_size, diameter=diameter)
        except Exception as e:  # noqa: BLE001  a model failing falls back (auto) or reports (explicit)
            if method != "auto":
                raise
            notes.append(f"{models.MODELS[mid].name}：{type(e).__name__}: {e}")
            continue
        nuc, cells = out.get("nuclei"), out.get("cells")
        used = mid
        if cells is None and nuc is not None:  # a nucleus-only model: grow cells classically
            cells = cells_from_nuclei(nuc, c[cytoplasm] if cytoplasm is not None else None, expand=expand)
            used = f"{mid}+classical"
        if nuc is None and cells is not None and nuclear is not None:
            nuc = nuclei_classical(c[nuclear], diameter=diameter)
            nuc = match_nuclei_to_cells(nuc, cells)
            used = f"{used}+classical nuclei"
        elif nuc is not None and cells is not None:
            nuc = match_nuclei_to_cells(nuc, cells)
        details: dict = {"model": mid}
        try:
            details["provenance"] = models.provenance(mid)
        except Exception as e:  # noqa: BLE001  the result stands; say the record is missing
            details["provenance"] = {"id": mid, "note": f"no record: {type(e).__name__}: {e}"}
        return Segmentation(nuc, cells, used, "；".join(notes), details)
    return classical("；".join(notes))


__all__ = ["Segmentation", "cells_from_nuclei", "match_nuclei_to_cells", "nuclei_classical", "nucleus_diameter", "segment"]
