"""Nuclei and cells in a fluorescence z-stack, in 3D, and what is measured on them.

Two routes (``segment_3d`` chooses, like ``segment.segment`` in 2D):

- **classical, in 3D** (``nuclei_3d``, ``cells_3d``): smoothing, threshold, holes filled, touching
  nuclei split by a 3D distance-transform watershed. Distances use the real voxel shape (one z
  step is ``ratio`` pixels), so a nucleus that spans few planes is not cut in z. Cells grow from
  the nuclei in 3D, on a cytoplasm or membrane channel or by a fixed distance.
- **a 2D model on every plane, then linked** (``link_planes``): the model (StarDist, InstanSeg,
  CellSAM) runs once over all planes in its own process; objects in neighbouring planes that
  overlap enough (intersection over union) become one object, as Cellpose's ``stitch_threshold``
  does. Nucleus-only models get their cells grown classically in 3D.

``measure_3d`` gives one row per cell: volume, planes spanned, surface area and sphericity
(marching cubes), and per channel the mean, the mean with each plane's background (the median
between cells) subtracted, the integrated intensity and, with nuclei, nucleus and cytoplasm
means and their ratio.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from vexel.packs.fluo import segment as sg


def _smooth(a: np.ndarray, sigma: float, ratio: float) -> np.ndarray:
    """Gaussian smoothing with ``sigma`` pixels in x and y and the same physical width in z."""
    return ndi.gaussian_filter(np.asarray(a, np.float32), (sigma / max(ratio, 1e-6), sigma, sigma)) if sigma > 0 else np.asarray(a, np.float32)


def _threshold(a: np.ndarray, threshold: str | float) -> float:
    from skimage import filters

    if not isinstance(threshold, str):
        return float(threshold)
    fn = {"otsu": filters.threshold_otsu, "li": filters.threshold_li, "triangle": filters.threshold_triangle}.get(threshold)
    if fn is None:
        raise ValueError(f"threshold must be otsu, li, triangle or a number, not {threshold!r}")
    step = max(1, int(round((a.size / 4e6) ** 0.5)))  # a few million voxels are enough for a histogram threshold
    return float(fn(a[:, ::step, ::step]))


def _relabel(labels: np.ndarray) -> np.ndarray:
    from skimage.segmentation import relabel_sequential

    return relabel_sequential(np.asarray(labels, np.int32))[0].astype(np.int32)


def _remove_small(labels: np.ndarray, min_voxels: float) -> np.ndarray:
    sizes = np.bincount(labels.ravel())
    small = sizes < min_voxels
    small[0] = False
    return np.where(small[labels], 0, labels).astype(np.int32)


def _peaks(dist: np.ndarray, radius_xy: int, radius_z: int, labels: np.ndarray) -> np.ndarray:
    """Watershed seeds: local maxima of ``dist`` in a box of the given radii (separable, so fast on
    large stacks), one per plateau, plus one in every component that has none."""
    top = ndi.maximum_filter(dist, size=(2 * radius_z + 1, 2 * radius_xy + 1, 2 * radius_xy + 1), mode="nearest")
    peak = (dist >= top) & (dist > 0)
    plateaus, n = ndi.label(peak)
    markers = np.zeros(dist.shape, np.int32)
    if n:
        centres = np.round(ndi.center_of_mass(peak, plateaus, np.arange(1, n + 1))).astype(int)
        markers[tuple(centres.T)] = np.arange(1, n + 1)
        markers[~peak] = 0  # a plateau's centre can fall outside a curved plateau: keep its own voxel then
        missing = np.setdiff1d(np.arange(1, n + 1), np.unique(markers))
        if missing.size:
            first = ndi.find_objects(plateaus)
            for k in missing:
                sl = first[k - 1]
                idx = np.argwhere(plateaus[sl] == k)[0]
                markers[tuple(s.start + i for s, i in zip(sl, idx))] = k
    have = np.unique(labels[markers > 0])
    comps = np.setdiff1d(np.unique(labels[labels > 0]), have)
    if comps.size:
        nxt = int(markers.max()) + 1
        boxes = ndi.find_objects(labels)
        for comp in comps:
            sl = boxes[comp - 1]
            d = np.where(labels[sl] == comp, dist[sl], -1)
            idx = np.unravel_index(int(np.argmax(d)), d.shape)
            markers[tuple(s.start + i for s, i in zip(sl, idx))] = nxt
            nxt += 1
    return markers


def nuclei_3d(volume: np.ndarray, *, ratio: float = 1.0, diameter: float | None = None, threshold: str | float = "otsu",
              smooth: float = 1.0, split: bool = True) -> np.ndarray:  # fmt: skip
    """Nucleus labels ``(Z, Y, X)`` from a nuclear stain. ``ratio``: pixels per z step;
    ``diameter``: nucleus diameter in x / y pixels (estimated on the projection when None)."""
    from skimage import segmentation

    a = _smooth(volume, smooth, ratio)
    mask = a > _threshold(a, threshold)
    mask = ndi.binary_fill_holes(mask)
    d = float(diameter) if diameter else sg.nucleus_diameter(mask.max(axis=0))
    if d <= 0:
        return np.zeros(a.shape, np.int32)
    voxel_volume = ratio  # one voxel, in cubic x / y pixels
    min_voxels = 0.1 * (4 / 3) * math.pi * (d / 2) ** 3 / voxel_volume
    lab_cc = _remove_small(ndi.label(mask)[0], min_voxels)
    mask = lab_cc > 0
    if not split:
        return _relabel(lab_cc)
    dist = ndi.distance_transform_edt(mask, sampling=(ratio, 1.0, 1.0)).astype(np.float32)
    dist = _smooth(dist, max(0.5, d * 0.06), ratio)
    r_xy = max(2, int(0.35 * d))
    r_z = max(1, int(round(r_xy / ratio)))
    markers = _peaks(dist, r_xy, r_z, lab_cc)
    labels = segmentation.watershed(-dist, markers, mask=mask)
    return _relabel(_remove_small(labels.astype(np.int32), min_voxels))


def cells_3d(nuclei: np.ndarray, cytoplasm: np.ndarray | None = None, *, ratio: float = 1.0, expand: float = 10.0,
             threshold: str | float = "otsu", smooth: float = 1.5, max_expand: float | None = None) -> np.ndarray:  # fmt: skip
    """Cell labels grown from nucleus labels in 3D (cell i contains nucleus i): with a cytoplasm or
    membrane channel, each stained voxel goes to the nearest nucleus (a watershed on the distance), at most ``max_expand`` pixels from
    the nucleus (default 3 nucleus diameters), or without one the nuclei expanded ``expand``
    pixels. Distances are physical (``ratio`` pixels per z step). The stained area is thresholded
    with Otsu, not Li as in 2D: a stack has many empty voxels above and below the cells, which
    pull Li's threshold into the blur (cells came out about 45% too large on test stacks)."""
    from skimage import segmentation

    nuc = np.asarray(nuclei, np.int32)
    if cytoplasm is None:
        return segmentation.expand_labels(nuc, distance=float(expand), spacing=(ratio, 1.0, 1.0)).astype(np.int32)
    c = _smooth(cytoplasm, smooth, ratio)
    fg = (c > _threshold(c, threshold)) | (nuc > 0)
    if max_expand is None:
        sizes = np.bincount(nuc.ravel())[1:]
        sizes = sizes[sizes > 0]
        d = 2 * (3 * np.median(sizes) * ratio / (4 * math.pi)) ** (1 / 3) if sizes.size else 20.0
        max_expand = 3.0 * d
    dist = ndi.distance_transform_edt(nuc == 0, sampling=(ratio, 1.0, 1.0)).astype(np.float32)
    # flooded by distance from the nuclei within the stained area: a cytoplasm stain has no dim
    # line between touching cells, and flooding by intensity (as in 2D) lets noise decide which
    # cell takes a neighbour's cytoplasm, which in 3D happened to most cells on test stacks
    return segmentation.watershed(dist, nuc, mask=fg & (dist <= max_expand)).astype(np.int32)


def _pair_counts(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For two label images: the (a, b) label pairs that overlap and how many pixels they share."""
    m = (a > 0) & (b > 0)
    if not m.any():
        e = np.zeros(0, np.int64)
        return e, e, e
    k = int(b.max()) + 1
    pairs, counts = np.unique(a[m].astype(np.int64) * k + b[m], return_counts=True)
    return pairs // k, pairs % k, counts


def link_planes(planes: np.ndarray, *, min_iou: float = 0.25, min_planes: int = 1) -> np.ndarray:
    """3D labels from labels made plane by plane ``(Z, Y, X)``: an object continues into the next
    plane when they overlap with an intersection over union of at least ``min_iou``, or when the
    smaller lies at least 60% inside the larger (each object matched at most once, best overlaps
    first). Objects in fewer than ``min_planes`` planes are
    dropped (single-plane specks in a stack are usually noise)."""
    p = np.asarray(planes, np.int32)
    out = np.zeros(p.shape, np.int32)
    nxt = 1
    for z in range(p.shape[0]):
        cur = p[z]
        ids = np.unique(cur[cur > 0])
        if ids.size == 0:
            continue
        lut = np.zeros(int(cur.max()) + 1, np.int32)
        if z > 0 and out[z - 1].any():
            prev = out[z - 1]
            a, b, inter = _pair_counts(cur, prev)
            if inter.size:
                area_a = np.bincount(cur.ravel())
                area_b = np.bincount(prev.ravel())
                iou = inter / (area_a[a] + area_b[b] - inter)
                # the top and bottom caps of a nucleus are small next to the plane beside them
                # (low IoU) but lie almost wholly inside it
                inside = inter / np.minimum(area_a[a], area_b[b])
                ok = (iou >= min_iou) | (inside >= 0.6)
                used_a: set[int] = set()
                used_b: set[int] = set()
                for i in np.argsort(-(iou + ok), kind="stable"):
                    if not ok[i]:
                        break
                    if a[i] in used_a or b[i] in used_b:
                        continue
                    used_a.add(int(a[i]))
                    used_b.add(int(b[i]))
                    lut[a[i]] = b[i]
        for i in ids:
            if lut[i] == 0:
                lut[i] = nxt
                nxt += 1
        out[z] = lut[cur]
    if min_planes > 1 and out.any():
        span = np.zeros(int(out.max()) + 1, np.int64)
        for z in range(out.shape[0]):
            span[np.unique(out[z][out[z] > 0])] += 1
        short = span < min_planes
        short[0] = False
        out[short[out]] = 0
    return _relabel(out)


def match_nuclei_to_cells(nuclei: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """``segment.match_nuclei_to_cells`` for any number of dimensions, in one pass: nucleus i is
    renumbered to the cell holding most of its voxels; a cell with two keeps the larger."""
    nuc = np.asarray(nuclei, np.int32)
    cel = np.asarray(cells, np.int32)
    a, b, inter = _pair_counts(nuc, cel)
    out = np.zeros_like(nuc)
    if not inter.size:
        return out
    best_cell: dict[int, tuple[int, int]] = {}
    for n, c, k in zip(a, b, inter):
        if int(n) not in best_cell or best_cell[int(n)][1] < k:
            best_cell[int(n)] = (int(c), int(k))
    size = np.bincount(nuc.ravel())
    owner: dict[int, int] = {}
    for n, (c, _k) in best_cell.items():
        if c not in owner or size[owner[c]] < size[n]:
            owner[c] = n
    lut = np.zeros(int(nuc.max()) + 1, np.int32)
    for c, n in owner.items():
        lut[n] = c
    out = lut[nuc]
    out[out != cel] = 0  # the nucleus inside its own cell only
    return out


def segment_3d(stack: np.ndarray, nuclear: int | None, cytoplasm: int | None = None, *, method: str = "auto",
               ratio: float = 1.0, diameter: float | None = None, expand: float = 10.0, pixel_size: float | None = None,
               min_iou: float = 0.25, run_model=None) -> sg.Segmentation:  # fmt: skip
    """Nuclei and cells ``(Z, Y, X)`` from corrected channels ``(C, Z, Y, X)``. ``method``:
    "classical" (3D watershed), a model id (2D model on every plane, linked), or "auto" (the
    models in ``segment.segment``'s order, else classical). ``details["route"]`` is "3d" or
    "planes"."""
    from vexel.packs.fluo import models

    c = np.asarray(stack, np.float32)
    if nuclear is None and cytoplasm is None:
        raise ValueError("choose a nuclear channel, a cytoplasm/membrane channel, or both")
    run = run_model or models.run
    notes: list[str] = []
    nz = c.shape[1]
    min_planes = 2 if nz >= 5 else 1

    def classical(note: str = "") -> sg.Segmentation:
        if nuclear is None:
            cells = nuclei_3d(c[cytoplasm], ratio=ratio, diameter=diameter, threshold="otsu", smooth=2.0)
            return sg.Segmentation(None, cells, "classical", note, {"route": "3d"})
        nuc = nuclei_3d(c[nuclear], ratio=ratio, diameter=diameter)
        cells = cells_3d(nuc, c[cytoplasm] if cytoplasm is not None else None, ratio=ratio, expand=expand)
        return sg.Segmentation(nuc, cells, "classical", note, {"route": "3d"})

    if method == "classical":
        return classical()
    if method != "auto" and method not in models.MODELS:
        raise ValueError(f"unknown method {method!r}; choose auto, classical or {', '.join(models.MODELS)}")
    for mid in ["instanseg", "stardist", "cellsam"] if method == "auto" else [method]:
        ok, why = models.available(mid)
        if not ok:
            notes.append(f"{models.MODELS[mid].name}：{why}")
            if method != "auto":
                raise models.ModelUnavailable(why)
            continue
        try:  # all planes in one call: the model loads once
            out = run(mid, c, nuclear=nuclear, cytoplasm=cytoplasm, pixel_size=pixel_size, diameter=diameter)
        except Exception as e:  # noqa: BLE001  auto falls back, an explicit choice reports
            if method != "auto":
                raise
            notes.append(f"{models.MODELS[mid].name}：{type(e).__name__}: {e}")
            continue
        nuc = out.get("nuclei")
        cells = out.get("cells")
        nuc = None if nuc is None else link_planes(nuc, min_iou=min_iou, min_planes=min_planes)
        cells = None if cells is None else link_planes(cells, min_iou=min_iou, min_planes=min_planes)
        used = mid
        if cells is None and nuc is not None:
            cells = cells_3d(nuc, c[cytoplasm] if cytoplasm is not None else None, ratio=ratio, expand=expand)
            used = f"{mid}+classical"
        if nuc is None and cells is not None and nuclear is not None:
            nuc = match_nuclei_to_cells(nuclei_3d(c[nuclear], ratio=ratio, diameter=diameter), cells)
            used = f"{used}+classical nuclei"
        elif nuc is not None and cells is not None:
            nuc = match_nuclei_to_cells(nuc, cells)
        details: dict = {"model": mid, "route": "planes", "min_iou": min_iou}
        try:
            details["provenance"] = models.provenance(mid)
        except Exception as e:  # noqa: BLE001
            details["provenance"] = {"id": mid, "note": f"no record: {type(e).__name__}: {e}"}
        return sg.Segmentation(nuc, cells, used, "；".join(notes), details)
    return classical("；".join(notes))


# -- measuring -------------------------------------------------------------------------------------


def plane_background(channels: np.ndarray, labels: np.ndarray, gap: int = 3) -> np.ndarray:
    """``(C, Z)``: each plane's background per channel, the median of the voxels more than ``gap``
    pixels (in x / y) from every object; planes without such voxels take the stack's median."""
    c = np.asarray(channels, np.float32)
    outside = ~ndi.maximum_filter(labels > 0, size=(1, 2 * gap + 1, 2 * gap + 1))
    bg = np.zeros(c.shape[:2], np.float32)
    for i in range(c.shape[0]):
        whole = float(np.median(c[i][outside])) if outside.any() else 0.0
        for z in range(c.shape[1]):
            o = outside[z]
            bg[i, z] = float(np.median(c[i, z][o])) if o.sum() >= 50 else whole
    return bg


def _surface(mask: np.ndarray, ratio: float) -> float:
    """Surface area (square x / y pixels) of a binary object, by marching cubes."""
    from skimage.measure import marching_cubes, mesh_surface_area

    if min(mask.shape) < 1 or mask.sum() < 4:
        return float("nan")
    padded = np.pad(mask.astype(np.float32), 1)
    try:
        verts, faces, _n, _v = marching_cubes(padded, 0.5, spacing=(ratio, 1.0, 1.0))
    except (RuntimeError, ValueError):
        return float("nan")
    return float(mesh_surface_area(verts, faces))


def measure_3d(channels: np.ndarray, cells: np.ndarray, names: list[str], *, nuclei: np.ndarray | None = None,
               ratio: float = 1.0, pixel_size: float | None = None, z_step: float | None = None,
               saturation: float | None = None, raw: np.ndarray | None = None):  # fmt: skip
    """One row per cell (see the module docstring). ``channels`` ``(C, Z, Y, X)`` in camera units
    after the corrections; ``ratio`` pixels per z step. Volumes in µm³ when the pixel size and z
    step are known. Flags cells truncated at the XY or Z stack borders (``at_xy_border``,
    ``at_z_border``, ``at_border``) and, when ``saturation`` is given, saturated cells, counted on ``raw`` (the stack as
    read, same shape as ``channels``) since the corrected channels no longer reach it."""
    import pandas as pd

    c = np.asarray(channels, np.float32)
    lab = np.asarray(cells, np.int32)
    ids = np.unique(lab[lab > 0])
    df = pd.DataFrame({"cell": ids.astype(int)})
    df.attrs["background"] = {n: 0.0 for n in names}  # per plane instead: see "plane_background"
    if ids.size == 0:
        return df
    bg = plane_background(c, lab)
    df.attrs["plane_background"] = {n: bg[i].round(3).tolist() for i, n in enumerate(names)}
    known = bool(pixel_size and z_step)
    voxel_um3 = pixel_size * pixel_size * z_step if known else None  # type: ignore[operator]
    n_vox = ndi.sum_labels(np.ones(lab.shape, np.float32), lab, ids)
    cz, cy, cx = np.array(ndi.center_of_mass(np.ones(lab.shape, np.float32), lab, ids)).T
    df["x"], df["y"], df["z"] = cx.round(1), cy.round(1), cz.round(2)
    df["volume_vox"] = n_vox.astype(int)
    if known:
        df["volume_um3"] = n_vox * voxel_um3
    xy_border = np.unique(np.concatenate([lab[:, 0, :].ravel(), lab[:, -1, :].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    xy_border = xy_border[xy_border > 0]
    z_border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel()])) if lab.shape[0] > 1 else np.zeros(0, np.int32)
    z_border = z_border[z_border > 0]
    df["at_xy_border"] = np.isin(ids, xy_border)
    df["at_z_border"] = np.isin(ids, z_border)
    df["at_border"] = df["at_xy_border"] | df["at_z_border"]
    boxes = ndi.find_objects(lab)
    planes, surf = [], []
    for i in ids:
        sl = boxes[i - 1]
        planes.append(sl[0].stop - sl[0].start)
        surf.append(_surface(lab[sl] == i, ratio))
    df["z_planes"] = planes
    area_px2 = np.array(surf, dtype=np.float64)
    vol_px3 = n_vox * ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        sph = math.pi ** (1 / 3) * (6 * vol_px3) ** (2 / 3) / np.where(area_px2 > 0, area_px2, np.nan)
    df["sphericity"] = np.clip(sph, 0.0, 1.0).round(3)
    if known:
        df["surface_um2"] = area_px2 * pixel_size**2  # type: ignore[operator]
    else:
        df["surface_px2"] = area_px2
    nuc = None if nuclei is None else np.asarray(nuclei, np.int32)
    if nuc is not None:
        n_nuc = ndi.sum_labels(np.ones(nuc.shape, np.float32), nuc, ids)
        if known:
            df["nucleus_volume_um3"] = n_nuc * voxel_um3
        else:
            df["nucleus_volume_vox"] = n_nuc.astype(int)
        df["nucleus_fraction"] = (n_nuc / np.maximum(n_vox, 1)).round(3)
        # Leave out one voxel on each side of the nuclear border and at the cell's outer border so
        # axial/lateral PSF blur does not mix nuclear and cytoplasmic signals. Respect z anisotropy:
        # thin nuclei (< 4 z-planes) or heavily anisotropic stacks fall back to XY-only erosion so
        # flat nuclei are never eroded to empty (NaN).
        core_xyz = np.where(ndi.minimum_filter(nuc, size=(3, 3, 3)) == nuc, nuc, 0)
        core_xy = np.where(ndi.minimum_filter(nuc, size=(1, 3, 3)) == nuc, nuc, 0)
        inner_xyz = ndi.minimum_filter(lab, size=(3, 3, 3)) == lab
        inner_xy = ndi.minimum_filter(lab, size=(1, 3, 3)) == lab
        cyto_xyz = np.where(ndi.maximum_filter(nuc > 0, size=(3, 3, 3)) | ~inner_xyz, 0, lab)
        cyto_xy = np.where(ndi.maximum_filter(nuc > 0, size=(1, 3, 3)) | ~inner_xy, 0, lab)
        nuc_boxes = ndi.find_objects(nuc)
        n_core_xyz = ndi.sum_labels(np.ones(nuc.shape, np.float32), core_xyz, ids)
        n_core_xy = ndi.sum_labels(np.ones(nuc.shape, np.float32), core_xy, ids)
        n_cyto_xyz = ndi.sum_labels(np.ones(lab.shape, np.float32), cyto_xyz, ids)
        n_cyto_xy = ndi.sum_labels(np.ones(lab.shape, np.float32), cyto_xy, ids)
        use_3d_erode = np.zeros(int(ids.max()) + 1, dtype=bool)
        for idx_pos, cid in enumerate(ids):
            sl_n = nuc_boxes[cid - 1] if cid - 1 < len(nuc_boxes) else None
            nuc_z = (sl_n[0].stop - sl_n[0].start) if sl_n is not None else 0
            if nuc_z >= 4 and ratio <= 3.5 and n_core_xyz[idx_pos] > 0 and n_cyto_xyz[idx_pos] > 0:
                use_3d_erode[cid] = True
        use_xy_core = np.zeros(int(ids.max()) + 1, dtype=bool)
        use_xy_cyto = np.zeros(int(ids.max()) + 1, dtype=bool)
        for idx_pos, cid in enumerate(ids):
            use_xy_core[cid] = n_core_xy[idx_pos] > 0
            use_xy_cyto[cid] = n_cyto_xy[idx_pos] > 0
        core = np.where(use_3d_erode[nuc], core_xyz, np.where(use_xy_core[nuc], core_xy, nuc))
        cyto_raw = np.where((lab > 0) & (nuc == 0), lab, 0)
        cyto = np.where(use_3d_erode[lab], cyto_xyz, np.where(use_xy_cyto[lab], cyto_xy, cyto_raw))
    for i, name in enumerate(names):
        corrected = c[i] - bg[i][:, None, None]
        df[f"{name}_mean"] = ndi.mean(c[i], lab, ids)
        df[f"{name}_mean_corrected"] = ndi.mean(corrected, lab, ids)
        df[f"{name}_integrated"] = ndi.sum_labels(corrected, lab, ids)
        if saturation:
            src = np.asarray(raw[i]) if raw is not None and np.shape(raw) == c.shape else c[i]
            df[f"{name}_saturated_vox"] = ndi.sum_labels((src >= saturation).astype(np.float32), lab, ids)
        if nuc is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                nm = np.asarray(ndi.mean(corrected, core, ids), np.float64)
                cm = np.asarray(ndi.mean(corrected, cyto, ids), np.float64)
                df[f"{name}_nucleus_mean"] = nm
                df[f"{name}_cytoplasm_mean"] = cm
                df[f"{name}_nc_ratio"] = np.where(cm > 0, nm / cm, np.nan)
    if saturation:
        sat_cols = [f"{n}_saturated_vox" for n in names]
        df["saturated"] = (df[sat_cols].to_numpy() > 0.005 * df["volume_vox"].to_numpy()[:, None]).any(axis=1)
    return df


def project_labels(labels: np.ndarray) -> np.ndarray:
    """``(Y, X)``: for drawing outlines over a projection, the object nearest the top of the stack
    at each pixel (the first non-zero label along z)."""
    lab = np.asarray(labels)
    first = np.argmax(lab > 0, axis=0)
    return np.take_along_axis(lab, first[None], axis=0)[0].astype(np.int32)


__all__ = ["cells_3d", "link_planes", "match_nuclei_to_cells", "measure_3d", "nuclei_3d", "plane_background", "project_labels", "segment_3d"]
