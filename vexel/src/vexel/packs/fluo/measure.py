"""Measurements per cell and channel, positivity, spots and colocalisation.

All functions take corrected channels (``vexel.packs.fluo.prep``) and label images
(``vexel.packs.fluo.segment``).

- ``measure_cells``: one row per cell: shape; per channel mean, median, integrated
  intensity, CTCF (integrated minus area x background), the background-corrected mean, the
  fraction of the cell's pixels above the background threshold (median + k x MAD of the pixels
  between the cells), saturated pixels; with nuclei, the nucleus and cytoplasm means and their
  ratio (background subtracted), and optionally a perinuclear ring of a set width around each
  nucleus (a cytoplasm measure that needs no cytoplasm stain).
- ``gate``: positive / negative per cell and channel (Otsu on log intensities, a fixed value,
  or mean + 3 SD of negative-control cells); ``positivity`` counts single and double positives.
- ``detect_spots``: spots (FISH, foci, vesicles) by Laplacian of Gaussian, assigned to cells.
- ``colocalisation``: Pearson (all pixels and above the thresholds), Manders M1/M2 with Costes'
  automatic thresholds, and Costes' randomisation test (blocks of one channel shuffled);
  ``coloc_per_cell`` the same per cell with the image's thresholds; ``object_overlap`` for
  segmented objects.

References: Costes et al. 2004 (Biophys J 86:3993), Manders et al. 1993, Bolte & Cordelières
2006 (J Microsc 224:213).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi

# -- per cell ------------------------------------------------------------------------------------


def background_levels(channels: np.ndarray, cells: np.ndarray, *, margin: int = 3) -> np.ndarray:
    """Per channel: the median of the pixels outside every cell (cells grown by ``margin``)."""
    from skimage.segmentation import expand_labels

    outside = expand_labels(np.asarray(cells, np.int32), margin) == 0
    c = np.asarray(channels, np.float32)
    if outside.sum() < 100:
        return np.array([float(np.percentile(ch, 5)) for ch in c])
    return np.array([float(np.median(ch[outside])) for ch in c])


def background_spread(channels: np.ndarray, cells: np.ndarray, *, margin: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Per channel: the median and the MAD (median absolute deviation, scaled by 1.4826 so it
    estimates the SD of normal noise) of the pixels outside every cell (cells grown by ``margin``)."""
    from skimage.segmentation import expand_labels

    outside = expand_labels(np.asarray(cells, np.int32), margin) == 0
    c = np.asarray(channels, np.float32)
    med, mad = [], []
    for ch in c:
        v = ch[outside] if outside.sum() >= 100 else ch[ch <= np.percentile(ch, 20)]
        step = max(1, v.size // 2_000_000)
        v = v[::step]
        m = float(np.median(v))
        med.append(m)
        mad.append(1.4826 * float(np.median(np.abs(v - m))))
    return np.array(med), np.array(mad)


def perinuclear_ring(nuclei: np.ndarray, cells: np.ndarray | None, width: float) -> np.ndarray:
    """Labels of a ring ``width`` pixels wide just outside each nucleus. With ``cells`` the ring
    stays inside the nucleus' own cell (nucleus and cell share a label); without (only nuclei were
    found) it grows freely, and touching rings split halfway between the nuclei."""
    from skimage.segmentation import expand_labels

    nuc = np.asarray(nuclei, np.int32)
    if cells is not None:
        lab = np.asarray(cells, np.int32)
        nuc = np.where((nuc > 0) & (nuc == lab), lab, 0)
    grown = expand_labels(nuc, max(1, int(round(width))))
    ring = (grown > 0) & (nuc == 0)
    if cells is not None:
        ring &= grown == lab
    return np.where(ring, grown, 0)


def measure_cells(channels: np.ndarray, cells: np.ndarray, names: list[str], *, nuclei: np.ndarray | None = None,
                  pixel_size: float | None = None, saturation: float | None = None,
                  background: np.ndarray | None = None, mad_k: float = 3.0, ring_width: float | None = None,
                  ring_nuclei: np.ndarray | None = None, raw: np.ndarray | None = None) -> "pd.DataFrame":  # noqa: F821  # fmt: skip
    """One row per cell (see the module docstring). Areas in µm² when ``pixel_size`` is known.
    ``mad_k``: the positive-pixel threshold is the background median + ``mad_k`` x MAD;
    ``ring_width``: perinuclear ring width in pixels (None: no ring columns); the ring is around
    ``ring_nuclei`` (default ``nuclei``). When the cells are the nuclei themselves, pass the nuclei
    only as ``ring_nuclei``: the ring then grows outside them. ``raw``: the channels as read (same
    shape as ``channels``); saturated pixels are counted on them, because after the offset and
    background are taken off no pixel reaches ``saturation`` any more."""
    import pandas as pd
    from skimage.measure import regionprops_table

    c = np.asarray(channels, np.float32)
    lab = np.asarray(cells, np.int32)
    ids = np.unique(lab[lab > 0])
    if ids.size == 0:
        return pd.DataFrame(columns=["cell", "area_px"])
    props = regionprops_table(lab, properties=("label", "area", "perimeter", "eccentricity", "centroid", "axis_major_length", "axis_minor_length"))
    df = pd.DataFrame({
        "cell": props["label"].astype(int), "y": props["centroid-0"], "x": props["centroid-1"], "area_px": props["area"].astype(float),
        "perimeter_px": props["perimeter"], "eccentricity": props["eccentricity"],
        "major_px": props["axis_major_length"], "minor_px": props["axis_minor_length"],
    })  # fmt: skip
    df["circularity"] = np.clip(4 * np.pi * df["area_px"] / np.maximum(df["perimeter_px"], 1e-6) ** 2, 0, 1)
    border_ids = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    border_ids = border_ids[border_ids > 0]
    df["at_border"] = np.isin(df["cell"].to_numpy(), border_ids)
    if pixel_size:
        df["area_um2"] = df["area_px"] * pixel_size**2
        df["major_um"] = df["major_px"] * pixel_size
        df["minor_um"] = df["minor_px"] * pixel_size
    bg_med, bg_mad = background_spread(c, lab)
    bg = bg_med if background is None else np.asarray(background, np.float64)
    threshold = bg + mad_k * bg_mad
    index = df["cell"].to_numpy()
    nuc_mask = None
    if nuclei is not None:
        nuc = np.asarray(nuclei, np.int32)
        nuc_in = np.where((nuc > 0) & (nuc == lab), lab, 0)  # nucleus pixels inside their own cell
        cyto = np.where((lab > 0) & (nuc_in == 0), lab, 0)
        n_area = np.asarray(ndi.sum(np.ones_like(lab), nuc_in, index))
        df["nucleus_area_px"] = n_area
        if pixel_size:
            df["nucleus_area_um2"] = n_area * pixel_size**2
        df["nucleus_fraction"] = n_area / df["area_px"]
        nuc_mask = (nuc_in, cyto)
    ring_nuc = nuclei if ring_nuclei is None else np.asarray(ring_nuclei, np.int32)
    ring = None
    if ring_width and ring_nuc is not None:
        own_cells = nuclei is not None  # cells beyond the nuclei: the ring stays in its cell
        ring = perinuclear_ring(ring_nuc, lab if own_cells else None, ring_width)
        nuc_of_cell = np.where((ring_nuc > 0) & (ring_nuc == lab), lab, 0) if own_cells else np.where(ring_nuc > 0, ring_nuc, 0)
        ring_area = np.asarray(ndi.sum(np.ones_like(lab), ring, index))
        df["ring_area_px"] = ring_area
    for i, name in enumerate(names):
        ch = c[i]
        mean = np.asarray(ndi.mean(ch, lab, index))
        df[f"{name}_mean"] = mean
        df[f"{name}_median"] = np.asarray(ndi.median(ch, lab, index))
        df[f"{name}_integrated"] = mean * df["area_px"].to_numpy()
        df[f"{name}_ctcf"] = df[f"{name}_integrated"] - df["area_px"] * bg[i]
        df[f"{name}_mean_corrected"] = mean - bg[i]
        df[f"{name}_positive_fraction"] = np.asarray(ndi.mean((ch > threshold[i]).astype(np.float32), lab, index))
        if ring is not None:
            rm = np.asarray(ndi.mean(ch, ring, index)) if ring.any() else np.full(len(index), np.nan)
            rm = np.where(ring_area > 0, rm, np.nan)
            df[f"{name}_ring_mean"] = rm
            nm_all = np.asarray(ndi.mean(ch, nuc_of_cell, index))
            with np.errstate(divide="ignore", invalid="ignore"):
                df[f"{name}_nuc_ring_ratio"] = (nm_all - bg[i]) / (rm - bg[i])
        if saturation:
            src = raw[i] if raw is not None and raw.shape == channels.shape else ch
            df[f"{name}_saturated_px"] = np.asarray(ndi.sum((src >= saturation).astype(np.float32), lab, index))
        if nuc_mask is not None:
            nuc_in, cyto = nuc_mask
            nm = np.asarray(ndi.mean(ch, nuc_in, index)) if nuc_in.any() else np.full(len(index), np.nan)
            cm = np.asarray(ndi.mean(ch, cyto, index)) if cyto.any() else np.full(len(index), np.nan)
            has_n = df["nucleus_area_px"].to_numpy() > 0
            has_c = np.asarray(ndi.sum(np.ones_like(lab), cyto, index)) > 0
            nm = np.where(has_n, nm, np.nan)
            cm = np.where(has_c, cm, np.nan)
            df[f"{name}_nucleus_mean"] = nm
            df[f"{name}_cytoplasm_mean"] = cm
            with np.errstate(divide="ignore", invalid="ignore"):
                df[f"{name}_nc_ratio"] = (nm - bg[i]) / (cm - bg[i])
    if saturation:
        sat_cols = [f"{n}_saturated_px" for n in names]
        df["saturated"] = (df[sat_cols].to_numpy() > 0.005 * df["area_px"].to_numpy()[:, None]).any(axis=1)
    df.attrs["background"] = {n: float(bg[i]) for i, n in enumerate(names)}
    df.attrs["background_mad"] = {n: float(bg_mad[i]) for i, n in enumerate(names)}
    df.attrs["positive_threshold"] = {n: float(threshold[i]) for i, n in enumerate(names)}
    return df


# -- positivity ------------------------------------------------------------------------------------


def gate_threshold(values: np.ndarray, method: str | float = "otsu", controls: np.ndarray | None = None) -> float:
    """The positive / negative threshold for per-cell intensities: ``otsu`` (on log intensities:
    two populations several-fold apart), ``control`` (mean + 3 SD of negative-control cells) or a
    number."""
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not isinstance(method, str):
        return float(method)
    if method == "control":
        if controls is None or len(controls) < 3:
            raise ValueError("the control method needs at least 3 negative-control cells")
        ctrl = np.asarray(controls, np.float64)
        return float(ctrl.mean() + 3 * ctrl.std(ddof=1))
    if method == "otsu":
        from skimage.filters import threshold_otsu

        if v.size < 3:
            return float(np.inf)
        # the floor: negative cells read near 0 after background subtraction, and their logs
        # would spread over orders of magnitude of noise; 1% of the bright end keeps them together
        pos = np.log(np.maximum(v, max(float(np.percentile(v, 1)), 0.01 * float(np.percentile(v, 99)), 1e-3)))
        if np.ptp(pos) < 1e-6:
            return float(np.inf)
        return float(np.exp(threshold_otsu(pos)))
    raise ValueError(f"gate method must be otsu, control or a number, not {method!r}")


def gate(df, channel: str, method: str | float = "otsu", *, column: str = "mean", controls: np.ndarray | None = None) -> float:
    """Adds ``<channel>_positive`` to ``df`` (background-subtracted ``<channel>_<column>``);
    returns the threshold (in the same background-subtracted units)."""
    bg = df.attrs.get("background", {}).get(channel, 0.0)
    v = df[f"{channel}_{column}"].to_numpy(np.float64) - bg
    t = gate_threshold(v, method, controls)
    df[f"{channel}_positive"] = v > t
    return t


def positivity(df, channels: list[str]) -> dict[str, float]:
    """Counts and fractions of each positive/negative combination of ``channels`` (gated first)."""
    n = len(df)
    out: dict[str, float] = {"cells": float(n)}
    if n == 0:
        return out
    pos = {c: df[f"{c}_positive"].to_numpy(bool) for c in channels}
    for c in channels:
        out[f"{c}+"] = float(pos[c].sum())
        out[f"{c}+ fraction"] = float(pos[c].mean())
    if len(channels) == 2:
        a, b = channels
        for sa, ma in (("+", pos[a]), ("-", ~pos[a])):
            for sb, mb in (("+", pos[b]), ("-", ~pos[b])):
                out[f"{a}{sa} {b}{sb}"] = float((ma & mb).sum())
                out[f"{a}{sa} {b}{sb} fraction"] = float((ma & mb).mean())
    return out


# -- spots ------------------------------------------------------------------------------------------


def detect_spots(channel: np.ndarray, sigma: float = 1.5, *, k: float = 4.0, labels: np.ndarray | None = None,
                 min_distance: int | None = None) -> np.ndarray:  # fmt: skip
    """Spots as rows ``(y, x, amplitude, cell)``.

    Candidates are local maxima of the negative Laplacian of Gaussian (scale ``sigma`` ~ spot
    radius / sqrt 2). A candidate is kept when it stands out from its own surroundings: its
    peak (3 x 3 mean) exceeds the median of a ring around it (from 2.5 to 4.5 sigma) by ``k``
    times the ring's robust spread plus the pixel noise. This keeps bright spots on a
    textured or uneven signal and rejects the texture's own maxima. ``amplitude`` is peak minus
    ring; ``cell`` the label under the spot (0 outside cells; only cells when ``labels`` is
    given)."""
    from skimage.feature import peak_local_max

    a = np.asarray(channel, np.float32)
    resp = -ndi.gaussian_laplace(a, sigma) * sigma**2
    med = float(np.median(resp))
    rnoise = 1.4826 * float(np.median(np.abs(resp - med)))
    md = min_distance if min_distance is not None else max(1, int(round(1.5 * sigma)))
    pk = peak_local_max(resp, min_distance=md, threshold_abs=med + 2 * max(rnoise, 1e-6), exclude_border=False,
                        labels=(np.asarray(labels) > 0).astype(np.int32) if labels is not None else None)  # fmt: skip
    if pk.size == 0:
        return np.zeros((0, 4), np.float32)
    d = np.diff(a, axis=1)
    pix_noise = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2)
    peak = ndi.uniform_filter(a, 3)
    r0, r1 = 2.5 * sigma, 4.5 * sigma
    R = int(np.ceil(r1))
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    rr = np.hypot(yy, xx)
    ring = np.argwhere((rr >= r0) & (rr <= r1)) - R
    h, w = a.shape
    keep = []
    amp = []
    for y, x in pk:
        ys, xs = ring[:, 0] + y, ring[:, 1] + x
        ok = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        vals = a[ys[ok], xs[ok]]
        if vals.size < 6:
            continue
        rmed = float(np.median(vals))
        spread = 1.4826 * float(np.median(np.abs(vals - rmed)))
        excess = float(peak[y, x]) - rmed
        if excess > k * (spread + pix_noise):
            keep.append((y, x))
            amp.append(excess)
    if not keep:
        return np.zeros((0, 4), np.float32)
    pk = np.array(keep)
    cell = np.asarray(labels)[pk[:, 0], pk[:, 1]] if labels is not None else np.zeros(len(pk))
    return np.column_stack([pk[:, 0], pk[:, 1], np.array(amp), cell]).astype(np.float32)


def estimate_spot_sigma(channel: np.ndarray, *, n: int = 40, sigmas: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)) -> float | None:
    """The scale of the spots in a channel: at the ``n`` strongest small-scale peaks, the sigma
    whose scale-normalised LoG response is largest; the median over peaks. None when there are
    too few peaks."""
    from skimage.feature import peak_local_max

    a = np.asarray(channel, np.float32)
    stack = np.stack([-ndi.gaussian_laplace(a, s) * s**2 for s in sigmas])
    peaks = peak_local_max(stack[0], min_distance=3, num_peaks=n, exclude_border=4)
    if len(peaks) < 5:
        return None
    best = np.asarray(sigmas)[np.argmax(stack[:, peaks[:, 0], peaks[:, 1]], axis=0)]
    return float(np.median(best))


def spots_per_cell(spots: np.ndarray, cell_ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(cell_ids, np.int64)
    if spots.size == 0:
        return np.zeros(len(ids), int)
    counts = np.bincount(spots[:, 3].astype(np.int64), minlength=int(ids.max(initial=0)) + 1)
    return counts[ids]


# -- colocalisation ---------------------------------------------------------------------------------


@dataclass
class Coloc:
    pearson: float  # all pixels in the mask
    pearson_above: float  # pixels above both thresholds
    m1: float  # fraction of channel A's intensity (above its threshold) where B is above its threshold
    m2: float  # the same for B
    threshold_a: float
    threshold_b: float
    costes: bool  # thresholds from Costes' method (False: no positive correlation; Otsu thresholds)
    p_value: float | None  # Costes randomisation: share of shuffled images with r >= the observed r
    n_pixels: int

    def to_dict(self) -> dict:
        return asdict(self)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    return float(np.dot(a, b) / d) if d > 0 else float("nan")


def costes_thresholds(a: np.ndarray, b: np.ndarray) -> tuple[float, float, bool]:
    """Costes' thresholds: along the orthogonal regression line of B on A, the highest pair
    (Ta, Tb) for which the pixels below either threshold no longer correlate (r <= 0).
    Returns (Ta, Tb, found)."""
    from skimage.filters import threshold_otsu

    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = float(np.mean((a - ma) * (b - mb)))
    if cov <= 0 or va <= 0 or vb <= 0:
        return float(threshold_otsu(a)), float(threshold_otsu(b)), False
    slope = (vb - va + np.sqrt((vb - va) ** 2 + 4 * cov**2)) / (2 * cov)
    icpt = mb - slope * ma

    def r_below(ta: float) -> float:
        below = (a < ta) | (b < slope * ta + icpt)
        return _pearson(a[below], b[below]) if below.sum() > 10 else 1.0

    hi, lo = float(a.max()), float(a.min())
    grid = np.linspace(hi, lo, 64)
    prev = hi
    for t in grid:
        r = r_below(t)
        if np.isfinite(r) and r <= 0:
            # refine between the last threshold with r > 0 (prev) and this one
            x0, x1 = t, prev
            for _ in range(20):
                mid = 0.5 * (x0 + x1)
                rm = r_below(mid)
                if np.isfinite(rm) and rm <= 0:
                    x0 = mid
                else:
                    x1 = mid
            return float(x0), float(slope * x0 + icpt), True
        prev = t
    return float(threshold_otsu(a)), float(threshold_otsu(b)), False


def _block_shuffle(b: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    h, w = b.shape
    hb, wb = h // block, w // block
    core = b[: hb * block, : wb * block].reshape(hb, block, wb, block).swapaxes(1, 2).reshape(hb * wb, block, block)
    core = core[rng.permutation(hb * wb)]
    return core.reshape(hb, wb, block, block).swapaxes(1, 2).reshape(hb * block, wb * block)


def colocalisation(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, *, n_random: int = 100,
                   block: int = 3, seed: int = 0, max_pixels: int = 400_000) -> Coloc:  # fmt: skip
    """Colocalisation of two corrected channels within ``mask`` (default: the whole image).
    ``block`` is the shuffled block size in pixels (about the resolution, the PSF's FWHM);
    ``n_random`` 0 skips the randomisation test."""
    A = np.asarray(a, np.float32)
    B = np.asarray(b, np.float32)
    m = np.ones(A.shape, bool) if mask is None else np.asarray(mask, bool)
    av, bv = A[m].astype(np.float64), B[m].astype(np.float64)
    n = int(av.size)
    if n < 10:
        raise ValueError("too few pixels for colocalisation")
    rng = np.random.default_rng(seed)
    sub = rng.choice(n, max_pixels, replace=False) if n > max_pixels else slice(None)
    ta, tb, found = costes_thresholds(av[sub], bv[sub])
    r = _pearson(av, bv)
    above = (av > ta) & (bv > tb)
    ra = _pearson(av[above], bv[above])
    sa = av[av > ta].sum()
    sb = bv[bv > tb].sum()
    m1 = float(av[(av > ta) & (bv > tb)].sum() / sa) if sa > 0 else float("nan")
    m2 = float(bv[(bv > tb) & (av > ta)].sum() / sb) if sb > 0 else float("nan")
    p = None
    if n_random > 0:
        hits = 0
        for _ in range(n_random):
            bs = _block_shuffle(B, block, rng)
            mm = m[: bs.shape[0], : bs.shape[1]]
            rr = _pearson(A[: bs.shape[0], : bs.shape[1]][mm].astype(np.float64), bs[mm].astype(np.float64))
            hits += int(np.isfinite(rr) and rr >= r)
        p = (hits + 1) / (n_random + 1)
    return Coloc(r, ra, m1, m2, ta, tb, found, p, n)


def coloc_per_cell(a: np.ndarray, b: np.ndarray, cells: np.ndarray, threshold_a: float, threshold_b: float) -> dict[str, np.ndarray]:
    """Pearson, M1 and M2 for every cell, with the image's thresholds (cells are too small for
    their own Costes thresholds). Returns arrays in the order of the sorted cell ids."""
    lab = np.asarray(cells, np.int32)
    ids = np.unique(lab[lab > 0])
    A = np.asarray(a, np.float64)
    B = np.asarray(b, np.float64)
    order = np.argsort(lab.ravel(), kind="stable")
    sl = lab.ravel()[order]
    starts = np.searchsorted(sl, ids)
    ends = np.searchsorted(sl, ids, side="right")
    av, bv = A.ravel()[order], B.ravel()[order]
    pr, m1, m2 = (np.full(len(ids), np.nan) for _ in range(3))
    for k, (s, e) in enumerate(zip(starts, ends, strict=True)):
        x, y = av[s:e], bv[s:e]
        pr[k] = _pearson(x, y)
        sa, sb = x[x > threshold_a].sum(), y[y > threshold_b].sum()
        both = (x > threshold_a) & (y > threshold_b)
        m1[k] = x[both].sum() / sa if sa > 0 else np.nan
        m2[k] = y[both].sum() / sb if sb > 0 else np.nan
    return {"cell": ids, "pearson": pr, "m1": m1, "m2": m2}


def object_overlap(labels_a: np.ndarray, labels_b: np.ndarray) -> dict[str, float]:
    """Object-based colocalisation: share of A objects touching a B object and the reverse, and
    the median distance from each A object's centroid to the nearest B centroid (pixels)."""
    from scipy.spatial import cKDTree

    la, lb = np.asarray(labels_a, np.int32), np.asarray(labels_b, np.int32)
    ia, ib = np.unique(la[la > 0]), np.unique(lb[lb > 0])
    if ia.size == 0 or ib.size == 0:
        return {"a_objects": float(ia.size), "b_objects": float(ib.size), "a_overlapping": float("nan"),
                "b_overlapping": float("nan"), "median_nearest_px": float("nan")}  # fmt: skip
    a_hit = np.unique(la[(la > 0) & (lb > 0)])
    b_hit = np.unique(lb[(la > 0) & (lb > 0)])
    ca = np.array(ndi.center_of_mass(np.ones_like(la), la, ia))
    cb = np.array(ndi.center_of_mass(np.ones_like(lb), lb, ib))
    d, _ = cKDTree(cb).query(ca)
    return {"a_objects": float(ia.size), "b_objects": float(ib.size), "a_overlapping": float(a_hit.size / ia.size),
            "b_overlapping": float(b_hit.size / ib.size), "median_nearest_px": float(np.median(d))}  # fmt: skip


__all__ = [
    "Coloc", "background_levels", "coloc_per_cell", "colocalisation", "costes_thresholds", "detect_spots", "estimate_spot_sigma", "gate",
    "gate_threshold", "measure_cells", "object_overlap", "positivity", "spots_per_cell",
]  # fmt: skip
