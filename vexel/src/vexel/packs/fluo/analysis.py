"""One analysis of a fluorescence image: corrections, segmentation, measurements.

``Settings`` holds every choice (channel roles, segmentation method, corrections, gates,
colocalisation pairs, spot channels). ``WORKFLOWS`` are ready-made settings for the common
questions; ``adapt`` fits a workflow's sizes to the image (nucleus diameter, background radius,
expansion) and says what it changed and why; ``run`` does the work and returns a ``Result``.

Order (fixed): corrections (``prep``; denoising and deconvolution of the z-stack before
projection, ``restore``) -> segmentation on the corrected (and restored) image -> measurements
on the measurement version of the corrected image (no clipping, background level between
cells subtracted; not denoised or deconvolved unless ``measure_deconvolved``) -> gates, spots,
colocalisation.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from vexel.packs.fluo import measure as ms
from vexel.packs.fluo import prep as pp
from vexel.packs.fluo import restore as rs
from vexel.packs.fluo import segment as sg
from vexel.packs.fluo.io import FluoImage

_NUCLEAR = re.compile(r"dapi|hoechst|draq|nuc|h2b|405", re.I)
_CYTO = re.compile(r"actin|phalloidin|tubulin|cellmask|wga|membrane|memb|cyto|cfse|calcein|cell\s*tracker|vimentin", re.I)
_LIVE = re.compile(r"calcein|\bfda\b|fluorescein\s*diacetate|cfda|live", re.I)
_DEAD = re.compile(r"propidium|\bpi\b|ethd|ethidium|7-?aad|sytox|dead|draq\s*7|to-?pro", re.I)


COSTES_NOTE = ("没有找到 Costes 阈值：两个通道在任何阈值以下仍然相关，M1/M2 改用 Otsu 阈值。"
               "常见原因：没有校正串扰（一个染料的光漏进另一个通道）、背景不均，或视野里几乎没有背景。")


@dataclass
class Settings:
    nuclear: int | None = 0  # nuclear stain channel (None: none)
    cytoplasm: int | None = None  # cytoplasm or membrane channel (None: grow cells from nuclei)
    method: str = "auto"  # auto, classical, cellsam, stardist, instanseg
    diameter: float | None = None  # nucleus diameter in pixels (None: estimated)
    expand: float = 10.0  # pixels nuclei grow into cells when there is no cytoplasm channel
    offset_auto: bool = True
    offset: float | None = None
    background_radius: float | None = None  # rolling ball radius in pixels (None: from the cell size)
    background_method: str = "rolling_ball"
    mixing: list[list[float]] | None = None  # bleed-through mixing matrix (channels x channels)
    register_to: int | None = None
    gates: dict[str, Any] = field(default_factory=dict)  # channel name -> "otsu" or a number
    coloc: list[tuple[str, str]] = field(default_factory=list)  # channel name pairs
    coloc_random: int = 100
    coloc_block: int = 3
    spots: dict[str, float] = field(default_factory=dict)  # channel name -> spot sigma (pixels)
    spot_k: float = 4.0
    mad_k: float = 3.0  # positive pixels: above the background median + mad_k x MAD
    ring_um: float | None = None  # perinuclear ring width in µm (pixels when the image has no scale); None: no ring
    exclude_border: bool = True  # exclude border-truncated cells from summary statistics (ISO 13322-1)
    bit_depth_override: int | None = None  # override detector bit depth (e.g. 12 for 12-bit camera stored in uint16)
    viability: dict[str, Any] | None = None  # live/dead stain: {"live": channel, "dead": channel, "live_gate", "dead_gate"}
    region: list[int] | None = None  # 框选区域 [y0, x0, y1, x1] (pixels): only cells whose centre is inside are measured; None: the whole image
    flat_path: str | None = None  # a measured flat-field image (one channel for all, or one per channel)
    denoise: str = "none"  # none, gaussian, median, nlm (before deconvolution; for segmentation)
    denoise_strength: float = 1.0
    decon: str = "none"  # none, rl (Richardson-Lucy), wiener, sparse (sparse-Hessian, then Richardson-Lucy); a z-stack in 3D before projection
    decon_iterations: int = 30  # Richardson-Lucy's (also after the sparse step)
    decon_tv: float = 0.0  # total-variation regularisation of Richardson-Lucy (0: none; 0.001-0.01 typical)
    decon_fidelity: float = 0.0  # sparse: how closely the reconstruction follows the image (0: from its noise)
    decon_sparsity: float = 0.02  # sparse: the ℓ1 weight relative to the fidelity (0: Hessian only)
    decon_sparse_iterations: int = 50  # sparse: split Bregman iterations of the Hessian step
    decon_z_continuity: float = 1.0  # sparse, z-stack: the weight of continuity along z
    psf_source: str = "theoretical"  # theoretical (from the optics) or file (psf_path)
    psf_path: str | None = None
    na: float | None = None  # optics overrides for the theoretical PSF (None: from the file's metadata)
    immersion: str | None = None
    modality: str | None = None  # widefield or confocal
    measure_deconvolved: bool = False  # advanced: measure intensities on the restored image too

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["coloc"] = [list(p) for p in self.coloc]
        if self.region is not None:
            d["region"] = [int(v) for v in self.region]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Settings:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "coloc" in known:
            known["coloc"] = [tuple(p) for p in known["coloc"]]
        return cls(**known)


@dataclass(frozen=True)
class Workflow:
    key: str
    name: str
    description: str
    needs: tuple[str, ...]  # "nuclear", "cytoplasm", "marker", "two markers"


WORKFLOWS: dict[str, Workflow] = {
    "nuclei": Workflow("nuclei", "细胞核计数", "在核染色通道上分割细胞核，计数并测每个核的面积、形状和各通道强度。", ("nuclear",)),
    "cells": Workflow("cells", "细胞与强度", "细胞核 + 细胞（有胞质或膜通道时沿染色边界，否则从核向外扩展），每个细胞每个通道的平均、积分强度与 CTCF。", ("nuclear",)),
    "positivity": Workflow("positivity", "阳性判读", "按每个细胞的强度把各标记通道分为阳性、阴性（对数强度上的 Otsu，或手动阈值），给出单阳、双阳比例。", ("nuclear", "marker")),
    "translocation": Workflow("translocation", "核质转位", "标记在细胞核与胞质中的平均强度之比（扣除背景），用于 NF-κB、YAP、TFEB 等的入核分析。", ("nuclear", "marker")),
    "spots": Workflow("spots", "斑点计数", "在标记通道上找亮斑（FISH、γH2AX 焦点、囊泡），按细胞计数并测亮度。", ("nuclear", "marker")),
    "viability": Workflow("viability", "活/死染色", "活细胞染料（Calcein-AM 等）和死细胞染料（PI、EthD-1 等）判断每个细胞是活是死，给出存活率；没有核染色时，死细胞按死细胞染料的核单独计数。", ("live", "dead")),
    "coloc": Workflow("coloc", "共定位", "两个通道的 Pearson 相关、Manders M1/M2（Costes 自动阈值）与随机化检验；整幅图一次，每个细胞一次。", ("two markers",)),
}  # fmt: skip


def guess_roles(img: FluoImage) -> tuple[int | None, int | None, list[int]]:
    """(nuclear channel, cytoplasm channel, marker channels) from channel names and colours."""
    nuc = next((i for i, n in enumerate(img.names) if _NUCLEAR.search(n)), None)
    if nuc is None:
        nuc = next((i for i, c in enumerate(img.colours) if c == "#3b82f6"), None)
    if nuc is None and img.n_channels > 1:
        nuc = 0
    cyto = next((i for i, n in enumerate(img.names) if _CYTO.search(n) and i != nuc), None)
    markers = [i for i in range(img.n_channels) if i not in (nuc, cyto)]
    if img.n_channels == 1:
        return 0, None, []
    return nuc, cyto, markers


def viability_channels(img: FluoImage, nuclear: int | None) -> tuple[int | None, int | None]:
    """(live-stain channel, dead-stain channel) from the names (Calcein, FDA / PI, EthD-1,
    7-AAD, SYTOX ...), else from the colours (green live, red dead), else the first two
    channels besides the nuclear stain."""
    others = [i for i in range(img.n_channels) if i != nuclear]
    live = next((i for i in others if _LIVE.search(img.names[i])), None)
    dead = next((i for i in others if _DEAD.search(img.names[i]) and i != live), None)
    green = {"#22c55e", "#10b981", "#4ade80"}
    red = {"#ef4444", "#f97316", "#dc2626", "#e11d48"}
    if live is None:
        live = next((i for i in others if img.colours[i].lower() in green and i != dead), None)
    if dead is None:
        dead = next((i for i in others if img.colours[i].lower() in red and i != live), None)
    rest = [i for i in others if i not in (live, dead)]
    if live is None and rest:
        live = rest.pop(0)
    if dead is None and rest:
        dead = rest.pop(0)
    return live, dead


def workflow_settings(key: str, img: FluoImage, *, nuclear: int | None = -1, cytoplasm: int | None = -1,
                      markers: list[int] | None = None) -> Settings:  # fmt: skip
    """Settings for a workflow on this image (channel roles guessed unless given; -1 = guess)."""
    if key not in WORKFLOWS:
        raise KeyError(f"unknown workflow {key!r}; choose {', '.join(WORKFLOWS)}")
    g_nuc, g_cyto, g_markers = guess_roles(img)
    nuc = g_nuc if nuclear == -1 else nuclear
    cyto = g_cyto if cytoplasm == -1 else cytoplasm
    mk = [m for m in (g_markers if markers is None else markers) if m not in (nuc, cyto)] or [
        i for i in range(img.n_channels) if i != nuc
    ]
    s = Settings(nuclear=nuc, cytoplasm=cyto if key != "nuclei" else None)
    names = img.names
    if key == "positivity":
        s.gates = {names[m]: "otsu" for m in mk}
    elif key == "translocation":
        s.gates = {}
        s.ring_um = 1.0  # nucleus / perinuclear ring as well: works without a cytoplasm stain
    elif key == "spots":
        if not mk:
            raise ValueError("spot counting needs a marker channel besides the nuclear stain")
        s.spots = {names[mk[0]]: 1.5}
    elif key == "viability":
        if nuc is not None and not _NUCLEAR.search(names[nuc]) and (
            _LIVE.search(names[nuc]) or _DEAD.search(names[nuc]) or (nuclear == -1 and img.n_channels == 2)
        ):
            nuc = None  # a two-colour kit (Calcein + PI): no nuclear stain
            s.nuclear = None
        live, dead = viability_channels(img, nuc)
        if live is None or dead is None:
            raise ValueError("live/dead needs a live-cell and a dead-cell stain channel besides the nuclear stain")
        s.viability = {"live": names[live], "dead": names[dead]}
        if nuc is None:
            s.cytoplasm = live  # cells from the live stain; dead cells from the dead stain's nuclei
    elif key == "coloc":
        pair = mk[:2] if len(mk) >= 2 else [i for i in range(img.n_channels) if i != nuc][:2]
        if len(pair) < 2:
            raise ValueError("colocalisation needs two channels besides the nuclear stain")
        s.coloc = [(names[pair[0]], names[pair[1]])]
    return s


# -- adjusting to the image ------------------------------------------------------------------------


@dataclass
class Change:
    setting: str
    before: Any
    after: Any
    why: str

    def text(self) -> str:
        f = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)  # noqa: E731
        return f"{self.setting}：{f(self.before)} → {f(self.after)}（{self.why}）"


def adapt(settings: Settings, img: FluoImage, seg_channels: np.ndarray | None = None) -> tuple[Settings, list[Change]]:
    """The settings with their sizes fitted to the image: nucleus diameter measured on the
    nuclear channel, background radius 3 x that diameter (larger than a cell), expansion for
    cells without a cytoplasm channel 0.6 x the diameter. Settings the user fixed (non-None
    diameter / radius) are kept."""
    s = replace(settings)
    changes: list[Change] = []
    c = img.channels if seg_channels is None else seg_channels
    ref = s.nuclear if s.nuclear is not None else s.cytoplasm
    if ref is None:
        return s, changes
    d = s.diameter
    if d is None:
        from scipy import ndimage as ndi
        from skimage.filters import threshold_otsu

        a = ndi.gaussian_filter(np.asarray(c[ref], np.float32), 1.0)
        bg = pp.background(a, radius=max(a.shape) / 8, method="gaussian")
        a = a - bg
        mask = ndi.binary_fill_holes(a > threshold_otsu(a))
        d = sg.nucleus_diameter(mask)
        if d > 0:
            changes.append(Change("核直径", "自动", round(d, 1), "在核通道上按大小中位数测得"))
            s.diameter = float(d)
    if d and s.background_radius is None:
        s.background_radius = float(round(max(15.0, 3 * d)))
        changes.append(Change("背景半径", "自动", s.background_radius, "取核直径的 3 倍，大于一个细胞"))
    if d and s.cytoplasm is None and settings.expand == Settings.expand:
        new = float(round(0.6 * d, 1))
        if abs(new - s.expand) >= 0.5:
            changes.append(Change("细胞扩展", s.expand, new, "没有胞质或膜通道，从核向外扩展约 0.6 个核直径"))
            s.expand = new
    for name, sigma in list(s.spots.items()):
        new = ms.estimate_spot_sigma(c[img.index(name)])
        if new and abs(new - sigma) >= 0.25:
            changes.append(Change(f"{name} 斑点尺度", sigma, round(new, 2), "按图中最亮斑点的大小测得"))
            s.spots[name] = round(new, 2)
    return s, changes


# -- live / dead -------------------------------------------------------------------------------------

LIVE, DEAD, DOUBLE, UNSTAINED = "live", "dead", "double", "unstained"
_STATE_ORDER = (LIVE, DEAD, DOUBLE, UNSTAINED)


def _noise_floor(channel: np.ndarray, objects: np.ndarray, k: float = 5.0) -> float:
    """The background median + ``k`` robust SDs of the pixels outside ``objects``."""
    between = channel[objects == 0]
    if between.size < 100:
        between = channel.ravel()
    med = float(np.median(between))
    return med + k * max(1.4826 * float(np.median(np.abs(between - med))), 1e-6)


def drop_faint(labels: np.ndarray, channel: np.ndarray) -> np.ndarray:
    """Objects whose mean is not clearly above the background noise removed (a stain that is
    absent from the field still gives "objects" in its noise). Labels renumbered 1..n."""
    from skimage.segmentation import relabel_sequential

    lab = np.asarray(labels)
    c = np.asarray(channel, np.float32)
    n = int(lab.max())
    if n == 0:
        return lab
    floor = _noise_floor(c, lab)
    means = np.asarray(ndi.mean(c, lab, np.arange(1, n + 1)))
    keep = np.zeros(n + 1, bool)
    keep[1:] = means > floor
    return relabel_sequential(np.where(keep[lab], lab, 0))[0]


def add_dead_cells(cells: np.ndarray, dead_channel: np.ndarray, *, diameter: float | None = None) -> tuple[np.ndarray, int]:
    """Without a nuclear stain the cells come from the live stain, so dead cells (no live stain)
    are missing: the dead stain's nuclei that lie mostly outside the live cells, and are clearly
    brighter than the background noise between cells, are added as cells of their own. Returns
    the labels and how many were added."""
    d = np.asarray(dead_channel, np.float32)
    nuc = sg.nuclei_classical(d, diameter=diameter)
    out = np.asarray(cells).copy()
    floor = _noise_floor(d, (out > 0) | (nuc > 0))  # an empty dead channel: Otsu still finds "nuclei" in the noise
    nxt = int(out.max()) + 1
    added = 0
    for k in range(1, int(nuc.max()) + 1):
        m = nuc == k
        n = int(m.sum())
        if n == 0 or (out[m] > 0).sum() > 0.5 * n:
            continue  # inside a live cell: that cell is measured as double-stained
        if float(d[m].mean()) <= floor:
            continue
        out[m & (out == 0)] = nxt
        nxt += 1
        added += 1
    return out, added


def _stained(df, channel: str, column: str, method: Any) -> tuple[np.ndarray, float]:
    """Which cells carry a stain: brighter than a threshold (Otsu on log intensities when the cells
    form two groups at least 3x apart, else no population threshold) and, as a floor, a mean above
    the pixel noise of the background (median + k x MAD between cells). The floor keeps an
    all-live or all-dead field from being split in two by Otsu."""
    bg = df.attrs.get("background", {}).get(channel, 0.0)
    v = df[f"{channel}_{column}"].to_numpy(np.float64) - bg
    floor = float(df.attrs.get("positive_threshold", {}).get(channel, bg)) - bg
    if isinstance(method, str) and method == "otsu":
        t = ms.gate_threshold(v, "otsu")
        lo, hi = v[v <= t], v[v > t]
        if not (len(lo) and len(hi) and np.isfinite(t) and np.median(hi) >= 3 * max(float(np.median(lo)), floor, 1e-6)):
            t = floor
        t = max(t, floor)
        return v > t, t
    t = ms.gate_threshold(v, method)
    return v > t, t


def classify_viability(df, v: dict[str, Any]) -> dict[str, float]:
    """Adds ``live_stain``, ``dead_stain`` and ``state`` (live, dead, double, unstained) to ``df``.
    A cell with the dead stain has a broken membrane and counts as dead even with some live stain
    left (``double``: dying, reported apart). The dead stain is read in the nucleus when nuclei
    exist (PI, EthD-1 stain DNA). Returns the two thresholds."""
    live, dead = v["live"], v["dead"]
    dcol = "nucleus_mean" if f"{dead}_nucleus_mean" in df else "mean"
    is_live, t_live = _stained(df, live, "mean", v.get("live_gate", "otsu"))
    is_dead, t_dead = _stained(df, dead, dcol, v.get("dead_gate", "otsu"))
    df["live_stain"] = is_live
    df["dead_stain"] = is_dead
    state = np.where(is_dead & is_live, DOUBLE, np.where(is_dead, DEAD, np.where(is_live, LIVE, UNSTAINED)))
    df["state"] = state
    return {live: t_live, dead: t_dead}


def viability_summary(df) -> dict[str, float]:
    """Counts per state and the viability: live / (live + dead + double). Unstained cells (neither
    stain) are left out of the ratio and counted apart."""
    st = df["state"].to_numpy()
    out: dict[str, float] = {k: float((st == k).sum()) for k in _STATE_ORDER}
    stained = out[LIVE] + out[DEAD] + out[DOUBLE]
    out["viability"] = out[LIVE] / stained if stained else float("nan")
    return out


# -- running ---------------------------------------------------------------------------------------


@dataclass
class Result:
    image: FluoImage
    settings: Settings
    seg_channels: np.ndarray  # corrected, for segmentation and display
    meas_channels: np.ndarray  # corrected, for measuring (not clipped, no rolling ball)
    segmentation: sg.Segmentation
    cells: Any  # pandas DataFrame, one row per cell
    summary: dict[str, Any]
    coloc: dict[str, ms.Coloc] = field(default_factory=dict)
    spots: dict[str, np.ndarray] = field(default_factory=dict)
    qc: list[pp.ChannelQC] = field(default_factory=list)
    prep_log: list[str] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)
    gates: dict[str, float] = field(default_factory=dict)
    dims: int = 2  # 3: a z-stack analysed in 3D (labels (Z, Y, X), channels (C, Z, Y, X))
    meas_base: np.ndarray | None = None  # 2D: the measurement version before the background between cells (for remeasure)


def load_flat(path: str, img: FluoImage) -> dict[int, np.ndarray]:
    """The flat-field images from ``path`` per channel of ``img``: one channel is used for every
    channel, or one per channel; its size must match the image."""
    from vexel.packs.fluo.io import read

    flat = read(path, projection="mean").channels
    if flat.shape[1:] != img.channels.shape[1:]:
        raise ValueError(f"平场图大小 {flat.shape[2]}×{flat.shape[1]} 与图像 {img.shape[1]}×{img.shape[0]} 不同")
    if flat.shape[0] == 1:
        return {i: flat[0] for i in range(img.n_channels)}
    if flat.shape[0] != img.n_channels:
        raise ValueError(f"平场图有 {flat.shape[0]} 个通道，图像有 {img.n_channels} 个：请用单通道或同样通道数的平场图")
    return {i: flat[i] for i in range(img.n_channels)}


def make_prep(s: Settings, img: FluoImage | None = None) -> pp.Prep:
    flat = load_flat(s.flat_path, img) if s.flat_path and img is not None else {}
    return pp.Prep(offset=s.offset, offset_auto=s.offset_auto and s.offset is None, flat=flat,
                   mixing=None if s.mixing is None else np.asarray(s.mixing, np.float64), register_to=s.register_to,
                   background_radius=s.background_radius, background_method=s.background_method)  # fmt: skip


def corrected(img: FluoImage, s: Settings, p: pp.Prep, *, measurement: bool = False) -> np.ndarray:
    """The segmentation (or ``measurement``) version of ``img`` after ``p``, as ``prepared`` makes it."""
    if not rs.needed(s):
        return p.apply(img.channels, measurement=measurement)
    return prepared(img, s, p)[1 if measurement else 0]


def prepared(img: FluoImage, s: Settings, p: pp.Prep) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The segmentation and measurement versions of ``img`` after ``p`` (restoring the z-stack
    once when ``s`` asks for it) and the log of what was done."""
    if not rs.needed(s):
        seg_c = p.apply(img.channels)
        log = list(p.log)
        return seg_c, p.apply(img.channels, measurement=True), log
    how = img.projection or "max"
    from vexel.packs.fluo.io import _project

    seg_c, meas_c = p.apply_both(img.channels, stack=img.stack, restore=lambda d, lg: rs.restore(d, img, s, lg),
                                 project=lambda st: _project(st, how)[0], restore_measurement=s.measure_deconvolved)  # fmt: skip
    log = list(p.log)
    log.append("measured on the " + ("restored (denoised / deconvolved) image" if s.measure_deconvolved else
                                     "corrected image, not denoised or deconvolved"))  # fmt: skip
    return seg_c, meas_c, log


def run(img: FluoImage, settings: Settings, *, adapt_to_image: bool = True, progress=None, run_model=None) -> Result:
    """The whole analysis (see the module docstring). ``progress(step_text)`` is called between steps."""
    say = progress or (lambda _t: None)
    changes: list[Change] = []
    s = settings
    if adapt_to_image:
        say("按图像调整参数")
        s, changes = adapt(settings, img)
    say("图像校正")
    p = make_prep(s, img)
    if rs.needed(s):
        say("去噪与反卷积")
    seg_c, meas_c, log = prepared(img, s, p)
    eff_sat = float(2 ** int(s.bit_depth_override) - 1) if s.bit_depth_override else img.saturation
    qc = pp.channel_qc(img.channels, eff_sat)
    say("分割")
    seg = sg.segment(seg_c, s.nuclear, s.cytoplasm, method=s.method, diameter=s.diameter, expand=s.expand,
                     pixel_size=img.pixel_size, run_model=run_model)  # fmt: skip
    cells = seg.cells if seg.cells is not None else seg.nuclei
    if s.viability and s.nuclear is None:
        say("死细胞")
        cells = drop_faint(cells, seg_c[img.index(s.viability["live"])])
        cells, added = add_dead_cells(cells, seg_c[img.index(s.viability["dead"])], diameter=s.diameter)
        seg = sg.Segmentation(seg.nuclei, cells, seg.used, seg.note, seg.details)
        log.append(f"live/dead without a nuclear stain: {added} dead-stain nuclei outside live cells added as cells")
    return _measure(img, s, seg_c, meas_c, seg, qc, log, changes, eff_sat, say)


def remeasure(res: Result, cells: np.ndarray, nuclei: np.ndarray | None, *, note: str = "") -> Result:
    """The measurements again on labels edited by hand (cells deleted, merged, split or drawn),
    without segmenting again: same image, settings and corrections. ``nuclei`` must keep
    nucleus i inside cell i (``fluo.edit`` does). 2D results only."""
    if res.dims != 2:
        raise ValueError("editing labels works on 2D results")
    img, s = res.image, res.settings
    if res.meas_base is not None:  # the run's own measurement version: same numbers, no second restoration
        meas_c = res.meas_base
    else:
        meas_c = prepared(img, s, make_prep(s, img))[1]
    eff_sat = float(2 ** int(s.bit_depth_override) - 1) if s.bit_depth_override else img.saturation
    old = res.segmentation
    used = old.used if old.used.endswith("edited") else f"{old.used} + edited"
    if old.cells is None:  # nuclei only: the edited labels are the nuclei
        seg = sg.Segmentation(cells, None, used, old.note, dict(old.details))
    else:
        seg = sg.Segmentation(nuclei, cells, used, old.note, dict(old.details))
    log = [line for line in res.prep_log if not line.startswith("measurement background")]
    if note:
        log.append(note)
    return _measure(img, s, res.seg_channels, meas_c, seg, list(res.qc), log, list(res.changes), eff_sat, lambda _t: None)


def _keep_region(df: Any, seg: sg.Segmentation, region: list[int], log: list[str]) -> tuple[Any, sg.Segmentation, np.ndarray, np.ndarray]:
    """框选区域: the cells whose centre is inside ``region`` ([y0, x0, y1, x1]); the others leave
    the table and the labels. Returns the table, the labels, the cells' labels and the box mask."""
    cells = seg.cells if seg.cells is not None else seg.nuclei
    y0, x0, y1, x1 = (int(v) for v in region)
    y0, y1 = sorted((max(0, y0), min(cells.shape[0], y1)))
    x0, x1 = sorted((max(0, x0), min(cells.shape[1], x1)))
    box = np.zeros(cells.shape, bool)
    box[y0:y1, x0:x1] = True
    n_all = len(df)
    if n_all:
        attrs = dict(df.attrs)
        df = df[(df["y"] >= y0) & (df["y"] < y1) & (df["x"] >= x0) & (df["x"] < x1)].reset_index(drop=True)
        df.attrs.update(attrs)
    keep = df["cell"].to_numpy() if len(df) else np.zeros(0, int)

    def only(lab: np.ndarray | None) -> np.ndarray | None:
        return None if lab is None else np.where(np.isin(lab, keep), lab, 0).astype(lab.dtype)

    seg = sg.Segmentation(only(seg.nuclei), only(seg.cells), seg.used, seg.note, dict(seg.details))
    log.append(f"region: {len(df)} of {n_all} cells with their centre in rows {y0}-{y1}, columns {x0}-{x1}")
    return df, seg, (seg.cells if seg.cells is not None else seg.nuclei), box


def _measure(img: FluoImage, s: Settings, seg_c: np.ndarray, meas_c: np.ndarray, seg: sg.Segmentation, qc: list, log: list[str],
             changes: list[Change], eff_sat: float, say) -> Result:  # fmt: skip
    """Everything after segmentation: background between the cells, per-cell measurements,
    gates, live/dead, spots, colocalisation and the summary."""
    cells = seg.cells if seg.cells is not None else seg.nuclei
    meas_base = meas_c
    if s.background_radius:  # the measurement version: background surface between the cells
        from skimage.segmentation import expand_labels

        outside = expand_labels(cells, 3) == 0
        meas_c = np.stack([ch - pp.background_surface(ch, outside, s.background_radius / 2) for ch in meas_c])
        log.append(f"measurement background: surface between cells (sigma {s.background_radius / 2:g} px)")
    say("测量")
    ring_px = (s.ring_um / img.pixel_size if img.pixel_size else s.ring_um) if s.ring_um else None
    df = ms.measure_cells(meas_c, cells, img.names, nuclei=seg.nuclei if seg.cells is not None else None,
                          pixel_size=img.pixel_size, saturation=eff_sat, mad_k=s.mad_k, ring_width=ring_px,
                          ring_nuclei=seg.nuclei, raw=img.channels)  # fmt: skip
    bg = np.array([df.attrs.get("background", {}).get(n, 0.0) for n in img.names]) if len(df) else np.zeros(img.n_channels)
    box = None
    if s.region is not None:  # measured with every cell (background between all of them), then only the box's cells kept
        df, seg, cells, box = _keep_region(df, seg, s.region, log)
    gates: dict[str, float] = {}
    for name, method in s.gates.items():
        if len(df):
            gates[name] = ms.gate(df, name, method)
    if s.viability and len(df):
        gates.update(classify_viability(df, s.viability))
    spots: dict[str, np.ndarray] = {}
    for name, sigma in s.spots.items():
        say(f"斑点：{name}")
        sp = ms.detect_spots(seg_c[img.index(name)], sigma, k=s.spot_k, labels=cells)
        spots[name] = sp
        if len(df):
            df[f"{name}_spots"] = ms.spots_per_cell(sp, df["cell"].to_numpy())
    coloc: dict[str, ms.Coloc] = {}
    for a, b in s.coloc:
        say(f"共定位：{a} / {b}")
        ia, ib = img.index(a), img.index(b)
        A, B = meas_c[ia] - bg[ia], meas_c[ib] - bg[ib]
        co = ms.colocalisation(A, B, box, n_random=s.coloc_random, block=s.coloc_block)
        coloc[f"{a}|{b}"] = co
        if len(df):
            per = ms.coloc_per_cell(A, B, cells, co.threshold_a, co.threshold_b)
            order = np.searchsorted(per["cell"], df["cell"].to_numpy())
            for k in ("pearson", "m1", "m2"):
                df[f"{a}|{b}_{k}"] = per[k][order]
    summary: dict[str, Any] = {"cells": int(len(df)), "segmentation": seg.used}
    if s.region is not None:
        summary["region"] = [int(v) for v in s.region]
    if seg.note:
        summary["segmentation_note"] = seg.note
    if seg.nuclei is None and s.nuclear is None and seg.used.startswith("classical") and not s.viability:
        summary["cells_note"] = "没有核染色：细胞轮廓只按亮度划出，挨在一起的细胞常分不开。请核对轮廓"  # F1 0.39 on Galectin-3 (docs/audit_default_methods.md)
    if seg.details.get("provenance"):
        summary["models"] = [seg.details["provenance"]]  # licence, versions, weight SHA-256 (vexel.runtime.weights)
    if len(df):
        at_border = int(df["at_border"].sum()) if "at_border" in df else 0
        stat_df = df[~df["at_border"]] if (s.exclude_border and "at_border" in df and (~df["at_border"]).any()) else df
        if at_border:
            summary["at_border"] = at_border
            summary["complete_cells"] = int(len(df) - at_border)
        if "area_um2" in stat_df:
            summary["median_area_um2"] = float(stat_df["area_um2"].median())
        summary["median_area_px"] = float(stat_df["area_px"].median())
        if "saturated" in df:
            summary["saturated_cells"] = int(df["saturated"].sum())
        if s.gates:
            summary["positivity"] = ms.positivity(stat_df, list(s.gates)[:2] if len(s.gates) >= 2 else list(s.gates))
        if s.viability and "state" in stat_df:
            summary["viability"] = viability_summary(stat_df)
        for name in img.names:
            col = f"{name}_nc_ratio"
            if col in stat_df:
                summary[f"{name}_median_nc_ratio"] = float(np.nanmedian(stat_df[col])) if stat_df[col].notna().any() else float("nan")
        for name in s.spots:
            summary[f"{name}_spots_per_cell"] = float(stat_df[f"{name}_spots"].mean())
        for name in img.names:
            col = f"{name}_nuc_ring_ratio"
            if col in stat_df:
                summary[f"{name}_median_nuc_ring_ratio"] = float(np.nanmedian(stat_df[col])) if stat_df[col].notna().any() else float("nan")
        summary["positive_threshold"] = {n: round(v, 4) for n, v in df.attrs.get("positive_threshold", {}).items()}
    for key, co in coloc.items():
        summary[f"coloc {key}"] = {k: v for k, v in co.to_dict().items() if k != "n_pixels"}
        if not co.costes:
            summary[f"coloc {key}"]["note"] = COSTES_NOTE
    return Result(img, s, seg_c, meas_c, seg, df, summary, coloc, spots, qc, log, changes, gates, meas_base=meas_base)


NOT_IN_3D = "三维分析暂不支持斑点计数和共定位：请在“分析用”里选投影或单层"
VIABILITY_NOT_IN_3D = "三维分析暂不支持活/死染色：请在“分析用”里选投影或单层"


def run_3d(img: FluoImage, settings: Settings, *, adapt_to_image: bool = True, progress=None, run_model=None) -> Result:
    """The analysis on the whole z-stack, in 3D (``seg3d``). Corrections: camera offset (from the
    whole stack) and bleed-through; no rolling ball and no channel registration (each plane's
    background is measured between the cells instead). Workflows with spots or colocalisation
    are not available in 3D yet."""
    from vexel.packs.fluo import seg3d
    from vexel.packs.fluo.volume import z_ratio

    if settings.viability:
        raise ValueError(VIABILITY_NOT_IN_3D)
    if img.stack is None:
        raise ValueError("this image has no z-stack")
    if settings.spots or settings.coloc:
        raise ValueError(NOT_IN_3D)
    say = progress or (lambda _t: None)
    changes: list[Change] = []
    s = settings
    if adapt_to_image:
        say("按图像调整参数")
        s, changes = adapt(settings, img.analysed_as("max"))
    say("图像校正")
    stack = np.asarray(img.stack, np.float32)
    offs = None
    if s.offset_auto and s.offset is None:
        step = max(1, stack.shape[1] // 8)
        offs = [pp.estimate_offset(ch[::step]) for ch in stack]
    elif s.offset is not None:
        offs = s.offset
    eff_sat = float(2 ** int(s.bit_depth_override) - 1) if s.bit_depth_override else img.saturation
    qc = pp.channel_qc(stack, eff_sat)
    flat = load_flat(s.flat_path, img) if s.flat_path else {}
    mixing = None if s.mixing is None else np.asarray(s.mixing, np.float64)
    if not rs.needed(s):
        p = pp.Prep(offset=offs, flat=flat, mixing=mixing)
        seg_c = np.empty(stack.shape, np.float32)
        meas_c = np.empty(stack.shape, np.float32)
        for z in range(stack.shape[1]):
            seg_c[:, z] = p.apply(stack[:, z])
            meas_c[:, z] = p.apply(stack[:, z], measurement=True)
        del stack
        log = list(p.log)
    else:
        # Physical order (matching 2D/projected `run`): offset -> flat -> 3D restore -> linear unmixing
        p_base = pp.Prep(offset=offs, flat=flat)
        base_u = np.empty(stack.shape, np.float32)
        for z in range(stack.shape[1]):
            base_u[:, z] = p_base.apply(stack[:, z], measurement=True)
        del stack
        log = list(p_base.log)
        say("去噪与反卷积")
        restored = rs.restore(base_u if s.measure_deconvolved else np.maximum(base_u, 0.0), img, s, log)
        if mixing is not None:
            seg_c = pp.unmix(np.maximum(restored, 0.0), mixing, clip=True)
            meas_c = pp.unmix(restored if s.measure_deconvolved else base_u, mixing, clip=False)
            log.append("bleed-through removed (linear unmixing)")
        else:
            seg_c = np.maximum(restored, 0.0)
            meas_c = restored if s.measure_deconvolved else base_u
        log.append("measured on the " + ("restored (denoised / deconvolved) stack" if s.measure_deconvolved else
                                         "corrected stack, not denoised or deconvolved"))  # fmt: skip
    log.append("3D: background measured per plane between cells; no rolling ball, no channel registration")
    ratio, known = z_ratio(img.pixel_size, img.z_step)
    say("三维分割")
    seg = seg3d.segment_3d(seg_c, s.nuclear, s.cytoplasm, method=s.method, ratio=ratio, diameter=s.diameter, expand=s.expand,
                           pixel_size=img.pixel_size, run_model=run_model)  # fmt: skip
    cells = seg.cells if seg.cells is not None else seg.nuclei
    say("测量")
    df = seg3d.measure_3d(meas_c, cells, img.names, nuclei=seg.nuclei if seg.cells is not None else None, ratio=ratio,
                          pixel_size=img.pixel_size, z_step=img.z_step, saturation=eff_sat, raw=img.stack)  # fmt: skip
    gates: dict[str, float] = {}
    for name, method in s.gates.items():
        if len(df):
            gates[name] = ms.gate(df, name, method, column="mean_corrected")
    summary: dict[str, Any] = {"cells": int(len(df)), "segmentation": seg.used, "dimensions": 3,
                               "route": seg.details.get("route", "3d"), "z_planes": int(img.stack.shape[1]), "z_known": known}  # fmt: skip
    if not known:
        summary["z_note"] = "z 间距或像素大小未知：按一层 = 一个像素算，体积和形状只能相对比较"
    if seg.note:
        summary["segmentation_note"] = seg.note
    if seg.details.get("provenance"):
        summary["models"] = [seg.details["provenance"]]
    if len(df):
        at_border = int(df["at_border"].sum()) if "at_border" in df else 0
        stat_df = df[~df["at_border"]] if (s.exclude_border and "at_border" in df and (~df["at_border"]).any()) else df
        if at_border:
            summary["at_border"] = at_border
            summary["at_xy_border"] = int(df["at_xy_border"].sum())
            summary["at_z_border"] = int(df["at_z_border"].sum())
            summary["complete_cells"] = int(len(df) - at_border)
        if "saturated" in df:
            summary["saturated_cells"] = int(df["saturated"].sum())
        if "volume_um3" in stat_df:
            summary["median_volume_um3"] = float(stat_df["volume_um3"].median())
        summary["median_volume_vox"] = float(stat_df["volume_vox"].median())
        if s.gates:
            summary["positivity"] = ms.positivity(stat_df, list(s.gates)[:2])
        for name in img.names:
            col = f"{name}_nc_ratio"
            if col in stat_df:
                summary[f"{name}_median_nc_ratio"] = float(np.nanmedian(stat_df[col])) if stat_df[col].notna().any() else float("nan")
    flat = img.analysed_as("max")  # the image the window draws and exports against
    return Result(flat, s, seg_c, meas_c, seg, df, summary, {}, {}, qc, log, changes, gates, dims=3)


__all__ = ["DEAD", "DOUBLE", "LIVE", "NOT_IN_3D", "UNSTAINED", "VIABILITY_NOT_IN_3D", "WORKFLOWS", "Change", "Result", "Settings", "Workflow",
           "add_dead_cells", "adapt", "classify_viability", "corrected", "guess_roles", "prepared", "load_flat", "make_prep", "remeasure", "run", "run_3d", "viability_channels", "viability_summary",
           "workflow_settings"]  # fmt: skip
