"""One analysis of a fluorescence image: corrections, segmentation, measurements.

``Settings`` holds every choice (channel roles, segmentation method, corrections, gates,
colocalisation pairs, spot channels). ``WORKFLOWS`` are ready-made settings for the common
questions; ``adapt`` fits a workflow's sizes to the image (nucleus diameter, background radius,
expansion) and says what it changed and why; ``run`` does the work and returns a ``Result``.

Order (fixed): corrections (``prep``) -> segmentation on the corrected image -> measurements
on the measurement version of the corrected image (no clipping, background level between
cells subtracted) -> gates, spots, colocalisation.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from vexel.packs.fluo import measure as ms
from vexel.packs.fluo import prep as pp
from vexel.packs.fluo import segment as sg
from vexel.packs.fluo.io import FluoImage

_NUCLEAR = re.compile(r"dapi|hoechst|draq|nuc|h2b|405", re.I)
_CYTO = re.compile(r"actin|phalloidin|tubulin|cellmask|wga|membrane|memb|cyto|cfse|calcein|cell\s*tracker|vimentin", re.I)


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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["coloc"] = [list(p) for p in self.coloc]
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
    elif key == "spots":
        if not mk:
            raise ValueError("spot counting needs a marker channel besides the nuclear stain")
        s.spots = {names[mk[0]]: 1.5}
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


def make_prep(s: Settings) -> pp.Prep:
    return pp.Prep(offset=s.offset, offset_auto=s.offset_auto and s.offset is None,
                   mixing=None if s.mixing is None else np.asarray(s.mixing, np.float64), register_to=s.register_to,
                   background_radius=s.background_radius, background_method=s.background_method)  # fmt: skip


def run(img: FluoImage, settings: Settings, *, adapt_to_image: bool = True, progress=None, run_model=None) -> Result:
    """The whole analysis (see the module docstring). ``progress(step_text)`` is called between steps."""
    say = progress or (lambda _t: None)
    changes: list[Change] = []
    s = settings
    if adapt_to_image:
        say("按图像调整参数")
        s, changes = adapt(settings, img)
    say("图像校正")
    p = make_prep(s)
    seg_c = p.apply(img.channels)
    log = list(p.log)
    meas_c = p.apply(img.channels, measurement=True)
    qc = pp.channel_qc(img.channels, img.saturation)
    say("分割")
    seg = sg.segment(seg_c, s.nuclear, s.cytoplasm, method=s.method, diameter=s.diameter, expand=s.expand,
                     pixel_size=img.pixel_size, run_model=run_model)  # fmt: skip
    cells = seg.cells if seg.cells is not None else seg.nuclei
    if s.background_radius:  # the measurement version: background surface between the cells
        from skimage.segmentation import expand_labels

        outside = expand_labels(cells, 3) == 0
        meas_c = np.stack([ch - pp.background_surface(ch, outside, s.background_radius / 2) for ch in meas_c])
        log.append(f"measurement background: surface between cells (sigma {s.background_radius / 2:g} px)")
    say("测量")
    df = ms.measure_cells(meas_c, cells, img.names, nuclei=seg.nuclei if seg.cells is not None else None,
                          pixel_size=img.pixel_size, saturation=img.saturation)  # fmt: skip
    bg = np.array([df.attrs.get("background", {}).get(n, 0.0) for n in img.names]) if len(df) else np.zeros(img.n_channels)
    gates: dict[str, float] = {}
    for name, method in s.gates.items():
        if len(df):
            gates[name] = ms.gate(df, name, method)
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
        co = ms.colocalisation(A, B, None, n_random=s.coloc_random, block=s.coloc_block)
        coloc[f"{a}|{b}"] = co
        if len(df):
            per = ms.coloc_per_cell(A, B, cells, co.threshold_a, co.threshold_b)
            order = np.searchsorted(per["cell"], df["cell"].to_numpy())
            for k in ("pearson", "m1", "m2"):
                df[f"{a}|{b}_{k}"] = per[k][order]
    summary: dict[str, Any] = {"cells": int(len(df)), "segmentation": seg.used}
    if seg.note:
        summary["segmentation_note"] = seg.note
    if seg.details.get("provenance"):
        summary["models"] = [seg.details["provenance"]]  # licence, versions, weight SHA-256 (vexel.runtime.weights)
    if len(df):
        if "area_um2" in df:
            summary["median_area_um2"] = float(df["area_um2"].median())
        summary["median_area_px"] = float(df["area_px"].median())
        if "saturated" in df:
            summary["saturated_cells"] = int(df["saturated"].sum())
        if s.gates:
            summary["positivity"] = ms.positivity(df, list(s.gates)[:2] if len(s.gates) >= 2 else list(s.gates))
        for name in img.names:
            col = f"{name}_nc_ratio"
            if col in df:
                summary[f"{name}_median_nc_ratio"] = float(np.nanmedian(df[col])) if df[col].notna().any() else float("nan")
        for name in s.spots:
            summary[f"{name}_spots_per_cell"] = float(df[f"{name}_spots"].mean())
    for key, co in coloc.items():
        summary[f"coloc {key}"] = {k: v for k, v in co.to_dict().items() if k != "n_pixels"}
        if not co.costes:
            summary[f"coloc {key}"]["note"] = COSTES_NOTE
    return Result(img, s, seg_c, meas_c, seg, df, summary, coloc, spots, qc, log, changes, gates)


__all__ = ["WORKFLOWS", "Change", "Result", "Settings", "Workflow", "adapt", "guess_roles", "make_prep", "run", "workflow_settings"]
