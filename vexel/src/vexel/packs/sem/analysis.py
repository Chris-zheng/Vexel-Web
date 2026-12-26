"""Automatic measurements (M4): recipes run on a region of the image, kept in the
measurement record and recomputed like manual measurements.

A recipe (``RECIPES``) turns a region of the corrected image into calibrated values:

==========  ===============================================================================
recipe      reports
==========  ===============================================================================
lines       line/space: CD (line width), space, pitch, LER and LWR (3σ, with and without
            the noise bias), correlation length (``metrology.lines_spaces``)
holes       contact holes and vias: diameter, ellipse, roundness, CD uniformity, the
            array's pitch and missing holes (``objects.holes``)
particles   particles and defects: equivalent and Feret diameters, circularity, aspect
            ratio, solidity, convexity, a rule-based class, size distribution by number
            and volume (``objects.particles``)
pores       porosity, pore size and shape (``objects.pores``)
fibres      fibre diameter (along the centre lines, away from crossings), orientation,
            gaps between fibres (``fibres.fibres``)
layers      cross-section layer stack: each interface and each layer's thickness and
            uniformity (``metrology.layers``)
profile     one line or trench in cross-section: height, top/middle/bottom width,
            sidewall angles (``metrology.feature_profile``)
tip         apex radius of curvature (with its uncertainty) and cone angle (``tips.tip``)
nested      regions inside regions - cells and nuclei: areas, area ratio, N/C
            (``objects.nested``)
traces      conductors seen from above (PCB, metal on a die): trace width along the centre
            lines, round pads, the minimum clearance between conductors (``traces.traces``)
==========  ===============================================================================

An ``AnalysisSpec`` (recipe, region ``[x0, y0, x1, y1]`` in image pixels, settings) is
all that is stored; ``run`` recomputes the ``Analysis``: a summary, one row per object
(line, hole, particle, layer...), shapes to draw on the image, warnings. Lengths are in
metres when the image is calibrated (else pixels).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from vexel.packs.sem.process import IMAGE_DTYPE
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from vexel.packs.sem.objects import CLASSES
from vexel.packs.sem.process import Param, Step

CLASS_NAMES = {"normal": "正常", "agglomerate": "团聚（相互接触）", "irregular": "不规则（可能破碎）", "outlier": "异常（尺寸或灰度，可能是异物）"}
CLASS_COLOURS = {"normal": "#a3e635", "agglomerate": "#f59e0b", "irregular": "#f472b6", "outlier": "#ef4444"}
COLOURS = {"edge_l": "#22d3ee", "edge_r": "#f472b6", "object": "#a3e635", "missing": "#ef4444", "fit": "#f59e0b", "region": "#facc15"}


class AnalysisSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    recipe: str
    region: list[float] | None = None  # [x0, y0, x1, y1] image pixels; None: the whole micrograph
    params: dict[str, Any] = Field(default_factory=dict)
    name: str = ""
    edits: list[dict[str, Any]] = Field(default_factory=list)  # particle corrections (vexel.packs.sem.corrections), image pixels
    checked: bool = False  # a person checked every particle: usable as training data even without edits
    prep: list[Step] = Field(default_factory=list)  # this measurement's own preprocessing, run on its region before it segments
    preset: str = ""  # the preset (PRESETS) it was made from, if any
    purpose: str = ""  # "train": a training region - every particle inside outlined, for training a model (not a result)
    outlines: str = ""  # particles: start from imported outlines (``outlines.store`` key) instead of finding them
    classes: list[str] = Field(default_factory=list)  # particles: names of classes 1.. (the record's, vexel.packs.sem.classes); empty: one


@dataclass
class Recipe:
    name: str
    label: str
    params: list[Param]
    help: str
    run: Callable[..., "Analysis"]

    def resolve(self, params: dict[str, Any]) -> dict[str, Any]:
        from vexel.packs.sem.process import Op

        return Op(self.name, self.label, "correct", lambda a: a, self.params).resolve(params)


@dataclass
class Analysis:
    spec: AnalysisSpec
    summary: list[tuple[str, str, Any, str]] = field(default_factory=list)  # (key, label, value, kind: length|area|angle|count|ratio|text)
    objects: pd.DataFrame = field(default_factory=pd.DataFrame)
    shapes: list[tuple[str, Any, str, tuple[float, float], str]] = field(default_factory=list)  # as measure_io._shapes
    warnings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def value(self, key: str) -> Any:
        for k, _, v, _ in self.summary:
            if k == key:
                return v
        return None


# -- helpers ------------------------------------------------------------------------------------


def region_of(spec: AnalysisSpec, shape: tuple[int, int], crop_rows: int | None) -> tuple[int, int, int, int]:
    rows = crop_rows if crop_rows and crop_rows < shape[0] else shape[0]
    if spec.region is None:
        return 0, 0, shape[1], rows
    x0, y0, x1, y1 = spec.region
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    X0, Y0 = max(int(math.floor(x0)), 0), max(int(math.floor(y0)), 0)
    X1, Y1 = min(int(math.ceil(x1)), shape[1]), min(int(math.ceil(y1)), rows)
    if X1 - X0 < 8 or Y1 - Y0 < 8:
        raise ValueError("the region is too small (at least 8 × 8 pixels)")
    return X0, Y0, X1, Y1


def _poly(xs: np.ndarray, ys: np.ndarray, step: int = 1) -> list[list[float]]:
    ok = np.isfinite(xs) & np.isfinite(ys)
    return [[float(x), float(y)] for x, y in zip(xs[ok][::step], ys[ok][::step])]


def _circle(cx: float, cy: float, r: float, n: int = 48, aspect: float = 1.0) -> list[list[float]]:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ry = r / aspect if aspect and aspect > 0 else r
    return [[float(cx + r * math.cos(a)), float(cy + ry * math.sin(a))] for a in t]


def _orientation(a: np.ndarray) -> str:
    gx = np.abs(np.diff(a, axis=1)).mean()
    gy = np.abs(np.diff(a, axis=0)).mean()
    return "vertical" if gx >= gy else "horizontal"


# -- recipes ------------------------------------------------------------------------------------


def _lines(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.metrology import lines_spaces

    orient = p["orientation"] if p["orientation"] != "auto" else _orientation(a)
    t = orient == "horizontal"
    arr, m = (a.T, None if mask is None else mask.T) if t else (a, mask)
    fx, fy = (sy, sx) if t else (sx, sy)  # across the lines, along the lines
    res = lines_spaces(arr, feature=p["feature"], method=p["method"], level=p["level"], smooth=p["smooth"], average=p["average"], mask=m)
    an = Analysis(spec=spec, warnings=list(res.warnings))
    s = res.summary
    if not s:
        return an

    def L(v: float | None) -> float | None:
        return None if v is None else v * fx

    an.summary = [("orientation", "线条方向", "竖直" if not t else "水平", "text"), ("lines", "线条数", s["lines"], "count"),
                  ("cd_mean", "线宽 CD（平均）", L(s["cd_mean"]), "length"), ("cd_sd", "线宽（线间标准差）", L(s["cd_sd"]), "length"),
                  ("space_mean", "间隔", L(s["space_mean"]), "length"), ("pitch", "周期（线中心）", L(s["pitch"]), "length"),
                  ("pitch_autocorrelation", "周期（自相关）", L(s["pitch_autocorrelation"]), "length"),
                  ("ler_3sigma", "LER 3σ（含噪声）", L(s["ler_3sigma"]), "length"), ("ler_3sigma_unbiased", "LER 3σ（扣除噪声）", L(s["ler_3sigma_unbiased"]), "length"),
                  ("lwr_3sigma", "LWR 3σ（含噪声）", L(s["lwr_3sigma"]), "length"), ("lwr_3sigma_unbiased", "LWR 3σ（扣除噪声）", L(s["lwr_3sigma_unbiased"]), "length"),
                  ("ler_noise_3sigma", "噪声造成的边缘抖动 3σ", L(s["ler_noise_3sigma"]), "length"),
                  ("corr_length", "相关长度", None if s["corr_length_lines"] is None else s["corr_length_lines"] * fy, "length"),
                  ("sampled_lines", "采样行数", s["sampled_lines"], "count"), ("line_spacing", "采样间距", fy, "length"),
                  ("edge_definition", "边缘定义", {"threshold": f"阈值 {p['level']:.0%}", "gradient": "最大梯度", "peak": "亮边峰值"}[p["method"]] + (f"，{p['average']} 行平均" if p["average"] > 1 else ""), "text"),
                  ("slant", "线条倾斜", s["slant_deg"], "angle")]  # fmt: skip
    rows = []
    n = arr.shape[0]
    yy = np.arange(n, dtype=float)
    step = max(1, n // 200)
    for i, ln in enumerate(res.lines, start=1):
        rows.append({"line": i, "position": L(ln["x"]), "cd": L(ln["cd"]), "cd_sd_along": L(ln["cd_sd"]),
                     "ler_left_3sigma": L(3 * ln["ler_left"]["sigma"]) if ln["ler_left"].get("sigma") is not None else None,
                     "ler_left_3sigma_unbiased": L(3 * ln["ler_left"]["sigma_unbiased"]) if ln["ler_left"].get("sigma_unbiased") is not None else None,
                     "ler_right_3sigma": L(3 * ln["ler_right"]["sigma"]) if ln["ler_right"].get("sigma") is not None else None,
                     "ler_right_3sigma_unbiased": L(3 * ln["ler_right"]["sigma_unbiased"]) if ln["ler_right"].get("sigma_unbiased") is not None else None,
                     "lwr_3sigma": L(3 * ln["lwr"]["sigma"]) if ln["lwr"].get("sigma") is not None else None,
                     "lwr_3sigma_unbiased": L(3 * ln["lwr"]["sigma_unbiased"]) if ln["lwr"].get("sigma_unbiased") is not None else None,
                     "missing": ln["missing"]})  # fmt: skip
        across = math.cos(math.atan(res.info["slant_px_per_line"]))
        for key, colour in (("left", COLOURS["edge_l"]), ("right", COLOURS["edge_r"])):
            pos = res.edges[ln[key]].position / across  # back to region pixels
            if t:
                xs, ys = yy + X0, pos + Y0
            else:
                xs, ys = pos + X0, yy + Y0
            label = f"{i}" if key == "left" else ""
            pts = _poly(xs, ys, step)
            if len(pts) >= 2:
                an.shapes.append(("polyline", pts, colour, tuple(pts[0]), label))
    an.objects = pd.DataFrame(rows)
    an.extra = {"edge_psd": [ln["ler_left"].get("psd") for ln in res.lines][:1], "freq": [ln["ler_left"].get("freq") for ln in res.lines][:1]}
    if p["method"] == "peak":  # true of every such measurement: said, but nothing to check on this image
        an.extra["notes"] = ["线宽按两条亮边的峰值之间计算，通常比外缘窄几个百分点；要绝对线宽请用标样核对"]
    return an


def _holes(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.objects import holes

    aspect = sy / sx if sx else 1.0
    res = holes(a, feature=p["feature"], method=p["method"], level=p["level"], smooth=p["smooth"], min_diameter=p["min_diameter"],
                mask=mask, aspect=aspect)  # fmt: skip
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    sm = res["summary"]
    if abs(aspect - 1.0) > 0.01:
        an.warnings.append("像素在 x、y 方向尺寸不同（或含样品倾角）：已按纵横比校正轮廓几何与孔径")
    an.summary = [("holes", "孔数", sm["holes"], "count"), ("diameter_mean", "孔径（圆拟合，平均）", sm["diameter_mean"] and sm["diameter_mean"] * sx, "length"),
                  ("diameter_3sigma", "孔径均匀性 3σ", sm["diameter_3sigma"] and sm["diameter_3sigma"] * sx, "length"),
                  ("roundness_mean", "圆度（短轴/长轴）", sm["roundness_mean"], "ratio"), ("merged", "疑似相连", sm["merged"], "count"),
                  ("at_border", "被边界截断（未计入）", sm["at_border"], "count"),
                  ("edge_definition", "边缘定义", f"阈值 {p['level']:.0%}" if p["method"] == "threshold" else "最大梯度", "text")]  # fmt: skip
    if "pitch_a" in sm:
        an.summary += [("pitch_a", "阵列周期 a", sm["pitch_a"] * sx, "length"), ("pitch_b", "阵列周期 b", sm["pitch_b"] * sx, "length"),
                       ("lattice_angle", "阵列夹角", sm["lattice_angle"], "angle"), ("missing", "缺失的孔", sm["missing"], "count")]  # fmt: skip
    rows = []
    for i, h in enumerate(res["holes"], start=1):
        rows.append({"hole": i, "x": (h["x"] + X0) * sx, "y": (h["y"] + Y0) * sy, "diameter": h["diameter"] * sx, "eq_diameter": h["eq_diameter"] * sx,
                     "major": h.get("major", np.nan) * sx, "minor": h.get("minor", np.nan) * sx, "orientation": h.get("orientation"),
                     "roundness": h.get("roundness"), "fit_residual": h["fit_residual"] * sx, "merged": h["merged"]})  # fmt: skip
        an.shapes.append(("polygon", _circle(h["x"] + X0, h["y"] + Y0, h["diameter"] / 2, aspect=aspect),
                          COLOURS["missing"] if h["merged"] else COLOURS["object"], (h["x"] + X0, h["y"] + Y0), ""))  # fmt: skip
    if res["lattice"]:
        miss = [[x + X0, y + Y0] for x, y in res["lattice"]["missing"]]
        if miss:
            an.shapes.append(("points", miss, COLOURS["missing"], tuple(miss[0]), f"missing {len(miss)}"))
        an.extra["missing"] = [[x * sx, y * sy] for x, y in miss]
    an.objects = pd.DataFrame(rows)
    return an


PIXEL_SIZE: ContextVar[float | None] = ContextVar("vexel_sem_pixel_size", default=None)  # metres per pixel of the image being measured


@contextmanager
def pixel_size_of(pixel_size: float | None):  # noqa: ANN201
    """Within this block a particle model trained at a fixed pixel size (``model_store.OnnxInstances.pixel_size``)
    gets the image resampled to it; set wherever particles are found (``run``, the annotation tools), so the
    labels a person corrected are the ones the measurement finds."""
    token = PIXEL_SIZE.set(pixel_size)
    try:
        yield
    finally:
        PIXEL_SIZE.reset(token)


def particle_base_labels(a: np.ndarray, mask: np.ndarray | None, p: dict[str, Any], notes: list[str] | None = None, *, outlines: str = "",
                         origin: tuple[int, int] = (0, 0)) -> tuple[np.ndarray | None, np.ndarray | None]:  # fmt: skip
    """``_found_labels``, then (``refine_sam``) each particle's outline redrawn by Segment Anything
    from its centre and box (``refine``), then (``edge_rule`` "outer") every outline put at the
    same place on the edge's flank (``edges.outer_edge``); ``notes`` collects what was done.
    ``outlines``: imported outlines (``outlines.store`` key) instead, cut to this region (its
    top-left corner ``origin`` in image pixels)."""
    if outlines:
        from vexel.packs.sem import outlines as O

        x0, y0 = origin
        labels = O.region(outlines, (x0, y0, x0 + a.shape[1], y0 + a.shape[0]))
        if notes is not None:
            notes.append(f"从导入的颗粒轮廓开始（{int(labels.max())} 个颗粒），不自动查找")
        return labels, None
    labels, centres = _found_labels(a, mask, p)
    if p.get("refine_sam"):
        labels = _sam_refined(a, mask, p, labels, notes)
    if p.get("edge_rule") == "outer":
        from vexel.packs.sem.edges import outer_edge
        from vexel.packs.sem.objects import particles

        if labels is None:
            labels = particles(a, feature=p["feature"], threshold=p["threshold"], split=p["split"], min_diameter=p["min_diameter"],
                               smooth=p["smooth"], mask=mask)["labels"]  # fmt: skip
        rim = p.get("separation") == "rim" and not p.get("model")
        feature = ("dark" if p["rim_polarity"] == "dark_rim" else "bright") if rim else p["feature"]
        labels, info = outer_edge(a, labels, feature=feature, mask=mask)
        if notes is not None:
            notes.append(f"边界：{info['rule']}（{info['redrawn']} 个颗粒按此重画，{info['clear_rays']:.0%} 的方向边缘清楚）")
    return labels, centres


def particle_classes(a: np.ndarray, labels: np.ndarray | None, p: dict[str, Any], spec: AnalysisSpec) -> tuple[list[str], np.ndarray | None, np.ndarray | None]:
    """(class names, class of each found particle (index = label) or None, painted background:
    None) before the corrections. The names are the record's (``spec.classes``), else those of a
    model with a class output; with a model that has classes, each particle starts as the class
    the model gave it (the model's class k is the record's class of the same name, else k)."""
    names = list(spec.classes)
    cats = None
    if p.get("model") and labels is not None:
        from vexel.plugins import load_model

        try:
            model = load_model(p["model"])
            mnames = list(getattr(model, "classes", []) or [])
        except (OSError, ValueError, KeyError):
            mnames = []
        if mnames:
            raw = model.instance_classes(np.asarray(a, np.float32), labels)
            if not names:
                names = mnames
            to_rec = np.array([0] + [names.index(n) + 1 if n in names else k for k, n in enumerate(mnames, start=1)], np.int32)
            cats = to_rec[np.clip(raw, 0, len(mnames))]
    return names, cats, None


def _sam_refined(a: np.ndarray, mask: np.ndarray | None, p: dict[str, Any], labels: np.ndarray | None, notes: list[str] | None) -> np.ndarray | None:
    from vexel.runtime.prompt import load

    sam = load()
    if sam is None:
        if notes is not None:
            notes.append("没有导入 Segment Anything（文件 → 模型），轮廓未精修")
        return labels
    if labels is None:  # the threshold route: its particles first
        from vexel.packs.sem.objects import particles

        labels = particles(a, feature=p["feature"], threshold=p["threshold"], split=p["split"], min_diameter=p["min_diameter"],
                           smooth=p["smooth"], mask=mask)["labels"]  # fmt: skip
    from vexel.packs.sem.refine import refine

    r = refine(sam, np.asarray(a, np.float32), labels, mask=mask)
    if notes is not None:
        notes.append(f"轮廓由 {sam.ref} 精修：{r.changed} 个颗粒按 SAM 重画，{r.kept} 个保持原样（SAM 不确定或与原轮廓相差太大）")
    return r.labels


def _found_labels(a: np.ndarray, mask: np.ndarray | None, p: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The particles of a region before any correction, by the measurement's way of finding them:
    (labels, ring centres). Labels are None for the plain threshold route (``objects.particles``
    finds them while measuring); centres only for the ring mode. The same for measuring and for
    making training labels."""
    if p.get("model"):
        from vexel.plugins import load_model

        from vexel.train.evaluate import model_instances

        labels = model_instances(load_model(p["model"]), a, pixel_size=PIXEL_SIZE.get())
        return (np.where(mask, 0, labels) if mask is not None else labels), None
    if p["separation"] == "rim":
        from vexel.packs.sem.segment import rim_labels

        return rim_labels(a, polarity=p["rim_polarity"], rim_width=p["rim_width"], gap=p["rim_gap"], min_diameter=p["min_diameter"],
                          sensitivity=p["rim_sensitivity"], merge=p["rim_merge"], mask=mask)  # fmt: skip
    if p["separation"] == "spheres":
        from vexel.packs.sem.spheres import spheres_labels

        d = float(p.get("sphere_diameter") or 0.0)
        return spheres_labels(a, diameter=d or None, min_diameter=max(8.0, p["min_diameter"]), max_diameter=8 * max(8.0, p["min_diameter"]),
                              sensitivity=p.get("sphere_sensitivity", 0.5), mask=mask)  # fmt: skip
    if p["separation"] == "edge":
        from vexel.packs.sem.segment import edge_labels

        return edge_labels(a, feature=p["feature"], min_diameter=p["min_diameter"], edge_strength=p["edge_strength"], split=p["split_level"],
                           merge=p["merge_level"], mask=mask), None  # fmt: skip
    return None, None


def _particles(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.objects import particles

    aspect = sy / sx if sx else 1.0
    notes: list[str] = []
    labels, centres = particle_base_labels(a, mask, p, notes, outlines=spec.outlines, origin=(X0, Y0))
    status: list[str] = []
    names, cats, background = particle_classes(a, labels, p, spec)
    if spec.edits:
        from vexel.packs.sem.corrections import apply_full

        if labels is None:  # the threshold route's particles, before measuring
            labels = particles(a, feature=p["feature"], threshold=p["threshold"], split=p["split"], min_diameter=p["min_diameter"],
                               smooth=p["smooth"], mask=mask, aspect=aspect)["labels"]  # fmt: skip
        got = apply_full(labels, spec.edits, (X0, Y0), cats)
        labels, status, cats, background = got.labels, got.status, got.classes, got.background
    res = particles(a, feature=p["feature"], threshold=p["threshold"], split=p["split"], min_diameter=p["min_diameter"], smooth=p["smooth"], mask=mask,
                    solidity_min=p["solidity_min"], outlier_k=p["outlier_k"], labels=labels, aspect=aspect)  # fmt: skip
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    if abs(aspect - 1.0) > 0.01:
        an.warnings.append("像素在 x、y 方向尺寸不同（或含样品倾角）：已按纵横比校正轮廓几何、圆度与 Feret 径")
    shell: list[tuple[float | None, float | None]] = []
    if centres is not None:
        # a ring's centroid lies in its centre: the label there is the particle; its centre's area gives
        # the inner diameter, and the wall is half the difference of the two diameters
        lab = res["labels"]
        for q in res["particles"]:
            k = int(lab[min(int(round(q["y"])), lab.shape[0] - 1), min(int(round(q["x"])), lab.shape[1] - 1)])
            inner = float((centres & (lab == k)).sum()) * aspect if k else 0.0
            d_in = 2 * math.sqrt(inner / math.pi) if inner else None
            shell.append((d_in, (q["eq_diameter"] - d_in) / 2 if d_in else None))
    if p.get("model"):
        an.warnings.insert(0, f"颗粒由模型 {p['model']} 找出（尺寸与形状按同样方法测量）")
    an.warnings[:0] = notes
    if spec.edits:
        missed = sum(st != "applied" for st in status)
        an.warnings.insert(0, f"含 {len(spec.edits)} 处人工修正" + (f"（{missed} 处没有作用：指向的颗粒已不存在）" if missed else ""))
        an.extra["edit_status"] = status
    sm = res["summary"]
    an.summary = [("particles", "颗粒数", sm["particles"], "count"), ("at_border", "被边界截断（未计入）", sm["at_border"], "count")]
    if sm.get("diameter_mean") is not None:
        L = lambda v: v * sx  # noqa: E731
        an.summary += [("diameter_mean", "等效圆直径（平均）", L(sm["diameter_mean"]), "length"), ("diameter_sd", "等效圆直径（标准差）", L(sm["diameter_sd"]), "length"),
                       ("d10_n", "d10（数量）", L(sm["d10_n"]), "length"), ("d50_n", "d50（数量）", L(sm["d50_n"]), "length"), ("d90_n", "d90（数量）", L(sm["d90_n"]), "length"),
                       ("d10_v", "d10（体积）", L(sm["d10_v"]), "length"), ("d50_v", "d50（体积）", L(sm["d50_v"]), "length"), ("d90_v", "d90（体积）", L(sm["d90_v"]), "length"),
                       ("agglomerated", "相互接触的比例", sm["agglomerated"], "ratio"), ("area_fraction", "面积分数", sm["area_fraction"], "ratio")]  # fmt: skip
        an.summary += [(f"class_{c}", f"分类：{CLASS_NAMES[c]}", sm[f"class_{c}"], "count") for c in CLASSES]
        if len(names) >= 2:  # the person's (or the model's) classes
            got_cat = [int(cats[q["label"]]) if cats is not None and q["label"] < len(cats) else 1 for q in res["particles"]]
            an.summary += [(f"category_{k}", f"类别：{n}", sum(c == k for c in got_cat), "count") for k, n in enumerate(names, start=1)]
        ins = [d for d, _w in shell if d is not None]
        walls = [wl for _d, wl in shell if wl is not None]
        if ins:
            an.summary += [("inner_diameter_mean", "内径（平均）", L(float(np.mean(ins))), "length"),
                           ("wall_mean", "壁厚（平均）", L(float(np.mean(walls))), "length"),
                           ("wall_sd", "壁厚（标准差）", L(float(np.std(walls, ddof=1))) if len(walls) > 1 else None, "length")]  # fmt: skip
    rows = []
    for i, q in enumerate(res["particles"], start=1):
        rows.append({"particle": i, "x": (q["x"] + X0) * sx, "y": (q["y"] + Y0) * sy, "eq_diameter": q["eq_diameter"] * sx, "area": q["area"] * sx * sx,
                     "feret_max": q["feret_max"] * sx, "feret_min": q["feret_min"] * sx, "circularity": q["circularity"],
                     "aspect_ratio": q["aspect_ratio"], "solidity": q["solidity"], "convexity": q["convexity"], "grey": q["grey"],
                     "touching": q["touching"], "class": q["class"], "reason": q["reason"]})  # fmt: skip
        if len(names) >= 2:
            k = int(cats[q["label"]]) if cats is not None and q["label"] < len(cats) else 1
            rows[-1]["category"] = names[k - 1] if 1 <= k <= len(names) else str(k)
        if shell:
            d_in, wall = shell[i - 1]
            rows[-1].update(inner_diameter=d_in * sx if d_in else None, wall=wall * sx if wall else None)
        if len(q["outline"]) > 2:
            pts = (np.asarray(q["outline"]) + [X0, Y0])[:: max(1, len(q["outline"]) // 60)].tolist()
            if len(names) >= 2:  # coloured by the person's class, not the shape rule
                from vexel.packs.sem.classes import colour

                k = int(cats[q["label"]]) if cats is not None and q["label"] < len(cats) else 1
                an.shapes.append(("polygon", pts, colour(k), (q["x"] + X0, q["y"] + Y0), ""))
            else:
                an.shapes.append(("polygon", pts, CLASS_COLOURS[q["class"]], (q["x"] + X0, q["y"] + Y0), ""))
    if len(names) >= 2:
        an.extra["classes"] = list(names)
    if background is not None and background.any():  # painted background: thin outlines, never filled
        from skimage.measure import find_contours

        from vexel.packs.sem.classes import BACKGROUND_COLOUR

        for c in find_contours(np.pad(background, 1).astype(float), 0.5):
            if len(c) > 4:
                o = c[:, ::-1] - 1 + [X0, Y0]
                o = o[:: max(1, len(o) // 120)]
                an.shapes.append(("polyline", np.vstack([o, o[:1]]).tolist(), BACKGROUND_COLOUR, (float(o[0][0]), float(o[0][1])), ""))
        an.extra["background_px"] = int(background.sum())
    if spec.purpose == "train":
        from skimage.measure import find_contours

        lab = res["labels"]
        h, w = lab.shape
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        for k in edge[edge > 0]:
            cs = find_contours(np.pad(lab == k, 1).astype(float), 0.5)
            if cs:
                o = max(cs, key=len)[:, ::-1] - 1 + [X0, Y0]
                cy, cx = np.argwhere(lab == k).mean(0)
                an.shapes.append(("polygon", o[:: max(1, len(o) // 60)].tolist(), CLASS_COLOURS["agglomerate"], (cx + X0, cy + Y0), ""))
        an.extra["cut_particles"] = int((edge > 0).sum())
    an.objects = pd.DataFrame(rows)
    return an


def _pores(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.objects import pores

    aspect = sy / sx if sx else 1.0
    res = pores(a, feature=p["feature"], threshold=p["threshold"], split=p["split"], min_diameter=p["min_diameter"], smooth=p["smooth"],
                mask=mask, aspect=aspect)  # fmt: skip
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    if abs(aspect - 1.0) > 0.01:
        an.warnings.append("像素在 x、y 方向尺寸不同（或含样品倾角）：已按纵横比校正轮廓几何与孔径")
    sm = res["summary"]
    an.summary = [("porosity", "孔隙率", sm["porosity"], "ratio"), ("pores", "孔数", sm["particles"], "count"),
                  ("at_border", "被边界截断（只计入孔隙率）", sm["at_border"], "count")]  # fmt: skip
    if sm.get("diameter_mean") is not None:
        L = lambda v: v * sx  # noqa: E731
        an.summary += [("diameter_mean", "等效圆直径（平均）", L(sm["diameter_mean"]), "length"), ("diameter_sd", "等效圆直径（标准差）", L(sm["diameter_sd"]), "length"),
                       ("d10_n", "d10（数量）", L(sm["d10_n"]), "length"), ("d50_n", "d50（数量）", L(sm["d50_n"]), "length"), ("d90_n", "d90（数量）", L(sm["d90_n"]), "length"),
                       ("d50_v", "d50（面积加权）", L(sm["d50_v"]), "length")]  # fmt: skip
    rows = []
    for i, q in enumerate(res["pores"], start=1):
        rows.append({"pore": i, "x": (q["x"] + X0) * sx, "y": (q["y"] + Y0) * sy, "eq_diameter": q["eq_diameter"] * sx, "area": q["area"] * sx * sx,
                     "feret_max": q["feret_max"] * sx, "feret_min": q["feret_min"] * sx, "circularity": q["circularity"],
                     "aspect_ratio": q["aspect_ratio"]})  # fmt: skip
        if len(q["outline"]) > 2:
            pts = (np.asarray(q["outline"]) + [X0, Y0])[:: max(1, len(q["outline"]) // 60)].tolist()
            an.shapes.append(("polygon", pts, COLOURS["edge_l"], (q["x"] + X0, q["y"] + Y0), ""))
    an.objects = pd.DataFrame(rows)
    return an


def _fibres(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.fibres import fibres

    res = fibres(a, feature=p["feature"], threshold=p["threshold"], method=p["method"], smooth=p["smooth"], min_diameter=p["min_diameter"],
                 mask=mask, sx=sx, sy=sy)  # fmt: skip
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    sm = res["summary"]
    an.summary = [("segments", "纤维段数", sm["segments"], "count"), ("samples", "测量点数", sm["samples"], "count")]
    if sm.get("diameter_mean") is not None:
        an.summary += [("diameter_mean", "直径（平均，按长度）", sm["diameter_mean"], "length"), ("diameter_sd", "直径（标准差）", sm["diameter_sd"], "length"),
                       ("diameter_median", "直径（中位数）", sm["diameter_median"], "length"), ("d10", "直径 d10", sm["d10"], "length"),
                       ("d90", "直径 d90", sm["d90"], "length"), ("diameter_min", "直径（最小）", sm["diameter_min"], "length"),
                       ("diameter_max", "直径（最大）", sm["diameter_max"], "length"), ("orientation", "主方向", sm["orientation"], "angle"),
                       ("order", "取向度（0 无序，1 平行）", sm["order"], "ratio")]  # fmt: skip
    an.summary.append(("coverage", "纤维覆盖率", sm["coverage"], "ratio"))
    if sm.get("gaps"):
        an.summary += [("gaps", "纤维间缝隙数", sm["gaps"], "count"), ("gap_mean", "缝隙等效直径（平均）", sm["gap_mean"], "length"),
                       ("gap_d50", "缝隙等效直径（中位数）", sm["gap_d50"], "length"), ("gap_max", "最大缝隙", sm["gap_max"], "length")]  # fmt: skip
    rows = []
    for g in res["segments"]:
        xs_, ys_ = g.pop("_pts")
        rows.append({"segment": g["segment"], "x": (g["x"] + X0) * sx, "y": (g["y"] + Y0) * sy, "diameter": g["diameter"], "sd": g["diameter_sd"],
                     "length_along": g["length"], "angle": g["angle"], "samples": g["samples"]})  # fmt: skip
        if len(rows) <= 400 and len(xs_) > 1:
            # order the centre-line pixels along the segment's main axis
            c = np.column_stack([xs_, ys_]).astype(float)
            u = c - c.mean(0)
            ax = np.linalg.svd(u, full_matrices=False)[2][0]
            o = np.argsort(u @ ax)
            pts = (c[o][:: max(1, len(o) // 40)] + [X0, Y0]).tolist()
            an.shapes.append(("polyline", pts, COLOURS["object"], tuple(pts[len(pts) // 2]), ""))
    an.objects = pd.DataFrame(rows)
    an.extra["samples"] = {k: np.asarray(v).tolist() for k, v in res["samples"].items() if k in ("diameter", "angle", "length")}
    return an


def _traces(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.traces import traces

    res = traces(a, feature=p["feature"], method=p["method"], smooth=p["smooth"], min_width=p["min_width"], pad_factor=p["pad_factor"],
                 mask=mask, sx=sx, sy=sy)  # fmt: skip
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    sm = res["summary"]
    an.summary = [("nets", "导体（相连的网络）数", sm["nets"], "count"), ("pads", "圆形焊盘数", sm["pads"], "count")]
    if sm.get("width_mean") is not None:
        an.summary += [("width_mean", "走线宽度（平均，按长度）", sm["width_mean"], "length"), ("width_sd", "走线宽度（标准差）", sm["width_sd"], "length"),
                       ("width_median", "走线宽度（中位数）", sm["width_median"], "length"),
                       ("narrowest", "最窄走线（段中位数）", sm.get("narrowest"), "length"), ("samples", "宽度测量点数", sm["samples"], "count")]  # fmt: skip
    if sm.get("clearance_min") is not None:
        an.summary += [("clearance_min", "最小间距（不同导体之间）", sm["clearance_min"], "length"),
                       ("clearance_median", "相邻导体间距（中位数）", sm["clearance_median"], "length"),
                       ("clearance_pairs", "相邻导体对数", sm["clearance_pairs"], "count")]  # fmt: skip
    if sm.get("pad_diameter_mean") is not None:
        an.summary += [("pad_diameter_mean", "焊盘直径（平均）", sm["pad_diameter_mean"], "length"), ("pad_diameter_min", "焊盘直径（最小）", sm["pad_diameter_min"], "length"),
                       ("pad_diameter_max", "焊盘直径（最大）", sm["pad_diameter_max"], "length")]  # fmt: skip
    if sm["wide_areas"]:
        an.summary.append(("wide_areas", "非圆形的宽区域（方焊盘、锐角拐弯）", sm["wide_areas"], "count"))
    an.summary.append(("coverage", "导体覆盖率", sm["coverage"], "ratio"))
    rows: list[dict[str, Any]] = []
    for q in res["pads"]:
        rows.append({"kind": "pad", "net": q["net"], "x": (q["x"] + X0) * sx, "y": (q["y"] + Y0) * sy, "diameter": q["diameter"],
                     "roundness_rms": q["roundness_rms"], "at_border": q["at_border"]})  # fmt: skip
        an.shapes.append(("polygon", _circle(q["x"] + X0, q["y"] + Y0, q["diameter_px"] / 2), COLOURS["fit"], (q["x"] + X0, q["y"] + Y0), ""))
    for q in res["wide"]:
        rows.append({"kind": "wide", "net": q["net"], "x": (q["x"] + X0) * sx, "y": (q["y"] + Y0) * sy, "eq_diameter": q["eq_diameter"],
                     "area": q["area"], "width_box": q["width_box"], "height_box": q["height_box"], "at_border": q["at_border"]})  # fmt: skip
        if len(q["_outline"]) > 2:
            o = q["_outline"][:: max(1, len(q["_outline"]) // 120)] + [X0, Y0]
            an.shapes.append(("polygon", o.tolist(), COLOURS["edge_r"], tuple(o[0]), ""))
    for g in res["segments"]:
        xs_, ys_ = g.pop("_pts")
        rows.append({"kind": "trace", "net": g["net"], "x": (g["x"] + X0) * sx, "y": (g["y"] + Y0) * sy, "width": g["diameter"], "sd": g["diameter_sd"],
                     "length_along": g["length"], "angle": g["angle"], "samples": g["samples"]})  # fmt: skip
        if len(xs_) > 1 and sum(r["kind"] == "trace" for r in rows) <= 400:
            c = np.column_stack([xs_, ys_]).astype(float)
            u = c - c.mean(0)
            ax = np.linalg.svd(u, full_matrices=False)[2][0]
            o = np.argsort(u @ ax)
            pts = (c[o][:: max(1, len(o) // 40)] + [X0, Y0]).tolist()
            an.shapes.append(("polyline", pts, COLOURS["object"], tuple(pts[len(pts) // 2]), ""))
    for i, q in enumerate(res["clearances"]):
        rows.append({"kind": "clearance", "net": q["nets"][0], "net_b": q["nets"][1], "x": (q["x1"] + X0) * sx, "y": (q["y1"] + Y0) * sy,
                     "x2": (q["x2"] + X0) * sx, "y2": (q["y2"] + Y0) * sy, "clearance": q["clearance"]})  # fmt: skip
        if i < 5 or q["clearance"] <= 1.5 * res["clearances"][0]["clearance"]:  # the closest gaps only: all are in the table
            seg = [[q["x1"] + X0, q["y1"] + Y0], [q["x2"] + X0, q["y2"] + Y0]]
            an.shapes.append(("polyline", seg, COLOURS["missing"] if i == 0 else COLOURS["edge_l"], tuple(seg[1]), "S min" if i == 0 else ""))
    if sm.get("narrowest") is not None:
        an.shapes.append(("points", [[sm["narrowest_x"] + X0, sm["narrowest_y"] + Y0]], COLOURS["missing"], (sm["narrowest_x"] + X0, sm["narrowest_y"] + Y0), "W min"))
    an.objects = pd.DataFrame(rows)
    an.extra["samples"] = {"width": np.asarray(res["samples"]["diameter"]).tolist()}
    return an


def _layers(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.metrology import stack_layers

    res = stack_layers(a, geometry=p.get("geometry", "auto"), orientation=p.get("orientation", "horizontal"), method=p["method"],
                       level=p["level"], smooth=p["smooth"], average=p["average"], mask=mask)  # fmt: skip
    vertical = res["orientation"] == "vertical"
    s_ = sx if vertical else sy  # thickness runs across the layers
    O_ = X0 if vertical else Y0
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    an.summary = [("interfaces", "界面数", len(res["interfaces"]), "count"), ("slant", "层面倾斜", res["slant_deg"], "angle"),
                  ("edge_definition", "边缘定义", f"阈值 {p['level']:.0%}" if p["method"] == "threshold" else "最大梯度", "text")]  # fmt: skip
    if res["flattened"]:
        an.summary.append(("bend", "层面弯曲（法向变化）", res["bend_deg"], "angle"))
        an.summary.append(("thickness_direction", "厚度方向", "沿局部法向（已拉平）", "text"))
    if vertical:
        an.summary.append(("orientation", "层的走向", "竖直", "text"))
    for ly in res["layers"]:
        if ly["thickness"] is not None:
            an.summary.append((f"layer{ly['layer']}", f"第 {ly['layer']} 层厚度", ly["thickness"] * s_, "length"))
    rows = [{"layer": ly["layer"], "top": (ly["top"] + O_) * s_, "bottom": (ly["bottom"] + O_) * s_,
             "thickness": ly["thickness"] and ly["thickness"] * s_, "sd": ly["sd"] and ly["sd"] * s_,
             "min": ly["min"] and ly["min"] * s_, "max": ly["max"] and ly["max"] * s_,
             "thickness_vertical": ly.get("thickness_vertical") and ly["thickness_vertical"] * s_} for ly in res["layers"]]  # fmt: skip
    rows += [{"interface": it["index"], "y": (it["y"] + O_) * s_, "roughness_3sigma": it["roughness_sigma"] and 3 * it["roughness_sigma"] * s_,
              "roughness_3sigma_unbiased": it["roughness_sigma_unbiased"] and 3 * it["roughness_sigma_unbiased"] * s_} for it in res["interfaces"]]  # fmt: skip
    along = np.arange(a.shape[0] if vertical else a.shape[1], dtype=float)
    step = max(1, len(along) // 200)
    for it in res["interfaces"]:
        pts = _poly(it["position"] + X0, along + Y0, step) if vertical else _poly(along + X0, it["position"] + Y0, step)
        if len(pts) >= 2:
            an.shapes.append(("polyline", pts, COLOURS["edge_l"], tuple(pts[-1]), f"I{it['index']}"))
    an.objects = pd.DataFrame(rows)
    return an


def _profile(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.metrology import feature_profile

    res = feature_profile(a, feature=p["feature"], level=p["level"], smooth=p["smooth"], fit_range=(p["fit_from"], p["fit_to"]), mask=mask)
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    if "height" not in res:
        return an
    an.summary = [("height", "高度（深度）", res["height"] * sy, "length"), ("width_top", "顶部宽度（10%）", res["width_top"] * sx, "length"),
                  ("width_middle", "中部宽度（50%）", res["width_middle"] * sx, "length"), ("width_bottom", "底部宽度（90%）", res["width_bottom"] * sx, "length"),
                  ("angle_left", "左侧壁角", _true_angle(res["angle_left"], sx, sy), "angle"), ("angle_right", "右侧壁角", _true_angle(res["angle_right"], sx, sy), "angle"),
                  ("fit_range", "侧壁拟合范围", f"{p['fit_from']:.0%}–{p['fit_to']:.0%} 高度", "text")]  # fmt: skip
    ys = np.arange(a.shape[0], dtype=float) + Y0
    rows = res["rows"]
    for key, colour in (("left", COLOURS["edge_l"]), ("right", COLOURS["edge_r"])):
        pts = _poly(res[key][rows] + X0, ys[rows], max(1, len(rows) // 100))
        if len(pts) >= 2:
            ang = _true_angle(res[f"angle_{key}"], sx, sy)
            an.shapes.append(("polyline", pts, colour, tuple(pts[len(pts) // 2]), f"{ang:.1f}°"))
    an.objects = pd.DataFrame([{"row": int(r + Y0), "depth": (r - res["top"]) * sy, "width": (res["right"][r] - res["left"][r]) * sx} for r in rows])
    return an


def _nested(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.objects import nested

    s = math.sqrt(sx * sy)
    A = sx * sy
    res = nested(a, parent=p["parent"], child=p["child"], membrane=p["membrane"], smooth=p["smooth"], min_diameter=p["min_diameter"],
                 child_max=p["child_max"], max_children=p["max_children"], mask=mask, child_method=p["child_method"],
                 contrast_z=p["contrast_z"], child_smooth=p["child_smooth"], margin=p["margin"], ring_min=p["ring_min"],
                 ring_max=p["ring_max"], sensitivity=p["sensitivity"])  # fmt: skip
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    sm = res["summary"]
    an.summary = [("parents", "区域数（完整）", sm["parents"], "count"), ("with_child", "含子区域的区域数", sm["with_child"], "count"),
                  ("at_border", "被边界截断（未计入）", sm["at_border"], "count")]  # fmt: skip
    if sm["area_mean"] is not None:
        an.summary.append(("area_mean", "区域面积（平均）", sm["area_mean"] * A, "area"))
    if sm["ratio_mean"] is not None:
        an.summary += [("child_area_mean", "子区域面积（平均）", sm["child_area_mean"] * A, "area"),
                       ("ratio_mean", "子区域/区域 面积比（平均）", sm["ratio_mean"], "ratio"), ("ratio_median", "子区域/区域 面积比（中位数）", sm["ratio_median"], "ratio"),
                       ("ratio_sd", "子区域/区域 面积比（标准差）", sm["ratio_sd"], "ratio"),
                       ("nc_mean", "子区域/其余部分（核质比 N/C，平均）", sm["nc_mean"], "ratio"), ("nc_median", "核质比 N/C（中位数）", sm["nc_median"], "ratio")]  # fmt: skip
    an.summary.append(("boundary", "区域边界", {"membrane": "膜线中央", "ring": "膜环（极坐标动态规划）", "bright": "亮对象边缘（半对比度）",
                                                "dark": "暗对象边缘（半对比度）"}[p["parent"]], "text"))  # fmt: skip
    rows = []
    for i, q in enumerate(res["parents"], start=1):
        rows.append({"region": i, "x": (q["x"] + X0) * sx, "y": (q["y"] + Y0) * sy, "area": q["area"] * A, "eq_diameter": q["eq_diameter"] * s,
                     "child_area": q["child_area"] and q["child_area"] * A, "ratio": q["ratio"], "nc": q["nc"],
                     "child_x": q["child_x"] and (q["child_x"] + X0) * sx, "child_y": q["child_y"] and (q["child_y"] + Y0) * sy,
                     "grey": q["grey"], "child_grey": q["child_grey"], "reason": q["reason"]})  # fmt: skip
        for key, colour in (("outline", COLOURS["object"]), ("child_outline", COLOURS["fit"])):
            o = q[key]
            if o and len(o) > 2:
                pts = (np.asarray(o) + [X0, Y0])[:: max(1, len(o) // 80)].tolist()
                label = f"{q['ratio']:.0%}" if key == "outline" and q["ratio"] is not None else ""
                an.shapes.append(("polygon", pts, colour, ((q["x"] + X0), (q["y"] + Y0)), label))
    an.objects = pd.DataFrame(rows)
    return an


def _true_angle(px_angle: float, sx: float, sy: float) -> float:
    """A wall angle measured in pixels, for pixels of size sx × sy."""
    if abs(sx - sy) <= 1e-12 * max(sx, sy):
        return px_angle
    t = math.tan(math.radians(px_angle))
    return math.degrees(math.atan2(t * sy, sx)) % 180


def _tip(a: np.ndarray, mask: np.ndarray | None, X0: int, Y0: int, sx: float, sy: float, p: dict[str, Any], spec: AnalysisSpec) -> Analysis:
    from vexel.packs.sem.tips import tip

    s = math.sqrt(sx * sy)
    res = tip(a, feature=p["feature"], smooth=p["smooth"], cone_from=p["cone_from"] or None, cone_to=p["cone_to"] or None, mask=mask)
    an = Analysis(spec=spec, warnings=list(res["warnings"]))
    if "radius" not in res:
        return an
    an.summary = [("radius", "尖端曲率半径", res["radius"] * s, "length"), ("radius_uncertainty", "半径不确定度（拟合范围变化）", res["radius_uncertainty"] * s, "length"),
                  ("fit_distance", "拟合范围（距尖端）", res["fit_distance"] * s, "length")]  # fmt: skip
    if "cone_angle" in res:
        an.summary += [("cone_angle", "锥角（全角）", res["cone_angle"], "angle"), ("half_angle_left", "左半角", res["half_angle_left"], "angle"),
                       ("half_angle_right", "右半角", res["half_angle_right"], "angle"),
                       ("cone_range", "锥角拟合范围", f"{res['cone_from'] * s * 1e9:.0f}–{res['cone_to'] * s * 1e9:.0f} nm" if s != 1 else f"{res['cone_from']:.0f}–{res['cone_to']:.0f} px", "text")]  # fmt: skip
    an.summary += [("axis_angle", "轴向（与水平）", res["axis_angle"], "angle"), ("length_visible", "可见长度", res["length_visible"] * s, "length")]
    ax, ay = res["apex"]
    outline = (np.asarray(res["outline"]) + [X0, Y0])
    an.shapes.append(("polyline", outline[:: max(1, len(outline) // 300)].tolist(), COLOURS["object"], (ax + X0, ay + Y0), ""))
    th = math.radians(res["axis_angle"])
    cx, cy = ax + X0 - res["radius"] * math.cos(th), ay + Y0 + res["radius"] * math.sin(th)
    an.shapes.append(("polygon", _circle(cx, cy, res["radius"]), COLOURS["fit"], (ax + X0, ay + Y0), f"R {res['radius'] * s * (1e9 if s != 1 else 1):.3g}{' nm' if s != 1 else ' px'}"))
    an.extra["apex"] = [(ax + X0) * sx, (ay + Y0) * sy]
    return an


FEATURE = Param("feature", "目标", "choice", "bright", (("bright", "亮"), ("dark", "暗")))
METHOD = Param("method", "边缘定义", "choice", "threshold", (("threshold", "阈值"), ("gradient", "最大梯度")))
LEVEL = Param("level", "阈值", "float", 0.5, lo=0.05, hi=0.95, step=0.05)
SMOOTH = Param("smooth", "平滑（像素）", "float", 1.0, lo=0, hi=10, step=0.5)

RECIPES: dict[str, Recipe] = {
    r.name: r
    for r in [
        Recipe("lines", "线条与间隔（CD、LER/LWR）", [
            Param("orientation", "线条方向", "choice", "auto", (("auto", "自动"), ("vertical", "竖直"), ("horizontal", "水平"))),
            Param("feature", "线条是", "choice", "bright", (("bright", "亮条"), ("dark", "暗条"))),
            Param("method", "边缘定义", "choice", "threshold", (("threshold", "阈值"), ("gradient", "最大梯度"), ("peak", "亮边峰值"))), LEVEL, SMOOTH,
            Param("average", "行平均", "int", 1, lo=1, hi=32, help="每个位置平均几行再找边缘：降噪，但会抹掉高频粗糙度"),
        ], "框选一组完整的线条（两侧边缘都在框内），沿线方向尽量长：线宽、间隔、周期、线边缘与线宽粗糙度", _lines),  # fmt: skip
        Recipe("holes", "接触孔与通孔", [
            Param("feature", "孔是", "choice", "dark", (("dark", "暗"), ("bright", "亮"))), METHOD, LEVEL, SMOOTH,
            Param("min_diameter", "最小直径（像素）", "float", 4.0, lo=2, hi=1000, step=1),
        ], "孔径（圆与椭圆拟合）、圆度、孔径均匀性、阵列周期与缺失的孔", _holes),
        Recipe("particles", "颗粒与缺陷", [
            Param("model", "找颗粒", "model", "", head="particles",
                  help="阈值：经典方法。模型：用导入的模型找颗粒并分开接触、叠加的颗粒，尺寸和形状仍按同样的方法测量；用模型时“颗粒是”“阈值”“分开”“平滑”不起作用"),
            FEATURE,
            Param("separation", "分割方式", "choice", "threshold", (("threshold", "灰度阈值（分散的颗粒）"),
                                                                ("edge", "亮边屏障（叠压的颗粒）"),
                                                                ("rim", "环形（亮边暗心或暗边亮心）"),
                                                                ("spheres", "球形颗粒（负染蛋白笼、紧密排列、大小相近）")),
                  help="亮边屏障：按颗粒边缘的亮边、缝隙与梯度划界，适合挤在一起、相互压盖、面上明暗不均的颗粒；阈值：颗粒与背景灰度分明时"),
            Param("threshold", "阈值", "choice", "mid", (("mid", "全图（两类灰度的中点）"), ("local", "局部（亮度不均时）")), help="只用于灰度阈值方式"),
            Param("split", "分开相互接触的颗粒", "bool", True, help="只用于灰度阈值方式"),
            Param("edge_strength", "边缘权重", "float", 0.7, lo=0, hi=1, step=0.05, help="只用于亮边屏障：亮边与缝隙相对灰度梯度的权重"),
            Param("split_level", "拆分程度", "float", 0.55, lo=0, hi=1, step=0.05, help="只用于亮边屏障：越大拆得越细（颗粒内部有弱边时）"),
            Param("merge_level", "合并程度", "float", 0.5, lo=0, hi=1, step=0.05, help="只用于亮边屏障：越大越容易把边界很弱的相邻块并成一个颗粒"),
            Param("rim_polarity", "环是", "choice", "bright_rim", (("bright_rim", "亮边、暗心"), ("dark_rim", "暗边、亮心")),
                  help="只用于环形方式：颗粒的边比中心亮（空心球、病毒衣壳、负染的囊泡），或比中心暗"),
            Param("rim_width", "环宽（像素）", "float", 3.0, lo=1, hi=100, step=0.5, help="只用于环形方式：亮（暗）边大约多宽"),
            Param("rim_gap", "补缺口（像素）", "float", 2.0, lo=0, hi=20, step=1, help="只用于环形方式：环上比这窄的缺口先补上；缺口更宽的环找不到"),
            Param("rim_sensitivity", "环的灵敏度", "float", 0.5, lo=0, hi=1, step=0.05, help="只用于环形方式：越大越能找出较淡的环，也越容易把纹理当成环"),
            Param("rim_merge", "合并内部纹理", "float", 0.0, lo=0, hi=1, step=0.05,
                  help="只用于环形方式：大颗粒内部有纹理、一个颗粒被分成几块时调高；会把相互接触的环并在一起，默认关"),
            Param("sphere_diameter", "典型直径（像素）", "float", 0.0, lo=0, hi=2000, step=1,
                  help="只用于球形颗粒：大多数颗粒的直径（在图上量一个即可），找 0.55–1.5 倍的颗粒；0 = 在最小直径到它的 8 倍之间找"),
            Param("sphere_sensitivity", "球形灵敏度", "float", 0.5, lo=0, hi=1, step=0.05,
                  help="只用于球形颗粒：越大越能找出较淡的颗粒，也越容易把颗粒间的染料空隙当成颗粒"),
            Param("refine_sam", "用 SAM 精修轮廓", "bool", False,
                  help="找出颗粒后，用 Segment Anything 按每个颗粒的中心和外框重画轮廓（需在 文件 → 模型 导入 SAM）。轮廓沿颗粒的外缘，"
                       "在真实电镜图上直径误差约从 9% 降到 3%；SAM 不确定或与原轮廓相差太大的颗粒保持原样。每个颗粒约 20 毫秒"),
            Param("edge_rule", "边界定义", "choice", "method", (("method", "按分割方法的轮廓"), ("outer", "外缘统一定义（亮边峰值向外下降 1/4 处）")),
                  help="二次电子像中颗粒的边是一圈亮边，向外逐渐暗下去；不同方法把轮廓放在这段斜坡的不同位置。统一定义：沿中心向外，"
                       "从亮边（或颗粒内部）的峰值向外侧灰度下降 1/4 处为边界。在模拟的 1、5、15 kV 下同一颗粒直径相差约 2.5–6%，"
                       "按方法的轮廓相差 10–17%；但在人工圈出的真实电镜图（EMPS）上直径误差从 9% 升到 16%，所以默认不用，"
                       "适合比较不同电压、不同仪器拍的同一种样品。规则写进测量记录与报告"),
            Param("min_diameter", "最小直径（像素）", "float", 3.0, lo=1, hi=1000, step=1),
            Param("smooth", "平滑（像素）", "float", 0.5, lo=0, hi=10, step=0.5, help="平滑会让小颗粒的轮廓向内收：颗粒小于 15 像素时不要超过 0.5"),
            Param("solidity_min", "不规则：凸度低于", "float", 0.85, lo=0, hi=1, step=0.05, help="面积 / 凸包面积；破碎、有棱角或粘连的颗粒较低"),
            Param("outlier_k", "异常：偏离超过（稳健标准差）", "float", 4.0, lo=1, hi=100, step=0.5, help="尺寸（对数）或平均灰度偏离总体的程度；至少 8 个颗粒时才判断"),
        ], "等效圆直径、Feret 直径、圆度、长宽比、凸度、粒度分布（数量与体积加权）；按规则分为正常、团聚、不规则、异常；被区域边界截断的不计入", _particles),  # fmt: skip
        Recipe("pores", "孔隙", [
            Param("feature", "孔是", "choice", "dark", (("dark", "暗"), ("bright", "亮"))),
            Param("threshold", "阈值", "choice", "mid", (("mid", "全图（两类灰度的中点）"), ("local", "局部（亮度不均时）"))),
            Param("split", "分开相连的孔", "bool", False), Param("min_diameter", "最小直径（像素）", "float", 3.0, lo=1, hi=1000, step=1),
            Param("smooth", "平滑（像素）", "float", 0.5, lo=0, hi=10, step=0.5),
        ], "孔隙率（孔所占面积比例，被边界截断的孔也计入）、孔径与形状分布（被截断的孔不计入）", _pores),  # fmt: skip
        Recipe("fibres", "纤维", [
            Param("feature", "纤维是", "choice", "bright", (("bright", "亮"), ("dark", "暗"))),
            Param("threshold", "阈值", "choice", "mid", (("mid", "全图（两类灰度的中点）"), ("local", "局部（亮度不均时）"))),
            Param("method", "边缘定义", "choice", "gradient", (("gradient", "最大梯度（不受边缘增亮影响）"), ("threshold", "阈值"))),
            Param("smooth", "平滑（像素）", "float", 1.0, lo=0, hi=10, step=0.5, help="纤维细于 8 像素时用 0.5"),
            Param("min_diameter", "最小直径（像素）", "float", 2.0, lo=1, hi=1000, step=1),
        ], "沿每根纤维的中心线测直径（避开交叉、端点和边界）、取向分布、纤维间的缝隙", _fibres),  # fmt: skip
        Recipe("traces", "导线与焊盘（PCB、芯片金属层）", [
            Param("feature", "导体是", "choice", "bright", (("bright", "比基底亮"), ("dark", "比基底暗"))),
            Param("method", "边缘定义", "choice", "threshold", (("threshold", "阈值（与焊盘、间距同一边缘）"), ("gradient", "最大梯度"))),
            Param("smooth", "平滑（像素）", "float", 1.0, lo=0, hi=10, step=0.5, help="线宽小于 8 像素时用 0.5"),
            Param("min_width", "最小线宽（像素）", "float", 3.0, lo=1, hi=1000, step=1),
            Param("pad_factor", "焊盘：比走线宽（倍）", "float", 1.5, lo=1.1, hi=10, step=0.1, help="比同一导体走线半宽的这个倍数还宽的部分当作焊盘"),
        ], "俯视的导体：沿中心线测走线宽度（避开焊盘、交叉、端点和边界）、圆形焊盘直径、不同导体之间的最小间距、导体覆盖率；不判断开路短路（没有设计图可比）", _traces),  # fmt: skip
        Recipe("layers", "截面层厚", [
            Param("method", "边缘定义", "choice", "gradient", (("gradient", "最大梯度"), ("threshold", "阈值"))), LEVEL,
            Param("smooth", "平滑（像素）", "float", 1.5, lo=0, hi=10, step=0.5), Param("average", "列平均", "int", 1, lo=1, hi=32),
            Param("geometry", "层面形状", "choice", "auto", (("auto", "自动（倾斜或弯曲时先拉平）"), ("straight", "水平直线（厚度竖直量）"),
                                                       ("curved", "倾斜或弯曲（先拉平）")),
                  help="倾斜或弯曲的层先逐列对齐拉平，厚度沿局部法向测量；假定各层共形（沉积膜）"),
            Param("orientation", "层的走向", "choice", "horizontal", (("horizontal", "水平"), ("vertical", "竖直"), ("auto", "自动"))),
        ], "层叠的截面：逐列找各界面，给出每层厚度、均匀性与界面粗糙度；倾斜或弯曲的层先拉平，厚度沿法向测量", _layers),  # fmt: skip
        Recipe("profile", "截面轮廓（侧壁角）", [
            Param("feature", "特征是", "choice", "bright", (("bright", "亮（线条）"), ("dark", "暗（沟槽）"))), LEVEL, SMOOTH,
            Param("fit_from", "侧壁拟合起点（高度比例）", "float", 0.1, lo=0, hi=0.9, step=0.05),
            Param("fit_to", "侧壁拟合终点（高度比例）", "float", 0.9, lo=0.1, hi=1, step=0.05),
        ], "框选一个线条或沟槽的截面（四周留出背景）：高度、顶/中/底宽度、两侧侧壁角（在特征内部、底部量，90° 为垂直）", _profile),  # fmt: skip
        Recipe("nested", "嵌套区域（细胞核/细胞）", [
            Param("parent", "区域是", "choice", "membrane", (("membrane", "由暗膜线围成（组织、带轮廓的细胞）"), ("ring", "大细胞：暗色膜环包围"),
                                                            ("dark", "比背景暗的对象"), ("bright", "比背景亮的对象")),
                  help="大细胞：视野里只有一个或几个大细胞、外缘是一圈暗膜时，沿膜环吸附出细胞轮廓"),
            Param("child", "子区域是", "choice", "dark", (("dark", "暗（例如细胞核）"), ("bright", "亮"))),
            Param("child_method", "子区域判定", "choice", "mid", (("mid", "两类灰度的中点"), ("robust", "明显偏离区域内典型灰度（纹理强时）")),
                  help="偏离：比区域内灰度的中位数暗（亮）超过若干个稳健标准差，再闭运算、填洞；细胞内纹理很强时更稳"),
            Param("contrast_z", "偏离程度（标准差）", "float", 2.1, lo=0.6, hi=4.5, step=0.1, help="只用于“明显偏离”"),
            Param("child_smooth", "子区域平滑（像素）", "float", 3.0, lo=0, hi=8, step=0.5, help="只用于“明显偏离”：先平滑掉内部纹理"),
            Param("membrane", "膜线宽度（像素）", "float", 3.0, lo=1, hi=30, step=0.5, help="区域由膜线围成时：膜线的宽度"),
            Param("margin", "子区域离边界至少（像素）", "float", 12.0, lo=0, hi=200, step=1, help="只用于大细胞：避开膜环本身"),
            Param("ring_min", "大细胞最小半径（占短边）", "float", 0.14, lo=0.03, hi=0.4, step=0.01),
            Param("ring_max", "大细胞最大半径（占短边）", "float", 0.44, lo=0.07, hi=0.55, step=0.01),
            Param("sensitivity", "膜环灵敏度", "float", 0.58, lo=0.15, hi=0.95, step=0.05, help="越大越容易接受较弱、不连续的膜环"),
            SMOOTH, Param("min_diameter", "区域最小直径（像素）", "float", 12.0, lo=3, hi=10000, step=1),
            Param("child_max", "子区域最大占比", "float", 0.8, lo=0.05, hi=1, step=0.05),
            Param("max_children", "每个区域的子区域数", "int", 1, lo=1, hi=20),
        ], "每个区域（细胞）与其中的子区域（细胞核）：面积、面积比与核质比 N/C；相邻细胞以共用膜线的中央分开，被边界截断的不计", _nested),  # fmt: skip
        Recipe("tip", "尖端", [
            FEATURE, SMOOTH,
            Param("cone_from", "锥角起点（距尖端，像素）", "float", 0.0, lo=0, hi=100000, step=5, help="0：2 倍曲率半径"),
            Param("cone_to", "锥角终点（距尖端，像素）", "float", 0.0, lo=0, hi=100000, step=5, help="0：10 倍曲率半径"),
        ], "框选一个尖端：曲率半径（自动选择拟合范围并给出不确定度）、锥角、轴向", _tip),  # fmt: skip
    ]
}



@dataclass
class Preset:
    """A ready-made workflow: a recipe, the settings that differ from its defaults, and the
    preprocessing run on the region before it segments (the web workbench's built-in recipes)."""

    key: str
    label: str
    recipe: str
    params: dict[str, Any] = field(default_factory=dict)
    prep: list[dict[str, Any]] = field(default_factory=list)  # Step dicts: op, params, enabled
    help: str = ""
    short: str = ""  # the tile's caption (default: the label before any bracket)
    tile: str = ""  # the tile it is a method of (another preset's key); "" = a tile of its own
    variant: str = ""  # its name in that tile's 方法 list

    @property
    def tile_key(self) -> str:
        return self.tile or self.key

    def steps(self) -> list[Step]:
        return [Step(**s) for s in self.prep]


def _st(op: str, enabled: bool = True, **params: Any) -> dict[str, Any]:
    return {"op": op, "params": params, "enabled": enabled}


_GAUSS = lambda s, on=True: _st("denoise", on, method="gaussian", strength=s)  # noqa: E731

PRESETS: dict[str, Preset] = {
    p.key: p
    for p in [
        Preset("lines", RECIPES["lines"].label, "lines", prep=[_st("line_level"), _st("destripe", strength=0.8)],
               help="先逐行校平、傅里叶去条纹（去掉扫描条纹），再提取亚像素线边缘"),
        Preset("holes", RECIPES["holes"].label, "holes", prep=[_st("background")], help="先扣除背景的大范围亮度不均，再测孔"),
        Preset("particles", RECIPES["particles"].label, "particles", prep=[_st("background")], variant="灰度阈值",
               help="先扣除背景亮度不均，再按灰度阈值分割，适合分散在基底上、与背景对比分明的颗粒"),
        Preset("particles_edge", "叠压晶体（亮边）", "particles", params={"separation": "edge", "min_diameter": 16.0},
               prep=[_GAUSS(0.75)], tile="particles", variant="亮边屏障",
               short="叠压晶体", help="二次电子像中挤在一起、相互压盖的晶体或颗粒，颗粒中心与边一样亮：轻度去噪后，按亮边、缝隙与梯度划出每个颗粒的边界，再把边界很弱的相邻块合并。多数图上灰度阈值更准：灰度阈值把挤在一起的颗粒连成一片时再试这个方法，并核对轮廓。亮边暗心（中心接近背景或更暗）的颗粒请用“环形颗粒”"),
        Preset("particles_rim", "环形颗粒（亮边暗心）", "particles", params={"separation": "rim", "min_diameter": 12.0},
               prep=[_st("background")], short="环形颗粒", tile="particles", variant="环形",
               help="边比中心亮（或暗）的颗粒：空心球、病毒衣壳、负染的囊泡与外泌体。先找出亮（暗）边，补上小缺口，每个被围住的中心向外长到边的外缘；"
                    "相邻颗粒在共用的边中间分开。还给出每个颗粒的内径与壁厚"),
        Preset("particles_spheres", "负染球形颗粒（蛋白笼）", "particles", params={"separation": "spheres", "min_diameter": 20.0, "smooth": 0.0},
               short="球形颗粒", tile="particles", variant="球形匹配",
               help="负染 TEM/STEM 中紧密排列、大小相近的球形颗粒：封装蛋白（encapsulin）、铁蛋白、病毒样颗粒。按颗粒挑选的做法："
                    "在亮壳的脊线上用不同半径的圆环匹配找中心，壳比中心和外侧染料亮才算，颗粒间被围住的空隙不算，再沿每个颗粒的壳外缘描出轮廓。"
                    "填上“典型直径”最准"),
        Preset("pores", RECIPES["pores"].label, "pores", prep=[_st("background")]),
        Preset("fibres", RECIPES["fibres"].label, "fibres", prep=[_st("background")]),
        Preset("traces", RECIPES["traces"].label, "traces", prep=[_st("background")]),
        Preset("layers", RECIPES["layers"].label, "layers", prep=[_GAUSS(0.8)], variant="标准"),
        Preset("layers_curved", "弯曲、弱对比的层", "layers", params={"geometry": "curved", "orientation": "auto"},
               prep=[_GAUSS(1.0)],  # no local contrast: it turns every layer's plateau into slopes, which read as extra interfaces
               short="弯曲层", tile="layers", variant="弯曲、弱对比", help="弯曲、噪声大的层：先去噪，再沿层的走向拉平后测厚度"),
        Preset("profile", RECIPES["profile"].label, "profile"),
        Preset("nested", RECIPES["nested"].label, "nested", prep=[_GAUSS(1.0)], variant="膜线围成"),
        Preset("nested_cell", "细胞 → 细胞核", "nested", params={"parent": "ring", "child_method": "robust", "min_diameter": 40.0, "child_max": 0.65},
               prep=[_GAUSS(1.0)],
               short="细胞与核", tile="nested", variant="大细胞与核", help="三段式：先沿暗色膜环找出细胞外边界，再只在每个细胞内部（避开膜环）分割比细胞质明显更暗的细胞核，最后给出核/细胞面积比"),
        Preset("tip", RECIPES["tip"].label, "tip"),
    ]
}  # fmt: skip



def tile_of(key: str) -> str:
    """The tile a workflow is shown under: its own key, or the tile it is a method of (颗粒's
    亮边屏障, 环形 and 球形匹配; 截面层厚's 弯曲、弱对比; 嵌套区域's 大细胞与核). Old keys in records,
    batch recipes and suggestions stay valid workflows; only the tiles are fewer."""
    pr = PRESETS.get(key)
    return pr.tile_key if pr is not None else key


def tiles() -> list[str]:
    """The workflow tiles, in order: the presets that are not a method of another tile."""
    return [k for k, p in PRESETS.items() if not p.tile]


def variants(tile: str) -> list[str]:
    """A tile's methods (preset keys), the tile's own preset first; one entry when it has none."""
    return [k for k, p in PRESETS.items() if p.tile_key == tile]


# settings that matter only for some values of another setting: recipe -> {setting: (controlling setting, values)}
DEPENDS: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {
    "particles": {
        "threshold": ("separation", ("threshold",)), "split": ("separation", ("threshold",)),
        "edge_strength": ("separation", ("edge",)), "split_level": ("separation", ("edge",)), "merge_level": ("separation", ("edge",)),
        "rim_polarity": ("separation", ("rim",)), "rim_width": ("separation", ("rim",)), "rim_gap": ("separation", ("rim",)),
        "rim_sensitivity": ("separation", ("rim",)), "rim_merge": ("separation", ("rim",)),
        "sphere_diameter": ("separation", ("spheres",)), "sphere_sensitivity": ("separation", ("spheres",)),
    },
    "nested": {
        "membrane": ("parent", ("membrane",)), "margin": ("parent", ("ring",)), "ring_min": ("parent", ("ring",)),
        "ring_max": ("parent", ("ring",)), "sensitivity": ("parent", ("ring",)),
        "contrast_z": ("child_method", ("robust",)), "child_smooth": ("child_method", ("robust",)),
    },
}  # fmt: skip


def relevant(recipe: str, name: str, values: dict[str, Any]) -> bool:
    """Whether setting ``name`` of ``recipe`` matters with these values of the others."""
    dep = DEPENDS.get(recipe, {}).get(name)
    return dep is None or values.get(dep[0]) in dep[1]

MIN_CONTRAST = 1.5  # contrast to noise below which a region is taken for noise (pure noise: 0.5-1.1; real images: 4.5 and up)


def contrast_to_noise(a: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Separation of the two grey classes (lightly smoothed) over the pixel noise (from
    neighbouring-pixel differences): how clearly anything stands out of the noise."""
    from scipy import ndimage as ndi

    from vexel.packs.sem.objects import _mid_threshold

    a = np.asarray(a, IMAGE_DTYPE)
    step = int(math.ceil(a.size / 4_000_000))  # large images: every step-th row is enough for these two numbers
    if step > 1 and a.shape[0] > 3 * step:
        a = a[::step]
        mask = mask[::step] if mask is not None else None
    d = np.diff(a, axis=1)
    noise = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2)
    sm = ndi.gaussian_filter(a, 1.0)
    vals = sm[~mask] if mask is not None and mask.any() and (~mask).sum() > 16 else sm.ravel()
    _, lo, hi = _mid_threshold(vals)
    return (hi - lo) / noise if noise > 0 else float("inf")


_PREP_CACHE: list[tuple[Any, ...]] = []  # (image, region, steps key, mask key, result): the last few, for previews and re-runs


def preprocess(image: np.ndarray, region: tuple[int, int, int, int], steps: list[Step], mask: np.ndarray | None = None) -> np.ndarray:
    """A measurement's own preprocessing (``AnalysisSpec.prep``) on its region of the image."""
    import json

    from vexel.packs.sem.process import OPS

    X0, Y0, X1, Y1 = region
    active = [s for s in steps if s.enabled]
    key = json.dumps([[s.op, s.params] for s in active], sort_keys=True, default=str)
    mkey = None if mask is None else int(mask.sum())
    for img, reg, k, mk, out in _PREP_CACHE:
        if img is image and reg == region and k == key and mk == mkey:
            return out
    a = np.asarray(image[Y0:Y1, X0:X1], IMAGE_DTYPE)
    for s in active:
        if s.op not in OPS:
            raise ValueError(f"unknown preprocessing step {s.op!r}")
        op = OPS[s.op]
        a = np.asarray(op.func(a, mask=mask, **op.resolve(s.params)), IMAGE_DTYPE)
    _PREP_CACHE.append((image, region, key, mkey, a))
    del _PREP_CACHE[:-4]
    return a


def analysis_input(spec: AnalysisSpec, image: np.ndarray, mask: np.ndarray | None = None,
                   crop_rows: int | None = None) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int, int]]:  # fmt: skip
    """(region image, region mask, region) exactly as the measurement segments it: ``image`` (the
    record's segmentation image, ``process.Result.seg``) cut to the region, then the measurement's
    own preprocessing. Measuring, training labels, training images and the completeness check all
    take it from here, so none of them works on a less processed image."""
    X0, Y0, X1, Y1 = region_of(spec, image.shape, crop_rows)
    a = np.asarray(image[Y0:Y1, X0:X1], IMAGE_DTYPE)
    m = None if mask is None else mask[Y0:Y1, X0:X1]
    if any(s.enabled for s in spec.prep):
        a = preprocess(image, (X0, Y0, X1, Y1), spec.prep, m)
    return a, m, (X0, Y0, X1, Y1)


def run(spec: AnalysisSpec, image: np.ndarray, scale: Any, mask: np.ndarray | None = None, crop_rows: int | None = None) -> Analysis:
    """Recompute one analysis on the (corrected) image with the record's scale."""
    if spec.recipe not in RECIPES:
        return Analysis(spec=spec, error=f"unknown recipe {spec.recipe!r}")
    rec = RECIPES[spec.recipe]
    try:
        p = rec.resolve(spec.params)
        X0, Y0, X1, Y1 = region_of(spec, image.shape, crop_rows)
        a = np.asarray(image[Y0:Y1, X0:X1], IMAGE_DTYPE)
        m = None if mask is None else mask[Y0:Y1, X0:X1]
        cnr = contrast_to_noise(a, m)
        if cnr < MIN_CONTRAST:
            raise ValueError(f"区域内看不出结构：灰度差只有噪声的 {cnr:.1f} 倍，测出的数值只会是噪声（空白、失焦或噪声过大的图像）")
        if any(s.enabled for s in spec.prep):
            a, m, _r = analysis_input(spec, image, mask, crop_rows)
        with pixel_size_of(getattr(scale, "pixel_size", None)):
            an = rec.run(a, m, X0, Y0, scale.sx, scale.sy, p, spec)
    except ValueError as e:
        return Analysis(spec=spec, error=str(e))
    label = f"A{spec.id} {spec.name}" if spec.purpose == "train" and spec.name else f"A{spec.id} {spec.recipe}"
    an.shapes.insert(0, ("polygon", [[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]], COLOURS["region"], (X0, Y0), label))
    an.extra["region"] = [X0, Y0, X1, Y1]
    return an


def summary_table(analyses: list[Analysis], unit: str, f: float) -> pd.DataFrame:
    """One row per summary value of every analysis, lengths in ``unit`` (size ``f`` metres)."""
    rows = []
    for an in analyses:
        if an.error:
            rows.append({"analysis": an.spec.id, "recipe": an.spec.recipe, "quantity": "error", "value": an.error})
            continue
        for key, label, v, kind in an.summary:
            u = unit if kind == "length" else f"{unit}²" if kind == "area" else "°" if kind == "angle" else ""
            val = v / f if kind == "length" and v is not None else v / f**2 if kind == "area" and v is not None else v
            rows.append({"analysis": an.spec.id, "recipe": an.spec.recipe, "name": an.spec.name, "key": key, "quantity": label, "value": val, "unit": u})
        for w in an.warnings:
            rows.append({"analysis": an.spec.id, "recipe": an.spec.recipe, "quantity": "warning", "value": w})
    return pd.DataFrame(rows)


LENGTH_COLUMNS = {"inner_diameter", "wall", "position", "cd", "cd_sd_along", "ler_left_3sigma", "ler_left_3sigma_unbiased", "ler_right_3sigma", "ler_right_3sigma_unbiased",
                  "lwr_3sigma", "lwr_3sigma_unbiased", "x", "y", "diameter", "eq_diameter", "major", "minor", "fit_residual", "feret_max",
                  "feret_min", "top", "bottom", "thickness", "sd", "min", "max", "length_along", "roughness_3sigma", "roughness_3sigma_unbiased", "depth",
                  "width", "clearance", "x2", "y2", "width_box", "height_box"}  # fmt: skip


def objects_table(analyses: list[Analysis], unit: str, f: float) -> pd.DataFrame:
    frames = []
    for an in analyses:
        if an.error or an.objects.empty:
            continue
        df = an.objects.copy()
        df.insert(0, "analysis", an.spec.id)
        df.insert(1, "recipe", an.spec.recipe)
        ren = {}
        for c in df.columns:
            if c in LENGTH_COLUMNS:
                df[c] = df[c].astype(float) / f
                ren[c] = f"{c} ({unit})"
            elif c == "area":
                df[c] = df[c].astype(float) / f**2
                ren[c] = f"area ({unit}²)"
        frames.append(df.rename(columns=ren))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


__all__ = ["CLASS_COLOURS", "CLASS_NAMES", "DEPENDS", "PRESETS", "tile_of", "tiles", "variants", "relevant", "RECIPES", "Preset", "preprocess", "Analysis", "AnalysisSpec", "Recipe", "objects_table", "region_of", "run", "summary_table"]
