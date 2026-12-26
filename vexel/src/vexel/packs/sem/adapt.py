"""Ready-made workflows adjusted to the image (like the web workbench's ``adaptRecipeForImage``).

A preset (``analysis.PRESETS``) fixes the steps and their order; its settings were chosen on a
typical image. ``adapt`` measures the image - grey level, contrast, noise, uneven background,
which grey the objects are - and moves the settings of the preset's steps toward what this image
needs, keeping the steps and their order as they are. Every change comes with its reason, shown
behind the ⓘ next to the workflow; in advanced mode the settings can still be changed by hand.

The reference is a balanced SEM image: noise about 3 % of the grey range, contrast to noise 12,
background varying by 10 % of the range across the image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

REF_NOISE = 0.03  # noise sigma / grey range (1st-99th percentile)
REF_CNR = 12.0
REF_GRADIENT = 0.10  # range of 4 x 4 block medians / grey range


@dataclass
class Profile:
    brightness: float  # median grey, 0-1 of the image's range
    grey_range: float  # 1st-99th percentile
    noise: float  # pixel noise sigma / grey range
    cnr: float  # contrast to noise (analysis.contrast_to_noise)
    gradient: float  # uneven background: range of block medians / grey range
    skew: float  # ((p95 - p50) - (p50 - p05)) / grey range: > 0 a minority of bright objects, < 0 of dark ones

    def describe(self) -> str:
        return (f"噪声 {self.noise:.1%}（参考 {REF_NOISE:.0%}）· 对比度/噪声 {self.cnr:.1f}（参考 {REF_CNR:g}）· "
                f"背景不均 {self.gradient:.0%}（参考 {REF_GRADIENT:.0%}）")  # fmt: skip


def profile(a: np.ndarray, mask: np.ndarray | None = None) -> Profile:
    from vexel.packs.sem.analysis import contrast_to_noise

    g = np.asarray(a, np.float32)
    step = max(1, int(math.sqrt(g.size / 1_000_000)))
    sub = g[::step, ::step]
    vals = sub[~mask[::step, ::step]] if mask is not None and mask.any() and not mask.all() else sub.ravel()
    p01, p05, p50, p95, p99 = np.percentile(vals, (1, 5, 50, 95, 99))
    rng = max(float(p99 - p01), 1e-6)
    d = np.diff(g, axis=1)  # one buffer, medians in place: the same value as median(|d - median(d)|)
    d -= np.median(d, overwrite_input=True)
    np.abs(d, out=d)
    noise = 1.4826 * float(np.median(d, overwrite_input=True)) / math.sqrt(2)
    del d
    h, w = g.shape
    meds = [float(np.median(g[i * h // 4 : (i + 1) * h // 4 : step, j * w // 4 : (j + 1) * w // 4 : step])) for i in range(4) for j in range(4)]
    try:
        cnr = float(contrast_to_noise(g, mask))
    except ValueError:
        cnr = 0.0
    return Profile(brightness=float((p50 - p01) / rng), grey_range=rng, noise=noise / rng, cnr=min(cnr, 1e3),
                   gradient=(max(meds) - min(meds)) / rng, skew=float(((p95 - p50) - (p50 - p05)) / rng))  # fmt: skip


@dataclass
class Change:
    where: str  # the step's label, or "分割"
    setting: str  # the setting's label
    before: Any
    after: Any
    why: str

    def text(self) -> str:
        f = lambda v: f"{v:g}" if isinstance(v, float) else str(v)  # noqa: E731
        return f"{self.where} · {self.setting}：{f(self.before)} → {f(self.after)}（{self.why}）"


@dataclass
class Adapted:
    preset: Any  # analysis.Preset with the adjusted settings
    profile: Profile
    changes: list[Change] = field(default_factory=list)


def _clip(v: float, lo: float, hi: float, step: float) -> float:
    v = min(max(v, lo), hi)
    return round(round(v / step) * step, 4) if step > 0 else v


def adapt(preset: Any, a: np.ndarray, mask: np.ndarray | None = None, prof: Profile | None = None, app: Any = None) -> Adapted:
    """``preset`` with its step settings adjusted to image ``a`` (see the module docstring).
    ``app``: how the particles look (``appearance.Appearance``), for the particle methods'
    polarity and smallest size; measured here when None and the preset is a particle one, not
    measured when False."""
    from vexel.packs.sem.analysis import RECIPES
    from vexel.packs.sem.process import OPS

    pf = prof or profile(a, mask)
    noise_r = float(np.clip(pf.noise / REF_NOISE, 0.4, 3.0))
    cnr_r = float(np.clip(pf.cnr / REF_CNR, 0.3, 2.5))
    out = Adapted(preset=preset, profile=pf)
    noisy = f"噪声 {pf.noise:.1%}，{'高于' if noise_r > 1 else '低于'}参考"
    faint = f"对比度/噪声 {pf.cnr:.1f}，{'低于' if cnr_r < 1 else '高于'}参考"

    prep = []
    for st in preset.prep:
        st = {"op": st["op"], "params": dict(st.get("params", {})), "enabled": st.get("enabled", True)}
        op = OPS.get(st["op"])
        if op is None or not st["enabled"]:
            prep.append(st)
            continue
        vals = op.resolve(st["params"])
        pdef = {p.name: p for p in op.params}

        def put(name: str, new: float, why: str, *, st: dict[str, Any] = st, vals: dict[str, Any] = vals, op: Any = op, pdef: dict[str, Any] = pdef) -> None:
            prm = pdef[name]
            new = int(round(new)) if prm.kind == "int" else _clip(new, prm.lo, prm.hi, prm.step)
            new = min(max(new, prm.lo), prm.hi)
            if abs(float(new) - float(vals[name])) >= max(prm.step * 0.5, 1e-4):
                out.changes.append(Change(op.label, prm.label, vals[name], new, why))
                st["params"][name] = new

        if st["op"] == "denoise":
            put("strength", vals["strength"] * noise_r**0.65, noisy + ("；加强去噪" if noise_r > 1 else "；减轻去噪以保留细边"))
        elif st["op"] == "local_contrast":
            damp = min(1.0, 1 / noise_r**0.45) if noise_r > 1.25 else 1.0
            put("clip", vals["clip"] * float(np.clip(1 / math.sqrt(cnr_r), 0.75, 1.45)) * damp, faint + ("；噪声高，限制增强" if damp < 1 else ""))
        elif st["op"] == "multiscale_fusion":
            put("noise_suppression", vals["noise_suppression"] + (noise_r - 1) * 0.28, noisy)
            put("fusion_strength", vals["fusion_strength"] + (1 - cnr_r) * 0.22, faint)
        elif st["op"] == "deconvolve":
            put("iterations", vals["iterations"] / noise_r**0.8, noisy + ("；少迭代以免放大噪声" if noise_r > 1 else "；可多迭代"))
            put("damping", vals["damping"] * noise_r, noisy)
        elif st["op"] == "background" and pf.gradient > 2.5 * REF_GRADIENT and vals["method"] == "polynomial" and vals["order"] < 3:
            put("order", 3, f"背景不均 {pf.gradient:.0%}；用更高阶曲面")
        prep.append(st)

    params = dict(preset.params)
    rec = RECIPES[preset.recipe]
    rdef = {p.name: p for p in rec.params}
    cur = rec.resolve({k: v for k, v in params.items() if k in rdef})

    def put_r(name: str, new: Any, why: str) -> None:
        if name in rdef and cur.get(name) != new:
            out.changes.append(Change("分割", rdef[name].label, cur.get(name), new, why))
            params[name] = new

    sep = cur.get("separation")
    if preset.recipe == "particles" and app is None and not cur.get("model") and sep in ("threshold", "edge", "rim"):
        from vexel.packs.sem.appearance import appearance

        try:
            app = appearance(a, mask=mask)
        except Exception:  # noqa: BLE001 - the appearance is optional
            app = None
    if app is False:  # the caller measured it and got nothing
        app = None
    looks = None
    if app is not None and app.kind != "unclear":
        looks = f"颗粒{app.name}（{app.confidence:.0%} 的候选颗粒如此）"
    if preset.recipe == "particles" and sep == "threshold" and not cur.get("model"):
        levelled = any(st["op"] in ("background", "local_contrast", "multiscale_fusion") and st.get("enabled", True) for st in prep)
        if pf.gradient > 2.5 * REF_GRADIENT and not levelled:  # with background levelling the global threshold is better
            put_r("threshold", "local", f"背景不均 {pf.gradient:.0%}；工作流里没有背景校平，用局部阈值")
        if "feature" not in preset.params:
            pol = app.polarity if app is not None else None
            if looks and pol:
                put_r("feature", pol, looks)
            elif pol and app is not None and app.count >= 4:
                put_r("feature", pol, "候选颗粒多数偏亮（外观不够确定）" if pol == "bright" else "候选颗粒多数偏暗（外观不够确定）")
            elif abs(pf.skew) > 0.2:
                put_r("feature", "bright" if pf.skew > 0 else "dark", f"颗粒的灰度偏{'亮' if pf.skew > 0 else '暗'}（灰度分布偏斜 {pf.skew:+.2f}）")
    if preset.recipe == "particles" and sep == "edge" and looks and app.kind in ("filled_bright", "filled_dark") and "feature" not in preset.params:
        put_r("feature", "bright" if app.kind == "filled_bright" else "dark", looks)
    if preset.recipe == "particles" and sep == "rim" and looks and app.kind in ("bright_rim", "dark_rim"):
        put_r("rim_polarity", app.kind, looks)
    if preset.recipe == "particles" and sep in ("threshold", "edge", "rim") and not cur.get("model") and app is not None and app.diameter and app.count >= 4:
        want = _clip(max(4.0, 0.35 * app.diameter), rdef["min_diameter"].lo, rdef["min_diameter"].hi, rdef["min_diameter"].step)
        if want < 0.8 * float(cur["min_diameter"]) or want > 1.25 * float(cur["min_diameter"]):
            put_r("min_diameter", want, f"典型颗粒直径约 {app.diameter:.0f} 像素；最小直径取其 35%")
    # the sphere matching keeps its settings: more or less sensitive, it mistakes the texture of the
    # particles for small ones and loses their size (docs/audit_default_methods.md)
    if preset.recipe == "particles" and sep == "rim":
        if cnr_r < 0.6:
            put_r("rim_sensitivity", _clip(cur["rim_sensitivity"] + 0.1, 0, 1, 0.05), faint + "；提高灵敏度以找出较淡的对象")
        elif noise_r > 1.8:
            put_r("rim_sensitivity", _clip(cur["rim_sensitivity"] - 0.1, 0, 1, 0.05), noisy + "；降低灵敏度以免把噪声当成对象")
    # not for the sphere matching: it finds the particles' size on the unsmoothed shells
    if preset.recipe == "particles" and sep != "spheres" and "smooth" in rdef and noise_r > 1.8 and cur["smooth"] < 1.0:
        put_r("smooth", 1.0, noisy + "；轮廓多平滑一些")

    if preset.recipe == "lines" and cur["method"] != "peak" and "method" not in preset.params:
        from vexel.packs.sem.analysis import _orientation
        from vexel.packs.sem.metrology import bright_edges

        g = np.asarray(a, np.float32)
        way = cur["orientation"] if cur["orientation"] != "auto" else _orientation(g)
        if bright_edges(g.T if way == "horizontal" else g, smooth=float(cur["smooth"])):
            put_r("method", "peak", "线条两侧有亮边；阈值会把每条亮边当成一条线")

    out.preset = replace(preset, params=params, prep=prep)
    return out


__all__ = ["Adapted", "Change", "Profile", "adapt", "profile"]
