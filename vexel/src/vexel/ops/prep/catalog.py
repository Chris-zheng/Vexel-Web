"""The preprocessing catalog: what each preprocessing step is called, its settings (kind, range,
unit, default, help), the modules that offer it and the image dimensions it works on.

Interfaces build their settings forms from these descriptions (``vexel.ui.prep_form``), the
recipe engine builds its parameter models from them (:func:`params_model`), and a step recorded
in a measurement record is checked and completed against them (:meth:`Op.resolve`). One
description per step, so a form, a recipe run and a rebuilt record agree.

A description carries no computation of its own: a module binds its function to it
(:meth:`Op.bind`). The steps here are the ones built on the shared functions in
:mod:`vexel.ops.prep`; steps only one module has (the SEM scan-artefact corrections, contrast
for display) are described the same way in that module's pack. SEM's settings, choices and
labels are those the SEM window has always shown, so SEM records rebuild as before; the
fluorescence entries are those of its ② 预处理 page, named by their keys in the fluorescence
analysis settings (``docs/eval_preprocessing_decon.md``, P4 and its follow-up).

Shared code: imports no module pack and no interface (``tests/test_architecture.py``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal

import numpy as np

KINDS = ("choice", "float", "int", "bool", "model")
ROLES = ("correct", "prep", "display")
_UNIT_RE = re.compile(r"^(.*?)\s*[（(]([^（）()]+)[）)]$")


@dataclass
class Param:
    """One setting of a step."""

    name: str
    label: str  # Chinese, translated by the interface; a trailing "（像素）" is the unit
    kind: str  # choice | float | int | bool | model
    default: Any
    choices: tuple[tuple[str, str], ...] = ()  # (value, label)
    lo: float = 0.0
    hi: float = 1e9
    step: float = 1.0
    help: str = ""
    head: str = ""  # kind "model": the output the model must have ("particles"); "" (the default) = no model
    hidden: bool = False  # not shown in forms or reports (e.g. an implementation version)
    new: Any = None  # written into newly made steps; a recorded step without the setting keeps ``default``
    advanced: bool = False  # left out of the short form under a step's button; the full form (专家模式) shows it
    when: tuple[str, tuple[Any, ...]] | None = None  # shown only while another setting has one of these values
    zero: str = ""  # int/float: what the lowest value means, shown in place of the number ("自动")

    @property
    def unit(self) -> str:
        """The unit written at the end of the label ("尺度（像素）" → "像素"); "" for none."""
        m = _UNIT_RE.match(self.label)
        return m.group(2).strip() if m and self.kind in ("int", "float") else ""


@dataclass
class Op:
    """One preprocessing step: its settings and where it applies.

    ``role``: ``correct`` (the image every measurement uses), ``prep`` (only before segmenting:
    changes grey levels) or ``display`` (only what is shown and exported as a picture).
    ``modules``: the modules whose forms offer it; ``dims``: 2 for (Y, X) images, 3 for
    (Z, Y, X) stacks. ``source``: the shared function it is built on, for reference."""

    name: str
    label: str
    role: str
    func: Callable[..., np.ndarray] | None
    params: list[Param]
    help: str = ""
    caution: str = ""  # shown when the step is added
    modules: tuple[str, ...] = ()
    dims: tuple[int, ...] = (2,)
    source: str = ""
    switch: tuple[str, Any, Any] | None = None  # (setting, off, on): the step is off while that setting is ``off``;
    # turning it on (its button) sets ``on``. A choice setting's ``off`` value is not offered in the form.

    def is_on(self, values: dict[str, Any]) -> bool:
        """Whether a step whose on/off is one of its settings (``switch``) is on; always True otherwise."""
        return self.switch is None or values.get(self.switch[0], self.defaults().get(self.switch[0])) != self.switch[1]

    def bind(self, func: Callable[..., np.ndarray], **changes: Any) -> Op:
        """This description with a module's function (and any other field changed)."""
        return replace(self, func=func, **changes)

    def visible(self, values: dict[str, Any] | None = None, *, compact: bool = False) -> list[Param]:
        """The settings a form or report shows; ``compact``: the short form under a step's button
        (no advanced settings); with ``values``, only the settings that apply to them (``Param.when``)."""
        out = [p for p in self.params if not p.hidden and not (compact and p.advanced)]
        if values is not None:
            out = [p for p in out if p.when is None or values.get(p.when[0]) in p.when[1]]
        return out

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def fresh(self) -> dict[str, Any]:
        """Settings a newly made step records (``Param.new``): e.g. the current implementation,
        while steps recorded without it keep the old one."""
        return {p.name: p.new for p in self.params if p.new is not None}

    def resolve(self, params: dict[str, Any]) -> dict[str, Any]:
        """All settings, typed and checked: the defaults with ``params`` over them."""
        out = self.defaults()
        for p in self.params:
            if p.name not in params:
                continue
            v = params[p.name]
            if p.kind == "choice":
                if v not in [c[0] for c in p.choices]:
                    raise ValueError(f"{self.name}: {p.name} must be one of {[c[0] for c in p.choices]}")
            elif p.kind == "model":
                v = str(v or "")  # checked when it runs: a record made with a model opens without it
            elif p.kind == "bool":
                v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            elif p.kind == "int":
                v = int(v)
            else:
                v = float(v)
            if p.kind in ("int", "float") and not (p.lo <= v <= p.hi):
                raise ValueError(f"{self.name}: {p.name} must be between {p.lo:g} and {p.hi:g}")
            out[p.name] = v
        unknown = set(params) - {p.name for p in self.params}
        if unknown:
            raise ValueError(f"{self.name}: unknown setting {sorted(unknown)}")
        return out


def params_model(name: str, params: list[Param], extra: dict[str, Any] | None = None) -> type:
    """A frozen pydantic model (``vexel.ops.registry.Params``) from ``Param`` descriptions, for
    the recipe engine. A recipe run is a new step, so ``Param.new`` is its default."""
    from pydantic import Field, create_model

    from vexel.ops.registry import Params

    fields: dict[str, Any] = {}
    for p in params:
        if getattr(p, "new", None) is not None:
            p = replace(p, default=p.new)
        desc = p.help or p.label
        if p.kind == "choice":
            fields[p.name] = (Literal[tuple(c[0] for c in p.choices)], Field(p.default, description=desc))  # type: ignore[misc]
        elif p.kind == "model":  # "" = no model; else <id>@<version> of an imported model (recorded in provenance)
            fields[p.name] = (str, Field(str(p.default), description=desc))
        elif p.kind == "bool":
            fields[p.name] = (bool, Field(bool(p.default), description=desc))
        elif p.kind == "int":
            fields[p.name] = (int, Field(int(p.default), ge=int(p.lo), le=int(min(p.hi, 2**31 - 1)), description=desc))
        else:
            fields[p.name] = (float, Field(float(p.default), ge=p.lo, le=p.hi, description=desc))
    fields.update(extra or {})
    return create_model(name, __base__=Params, **fields)


# -- the shared steps ------------------------------------------------------------------------------
# SEM's three are taken unchanged from the SEM window (packs/sem/process.py before 2026-12-24):
# its records name these settings.

CATALOG: dict[str, Op] = {
    o.name: o
    for o in [
        Op("background", "背景校平", "correct", None, [
            Param("method", "方法", "choice", "polynomial", (("polynomial", "多项式曲面"), ("gaussian", "高斯"), ("rolling_ball", "滚球"))),
            Param("size", "尺度（像素）", "float", 0.0, lo=0, hi=100000, step=10, help="高斯宽度或滚球半径；0：图宽的 1/8",
                  when=("method", ("gaussian", "rolling_ball")), zero="自动"),
            Param("order", "多项式阶数", "int", 2, lo=1, hi=6, when=("method", ("polynomial",))),
            Param("mode", "方式", "choice", "subtract", (("subtract", "扣除"), ("divide", "相除")), advanced=True),
        ], help="估计大范围的亮度不均（一侧亮、中央亮）并扣除",
           modules=("sem",), dims=(2,),
           source="vexel.ops.prep.background: polynomial_surface, blur_large, rolling_ball_scaled"),
        Op("denoise", "去噪", "correct", None, [
            Param("method", "方法", "choice", "nlm", (("nlm", "非局部均值"), ("median", "中值"), ("bilateral", "双边"), ("gaussian", "高斯"))),
            Param("strength", "强度", "float", 1.0, lo=0.1, hi=10, step=0.1),
        ], help="降低像素噪声；高斯会把边缘抹宽，测线宽前慎用",
           modules=("sem",), dims=(2,), source="vexel.ops.prep.noise.denoise"),
        Op("deconvolve", "反卷积", "prep", None, [
            Param("method", "方法", "choice", "rl", (("rl", "Richardson–Lucy"), ("wiener", "Wiener")),
                  help="Richardson–Lucy：迭代计算，结果更好；Wiener：一次算完，适合产线"),
            Param("psf", "束斑形状", "choice", "gaussian", (("gaussian", "高斯"), ("lorentzian", "洛伦兹")),
                  help="洛伦兹的拖尾比高斯长", advanced=True),
            Param("sigma", "束斑模糊 σ（像素）", "float", 0.0, lo=0, hi=10, step=0.1, zero="自动",
                  help="电子束斑造成的模糊宽度（洛伦兹时为半高宽相同的高斯宽度）；0：按图中最锐利的边缘自动估计；产线配方应固定此值"),
            Param("iterations", "迭代次数", "int", 15, lo=1, hi=100, help="越多越锐，也越放大噪声；只用于 Richardson–Lucy",
                  when=("method", ("rl",))),
            Param("balance", "Wiener 正则", "float", 0.0, lo=0, hi=1, step=0.005, help="0：按图的噪声自动设定；越大越平滑、越不锐；只用于 Wiener",
                  when=("method", ("wiener",)), zero="自动", advanced=True),
            Param("damping", "噪声抑制", "float", 0.5, lo=0, hi=2, step=0.1, help="先轻度平滑并把噪声范围内的变化退回原图，防止振铃和噪点放大；0：不抑制",
                  advanced=True),
            Param("impl", "实现版本", "int", 1, lo=1, hi=2, hidden=True, new=2,
                  help="1：scikit-image（2026-12-23 以前的记录）；2：FFT、边缘镜像（新建的步骤）"),
        ], help="反卷积：按束斑模型（高斯或洛伦兹）去掉一部分模糊，让紧贴的颗粒分开、边缘变锐；用于分割前，改变灰度值",
           caution="会放大噪声；噪声大的图先去噪",
           modules=("sem",), dims=(2,), source="vexel.ops.prep.psf, vexel.ops.prep.decon"),
        # Fluorescence (② 预处理 → 校正与复原, ui/fluo/prep_panel.py). Separate entries, not SEM's with
        # "fluo" added: the choices differ ("关" first, no bilateral, a z-stack in 3D), and a setting's
        # name is its key in the fluorescence analysis Settings (packs/fluo/analysis.py), which
        # records and batch settings use. Settings with no form input stay outside the catalog: the
        # flat-field image, the registration channel (its choices are the image's channels), the PSF
        # file and bead image (file dialogs), the objective (NA, immersion and imaging mode, read
        # from the image; empty = from the file) and "measure on the restored image" (about which
        # image the measurement uses, for both steps).
        Op("fluo_denoise", "降噪", "prep", None, [
            Param("denoise", "方法", "choice", "none", (("none", "关"), ("gaussian", "高斯"), ("median", "中值"), ("nlm", "非局部均值")),
                  help="分割前降噪；测量仍用未降噪的图像。非局部均值保边，较慢"),
            Param("denoise_strength", "强度", "float", 1.0, lo=0.2, hi=5, step=0.1, help="降噪强度：高斯、中值为像素半径，非局部均值为噪声水平的倍数"),
        ], help="分割前降噪，z-stack 逐层计算；测量仍用未降噪的图像",
           modules=("fluo",), dims=(2, 3), source="vexel.ops.prep.noise.denoise (a stack plane by plane)",
           switch=("denoise", "none", "gaussian")),
        Op("fluo_deconvolve", "反卷积", "prep", None, [
            Param("decon", "方法", "choice", "none", (("none", "关"), ("rl", "Richardson–Lucy"), ("wiener", "Wiener"), ("sparse", "稀疏反卷积")),
                  help="反卷积：按显微镜的点扩散函数（PSF）去掉一部分模糊，z-stack 在投影前三维计算；用于分割，测量默认仍用校正后的原图。"
                       "Richardson–Lucy 迭代计算；Wiener 一次算完；稀疏反卷积先按结构连续、背景稀疏重建再做 Richardson–Lucy，噪声放大少，较慢"),
            Param("decon_iterations", "迭代次数（次）", "int", 30, lo=1, hi=200, help="Richardson–Lucy 迭代次数：越多越锐利，噪声也越多",
                  when=("decon", ("rl", "sparse"))),
            Param("decon_fidelity", "保真度", "float", 0.0, lo=0, hi=1000, step=5, zero="自动",
                  help="重建贴近原图的程度：越小越平滑、去噪越强；0：按图的噪声自动设定", when=("decon", ("sparse",))),
            Param("decon_sparsity", "稀疏度", "float", 0.02, lo=0, hi=0.5, step=0.01,
                  help="把暗处的弱信号压向 0 的强度，约为最亮处的比例；噪声大的图可调高，过高会抹掉弱结构；0：不用", when=("decon", ("sparse",))),
            Param("decon_sparse_iterations", "重建迭代次数", "int", 50, lo=5, hi=500, hidden=True,
                  help="稀疏重建（Hessian）的迭代次数"),
            Param("decon_z_continuity", "z 连续性", "float", 1.0, lo=0, hi=10, step=0.1, hidden=True,
                  help="z-stack：沿 z 方向连续的权重；0：各层独立"),
            # No input on the ② page yet (a new input would change the page): records and batch settings can set it.
            Param("decon_tv", "TV 正则", "float", 0.0, lo=0, hi=1, step=0.001, hidden=True,
                  help="Richardson–Lucy 的全变差正则：抑制噪点和振铃；0：不用；常用 0.001–0.01"),
            Param("psf_source", "PSF", "choice", "theoretical", (("theoretical", "理论"), ("file", "PSF 文件")),
                  help="理论 PSF 按物镜参数（数值孔径、浸没介质、成像方式）计算；PSF 文件为实测或由珠子图生成"),
        ], help="按显微镜的点扩散函数（PSF）去掉一部分模糊：理论 PSF 按物镜参数计算，或用 PSF 文件（实测或珠子图生成）；"
                "z-stack 在投影前三维计算；Wiener 的正则按图的噪声自动设定",
           modules=("fluo",), dims=(2, 3), source="vexel.ops.prep.psf, vexel.ops.prep.decon",
           switch=("decon", "none", "rl")),
        # Fluorescence 均一化: the background subtracted before segmenting (and, between the cells, before
        # measuring): Settings.background_method / background_radius. Radius 0 here = from the cell size
        # (Settings None, filled in by the workflow's adapt); the step switched off is Settings 0.
        Op("fluo_background", "均一化/去背景", "correct", None, [
            Param("background_method", "方法", "choice", "rolling_ball", (("rolling_ball", "滚球"), ("tophat", "顶帽"), ("gaussian", "高斯")),
                  help="滚球、顶帽：去掉比半径大的背景；高斯：只去平缓的亮度变化"),
            Param("background_radius", "半径（像素）", "float", 0.0, lo=0, hi=2000, step=5, zero="自动",
                  help="比最大的细胞大；0：按细胞核直径自动（3 倍）"),
        ], help="扣除细胞之间的背景和照明不均：分割前用滚球等方法，测量时用细胞之间的背景面",
           modules=("fluo",), dims=(2, 3), source="vexel.ops.prep.background: background_under, background_surface"),
        # Steps whose input is not a number or a choice from a list (a file, one of the image's channels):
        # no settings here; the fluorescence page puts its own control under the button.
        Op("fluo_flat", "平场校正", "correct", None, [],
           help="除以均匀荧光样品拍的平场图，校正照明不均；平场图为单通道（所有通道共用）或与图像同样通道数",
           modules=("fluo",), dims=(2, 3), source="vexel.ops.prep.flatfield.apply_flatfield"),
        Op("fluo_register", "通道配准", "correct", None, [],
           help="用相位相关测出各通道相对参考通道的平移（色差），测量前对齐",
           modules=("fluo",), dims=(2,), source="vexel.packs.fluo.prep.register_channels"),
    ]
}  # fmt: skip


def ops_for(module: str, ndim: int = 2) -> list[Op]:
    """The shared steps a module offers for images of ``ndim`` dimensions, in catalog order."""
    return [o for o in CATALOG.values() if module in o.modules and ndim in o.dims]


__all__ = ["CATALOG", "KINDS", "ROLES", "Op", "Param", "ops_for", "params_model"]
