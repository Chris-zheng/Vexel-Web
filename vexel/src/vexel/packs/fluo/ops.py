"""Fluorescence operator on Vexel's operator registry (docs/review_modularity.md, M2).

``fluo.analyze`` runs the fluorescence window's analysis (``packs.fluo.analysis.run``) inside
the recipe engine, so fluorescence images get ``vexel batch`` runs, group statistics, provenance
and the hot folder like the other modules. One operator for the whole analysis on purpose: the
window and a recipe then give the same numbers from the same settings.

Channels come in as ``image`` (the recipe's ``source``) and optional ``ch1`` … ``ch7``
(``source.<name>`` in the recipe's ``input.channels``), in that order. ``settings`` takes the
settings as the window or a run record writes them (``Settings.to_dict()``) and overrides the
simple parameters.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field

from vexel.ops.registry import Context, Kind, OpResult, Params, Scope, register_op
from vexel.packs.fluo import analysis as an

EXTRA = tuple(f"ch{i}" for i in range(1, 8))
_TO_UM = {"um": 1.0, "µm": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}


class FluoAnalyzeParams(Params):
    workflow: Literal[tuple(an.WORKFLOWS)] = Field("cells", description="ready-made analysis, as in the window")  # type: ignore[valid-type]
    names: tuple[str, ...] = Field((), description="channel names in input order (default: the file's channel names, else ch0, ch1 …)")
    nuclear: int | None = Field(-1, description="nuclear channel, position in the inputs; -1: guessed from the names; None: none")
    cytoplasm: int | None = Field(-1, description="cytoplasm/membrane channel; -1: guessed; None: none")
    method: Literal["auto", "classical", "stardist", "instanseg", "cellsam"] = "auto"
    diameter: float | None = Field(None, gt=0, description="nucleus diameter in pixels (None: measured)")
    adapt: bool = Field(True, description="fit sizes to the image (as the window does)")
    settings: dict[str, Any] = Field(default_factory=dict, description="full settings (Settings.to_dict()); overrides the above")


def pixel_size_um(ctx: Context) -> float | None:
    unit = (ctx.space_unit or "px").lower()
    return float(ctx.spacing_yx[1]) * _TO_UM[unit] if unit in _TO_UM else None


def z_step_um(ctx: Context) -> float | None:
    unit = (ctx.space_unit or "px").lower()
    return float(ctx.spacing_z) * _TO_UM[unit] if ctx.spacing_z and unit in _TO_UM else None


def flat_summary(summary: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested summary values as ``a.b`` keys, so results.csv gets one column per number."""
    out: dict[str, Any] = {}
    for k, v in summary.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat_summary(v, f"{key}."))
        elif isinstance(v, (int, float, str, bool, np.integer, np.floating)) or v is None:
            out[key] = v.item() if isinstance(v, np.generic) else v
    return out


@register_op(
    "fluo.analyze",
    scope=Scope.FRAME,
    inputs={"image": Kind.IMAGE, **{c: Kind.IMAGE for c in EXTRA}},
    optional_inputs=EXTRA,
    outputs={"table": Kind.TABLE, "summary": Kind.SUMMARY, "labels": Kind.LABELS},
    params=FluoAnalyzeParams,
)
def op_fluo_analyze(params: FluoAnalyzeParams, ctx: Context, *, image: np.ndarray, **extra: np.ndarray | None) -> OpResult:
    """Fluorescence cells: correction, nuclei and cells, intensities, positivity, spots, colocalisation."""
    from vexel.packs.fluo.io import from_array

    planes = [np.asarray(image, np.float32)] + [np.asarray(extra[c], np.float32) for c in EXTRA if extra.get(c) is not None]
    from_file = [name for _ref, name in ctx.channel_names]
    names = list(params.names) or (from_file if len(from_file) == len(planes) else [f"ch{i}" for i in range(len(planes))])
    if len(names) != len(planes):
        raise ValueError(f"{len(names)} channel names for {len(planes)} channels")
    img = from_array(np.stack(planes), names, pixel_size=pixel_size_um(ctx))
    if params.settings:
        s = an.Settings.from_dict(dict(params.settings))
    else:
        s = an.workflow_settings(params.workflow, img, nuclear=params.nuclear, cytoplasm=params.cytoplasm)
        s.method = params.method
        if params.diameter:
            s.diameter = params.diameter
    res = an.run(img, s, adapt_to_image=params.adapt and not params.settings)
    table = res.cells.copy()
    summary = flat_summary(res.summary)
    summary.update({"workflow": params.workflow, "segmentation": res.segmentation.used, "pixel_size_um": img.pixel_size})
    seg = res.segmentation
    labels = seg.cells if seg.cells is not None else seg.nuclei
    qc = {"n_cells": float(res.summary.get("cells") or 0), "n_channel_warnings": float(sum(1 for q in res.qc if getattr(q, "warnings", None)))}
    return OpResult({"table": table, "summary": summary, "labels": labels}, qc=qc)


@register_op(
    "fluo.analyze_3d",
    scope=Scope.VOLUME,
    inputs={"image": Kind.IMAGE, **{c: Kind.IMAGE for c in EXTRA}},
    optional_inputs=EXTRA,
    outputs={"table": Kind.TABLE, "summary": Kind.SUMMARY, "labels": Kind.LABELS},
    params=FluoAnalyzeParams,
)
def op_fluo_analyze_3d(params: FluoAnalyzeParams, ctx: Context, *, image: Any, **extra: Any) -> OpResult:
    """3D fluorescence z-stack: per-plane correction, 3D segmentation, volume and intensity measurements."""
    import dataclasses

    from vexel.packs.fluo.io import from_array

    def _to_stack(arr: Any) -> np.ndarray:
        a = arr.compute() if hasattr(arr, "compute") else arr
        return np.asarray(a, np.float32)

    stacks = [_to_stack(image)] + [_to_stack(extra[c]) for c in EXTRA if extra.get(c) is not None]
    stack = np.stack(stacks, axis=0)  # (C, Z, Y, X)
    if stack.ndim != 4 or stack.shape[1] < 2:
        raise ValueError("3D fluorescence analysis requires a z-stack with at least 2 planes")
    from_file = [name for _ref, name in ctx.channel_names]
    names = list(params.names) or (from_file if len(from_file) == len(stacks) else [f"ch{i}" for i in range(len(stacks))])
    if len(names) != len(stacks):
        raise ValueError(f"{len(names)} channel names for {len(stacks)} channels")
    img = from_array(stack.max(axis=1), names, pixel_size=pixel_size_um(ctx))
    img = dataclasses.replace(img, stack=stack, z_planes=int(stack.shape[1]), projection="max", z_step=z_step_um(ctx))
    if params.settings:
        s = an.Settings.from_dict(dict(params.settings))
    else:
        s = an.workflow_settings(params.workflow, img, nuclear=params.nuclear, cytoplasm=params.cytoplasm)
        s.method = params.method
        if params.diameter:
            s.diameter = params.diameter
    res = an.run_3d(img, s, adapt_to_image=params.adapt and not params.settings)
    table = res.cells.copy()
    summary = flat_summary(res.summary)
    summary.update({"workflow": params.workflow, "segmentation": res.segmentation.used, "pixel_size_um": img.pixel_size, "z_step_um": img.z_step})
    seg = res.segmentation
    labels = seg.cells if seg.cells is not None else seg.nuclei
    qc = {"n_cells": float(res.summary.get("cells") or 0), "n_channel_warnings": float(sum(1 for q in res.qc if getattr(q, "warnings", None)))}
    return OpResult({"table": table, "summary": summary, "labels": labels}, qc=qc)


__all__ = ["EXTRA", "FluoAnalyzeParams", "flat_summary", "op_fluo_analyze", "op_fluo_analyze_3d", "pixel_size_um", "z_step_um"]
