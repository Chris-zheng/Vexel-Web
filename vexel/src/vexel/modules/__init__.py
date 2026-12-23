"""Application modules: independent analysis areas on one platform.

A module (microfluidic droplets, SEM, ...) brings its own operators and recipes (its
packs), desktop window, run report, batch metrics and review adapter. Everything else is
shared: data model, readers, operator registry, recipe engine, provenance, QC, batch
runs and group statistics, plugins, planning models, diagnostics.

The shared code never imports a module directly: it asks this registry. Entries name
their parts as ``"package.module:attribute"`` strings, imported only when used, so a
module's dependencies (and any failure in them) stay inside that module.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class Module:
    id: str
    name: str  # shown in the interface (Chinese)
    name_en: str
    description: str
    packs: tuple[str, ...]  # packages under vexel.packs: operators (ops.py) and recipes (recipes/*.json)
    window: str  # "module:Class" of the desktop window; called with no arguments
    status: str = "ready"  # "ready" or "preview" (shown, not yet usable)
    detect: str | None = None  # "module:function(path) -> float in 0..1": how likely a file belongs here
    report: str | None = None  # "module:write_report(run_dir) -> Path" for this module's runs
    batch_metrics: str | None = None  # "module:LIST" of vexel.batch.stats.Metric
    review: str | None = None  # "module:adapter(recipe) -> ReviewAdapter | None"
    op_prefixes: tuple[str, ...] = field(default_factory=tuple)  # operators that mark a recipe as this module's
    image_report: str | None = None  # "module:write_report(...)": the HTML report of one analysed image
    reader: str | None = None  # "module:function(path)": open one of this module's images
    quick_metrics: str | None = None  # "module:function(path) -> dict[str, float]" for the hot-folder watcher
    replay: str | None = None  # "module:replay(record, image=None) -> .reproduced": run a saved result again
    sample: str | None = None  # "module:sample(folder) -> Path": a small synthetic file to try the module on
    settings_schema: str | None = None  # "module:function() -> dict": JSON schema of the module's saved settings
    classical_labels: str | None = None  # "module:function(image, params) -> labels": the classical method, for training and scoring
    recipes: str | None = None  # "module:DICT" name -> recipe definition with ``.params`` (what an AI proposal may set)
    volume_reader: str | None = None  # "module:function(path, *, pixel_size=None, frame_interval=None) -> SpatialVolume" for batch runs

    @property
    def ready(self) -> bool:
        return self.status == "ready"


def resolve(ref: str) -> Any:
    """Import ``"package.module:attribute"``."""
    module, _, attr = ref.partition(":")
    obj: Any = importlib.import_module(module)
    for part in attr.split(".") if attr else []:
        obj = getattr(obj, part)
    return obj


MODULES: tuple[Module, ...] = (
    Module(
        id="droplet",
        name="微流控液滴",
        name_en="Microfluidic droplets",
        description="液滴粒径与频率、包裹计数与泊松统计、荧光阴阳判读；录像分析、在线监控、批量与分组统计。",
        packs=("droplet",),
        window="vexel.ui.droplet.window:DropletWindow",
        detect="vexel.packs.droplet.detect:score",
        report="vexel.report.html_reporter:write_report",
        batch_metrics="vexel.batch.stats:DROPLET_METRICS",
        review="vexel.packs.droplet.review:adapter",
        op_prefixes=("droplet.",),
        reader="vexel.readers:open_volume",
        replay="vexel.packs.droplet.record:replay",
        sample="vexel.packs.droplet.record:sample",
        settings_schema="vexel.packs.droplet.record:settings_schema",
    ),
    Module(
        id="sem",
        name="SEM 扫描电镜",
        name_en="SEM",
        description="自动标定与信息栏裁剪、手动测量、图像处理、尺寸计量与分割、标注与训练自己的模型。",
        packs=("sem",),
        window="vexel.ui.sem_window:SemWindow",
        detect="vexel.packs.sem.detect:score",
        image_report="vexel.packs.sem.report:write_report",
        batch_metrics="vexel.batch.stats:SEM_METRICS",
        op_prefixes=("sem.",),
        reader="vexel.packs.sem.calibrate:load_image",
        quick_metrics="vexel.packs.sem.watch:quick_metrics",
        replay="vexel.packs.sem.record:replay",
        sample="vexel.packs.sem.record:sample",
        settings_schema="vexel.packs.sem.record:settings_schema",
        classical_labels="vexel.packs.sem.annotate:classical_labels",
        recipes="vexel.packs.sem.analysis:RECIPES",
        volume_reader="vexel.packs.sem.record:open_batch_volume",
    ),
    Module(
        id="fluo",
        name="荧光细胞",
        name_en="Fluorescence cells",
        description="多通道荧光图像：校正（平场、背景、串扰、配准），细胞核与细胞分割，强度与 CTCF、阳性判读、核质比、斑点计数、共定位。",
        packs=("fluo",),
        window="vexel.ui.fluo_window:FluoWindow",  # ready for testing since 2026-12-08 (was preview)
        detect="vexel.packs.fluo.detect:score",
        image_report="vexel.packs.fluo.report:write_report",
        batch_metrics="vexel.batch.stats:FLUO_METRICS",
        op_prefixes=("fluo.",),
        reader="vexel.packs.fluo.io:read",
        quick_metrics="vexel.packs.fluo.watch:quick_metrics",
        replay="vexel.packs.fluo.record:replay",
        sample="vexel.packs.fluo.record:sample",
        settings_schema="vexel.packs.fluo.record:settings_schema",
    ),
)


def modules(include_preview: bool = True) -> list[Module]:
    return [m for m in MODULES if include_preview or m.ready]


def part(module_id: str, field: str) -> Any:
    """What a module registered under ``field`` (e.g. ``part("sem", "classical_labels")``), loaded.
    Shared code uses this instead of importing ``vexel.packs.<module>`` (tests/test_architecture.py)."""
    ref = getattr(get(module_id), field)
    if not ref:
        raise LookupError(f"module {module_id!r} has no {field}")
    return resolve(ref)


def get(module_id: str) -> Module:
    for m in MODULES:
        if m.id == module_id:
            return m
    raise KeyError(f"unknown module {module_id!r}; available: {', '.join(m.id for m in MODULES)}")


def packs() -> list[str]:
    out: list[str] = []
    for m in MODULES:
        out += [p for p in m.packs if p not in out]
    return out


def for_recipe(recipe: Any) -> Module:
    """The module a recipe belongs to: the one whose operators it uses (droplet by default,
    for recipes made only of shared operators)."""
    ops = [s.op for s in recipe.steps] if hasattr(recipe, "steps") else [s["op"] for s in recipe.get("steps", [])]
    for m in MODULES:
        if any(op.startswith(p) for op in ops for p in m.op_prefixes):
            return m
    return MODULES[0]


def for_path(path: str | Path) -> tuple[Module | None, dict[str, float]]:
    """The module most likely to handle this file, with every module's score. None when no
    module is reasonably sure (the person chooses)."""
    if not Path(path).exists():
        raise FileNotFoundError(path)
    scores: dict[str, float] = {}
    for m in MODULES:
        if m.detect is None:
            continue
        try:
            fn: Callable[[Path], float] = resolve(m.detect)
            scores[m.id] = float(fn(Path(path)))
        except Exception:  # noqa: BLE001  a detector failing must not stop the others
            scores[m.id] = 0.0
    if not scores:
        return None, scores
    best = max(scores, key=scores.__getitem__)
    ranked = sorted(scores.values(), reverse=True)
    sure = scores[best] >= 0.6 and (len(ranked) < 2 or ranked[0] - ranked[1] >= 0.2)
    return (get(best) if sure else None), scores


def batch_metrics(recipe: Any) -> list[Any]:
    """The group-statistics metrics of the module this recipe belongs to."""
    m = for_recipe(recipe)
    return list(resolve(m.batch_metrics)) if m.batch_metrics else []


def open_batch_volume(
    recipe: Any,
    path: str | Path,
    *,
    pixel_size: float | None = None,
    frame_interval: float | None = None,
) -> Any:
    """Open ``path`` as a ``SpatialVolume`` for a batch run of ``recipe`` (uses the module's
    ``volume_reader`` when registered, e.g. SEM vendor calibration and data-bar detection)."""
    m = for_recipe(recipe)
    if m.volume_reader:
        return resolve(m.volume_reader)(path, pixel_size=pixel_size, frame_interval=frame_interval)
    from vexel.readers import open_volume

    return open_volume(path, pixel_size=pixel_size, frame_interval=frame_interval)
