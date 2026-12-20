"""Shared constants, config helpers, and worker QObjects for modular SEM UI mixins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QObject, Signal

from vexel.i18n import tr
from vexel.ui.workflow import TAB_3D, TAB_PROCESSING

VENDORS = {
    "thermo_fisher": tr("Thermo Fisher（FEI）"),
    "zeiss": "Zeiss",
    "tescan": "TESCAN",
    "hitachi": "Hitachi",
    "jeol": "JEOL",
    "imagej": tr("ImageJ 标定"),
}
SOURCES = {"metadata": tr("仪器元数据"), "databar": tr("信息栏比例尺识别"), "manual": tr("手动"), "none": tr("无")}
STATE_COLOURS = {"confirmed": "#16a34a", "pending": "#d97706", "none": "#dc2626"}
EXTRA_STEPS = [(TAB_PROCESSING, tr("图像增强")), (TAB_3D, tr("三维"))]
BACKGROUND_PIXELS = 4_000_000
SLOW = {("denoise", "nlm"), ("denoise", "bilateral"), ("background", "rolling_ball")}


def _inside(polygon: list[list[float]], at: tuple[float, float]) -> tuple[float, float]:
    """``at`` if it lies inside the polygon, else the polygon's pixel nearest to it."""
    from skimage.draw import polygon as fill
    from skimage.measure import points_in_poly

    pts = np.asarray(polygon, float)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    rr, cc = fill(pts[:, 1] - y0, pts[:, 0] - x0)
    if not len(rr):
        return at
    xs, ys = cc + x0 + 0.5, rr + y0 + 0.5
    if points_in_poly([at], pts)[0]:
        return at
    i = int(np.argmin(np.hypot(xs - at[0], ys - at[1])))
    return float(xs[i]), float(ys[i])


def _spec_name(spec: Any) -> str:
    """An automatic measurement as the task strip names it: its preset's (or recipe's) label."""
    from vexel.packs.sem.analysis import PRESETS, RECIPES

    pr = PRESETS.get(spec.preset or "")
    label = pr.label if pr is not None else RECIPES[spec.recipe].label if spec.recipe in RECIPES else spec.recipe
    return tr(f"A{spec.id} {tr(label)}")


def _slow(chain: Any) -> bool:
    from vexel.packs.sem.process import OPS

    for st in chain.active():
        op = OPS.get(st.op)
        if op is not None and (st.op, op.resolve(st.params).get("method")) in SLOW:
            return True
    return False


def _config() -> dict[str, Any]:
    from vexel.i18n import _config_path

    try:
        return json.loads(_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _set_config(key: str, value: Any) -> None:
    from vexel.i18n import _config_path

    cfg = _config()
    cfg[key] = value
    p = _config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


class _CalibrateJob(QObject):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def run(self) -> None:
        from vexel.packs.sem.calibrate import for_file

        try:
            self.done.emit(for_file(self.path))
        except Exception as e:  # noqa: BLE001 - shown to the person
            self.failed.emit(f"{type(e).__name__}: {e}")


class _RecommendJob(QObject):
    """The 推荐 tag's offline recognition, away from the window (about 1 s at 50 MP)."""

    done = Signal(object)  # (token, plan or None)

    def __init__(self, token: int, kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.token = token
        self.kwargs = kwargs

    def run(self) -> None:
        from vexel.packs.sem.plan import make_plan

        try:
            plan = make_plan(**self.kwargs)
        except Exception:  # noqa: BLE001 - a recommendation is optional
            plan = None
        self.done.emit((self.token, plan))


class _AutoJob(QObject):
    """Automatic measurements of a large image, off the window's thread."""

    done = Signal(object)  # {cache key: Analysis}
    step = Signal(int, int, str)  # done, of, the next measurement's name

    def __init__(self, todo: list[tuple[str, Any]], image: Any, scale: Any, mask: Any, crop: Any) -> None:
        super().__init__()
        self.todo, self.image, self.scale, self.mask, self.crop = todo, image, scale, mask, crop

    def run(self) -> None:
        from vexel.packs.sem.analysis import Analysis, run

        out = {}
        for i, (k, spec) in enumerate(self.todo):
            self.step.emit(i, len(self.todo), _spec_name(spec))
            try:
                out[k] = run(spec, self.image, self.scale, self.mask, self.crop)
            except Exception as e:  # noqa: BLE001 - shown to the person in the list
                out[k] = Analysis(spec=spec, error=f"{type(e).__name__}: {e}")
        self.done.emit(out)


class _ProcessJob(QObject):
    """Runs a processing chain away from the window (non-local means on a large image takes seconds)."""

    done = Signal(object, str, object)  # result, chain key, processor
    failed = Signal(str, str, object)

    def __init__(self, processor: Any, chain: Any, key: str) -> None:
        super().__init__()
        self.processor, self.chain, self.key = processor, chain, key

    def run(self) -> None:
        try:
            self.done.emit(self.processor.run(self.chain), self.key, self.processor)
        except Exception as e:  # noqa: BLE001 - shown to the person
            self.failed.emit(f"{type(e).__name__}: {e}", self.key, self.processor)
