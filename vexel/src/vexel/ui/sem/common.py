"""Shared constants, config helpers, and worker QObjects for modular SEM UI mixins."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QEvent, QObject, Qt, Signal
from qtpy.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QScrollArea, QSpinBox, QWidget

from vexel.i18n import tr
from vexel.ui.workflow import (
    TAB_3D,
    TAB_AUTO,
    TAB_CALIBRATION,
    TAB_DATABAR,
    TAB_MEASURE,
    TAB_PROCESSING,
    TAB_REPORT,
)

ROI_SELECTED, ROI_OTHER = "#f97316", "#64748b"
FIX_TOOLS = [
    ("fix_outline", "点选添加（SAM）"),
    ("fix_brush", "画笔添加"),
    ("fix_draw", "画轮廓添加"),
    ("fix_delete", "删除"),
    ("fix_merge", "合并"),
    ("fix_split", "切开"),
    ("fix_brush_erase", "画笔擦除"),
    ("fix_erase", "圈出擦除"),
]
SAM_STEP, WAND_STEP = 0.5, 0.05
BRUSH_STEP = 1.2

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
STATE_TONES = {"confirmed": "good", "pending": "warn", "none": "bad"}  # theme.set_tone: follows the theme
TOOLS = [
    ("pan", tr("选择"), "V"),
    ("outline", tr("点选轮廓"), "S"),
    ("line", tr("长度"), "L"),
    ("polyline", tr("折线"), "Shift+L"),
    ("polygon", tr("面积"), "A"),
    ("freehand", tr("自由画"), "F"),
    ("brush", tr("画笔"), "B"),
    ("wand", tr("魔棒"), "W"),
    ("angle", tr("角度"), "G"),
    ("point", tr("计数"), "N"),
    ("circle", tr("圆"), "C"),
    ("ellipse", tr("椭圆"), "E"),
    ("profile", tr("线剖面"), "P"),
]
PREVIEW_RECIPES = ("nested", "traces")
SYNTHETIC_ONLY = ("lines", "holes", "layers", "profile", "tip", "pores", "fibres")
CORE_TOOLS = ("pan", "outline", "line", "point")
EDGE_METHODS = [("threshold", tr("阈值（50% 等）")), ("gradient", tr("最大梯度")), ("peak", tr("亮边峰值"))]
STEPS = [
    (TAB_CALIBRATION, tr("① 标定")),
    (TAB_DATABAR, tr("② 信息栏")),
    (TAB_MEASURE, tr("③ 测量")),
    (TAB_AUTO, tr("④ 分割")),
    (TAB_REPORT, tr("⑤ 报告")),
]
EXTRA_STEPS = [(TAB_PROCESSING, tr("图像增强")), (TAB_3D, tr("三维"))]
BACKGROUND_PIXELS = 4_000_000
SLOW = {("denoise", "nlm"), ("denoise", "bilateral"), ("background", "rolling_ball")}


def background_pixels() -> int:
    """Resolve BACKGROUND_PIXELS dynamically so tests monkeypatching sem_window.BACKGROUND_PIXELS take effect."""
    mod = sys.modules.get("vexel.ui.sem_window")
    return int(getattr(mod, "BACKGROUND_PIXELS", BACKGROUND_PIXELS)) if mod is not None else BACKGROUND_PIXELS


def _hide_when_empty(table: Any) -> None:
    """A results table shows only when it has rows (no empty boxes on the first screen)."""
    import shiboken6

    model = table.model()

    def update(*_a: Any) -> None:
        if shiboken6.isValid(table):  # the model still signals while the window is being destroyed
            table.setVisible(table.rowCount() > 0)

    for sig in (model.rowsInserted, model.rowsRemoved, model.modelReset):
        sig.connect(update)
    update()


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


_UNITS = {"像素": " 像素", "px": " px", "行": " 行", "lines": " lines", "倍": " ×", "times": " ×",
          "标准差": " SD", "standard deviations": " SD"}  # fmt: skip
_UNIT_RE = re.compile(r"^(.*?)\s*[（(]([^（）()]+)[）)]$")


def param_label(prm: Any) -> tuple[str, str]:
    """A parameter's label in the interface language and its unit for inside the box: "最小直径
    （像素）" gives ("最小直径", " 像素"); labels without a plain unit come back whole."""
    text = tr(prm.label)
    m = _UNIT_RE.match(text)
    if m and prm.kind in ("int", "float") and m.group(2).strip() in _UNITS:
        return m.group(1), _UNITS[m.group(2).strip()]
    return text, ""


def _param_widget(prm: Any, value: Any) -> Any:
    """An input for one recipe or processing setting."""
    if prm.kind == "model":  # no model, then the imported models with the right output
        w: Any = QComboBox()
        w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        w.setMinimumContentsLength(6)
        choices = prm.model_choices()
        if value and value not in [c[0] for c in choices]:
            choices.append((value, f"{value}（这台电脑上没有）"))
        for v, label in choices:
            w.addItem(tr(label) if not v else label, v)
        w.setCurrentIndex(max(0, [c[0] for c in choices].index(value or "")))
        from vexel.runtime.model_store import supported

        why = supported()
        if why or len(choices) == 1:
            w.setToolTip(tr(why or "还没有导入模型：文件 → 导入模型…"))
            return w
    elif prm.kind == "choice":
        w: Any = QComboBox()
        w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        w.setMinimumContentsLength(6)
        for v, label in prm.choices:
            w.addItem(tr(label), v)
        w.setCurrentIndex(max(0, [c[0] for c in prm.choices].index(value)))
    elif prm.kind == "bool":
        w = QCheckBox()
        w.setChecked(bool(value))
    elif prm.kind == "int":
        w = QSpinBox()
        w.setRange(int(prm.lo), int(min(prm.hi, 2**31 - 1)))
        w.setValue(int(value))
    else:
        w = QDoubleSpinBox()
        w.setDecimals(3 if prm.step < 0.1 else 2 if prm.step < 1 else 1)
        w.setRange(prm.lo, prm.hi)
        w.setSingleStep(prm.step)
        w.setValue(float(value))
    if prm.kind in ("int", "float"):
        w.setSuffix(param_label(prm)[1])
    if tr(prm.help):
        w.setToolTip(tr(prm.help))
    return w


def _param_value(prm: Any, w: Any) -> Any:
    if prm.kind in ("choice", "model"):
        return w.currentData()
    if prm.kind == "bool":
        return w.isChecked()
    return w.value()


def _area(polygon: list[list[float]]) -> float:
    p = np.asarray(polygon, float)
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))) / 2)


def _inside(polygon: list[list[float]], at: tuple[float, float]) -> tuple[float, float]:
    """``at`` if it lies inside the polygon, else the polygon's pixel nearest to it."""
    from skimage.draw import polygon as fill

    pts = np.asarray(polygon, float)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    rr, cc = fill(pts[:, 1] - y0, pts[:, 0] - x0)
    if not len(rr):
        return at
    xs, ys = cc + x0 + 0.5, rr + y0 + 0.5
    from skimage.measure import points_in_poly

    if points_in_poly([at], pts)[0]:
        return at
    i = int(np.argmin(np.hypot(xs - at[0], ys - at[1])))
    return float(xs[i]), float(ys[i])


def plan_preview(plan: Any, ms: Any, image: Any) -> Any:
    """The plan's measurement as it would be on this image (on a copy of the record), for the
    card and the picture before the person decides; None when the plan has no measurement."""
    from vexel.packs.sem import measure_io

    if plan is None or plan.recipe is None or ms is None:
        return None
    m = ms.model_copy(deep=True)
    try:
        spec = plan.apply(m)
        return next((a for a in measure_io.analyses_of(m, image) if a.spec.id == spec.id), None)
    except (ValueError, OSError):
        return None


class _PreviewJob(QObject):
    """Computes the live preview of the panel's method away from the window."""

    done = Signal(object, int)  # result (or the exception), the preview's revision

    def __init__(self, ms: Any, image: Any, rev: int = 0) -> None:
        super().__init__()
        self.ms, self.image, self.rev = ms, image, rev

    def run(self) -> None:
        from vexel.packs.sem import measure_io

        try:
            res = measure_io.analyses_of(self.ms, self.image)
            self.done.emit(res[-1] if res else None, self.rev)
        except Exception as e:  # noqa: BLE001 - shown in the panel, never lost
            self.done.emit(e, self.rev)


class _PlanJob(QObject):
    """Plans an SEM measurement away from the window (a language-model tier may take a while)
    and computes its preview."""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, kwargs: dict[str, Any], ms: Any) -> None:
        super().__init__()
        self.kwargs = kwargs
        self.ms = ms

    def run(self) -> None:
        from vexel.packs.sem.plan import make_plan

        try:
            plan = make_plan(**self.kwargs)
            self.done.emit((plan, plan_preview(plan, self.ms, self.kwargs["image"])))
        except Exception as e:  # noqa: BLE001 - shown to the person
            self.failed.emit(f"{type(e).__name__}: {e}")


def _framed(an: Any) -> list[Any]:
    """An analysis's shapes for the canvas, its region frame (the first shape, see
    ``analysis.run``) marked "frame": drawn as a bold outline, never filled. With the person's
    classes (``an.extra["classes"]``) its particles are "classed": their class colour in every style."""
    shapes = list(an.shapes)
    if shapes and an.extra.get("region") is not None and shapes[0][0] == "polygon" and len(shapes[0][1]) == 4:
        shapes[0] = ("frame", *shapes[0][1:])
    if an.extra.get("classes"):
        shapes = [("classed", *sh[1:]) if sh[0] == "polygon" else sh for sh in shapes]
    return shapes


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


class _TiltJob(QObject):
    """Reconstructs a height map away from the window (several seconds per pair)."""

    done = Signal(object, str)
    failed = Signal(str, str)

    def __init__(self, spec: Any, path: Path, key: str) -> None:
        super().__init__()
        self.spec, self.path, self.key = spec, path, key

    def run(self) -> None:
        from vexel.packs.sem.tilt3d import run_spec

        try:
            self.done.emit(run_spec(self.spec, self.path), self.key)
        except Exception as e:  # noqa: BLE001 - shown to the person
            self.failed.emit(f"{type(e).__name__}: {e}", self.key)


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


def _spec_name(spec: Any) -> str:
    """An automatic measurement as the task strip names it: its preset's (or recipe's) label."""
    from vexel.packs.sem.analysis import PRESETS, RECIPES

    pr = PRESETS.get(spec.preset or "")
    label = pr.label if pr is not None else RECIPES[spec.recipe].label if spec.recipe in RECIPES else spec.recipe
    return tr(f"A{spec.id} {tr(label)}")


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


class _PanelScroll(QScrollArea):
    """One page of the side bar. It never scrolls sideways, so when its contents need more than
    the side bar's width (wider fonts, as on Windows) the side bar grows, by ``GROW`` px at most."""

    GROW = 40

    def __init__(self, side: QWidget) -> None:
        super().__init__()
        self._side, self._most = side, side.width() + self.GROW
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # the panel wraps instead

    def eventFilter(self, o: Any, e: Any) -> bool:  # noqa: N802 - Qt's name; Qt calls it for the page's events
        done = super().eventFilter(o, e)
        if e.type() == QEvent.Type.LayoutRequest and o is self.widget():
            self.fit()
        return done

    def showEvent(self, e: Any) -> None:  # noqa: N802 - Qt's name
        super().showEvent(e)
        self.fit()

    def resizeEvent(self, e: Any) -> None:  # noqa: N802 - Qt's name; after growing, check again (it only ever grows)
        super().resizeEvent(e)
        self.fit()

    def fit(self) -> None:
        """Grow the side bar by what the page is short of, measured against the page's own
        viewport: the side bar's margins and the scroll bar (wider on Windows) are then counted."""
        if not self.isVisible():
            return
        short = self.widget().minimumSizeHint().width() - self.viewport().width()
        if short > 0 and self._side.width() < self._most:
            self._side.setFixedWidth(min(self._side.width() + short, self._most))

