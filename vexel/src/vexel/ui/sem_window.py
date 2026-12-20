"""The SEM module window: the desktop app's SEM workflow (导入 → 预处理 → 测量 → 分割 → 报告).

Calibration (instrument metadata, the data bar's scale bar, or by hand), manual measurements,
image processing, automatic measurements with presets and their preprocessing, corrections,
training a particle model from outlined regions, and reports. Measurements are kept per image
(by its SHA-256) and saved after every change, so reopening the image brings them back; values
are always recomputed from the drawn geometry and the calibration in force. The web workbench
(``vexel desktop``) is a preview.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QAction, QActionGroup, QGuiApplication, QKeySequence
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.info import InfoButton, with_info
from vexel.ui.sem import (
    SemBatchMixin,
    SemCalibrationMixin,
    SemProcessMixin,
    SemTilt3DMixin,
    SemTrainMixin,
)
from vexel.ui.sem.common import (
    BACKGROUND_PIXELS,
    EXTRA_STEPS,
    SLOW,
    SOURCES,
    STATE_COLOURS,
    VENDORS,
    _AutoJob,
    _CalibrateJob,
    _config,
    _inside,
    _ProcessJob,
    _RecommendJob,
    _set_config,
    _slow,
    _spec_name,
)
from vexel.ui.sem_canvas import BRUSH_TOOLS, TOOL_HINTS, ImageView, ProfilePlot
from vexel.ui.shared.command_stack import CommandStack

ROI_SELECTED, ROI_OTHER = "#f97316", "#64748b"  # 标注与训练: the selected training region and the others
FIX_TOOLS = [("fix_outline", "点选添加（SAM）"), ("fix_brush", "画笔添加"), ("fix_draw", "画轮廓添加"), ("fix_delete", "删除"),
             ("fix_merge", "合并"), ("fix_split", "切开"), ("fix_brush_erase", "画笔擦除"), ("fix_erase", "圈出擦除")]  # fmt: skip
SAM_STEP, WAND_STEP = 0.5, 0.05  # one wheel notch: SAM logit threshold, magic-wand tolerance
from vexel.ui.widgets import heading, muted

VENDORS = {"thermo_fisher": tr("Thermo Fisher（FEI）"), "zeiss": "Zeiss", "tescan": "TESCAN", "hitachi": "Hitachi", "jeol": "JEOL", "imagej": tr("ImageJ 标定")}
SOURCES = {"metadata": tr("仪器元数据"), "databar": tr("信息栏比例尺识别"), "manual": tr("手动"), "none": tr("无")}
STATE_COLOURS = {"confirmed": "#16a34a", "pending": "#d97706", "none": "#dc2626"}
TOOLS = [("pan", tr("选择"), "V"), ("outline", tr("点选轮廓"), "S"), ("line", tr("长度"), "L"), ("polyline", tr("折线"), "Shift+L"), ("polygon", tr("面积"), "A"), ("freehand", tr("自由画"), "F"), ("brush", tr("画笔"), "B"),
         ("wand", tr("魔棒"), "W"), ("angle", tr("角度"), "G"), ("point", tr("计数"), "N"), ("circle", tr("圆"), "C"), ("ellipse", tr("椭圆"), "E"),
         ("profile", tr("线剖面"), "P")]  # fmt: skip
PREVIEW_RECIPES = ("nested", "traces")  # listed only with VEXEL_PREVIEW=1 (0.8 feature audit)
SYNTHETIC_ONLY = ("lines", "holes", "layers", "profile", "tip", "pores", "fibres")  # accepted on synthetic images only so far
CORE_TOOLS = ("pan", "outline", "line", "point")  # 面积 (polygon) under "更多工具": click-to-outline covers most areas (gate 1: <= 12 controls)  # on the toolbar; the others under "更多工具"
EDGE_METHODS = [("threshold", tr("阈值（50% 等）")), ("gradient", tr("最大梯度")), ("peak", tr("亮边峰值"))]
from vexel.ui.preferences import (
    SENSITIVITY_FACTOR,
    PreferencesDialog,
    ShortcutCheatSheetDialog,
    load_prefs,
    resolved_shortcuts,
)
from vexel.ui.quick_prep import PreprocessSummaryBar, QuickPrepStrip
from vexel.ui.toast import WheelGuardFilter
from vexel.ui.workflow import (
    PREP_SUBTABS,
    SKIPPABLE_STEPS,
    TAB_3D,
    TAB_AUTO,
    TAB_CALIBRATION,
    TAB_DATABAR,
    TAB_MEASURE,
    TAB_PROCESSING,
    TAB_REPORT,
    WorkflowBar,
    WorkflowState,
    WorkflowStep,
    tab_to_workflow,
)

# kept for backward compatibility with scripts and tests
STEPS = [(TAB_CALIBRATION, tr("① 标定")), (TAB_DATABAR, tr("② 信息栏")), (TAB_MEASURE, tr("③ 测量")), (TAB_AUTO, tr("④ 分割")),
         (TAB_REPORT, tr("⑤ 报告"))]  # fmt: skip
EXTRA_STEPS = [(TAB_PROCESSING, tr("图像增强")), (TAB_3D, tr("三维"))]
BRUSH_STEP = 1.2  # one wheel notch: the brush 20 % larger or smaller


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


BACKGROUND_PIXELS = 4_000_000  # automatic measurements of larger images run off the window's thread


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


SLOW = {("denoise", "nlm"), ("denoise", "bilateral"), ("background", "rolling_ball")}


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

    def fit(self) -> None:
        need = self.widget().minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width() + 2 * self.frameWidth()
        if need > self._side.width() and self._side.width() < self._most:
            self._side.setFixedWidth(min(need, self._most))


class SemWindow(SemCalibrationMixin, SemTrainMixin, SemProcessMixin, SemBatchMixin, SemTilt3DMixin, QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(tr("Vexel · SEM"))
        self.resize(1400, 880)
        self.path: Path | None = None
        self.image: np.ndarray | None = None
        self._adapt_cache: dict[Any, Any] = {}  # image profile and adjusted presets, per processed image
        self.cal: Any = None
        self.ms: Any = None  # MeasurementSet
        self.values: dict[int, dict[str, Any]] = {}
        self._cmd_stack: CommandStack[str] = CommandStack(max_depth=100)
        self._undo: list[str] = self._cmd_stack.undo_stack
        self._redo: list[str] = self._cmd_stack.redo_stack
        self._thread: QThread | None = None
        self._job: _CalibrateJob | None = None
        self.processor: Any = None  # process.Processor of this image
        self.result: Any = None  # process.Result for the chain in force
        self._result_key: str | None = None
        self._proc_thread: QThread | None = None
        self._proc_job: _ProcessJob | None = None
        self._sync = False  # tests and scripts: process on this thread
        self._rec_jobs: list[tuple[QThread, _RecommendJob]] = []  # recommendations still running (a newer image ignores their result)
        self._rec_token = 0
        self.analyses: list[Any] = []  # analysis.Analysis for each spec of the record
        self._auto_key: str | None = None
        self._pending_region: list[float] | None = None
        self._auto_widgets: dict[str, Any] = {}
        self.tilt_result: Any = None  # tilt3d.Tilt3DResult of the record's spec
        self._tilt_key: str | None = None
        self._tilt_thread: QThread | None = None
        self._tilt_job: _TiltJob | None = None
        self._box_first: list[float] | None = None
        self._prefs: dict[str, Any] = load_prefs()
        self.workflow = WorkflowState()
        self._selected_objects: set[int] = set()
        self._hover_row: int | None = None
        self._preview_rev = 0
        self._wheel_guard = WheelGuardFilter(self)
        self._param_widgets: dict[str, Any] = {}
        self._param_timer = QTimer(self)
        self._param_timer.setSingleShot(True)
        self._param_timer.setInterval(int(self._prefs.get("live_debounce_ms", 120)))
        self._param_timer.timeout.connect(self._apply_params)

        from vexel.ui.sem_overlay_controls import apply_display_prefs

        self.view = ImageView()
        apply_display_prefs(self.view, self._prefs)
        self.view.shape_done.connect(self._shape_done)
        self.view.point_moved.connect(self._point_moved)
        self.view.item_clicked.connect(self._select)
        self.view.hovered.connect(self._hover)
        self.view.prompt_click.connect(self.prompt_click)
        self.view.prompt_key.connect(self._prompt_key)
        self.view.prompt_wheel.connect(self.prompt_wheel)
        self.view.brush_paint.connect(self.brush_paint)
        self.view.threshold_wheel.connect(self.adjust_threshold_by_wheel)
        self.view.opacity_wheel.connect(self.adjust_overlay_opacity)
        self.view.fill_opacity_changed.connect(self._on_fill_opacity_changed)
        self.view.escape_pressed.connect(self._on_canvas_escape)
        self.view.delete_pressed.connect(self._on_canvas_delete)
        self.view.split_moved.connect(self._on_split_moved)
        self._brush: dict[str, Any] | None = None  # the area being painted with the brush
        self._prompt: dict[str, Any] | None = None  # the outline being made by clicks
        self._sam: Any = None  # Segment Anything (loaded on first use)
        self._build_toolbar()

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        from vexel.ui.task_bar import TaskBar

        canvas = QWidget()  # the image, and under it what is being computed (TaskBar)
        cv = QVBoxLayout(canvas)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)
        from qtpy.QtWidgets import QStackedWidget

        from vexel.ui.surface_view import SurfaceView

        self.image_stack = QStackedWidget()  # the micrograph, or the height map in 3D (三维 page)
        self.image_stack.addWidget(self.view)
        self.surface_view = SurfaceView()
        self.image_stack.addWidget(self.surface_view)
        cv.addWidget(self.image_stack, 1)
        self.task_bar = TaskBar()
        cv.addWidget(self.task_bar)
        root.addWidget(canvas, 1)
        self.tabs = QTabWidget()
        from vexel.i18n import language
        from vexel.ui.sem_cards import CalibrationBanner

        side = QWidget()
        side.setFixedWidth(390 if language() == "zh" else 450)  # English tab names are longer
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(0)
        self.banner = CalibrationBanner()
        self.banner.confirm.connect(self._confirm)
        self.banner.open_calibration.connect(lambda: self.tabs.setCurrentIndex(TAB_CALIBRATION))
        sv.addWidget(self.banner)
        self.sat_badge = QLabel("")  # "⚠ 过曝 0.42%": a click shows the pixels in red
        self.sat_badge.setObjectName("notes")
        self.sat_badge.setToolTip(tr("过曝（饱和）像素的比例：那里的信息已经丢失，魔棒和线剖面不使用这些像素。点击在图上用红色显示"))
        self.sat_badge.linkActivated.connect(lambda _l: self.sat_show.setChecked(True))
        self.sat_badge.hide()
        sv.addWidget(self.sat_badge, 0, Qt.AlignmentFlag.AlignLeft)
        self.start_panel = QFrame()
        spv = QVBoxLayout(self.start_panel)
        spv.setContentsMargins(16, 24, 16, 16)
        spv.addWidget(with_info(heading(tr("开始")), "打开一张 SEM 图片：标定会自动完成（仪器元数据或信息栏的比例尺），然后自动规划测量。")[0])
        self.start_btn = QPushButton(tr("打开 SEM 图片…"))
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self._choose)
        spv.addWidget(self.start_btn)
        spv.addStretch(1)
        sv.addWidget(self.start_panel, 1)
        self.step_bar = self._build_steps()
        sv.addWidget(self.step_bar)
        sv.addWidget(self.tabs, 1)
        for title, build in ((tr("标定"), self._build_calibration), (tr("信息栏"), self._build_databar), (tr("图像增强"), self._build_processing),
                             (tr("测量"), self._build_measurements), (tr("分割"), self._build_auto), (tr("报告"), self._build_report),
                             (tr("三维"), self._build_3d)):  # fmt: skip
            scroll = _PanelScroll(side)
            panel = QFrame()
            panel.setObjectName("sidebar")
            scroll.setWidget(panel)
            v = QVBoxLayout(panel)
            build(v)
            v.addStretch(1)
            self.tabs.addTab(scroll, title)
        self.tabs.tabBar().hide()  # the step bar above chooses the page
        self.nav_bar = self._build_nav()
        sv.addWidget(self.nav_bar)
        self.tabs.currentChanged.connect(self._step_shown)
        self.overlay_act = QAction(tr("显示标注"), self)
        self.overlay_act.setCheckable(True)
        self.overlay_act.setChecked(True)
        self.overlay_act.setShortcut(QKeySequence("H"))
        self.overlay_act.setToolTip(tr("显示或隐藏图上的全部标注（测量、分割结果、标定线）"))
        self.overlay_act.toggled.connect(self.view.set_overlays_visible)
        self.view.overlay_btn.toggled.connect(self.overlay_act.setChecked)
        self.view_menu.insertAction(self.processing_act, self.overlay_act)  # each kind of annotation: the 图层 panel
        self.addAction(self.overlay_act)
        self._build_layer_dock()
        self.view_menu.addSeparator()
        self.view_menu.addAction(self.live_toolbar_act)  # 实时预览 (the 分割 panel has the same switch)
        self.autoplan_act = self.view_menu.addAction(tr("打开图片时自动规划"))
        self.autoplan_act.setCheckable(True)
        self.autoplan_act.setVisible(False)  # opening always recommends a method now (offline); there is no planning to switch
        self.autoplan_act.setChecked(self.autoplan_on.isChecked())
        self.autoplan_act.toggled.connect(self.autoplan_on.setChecked)
        self.autoplan_on.toggled.connect(self.autoplan_act.setChecked)
        from vexel.ui import info

        self.inline_help_act = self.view_menu.addAction(tr("显示说明文字"))
        self.inline_help_act.setCheckable(True)
        self.inline_help_act.setChecked(info.inline())
        self.inline_help_act.setToolTip(tr("把每个 ⓘ 的说明直接显示在界面里（学习时用）；关掉后只在鼠标移到 ⓘ 上时显示"))
        self.inline_help_act.toggled.connect(lambda on: info.set_inline(on))
        self.advanced_act = self.view_menu.addAction(tr("专家模式（显示全部参数）"))
        self.advanced_act.setCheckable(True)
        self.advanced_act.setChecked(self._advanced())
        self.advanced_act.setToolTip(tr("显示每一步预处理和分割的全部参数，可以逐项修改；关掉时用训练好的模型或按图像自动调整的工作流，再手动修正结果"))
        self.advanced_act.toggled.connect(lambda on: (_set_config("sem_advanced", bool(on)), self._apply_advanced()))
        self.adapt_act = self.view_menu.addAction(tr("按图像自动调整工作流参数"))
        self.adapt_act.setCheckable(True)
        self.adapt_act.setChecked(self._auto_adapt())
        self.adapt_act.setToolTip(tr("选择方法时，按这张图的亮暗、对比度和噪声调整工作流各步的参数（步骤和顺序不变）"))
        self.adapt_act.toggled.connect(lambda on: (_set_config("sem_auto_adapt", bool(on)), self._adapt_cache.clear(), self._show_recipe()))
        self._apply_advanced()
        self._update_tabs()
        for box in self.tabs.findChildren(QComboBox):  # long choices must not widen the panel
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(6)
        self._install_wheel_guards(side)
        self._bind_phase3_shortcuts()
        self._apply_preferences(self._prefs, save=False)
        root.addWidget(side)
        self.setCentralWidget(central)
        self._set_buttons()
        self.say(tr("打开一张 SEM 图片开始"))

    # -- layout ---------------------------------------------------------------------------

    def _build_layer_dock(self) -> None:
        """The 图层 panel on the left: the image and each kind of annotation, with an eye each;
        the segmentation result's drawing style and opacities under it when picked."""
        from vexel.ui.layer_panel import LayerDock, controls_box, slider_row
        from vexel.ui.sem_canvas import LAYERS
        from vexel.ui.shared.histogram_lut import HistogramLutWidget

        dock = self.layer_dock = LayerDock(self, "sem", default_open=False)  # folded: the SEM steps keep the first screen small
        img_ctl, iv = controls_box()
        iv.addWidget(QLabel(tr("直方图与窗宽窗位（仅影响显示）")))
        self.hist_lut = HistogramLutWidget(img_ctl)
        self.hist_lut.lut_changed.connect(self._apply_display_lut)
        iv.addWidget(self.hist_lut)
        iv.addStretch(1)
        self._display_lut: tuple[float, float, float] | None = None
        dock.add("image", tr("图像"), note=tr("尚未打开图片"), controls=img_ctl)
        for key, label in LAYERS:
            controls = None
            if key == "auto":
                controls, v = controls_box()
                v.addWidget(QLabel(tr("显示方式")))
                style = self.layer_style = QComboBox()
                for k, name in (("outline", tr("轮廓")), ("fill", tr("填充")), ("pseudocolor", tr("伪彩（相邻不同色）"))):
                    style.addItem(name, k)
                style.setCurrentIndex(max(0, style.findData(self.view.auto_style)))
                style.currentIndexChanged.connect(lambda _i: self._set_auto_style(self.layer_style.currentData()))
                v.addWidget(style)
                box, self.layer_fill = slider_row(tr("填充不透明度"), 0, 95, int(round(self.view.mask_fill_opacity * 100)),
                                                  lambda x: self.view.set_fill_opacity(x / 100, emit=True))  # fmt: skip
                v.addWidget(box)
                self.view.fill_opacity_changed.connect(self._sync_layer_fill)
                box, self.layer_opacity = slider_row(tr("标注不透明度"), 10, 100, int(round(self.view.overlay_opacity * 100)),
                                                     lambda x: self._set_overlay_opacity(x / 100))  # fmt: skip
                v.addWidget(box)
                v.addStretch(1)
            dock.add(key, tr(label), visible=self.view.layers[key], on_visible=lambda on, k=key: self.view.set_layer(k, on), controls=controls)
            self.view.layer_actions[key].toggled.connect(lambda _on: self._sync_layer_rows())
        self.overlay_act.toggled.connect(lambda _on: self._sync_layer_rows())
        sat = self.view.layer_actions["saturation"]  # 过曝: off until asked for, one state with sat_show
        sat.setChecked(self.sat_show.isChecked())
        sat.toggled.connect(lambda on: self.sat_show.isChecked() != on and self.sat_show.setChecked(on))
        self.sat_show.toggled.connect(lambda on: sat.isChecked() != on and sat.setChecked(on))
        self._sync_layer_rows()
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.view_menu.insertAction(self.processing_act, dock.toggle_action)
        # the 标注 button on the image shows or hides everything (H); its arrow opens the panel, not a copy of it
        pop = QMenu(self.view)
        pop.addAction(dock.toggle_action)
        self.view.overlay_btn.setMenu(pop)
        self.view.overlay_btn.setToolTip(tr("显示或隐藏全部标注（H）；箭头：图层面板，逐层显示、样式与不透明度"))
        from vexel.ui.theme import add_appearance_menu

        add_appearance_menu(self.view_menu, self)

    def _image_layer_note(self) -> None:
        """Under 图像 in the layer list: the file, its size and its scale."""
        if not hasattr(self, "layer_dock") or "image" not in self.layer_dock.rows:
            return
        if self.image is None:
            self.layer_dock.rows["image"].set_note(tr("尚未打开图片"))
            return
        h, w = self.image.shape[:2]
        px = getattr(getattr(self.ms, "scale", None), "pixel_size", None) if self.ms is not None else None
        scale = f" · {px * 1e9:.3g} nm" if px else ""
        self.layer_dock.rows["image"].set_note(f"{Path(self.path).name if self.path else ''}\n{w} × {h}{scale}")

    def _apply_display_lut(self, lo: float, hi: float, gamma: float) -> None:
        """Display-only Window/Level + Gamma LUT stretch on the canvas (never alters analysis pixels)."""
        from vexel.ui.shared.histogram_lut import apply_window_lut

        self._display_lut = (float(lo), float(hi), float(gamma))
        base = self.result.display if self.result is not None else self.image
        if base is None:
            return
        mapped = np.clip(apply_window_lut(base, lo, hi, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
        orig = self.result.original if self.result is not None else self.image
        self.view.set_picture(mapped, orig)

    def _refresh_histogram(self, img: np.ndarray | None, *, saturation: float | None = None) -> None:
        hist = getattr(self, "hist_lut", None)
        if hist is not None and img is not None:
            hist.set_image(img, saturation=saturation, auto=True)
            self._display_lut = None

    def audit_trail(self) -> Any:
        """Per-image tamper-evident hash-chained AuditTrail keyed by file SHA-256."""
        from vexel.engine.audit import AuditTrail
        from vexel.packs.sem import measure_io

        sha = (self.ms.image.get("sha256") if self.ms is not None else None) or (self.cal.sha256 if self.cal is not None else None)
        if not sha:
            return None
        return AuditTrail(measure_io.audit_path(str(sha)))

    def _audit(
        self,
        action: str,
        *,
        reason: str = "",
        before: Any = None,
        after: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> Any:
        trail = self.audit_trail()
        if trail is None:
            return None
        target = Path(self.path).name if self.path else (self.ms.image.get("file", "image") if self.ms is not None else "image")
        try:
            return trail.append(action, target, reason=reason, before=before, after=after, extra=extra)
        except OSError:
            return None

    def verify_audit(self) -> Any:
        """Verify integrity of the current image's hash-chained audit log."""
        from vexel.engine.audit import verify_audit_log

        trail = self.audit_trail()
        if trail is None:
            return None
        return verify_audit_log(trail.path)

    def _sync_layer_rows(self) -> None:
        """The eyes follow the layers however they were changed (H, the button on the image, menus)."""
        for key, on in self.view.layers.items():
            self.layer_dock.set_visible(key, on and self.view.overlays_on)

    def _set_auto_style(self, style: str) -> None:
        """How the result is drawn: one setting, changed in the 图层 panel or with Shift+C, kept."""
        from vexel.ui.preferences import save_prefs

        self.view.set_auto_style(style)
        box = getattr(self, "layer_style", None)
        if box is not None and box.currentData() != style:
            box.blockSignals(True)
            box.setCurrentIndex(max(0, box.findData(style)))
            box.blockSignals(False)
        self._prefs["overlay_style"] = style
        save_prefs(self._prefs)

    def _set_overlay_opacity(self, alpha: float) -> None:
        from vexel.ui.preferences import save_prefs

        alpha = round(max(0.1, min(1.0, float(alpha))), 2)
        self.view.set_overlay_opacity(alpha)
        s = getattr(self, "layer_opacity", None)
        if s is not None and s.value() != int(round(alpha * 100)):
            s.blockSignals(True)
            s.setValue(int(round(alpha * 100)))
            s.blockSignals(False)
            s.show_value(s.value())
        self._prefs["overlay_opacity"] = alpha
        save_prefs(self._prefs)

    def _sync_layer_fill(self, opacity: float) -> None:
        s = self.layer_fill
        s.blockSignals(True)
        s.setValue(int(round(opacity * 100)))
        s.blockSignals(False)
        s.show_value(s.value())

    def _build_toolbar(self) -> None:
        """A short toolbar - open, the four everyday tools, the others under "更多工具", undo,
        export - and menus for everything used now and then (0.8: simple first screen)."""
        from qtpy.QtWidgets import QToolButton

        from qtpy.QtCore import QSize

        from vexel.ui.icons import icon

        bar = QToolBar(tr("测量工具"))
        bar.setMovable(False)
        bar.setIconSize(QSize(18, 18))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(bar)
        self.open_act = bar.addAction(icon("open"), tr("打开…"), self._choose)
        self.open_act.setShortcut(QKeySequence.StandardKey.Open)
        bar.addSeparator()
        self.tool_actions: dict[str, QAction] = {}
        group = QActionGroup(self)
        for tool, label, key in TOOLS:
            act = QAction(icon(tool), label, self)
            act.setCheckable(True)
            act.setShortcut(QKeySequence(key))
            act.setToolTip(tr(f"{label}（{key}）：{TOOL_HINTS[tool]}"))
            act.triggered.connect(lambda _c=False, t=tool: self.set_tool(t))
            group.addAction(act)
            self.tool_actions[tool] = act
            if tool in CORE_TOOLS:
                bar.addAction(act)
        self.more_menu = QMenu(tr("更多工具"), self)
        for tool, _label, _key in TOOLS:
            if tool not in CORE_TOOLS:
                self.more_menu.addAction(self.tool_actions[tool])
                self.addAction(self.tool_actions[tool])  # shortcuts work while the menu is closed
        self.more_btn = QToolButton()
        self.more_btn.setText(tr("更多工具"))
        self.more_btn.setIcon(icon("more"))
        self.more_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.more_btn.setMenu(self.more_menu)
        self.more_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more_btn.setToolTip(tr("面积、折线、自由画、魔棒、角度、圆、椭圆、线剖面"))
        bar.addWidget(self.more_btn)
        group.triggered.connect(self._tool_chosen)
        self.tool_actions["pan"].setChecked(True)
        bar.addSeparator()
        self.undo_act = bar.addAction(icon("undo"), tr("撤销"), self.undo)
        self.undo_act.setShortcut(QKeySequence.StandardKey.Undo)
        self.clear_all_act = QAction(icon("clear"), tr("清空结果"), self)  # 编辑 menu: a destructive action does not sit next to 撤销
        self.clear_all_act.triggered.connect(self.clear_all_results)
        self.clear_all_act.setToolTip(tr("一键清除本图全部测量、分割结果与标注叠加层（可撤销）（Ctrl+Shift+Delete）"))
        self.live_toolbar_act = QAction(icon("live"), tr("实时预览"), self)  # 视图 menu; the 分割 panel has the switch
        self.live_toolbar_act.setCheckable(True)
        self.live_toolbar_act.setChecked(bool(_config().get("sem_live_preview", True)))
        self.live_toolbar_act.setToolTip(tr("修改参数时实时更新图片预览结果"))
        self.export_act = QAction(tr("导出…"), self)  # File menu; the report step has the usual exports
        self.export_act.triggered.connect(self._export)
        self.redo_act = QAction(tr("重做"), self)
        self.redo_act.triggered.connect(self.redo)
        self.redo_act.setShortcut(QKeySequence.StandardKey.Redo)
        self.fit_act = QAction(tr("适应窗口"), self)
        self.fit_act.triggered.connect(self.view.fit)
        self.fit_act.setShortcut(QKeySequence("Ctrl+0"))
        self.clear_meas_act = QAction(tr("一键删除全部测量"), self)
        self.clear_meas_act.triggered.connect(self.delete_all)
        self.clear_seg_act = QAction(tr("一键清空全部分割"), self)
        self.clear_seg_act.triggered.connect(self.clear_analyses)
        self.merge_sel_act = QAction(tr("合并多选分割个体"), self)
        self.merge_sel_act.triggered.connect(self.merge_selected_objects)
        self.split_act = QAction(icon("split"), tr("左右对比卷帘"), self)
        self.split_act.setIconText(tr("卷帘"))
        self.split_act.setToolTip(tr("左右对比卷帘：黄线左侧显示原图，右侧显示处理后的图；在每个步骤都可以开关，切换步骤时保持"))
        self.split_act.setCheckable(True)
        self.split_act.triggered.connect(self.toggle_compare_split)
        bar.addAction(self.split_act)  # one switch for every step (预处理, 测量, 分割, ...)
        self.style_act = QAction(tr("切换分割显示样式（轮廓/填充/伪彩）"), self)
        self.style_act.triggered.connect(self.cycle_segmentation_style)
        self.wheel_mode_act = QAction(tr("滚轮调阈值模式"), self)
        self.wheel_mode_act.setCheckable(True)
        self.wheel_mode_act.triggered.connect(self.toggle_wheel_threshold_mode)
        self.prefs_act = QAction(tr("偏好设置与快捷键…"), self)
        self.prefs_act.triggered.connect(self.open_preferences)
        self.shortcuts_act = QAction(tr("快捷键速查…"), self)
        self.shortcuts_act.triggered.connect(self.open_shortcuts)
        self.load_act = QAction(tr("载入测量记录…"), self)
        self.load_act.triggered.connect(self._load_record_file)
        self.bug_act = QAction(tr("诊断包…"), self)
        self.bug_act.triggered.connect(self._bugreport)
        self.bug_act.setToolTip(tr("报告问题用：版本、系统、这张图的标定与测量记录；不含图像，也不含信息栏上的文字"))
        from vexel.i18n import language

        other = "en" if language() == "zh" else "zh"
        self.lang_act = QAction("English" if other == "en" else "中文", self)
        self.lang_act.triggered.connect(lambda: self.switch_language(other))
        self.lang_act.setToolTip("Show the SEM window in English (when it is next opened)" if other == "en" else "下次打开 SEM 窗口时使用中文界面")
        self.processing_act = QAction(tr("图像增强"), self)
        self.processing_act.setCheckable(True)
        self.processing_act.setVisible(False)  # the 图像增强 link under ② 预处理 opens the page; no second way in the menu
        self.processing_act.setToolTip(tr("校平、去条纹、背景、去噪、对比度、饱和区与多帧平均"))
        self.processing_act.toggled.connect(lambda _on: self._update_tabs(show_processing=_on))
        menus = self.menuBar()
        m = menus.addMenu(tr("文件"))
        m.addAction(self.open_act)
        m.addAction(self.load_act)
        m.addAction(self.export_act)
        m.addSeparator()
        self.training_act = m.addAction(tr("导出训练包（修正过的颗粒）…"))
        self.training_act.triggered.connect(self._export_training_dialog)
        self.outlines_in_act = m.addAction(tr("导入颗粒轮廓（标注图）…"))
        self.outlines_in_act.setToolTip(tr("从一张标注图（0 为背景，每个颗粒一个编号）开始核对颗粒，例如机器草稿；修正照常记录"))
        self.outlines_in_act.triggered.connect(lambda: self.import_outlines())
        self.outlines_out_act = m.addAction(tr("保存颗粒轮廓为标准答案…"))
        self.outlines_out_act.setToolTip(tr("把核对好的颗粒存成标注图（labels/ 下同名 PNG），用于 vexel sem benchmark 给方法打分"))
        self.outlines_out_act.triggered.connect(lambda: self.save_outlines())
        self.models_act = m.addAction(tr("模型（导入、删除）…"))
        self.models_act.triggered.connect(self.open_models)
        m = menus.addMenu(tr("编辑"))
        m.addAction(self.undo_act)
        m.addAction(self.redo_act)
        m.addSeparator()
        m.addAction(self.clear_meas_act)
        m.addAction(self.clear_seg_act)
        m.addAction(self.clear_all_act)
        m.addSeparator()
        m.addAction(self.merge_sel_act)
        m.addSeparator()
        m.addAction(self.prefs_act)
        m = menus.addMenu(tr("视图"))
        self.view_menu = m
        m.addAction(self.fit_act)
        m.addAction(self.split_act)
        m.addAction(self.style_act)
        m.addAction(self.wheel_mode_act)
        m.addSeparator()
        m.addAction(self.processing_act)
        m = menus.addMenu(tr("帮助"))
        m.addAction(self.shortcuts_act)
        self.ai_act = m.addAction(tr("AI 规划服务…"))
        self.ai_act.triggered.connect(self.open_ai_service)
        m.addAction(self.bug_act)
        m.addAction(self.lang_act)
        for act in (
            self.redo_act,
            self.fit_act,
            self.clear_meas_act,
            self.clear_seg_act,
            self.clear_all_act,
            self.merge_sel_act,
            self.split_act,
            self.style_act,
            self.wheel_mode_act,
            self.prefs_act,
            self.shortcuts_act,
        ):
            self.addAction(act)

    def open_models(self) -> None:
        from vexel.ui.models_dialog import ModelsDialog

        dlg = ModelsDialog(self)
        dlg.changed.connect(self._models_changed)
        dlg.exec()

    def _models_changed(self) -> None:
        """Offer the newly imported (or no longer removed) models in the settings, keeping the rest."""
        self._sam = None  # Segment Anything may have been imported or removed
        self._pmodel = False
        if hasattr(self, "model_run_btn"):
            self._set_buttons()
        if not getattr(self, "_auto_widgets", None):
            return
        params = self._recipe_params()
        prep = self._prep_steps()
        self._show_recipe()
        self._load_params(params, prep=prep)

    def open_ai_service(self) -> None:
        from vexel.ui.ai_service import AiServiceDialog

        self.ai_dialog = AiServiceDialog(self)
        self.ai_dialog.show()

    def _tool_chosen(self, act: QAction) -> None:
        """The "更多工具" button names the tool in use when it is one of its tools."""
        tool = next((t for t, a in self.tool_actions.items() if a is act), None)
        more = tool is not None and tool not in CORE_TOOLS
        self.more_btn.setText(act.text() if more else tr("更多工具"))
        self.more_btn.setProperty("active", more)  # pressed look while one of its tools is in use
        self.more_btn.style().unpolish(self.more_btn)
        self.more_btn.style().polish(self.more_btn)
        self.more_btn.setDown(False)

    def _build_calibration(self, v: QVBoxLayout) -> None:
        self.file_label = muted("")
        v.addWidget(self.file_label)
        v.addWidget(with_info(heading(tr("标定")), "标定把像素换成实际长度。Vexel 先读仪器写在文件里的像素尺寸，没有时识别信息栏里的比例尺并读出它的长度。"
                                                   "自动读出的标定要人工核对一次：核对后点“确认标定”；不对时按比例尺重新标定，或直接输入像素尺寸。")[0])  # fmt: skip
        self.pixel = QLabel("–")
        self.pixel.setObjectName("cardValue")
        v.addWidget(self.pixel)
        self.state = QLabel("")
        self.state.setWordWrap(True)
        v.addWidget(self.state)
        self.detail = muted("")  # one line: whether the cross-checks agree; the full checks behind its ⓘ
        detail_row, self.detail_info = with_info(self.detail, "")
        v.addWidget(detail_row)
        self.notes = QLabel("")
        self.notes.setObjectName("notes")
        self.notes.setWordWrap(True)
        self.notes.hide()
        v.addWidget(self.notes)
        # the scale bar: its ends are dragged on the image, its length typed here
        self.bar_box = QWidget()
        bl = QVBoxLayout(self.bar_box)
        bl.setContentsMargins(0, 4, 0, 4)
        brow = QHBoxLayout()
        self.bar_px_label = QLabel("")
        self.bar_len = QLineEdit()
        self.bar_len.setPlaceholderText(tr("例如 15 µm"))
        self.bar_len.setToolTip(tr("比例尺代表的长度，带单位：nm、µm（或 um）、mm"))
        self.bar_len.returnPressed.connect(lambda: self.apply_bar())
        self.bar_len.textEdited.connect(lambda _t: self._set_buttons())
        self.bar_apply_btn = QPushButton(tr("按比例尺标定"))
        self.bar_apply_btn.clicked.connect(lambda: self.apply_bar())
        brow.addWidget(self.bar_px_label)
        brow.addWidget(self.bar_len, 1)
        brow.addWidget(self.bar_apply_btn)
        bar_info = InfoButton()
        brow.addWidget(bar_info)
        bl.addLayout(brow)
        bar_info.inline_label = muted("")
        bl.addWidget(bar_info.inline_label)
        bar_info.set_text("比例尺从一端端线的中心量到另一端端线的中心。位置不对时，拖动图上的橙色标记对准端线中心，再核对长度")
        v.addWidget(self.bar_box)
        self.view.bar_moved.connect(lambda *_e: self._show_bar_length())
        self.confirm_btn = QPushButton(tr("确认标定"))
        self.confirm_btn.setObjectName("primary")
        self.confirm_btn.clicked.connect(self._confirm)
        v.addWidget(self.confirm_btn)
        row = QHBoxLayout()
        self.pick_btn = QPushButton(tr("点比例尺两端…"))
        self.pick_btn.setToolTip(tr("在图上依次点击比例尺的两端，再输入它代表的长度"))
        self.pick_btn.clicked.connect(lambda: self.set_tool("calibrate"))
        self.size_btn = QPushButton(tr("输入像素尺寸…"))
        self.size_btn.clicked.connect(self._enter_size)
        row.addWidget(self.pick_btn)
        row.addWidget(self.size_btn)
        v.addLayout(row)
        self.cal_change_btn = QPushButton(tr("更改标定…"))
        self.cal_change_btn.setFlat(True)
        self.cal_change_btn.setObjectName("disclosure")
        self.cal_change_btn.clicked.connect(lambda: (setattr(self, "_cal_edit", not self._cal_edit), self._set_buttons()))
        v.addWidget(self.cal_change_btn)
        self._cal_edit = False
        self.tilt_on = QCheckBox(tr("样品台倾斜校正"))
        self.tilt_on.setToolTip(tr("样品台倾斜时，垂直方向的距离被缩短；勾选后按 1/cos(倾角) 校正（倾转轴为图像水平方向）"))
        self.tilt = QDoubleSpinBox()
        self.tilt.setRange(0, 89)
        self.tilt.setDecimals(1)
        self.tilt.setSuffix("°")
        self.tilt.setEnabled(False)
        self.tilt_on.toggled.connect(lambda on: (self.tilt.setEnabled(on), self._apply_scale()))
        self.tilt.valueChanged.connect(lambda _v: self._apply_scale())
        trow = QHBoxLayout()
        trow.addWidget(self.tilt_on)
        trow.addWidget(self.tilt)
        trow.addStretch(1)
        self.tilt_row = QWidget()
        self.tilt_row.setLayout(trow)
        v.addWidget(self.tilt_row)
        self.meta = muted(tr("仪器信息"))  # the instrument's metadata behind the ⓘ
        meta_row, self.meta_info = with_info(self.meta, "")
        v.addWidget(meta_row)

    def _build_steps(self) -> QWidget:
        """Five-step non-blocking workflow bar (导入 → 预处理 → 测量 → 分割 → 报告) with
        contextual Preprocess sub-tabs (标定 / 信息栏 / 图像增强) and optional 3D button."""
        self.workflow_bar = WorkflowBar(self)
        self.workflow_bar.step_clicked.connect(lambda s: self.jump_workflow(WorkflowStep(s)))
        self.workflow_bar.substep_clicked.connect(self._open_prep_subtab)

        # Compatibility map so legacy tests/scripts addressing step_buttons[TAB_*] keep working
        self.step_buttons: dict[int, QPushButton] = {
            TAB_CALIBRATION: self.workflow_bar.buttons[WorkflowStep.PREPROCESS],
            TAB_DATABAR: self.workflow_bar.buttons[WorkflowStep.PREPROCESS],
            TAB_PROCESSING: self.workflow_bar.buttons[WorkflowStep.PREPROCESS],
            TAB_MEASURE: self.workflow_bar.buttons[WorkflowStep.MEASURE],
            TAB_AUTO: self.workflow_bar.buttons[WorkflowStep.SEGMENT],
            TAB_REPORT: self.workflow_bar.buttons[WorkflowStep.REPORT],
        }
        b3d = QPushButton(tr("三维"))
        b3d.setObjectName("substep")
        b3d.setCheckable(True)
        b3d.setProperty("done", False)
        b3d.clicked.connect(self._toggle_3d)
        b3d.hide()
        self.workflow_bar.layout().addWidget(b3d)
        self.step_buttons[TAB_3D] = b3d
        return self.workflow_bar

    def _open_prep_subtab(self, tab: int) -> None:
        if tab == TAB_PROCESSING and not self.tabs.isTabVisible(TAB_PROCESSING):
            self.processing_act.setChecked(True)
        self.workflow.clear_skipped(WorkflowStep.PREPROCESS)
        self.tabs.setCurrentIndex(tab)

    def jump_workflow(self, step: WorkflowStep) -> None:
        """Jump directly to any of the 5 workflow steps without blocking."""
        if step == WorkflowStep.IMPORT:
            self._choose()
            return
        if self.path is None:
            return
        self.workflow.clear_skipped(step)
        if step == WorkflowStep.PREPROCESS:
            cal = self.cal
            if cal is not None and (not cal.ok or cal.needs_confirmation):
                target = TAB_CALIBRATION
            elif cal is not None and not cal.crop_confirmed:
                target = TAB_DATABAR
            else:
                if not self.tabs.isTabVisible(TAB_PROCESSING):
                    self.processing_act.setChecked(True)
                target = TAB_PROCESSING
            self.tabs.setCurrentIndex(target)
        elif step == WorkflowStep.MEASURE:
            self.tabs.setCurrentIndex(TAB_MEASURE)
        elif step == WorkflowStep.SEGMENT:
            self.tabs.setCurrentIndex(TAB_AUTO)
        elif step == WorkflowStep.REPORT:
            self.tabs.setCurrentIndex(TAB_REPORT)
        self._update_steps()

    def skip_step(self) -> WorkflowStep | None:
        """Skip the current workflow step without forcing confirmation and advance to the next."""
        if self.path is None:
            return None
        cur = tab_to_workflow(self.tabs.currentIndex())
        if cur not in SKIPPABLE_STEPS:
            return None
        self.workflow.mark_skipped(cur)
        nxt = WorkflowState.next_step(cur)
        if nxt is not None:
            self.jump_workflow(nxt)
            self.view.toast.show_message(
                tr(f"已跳过“{self._workflow_name(cur)}”，随时可点击顶栏返回"),
                duration_ms=2600,
            )
            return nxt
        self._update_steps()
        self.view.toast.show_message(tr("已跳过报告导出，测量与分割记录已自动保存"), duration_ms=2600)
        return None

    @staticmethod
    def _workflow_name(step: WorkflowStep) -> str:
        names = {
            WorkflowStep.IMPORT: "导入",
            WorkflowStep.PREPROCESS: "预处理",
            WorkflowStep.MEASURE: "测量",
            WorkflowStep.SEGMENT: "分割",
            WorkflowStep.REPORT: "报告",
        }
        return tr(names[step])

    def _build_nav(self) -> QWidget:
        """上一步 / 跳过此步 / 下一步 under the panel."""
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(6)
        self.prev_btn = QPushButton(tr("‹ 上一步"))
        self.prev_btn.clicked.connect(lambda: self._step_clicked(-1))
        self.skip_btn = QPushButton(tr("跳过此步 ↷"))
        self.skip_btn.setToolTip(tr("跳过当前步骤直接进入下一步，不强制确认（Alt+S）"))
        self.skip_btn.clicked.connect(lambda: self.skip_step())
        self.next_btn = QPushButton(tr("下一步 ›"))
        self.next_btn.setObjectName("primary")
        self.next_btn.clicked.connect(lambda: self._step_clicked(1))
        lay.addWidget(self.prev_btn)
        lay.addStretch(1)
        lay.addWidget(self.skip_btn)
        lay.addWidget(self.next_btn)
        return bar

    def _step_order(self) -> list[int]:
        """The pages in workflow order: image processing (when shown) before measuring, 3D after segmentation."""
        order = [TAB_CALIBRATION, TAB_DATABAR, TAB_PROCESSING, TAB_MEASURE, TAB_AUTO, TAB_3D, TAB_REPORT]
        return [t for t in order if self.tabs.isTabVisible(t)]

    def _pending_here(self) -> str | None:
        """What 下一步 does first on the page shown: "calibration" or "databar" (confirm),
        "choose" (segmentation page, no method picked) or "segment" (picked, not yet run)."""
        cal, tab = self.cal, self.tabs.currentIndex()
        if tab == TAB_AUTO and self.ms is not None and not self.workflow.is_skipped(WorkflowStep.SEGMENT):
            if not self._method_chosen:
                return None if self.ms.analyses else "choose"
            return None if self._results_of(self.recipe.currentData()) else "segment"
        if cal is None:
            return None
        if tab == TAB_CALIBRATION and (cal.needs_confirmation or self._bar_edited()):
            return "calibration"
        if tab == TAB_DATABAR and not cal.crop_confirmed:
            return "databar"
        return None

    _last_step_at = 0.0

    def _step_clicked(self, delta: int) -> None:
        """上一步 / 下一步 clicked: a second click within the double-click interval is ignored
        (Qt turns a double-click into two clicks, which used to move two pages: 测量 → 报告)."""
        import time

        from qtpy.QtWidgets import QApplication

        now = time.monotonic()
        if (now - self._last_step_at) * 1000 < QApplication.doubleClickInterval():
            return
        self._last_step_at = now
        self.go_step(delta)

    def go_step(self, delta: int) -> None:
        """The previous (-1) or next (+1) step, one page at a time.

        Going on first finishes the page: confirms the calibration or data bar; on the
        segmentation page runs the chosen method and stays so its result can be checked (with
        no method chosen it stays and says so - 跳过此步 leaves without segmenting)."""
        order = self._step_order()
        tab = self.tabs.currentIndex()
        if tab not in order:
            return
        if delta > 0:
            pending = self._pending_here()
            if pending == "choose":
                self.say(tr("先选择一种分割方法；不需要分割时点“跳过此步”"))
                return
            if pending == "segment":
                if "auto" in self.task_bar.running():
                    self.say(tr("分割还在进行，完成后再点下一步"))
                    return
                self.run_analysis()
                self._update_nav()
                return  # stay on the page: the result is checked before going on
            if pending == "calibration":
                self._confirm()
            elif pending == "databar":
                self.confirm_databar()
            if pending and self._pending_here() == pending:
                return  # not confirmed (e.g. no length typed): stay
        i = order.index(tab) + delta
        if 0 <= i < len(order):
            self.tabs.setCurrentIndex(order[i])

    def _update_nav(self) -> None:
        order = self._step_order()
        tab = self.tabs.currentIndex()
        i = order.index(tab) if tab in order else -1
        self.nav_bar.setVisible(self.path is not None)
        self.prev_btn.setEnabled(i > 0)
        self.next_btn.setEnabled(0 <= i < len(order) - 1)
        pending = self._pending_here()
        self.next_btn.setText(tr("运行分割 ›") if pending == "segment" else tr("确认，下一步 ›") if pending in ("calibration", "databar") else tr("下一步 ›"))
        cur = tab_to_workflow(tab)
        self.skip_btn.setVisible(self.path is not None and cur in SKIPPABLE_STEPS)
        self.skip_btn.setText(tr("跳过报告 ↷") if cur == WorkflowStep.REPORT else tr("跳过此步 ↷"))

    def _step_shown(self, tab: int) -> None:
        if hasattr(self, "image_stack"):  # the 3D picture belongs to the 三维 page
            self._sync_image_stack()
        b = self.step_buttons.get(tab)
        if b is not None and not b.isChecked():
            b.setChecked(True)
        if self.view.tool == "crop" and tab != TAB_DATABAR:
            self.set_tool("pan")
        self._sync_crop_view()
        self._set_buttons()
        self._update_prep_summary()
        if tab == TAB_AUTO:
            if self._prefs.get("wheel_mode") == "threshold":
                self.view.set_wheel_threshold_mode(True)
            self._want_preview()
        else:
            if self._prefs.get("wheel_mode") == "threshold":
                self.view.set_wheel_threshold_mode(False)
            self.clear_live_preview()

    def _update_steps(self) -> None:
        """Refresh the 5-step workflow bar (done / auto-ready / skipped) and Preprocess sub-bar."""
        cal, ms = self.cal, self.ms
        cal_done = bool(cal is not None and cal.ok and not cal.needs_confirmation)
        bar_done = bool(cal is not None and cal.crop_confirmed)
        proc_done = bool(ms is not None and bool(ms.processing.active()))
        meas_done = bool(ms is not None and ms.items)
        seg_done = bool(ms is not None and ms.analyses)

        self.workflow.done[WorkflowStep.IMPORT] = self.path is not None
        self.workflow.done[WorkflowStep.PREPROCESS] = cal_done and bar_done
        self.workflow.auto_ready[WorkflowStep.PREPROCESS] = bool(cal is not None and (cal.ok or cal.crop_rows is not None or proc_done))
        self.workflow.done[WorkflowStep.MEASURE] = meas_done
        self.workflow.done[WorkflowStep.SEGMENT] = seg_done
        self.workflow.done[WorkflowStep.REPORT] = self._reported
        if meas_done:
            self.workflow.clear_skipped(WorkflowStep.MEASURE)
        if seg_done:
            self.workflow.clear_skipped(WorkflowStep.SEGMENT)
        if self._reported:
            self.workflow.clear_skipped(WorkflowStep.REPORT)

        sub_done = {TAB_CALIBRATION: cal_done, TAB_DATABAR: bar_done, TAB_PROCESSING: proc_done}
        self.workflow_bar.sync(self.workflow, self.tabs.currentIndex(), sub_done, has_image=self.path is not None)
        self.step_buttons[TAB_3D].setVisible(self.tabs.isTabVisible(TAB_3D))
        self.step_bar.setVisible(self.path is not None)
        if hasattr(self, "nav_bar"):
            self._update_nav()
        self._update_prep_summary()

    _reported = False

    def _build_databar(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("信息栏")), "仪器在图片底部加的信息栏（比例尺、放大倍数等）不参与测量。Vexel 自动找出它的上边缘；请核对图上的分界线，"
                                                     "确认后测量、分割和报告只用分界线以上的部分，图上也不再显示信息栏。")[0])  # fmt: skip
        self.bar_state = QLabel("")
        self.bar_state.setWordWrap(True)
        v.addWidget(self.bar_state)
        self.bar_confirm_btn = QPushButton(tr("确认分界线"))
        self.bar_confirm_btn.setObjectName("primary")
        self.bar_confirm_btn.clicked.connect(self.confirm_databar)
        v.addWidget(self.bar_confirm_btn)
        row = QHBoxLayout()
        self.bar_adjust_btn = QPushButton(tr("调整分界线"))
        self.bar_adjust_btn.setObjectName("toggle")
        self.bar_adjust_btn.setCheckable(True)
        self.bar_adjust_btn.setToolTip(tr("在图上信息栏的上边缘点击或拖动"))
        self.bar_adjust_btn.toggled.connect(lambda on: self.set_tool("crop" if on else "pan"))
        self.bar_none_btn = QPushButton(tr("没有信息栏"))
        self.bar_none_btn.setToolTip(tr("整张图都是显微图像"))
        self.bar_none_btn.clicked.connect(lambda: self.set_databar(None))
        self.bar_detect_btn = QPushButton(tr("重新识别"))
        self.bar_detect_btn.clicked.connect(self.detect_databar)
        for b in (self.bar_adjust_btn, self.bar_none_btn, self.bar_detect_btn):
            row.addWidget(b)
        v.addLayout(row)

    def _update_databar_panel(self) -> None:
        cal = self.cal
        if cal is None:
            self.bar_state.setText("")
            return
        h = cal.image_shape[0]
        how = {"metadata": tr("元数据给出"), "detected": tr("自动识别"), "manual": tr("手动"), "none": tr("未找到")}.get(cal.crop_source, cal.crop_source)
        if cal.crop_rows:
            text = tr(f"信息栏从第 {cal.crop_rows} 行开始，高 {h - cal.crop_rows} 像素（{how}）")
        else:
            text = tr("没有信息栏：整张图参与测量") if cal.crop_confirmed else tr("没有找到信息栏：如果图片底部有信息栏，请点“调整分界线”后在它的上边缘点击")
        key = "confirmed" if cal.crop_confirmed else "pending"
        text += " · " + (tr("已确认") if cal.crop_confirmed else tr("待确认"))
        self.bar_state.setText(text)
        self.bar_state.setStyleSheet(f"color: {STATE_COLOURS[key]}; font-weight: 600;")
        self.bar_confirm_btn.setVisible(not cal.crop_confirmed)
        self.bar_confirm_btn.setText(tr("确认分界线") if cal.crop_rows else tr("确认没有信息栏"))
        adjusting = self.bar_adjust_btn.isChecked()
        self.bar_none_btn.setVisible(adjusting and bool(cal.crop_rows))  # the other answers, while adjusting
        self.bar_detect_btn.setVisible(adjusting)

    def _sync_crop_view(self) -> None:
        """A confirmed data bar is hidden from the picture, except while calibrating or checking it."""
        cal = self.cal
        hide = cal is not None and cal.crop_confirmed and bool(cal.crop_rows) and self.tabs.currentIndex() not in (TAB_CALIBRATION, TAB_DATABAR)
        self.view.set_view_crop(cal.crop_rows if hide else None)

    def _store_databar(self, rows: int | None, source: str, confirmed: bool) -> None:
        from vexel.packs.sem.calibrate import save

        cal = self.cal
        if cal is None:
            return
        cal.crop_rows, cal.crop_source, cal.crop_confirmed = rows, source, confirmed
        save(cal)
        if self.ms is not None and self.ms.image.get("crop_rows") != rows:
            self.ms.image["crop_rows"] = rows
            self._auto_key = None
        self._show(cal)
        self._set_buttons()

    def confirm_databar(self) -> None:
        if self.cal is not None:
            self._store_databar(self.cal.crop_rows, self.cal.crop_source, True)
            self.say(tr("信息栏已确认"))

    def set_databar(self, rows: int | None) -> bool:
        """The data bar starts at row ``rows`` (None: there is none); a person's choice, so confirmed."""
        if self.cal is None or self.image is None:
            return False
        h = self.image.shape[0]
        if rows is not None:
            rows = int(round(rows))
            if not h // 2 <= rows <= h - 4:
                self.say(tr("信息栏的上边缘应在图片下半部分"))
                return False
        if self.bar_adjust_btn.isChecked():
            self.bar_adjust_btn.setChecked(False)
        self._store_databar(rows, "manual" if rows else "none", True)
        self.say(tr(f"信息栏从第 {rows} 行开始") if rows else tr("没有信息栏"))
        return True

    def detect_databar(self) -> None:
        from vexel.packs.sem.databar import find_databar

        if self.cal is None or self.image is None:
            return
        bar = find_databar(self.image)
        self._store_databar(bar.top if bar else None, "detected" if bar else "none", False)
        self.say(tr(f"找到信息栏：从第 {bar.top} 行开始，请核对") if bar else tr("没有找到信息栏"))

    def _build_report(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("报告")), "报告包括标定、图像处理、标注图、手动测量和分割结果及其分布：一个 HTML 文件，任何浏览器都能打开，"
                                                   "也可以从浏览器打印成 PDF。完整的表格在 Excel 里。")[0])  # fmt: skip
        self.report_info = QLabel("")
        self.report_info.setWordWrap(True)
        v.addWidget(self.report_info)
        self.report_preview_btn = QPushButton(tr("预览报告"))
        self.report_preview_btn.setObjectName("primary")
        self.report_preview_btn.clicked.connect(lambda: self.preview_report())
        v.addWidget(self.report_preview_btn)
        row = QHBoxLayout()
        self.report_html_btn = QPushButton(tr("导出报告…"))
        self.report_html_btn.clicked.connect(lambda: self._export_as(".html"))
        self.report_xlsx_btn = QPushButton(tr("导出表格…"))
        self.report_xlsx_btn.clicked.connect(lambda: self._export_as(".xlsx"))
        self.report_png_btn = QPushButton(tr("导出标注图…"))
        self.report_png_btn.clicked.connect(lambda: self._export_as(".png"))
        for b in (self.report_html_btn, self.report_xlsx_btn, self.report_png_btn):
            row.addWidget(b)
        v.addLayout(row)

    def _update_report_panel(self) -> None:
        ms, cal = self.ms, self.cal
        if ms is None:
            self.report_info.setText("")
            return
        lines = []
        if cal is None or not cal.ok:
            lines.append(tr("⚠ 未标定（已跳过标定）：长度以像素为单位"))
        elif cal.needs_confirmation:
            lines.append(tr("⚠ 标定待确认"))
        if cal is not None and not cal.crop_confirmed:
            lines.append(tr("⚠ 信息栏待确认"))
        included = []
        if ms.processing.active():
            included.append(tr(f"预处理 {len(ms.processing.active())} 步"))
        if ms.items:
            included.append(tr(f"手动测量 {len(ms.items)} 项"))
        elif self.workflow.is_skipped(WorkflowStep.MEASURE):
            lines.append(tr("↷ 已跳过手动测量（报告自动省略该章节）"))
        if ms.analyses:
            included.append(tr(f"分割结果 {len(ms.analyses)} 项"))
        elif self.workflow.is_skipped(WorkflowStep.SEGMENT):
            lines.append(tr("↷ 已跳过分割（报告自动省略该章节）"))
        lines.append(tr("报告包含：") + (" · ".join(included) if included else tr("暂无测量或分割结果（可跳过报告）")))
        self.report_info.setText("\n".join(lines))
        has = bool(ms.items or ms.analyses)
        for b in (self.report_preview_btn, self.report_html_btn, self.report_xlsx_btn, self.report_png_btn):
            b.setEnabled(has)

    def preview_report(self, open_it: bool = True) -> Path | None:
        """Write the report to a temporary file and open it in the browser."""
        import tempfile

        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices

        if self.ms is None or self.path is None:
            return None
        folder = Path(tempfile.gettempdir()) / "vexel-report"
        folder.mkdir(exist_ok=True)
        out = self.export(folder / (self.path.with_suffix("").name + "_report.html"))[0]
        if open_it:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
        return out

    def _export_as(self, suffix: str) -> None:
        if self.ms is None or self.path is None:
            return
        names = {".html": (tr("导出报告"), "_report", tr("报告 HTML (*.html)")), ".xlsx": (tr("导出表格"), "_measurements", "Excel (*.xlsx)"),
                 ".png": (tr("导出标注图"), "_annotated", tr("标注图 PNG (*.png)"))}  # fmt: skip
        title, tail, filt = names[suffix]
        path, _ = QFileDialog.getSaveFileName(self, title, str(self.path.parent / (self.path.with_suffix("").name + tail + suffix)), filt)
        if path:
            self.export(path)
            self._reported = True
            self._update_steps()

    def _build_measurements(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("测量")), "用上方工具栏在图上手动测量：长度、面积、角度、圆、计数、线剖面……结果列在下面的表里，点一行在图上高亮它。点选轮廓（S）点一下就勾出一个颗粒的轮廓；面积类测量自动给出面积、周长和圆形度。")[0])  # fmt: skip
        # area and perimeter: two ways, side by side
        area_title = QLabel(tr("<b>面积与周长</b>"))
        area_title.hide()  # 点选轮廓 (S) and 画笔 (B) are on the toolbar; these two stay for scripts
        v.addWidget(area_title)
        arow = QHBoxLayout()
        self.area_sam_btn = QPushButton(tr("SAM 自动"))
        self.area_brush_btn = QPushButton(tr("手动画笔"))
        for b, tool in ((self.area_sam_btn, "outline"), (self.area_brush_btn, "brush")):
            b.setObjectName("toggle")
            b.setCheckable(True)
            b.setToolTip(TOOL_HINTS[tool])
            b.clicked.connect(lambda on, t=tool: self.set_tool(t if on else "pan"))
            b.hide()
            arow.addWidget(b)
        v.addLayout(arow)
        self.area_info = muted("")
        self.area_info.setWordWrap(True)
        v.addWidget(self.area_info)
        form = QFormLayout()
        self.category = QComboBox()
        self.category.setEditable(True)
        self.category.addItems(["", tr("颗粒"), tr("缺陷"), tr("孔")])
        self.category.setToolTip(tr("计数工具：这一组标记属于哪一类"))
        form.addRow(tr("计数类别"), self.category)
        self.profile_width = QSpinBox()
        self.profile_width.setRange(1, 101)
        self.profile_width.setValue(5)
        self.profile_width.setSuffix(tr(" 像素"))
        self.profile_width.setToolTip(tr("线剖面在垂直方向上平均的宽度：越宽越抗噪，但会把倾斜的边缘抹宽"))
        form.addRow(tr("剖面宽度"), self.profile_width)
        self.edge_method = QComboBox()
        for key, label in EDGE_METHODS:
            self.edge_method.addItem(label, key)
        self.edge_method.setToolTip(tr("边缘的定义不同，测得的线宽也不同；结果中总会写明所用定义"))
        form.addRow(tr("边缘定义"), self.edge_method)
        self.edge_level = QSpinBox()
        self.edge_level.setRange(5, 95)
        self.edge_level.setValue(50)
        self.edge_level.setSuffix(" %")
        form.addRow(tr("阈值"), self.edge_level)
        for w in (self.edge_method, self.edge_level, self.profile_width):
            (w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged).connect(lambda _x: self._profile_settings_changed())
        v.addLayout(form)
        self.meas_form = form
        self.tool_hint = muted("")  # the heading's ⓘ explains the tools; this only names a chosen tool's use
        self.tool_hint.hide()
        v.addWidget(self.tool_hint)
        self._update_tool_settings("pan")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", tr("工具"), tr("结果"), tr("名称"), ""])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        hh.resizeSection(3, 80)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        hh.resizeSection(4, 28)
        self.table.setMinimumHeight(220)
        self.table.itemSelectionChanged.connect(self._table_selected)
        self.table.itemChanged.connect(self._name_edited)
        v.addWidget(self.table, 1)
        _hide_when_empty(self.table)
        brow = QHBoxLayout()
        self.delete_btn = QPushButton(tr("删除所选"))
        self.delete_btn.clicked.connect(self.delete_selected)
        self.delete_btn.setShortcut(QKeySequence.StandardKey.Delete)
        brow.addWidget(self.delete_btn)
        self.delete_all_btn = QPushButton(tr("全部删除"))
        self.delete_all_btn.setToolTip(tr("删除这张图的全部手动测量（可撤销）"))
        self.delete_all_btn.clicked.connect(self.delete_all)
        brow.addWidget(self.delete_all_btn)
        brow.addStretch(1)
        v.addLayout(brow)
        self.item_detail = QLabel("")  # the selected measurement's common values (area, perimeter, circularity...)
        self.item_detail.setObjectName("card")
        self.item_detail.setWordWrap(True)
        self.item_detail.setContentsMargins(10, 8, 10, 8)
        self.item_detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.item_detail.hide()
        v.addWidget(self.item_detail)
        self.summary = muted("")
        v.addWidget(self.summary)
        self.profile_plot = ProfilePlot()
        self.profile_plot.hide()
        v.addWidget(self.profile_plot)
        self.profile_info = muted("")
        v.addWidget(self.profile_info)

    def _build_processing(self, v: QVBoxLayout) -> None:
        from vexel.packs.sem.process import OPS

        v.addWidget(with_info(heading(tr("预处理 · 图像增强")), "标定、裁切信息栏，以及对整张图的去条纹、平滑降噪、均一化都在这一步；不需要时可直接跳过。\n"
                                                           "校正（去条纹、均一化、降噪）作用于整张图，手动测量和所有分割都用校正后的图；多尺度融合、反卷积只用于分割（改变灰度值，手动测量不用）。"
                                                           "分割总是在这里处理后的图上进行，再加上所选方法自己的预处理。\n"
                                                           "荷电最有效的办法在采集端（降低电压、缩短驻留时间、交错扫描、镀膜）；软件处理只是补救。")[0])  # fmt: skip
        self.quick_prep = QuickPrepStrip(self)
        self.quick_prep.toggled_op.connect(self._toggle_quick_prep)
        self.quick_prep.compare_toggled.connect(self.toggle_compare_split)
        v.addWidget(self.quick_prep)
        # the full step list and each step's settings: advanced mode only (视图 → 专家模式)
        self.proc_expert = QWidget()
        outer_v, v = v, QVBoxLayout(self.proc_expert)
        v.setContentsMargins(0, 0, 0, 0)
        outer_v.addWidget(self.proc_expert)
        row = QHBoxLayout()
        self.op_choice = QComboBox()
        for name, op in OPS.items():
            self.op_choice.addItem(tr(op.label) + (tr("（仅显示）") if op.role == "display" else tr("（用于分割）") if op.role == "prep" else ""), name)
            self.op_choice.setItemData(self.op_choice.count() - 1, tr(op.help), Qt.ItemDataRole.ToolTipRole)
        self.add_step_btn = QPushButton(tr("添加"))
        self.add_step_btn.clicked.connect(lambda: self.add_step(self.op_choice.currentData()))
        row.addWidget(self.op_choice, 1)
        row.addWidget(self.add_step_btn)
        v.addLayout(row)
        self.steps = QListWidget()
        self.steps.setMaximumHeight(150)
        self.steps.currentRowChanged.connect(lambda _r: self._show_params())
        self.steps.itemChanged.connect(self._step_toggled)
        v.addWidget(self.steps)
        brow = QHBoxLayout()
        self.up_btn = QPushButton(tr("上移"))
        self.up_btn.clicked.connect(lambda: self.move_step(self.steps.currentRow(), -1))
        self.down_btn = QPushButton(tr("下移"))
        self.down_btn.clicked.connect(lambda: self.move_step(self.steps.currentRow(), 1))
        self.remove_step_btn = QPushButton(tr("删除"))
        self.remove_step_btn.clicked.connect(lambda: self.remove_step(self.steps.currentRow()))
        for b in (self.up_btn, self.down_btn, self.remove_step_btn):
            brow.addWidget(b)
        v.addLayout(brow)
        self.params_box = QWidget()
        self.params_form = QFormLayout(self.params_box)
        self.params_form.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.params_box)
        self.step_help = muted("")
        v.addWidget(self.step_help)
        v = outer_v

        v.addWidget(with_info(heading(tr("饱和区")), "严重荷电或探测器削顶的像素（过曝）只标记、不修复：那里的信息已经丢失。魔棒、线剖面和分割都不使用这些像素。")[0])  # fmt: skip
        self.sat_on = QCheckBox(tr("标记饱和区（魔棒和线剖面不使用）"))
        self.sat_on.setToolTip(tr("严重荷电或探测器饱和处的信息已经丢失，只能标记，不能“修复”"))
        self.sat_on.toggled.connect(lambda on: self.set_saturation(enabled=on))
        v.addWidget(self.sat_on)
        self.sat_show = QCheckBox(tr("在图上显示（红色）"))
        self.sat_show.setChecked(False)  # a warning above the panel offers to show it
        self.sat_show.toggled.connect(lambda _on: (self._show_mask(), self._show_sat_badge()))
        self.sat_show.setParent(self)
        self.sat_show.hide()  # the 过曝 eye in the 图层 panel (and the warning's link) is the one switch
        self.sat_info = muted("")
        v.addWidget(self.sat_info)
        self.proc_notes = QLabel("")
        self.proc_notes.setObjectName("notes")
        self.proc_notes.setWordWrap(True)
        self.proc_notes.hide()
        v.addWidget(self.proc_notes)

        # 前后对比 is the 卷帘 switch on the toolbar (Shift+B) and the yellow line on the image; these
        # two only keep its state, out of sight (2026-12-19: one switch, not three)
        crow = QHBoxLayout()
        self.compare_on = QCheckBox(tr("左侧显示原图"))
        self.compare_on.toggled.connect(lambda _on: self._apply_split())
        self.compare_pos = QSlider(Qt.Orientation.Horizontal)
        self.compare_pos.setRange(0, 100)
        self.compare_pos.setValue(50)
        self.compare_pos.valueChanged.connect(lambda _v: self._apply_split())
        crow.addWidget(self.compare_on)
        crow.addWidget(self.compare_pos, 1)
        compare_row = QWidget()
        compare_row.setLayout(crow)
        compare_row.hide()
        v.addWidget(compare_row)

        v.addWidget(with_info(heading(tr("多帧与导出")), "多帧平均：同一位置连拍的几张图对齐后平均，降低噪声。导出处理后的图：带标定写成新的 TIFF，原文件不变。")[0])  # fmt: skip
        orow = QHBoxLayout()
        self.average_btn = QPushButton(tr("多帧平均…"))
        self.average_btn.setToolTip(tr("选择同一位置的其他帧：对齐（亚像素）后平均，结果另存为新图并沿用本图的标定"))
        self.average_btn.clicked.connect(self._choose_frames)
        self.export_proc_btn = QPushButton(tr("导出处理后的图…"))
        self.export_proc_btn.setToolTip(tr("校正后的图（32 位浮点 TIFF，信息栏保留），在 Vexel 中打开时沿用本图的标定"))
        self.export_proc_btn.clicked.connect(self._export_processed)
        orow.addWidget(self.average_btn)
        orow.addWidget(self.export_proc_btn)
        v.addLayout(orow)

    def _step_head(self, number: str, title: str, info: str = "") -> QWidget:
        """A numbered step heading on the 分割 page (one short line; the explanation behind ⓘ)."""
        mark = f"<span style='font-weight:700'>{number}</span>&nbsp; " if number else ""  # unnumbered: an option of the step above
        lab = QLabel(f"{mark}<span style='font-weight:650'>{tr(title)}</span>")
        lab.setObjectName("stepHead")
        lab.setTextFormat(Qt.TextFormat.RichText)
        if info:
            return with_info(lab, info)[0]
        return lab

    def _build_auto(self, v: QVBoxLayout) -> None:
        """④ 分割, two sub-pages:

        - 分割: ① 工作流 (method tiles, or a description turned into a workflow by AI; the chosen
          workflow's steps on one line), with 分割模型 under it for particle methods (the classical
          method or a trained model; unnumbered, as it is often hidden) → ② 区域 (whole image or a
          box) → ③ 运行, results; "结果不满意？" leads to
        - 标注与训练: the segmentation outlines are hidden, ≥ 3 training regions are outlined with
          SAM clicks or the brush, the model is trained here or on the online GPU, and the new
          model's result comes back on the 分割 page (继续微调 / 保存模型)."""
        from qtpy.QtWidgets import QButtonGroup

        from vexel.ui.section import Section

        head = QHBoxLayout()
        head.addWidget(with_info(heading(tr("分割")), "选工作流 → 选模型 → 选区域 → 运行。结果不满意时，在“标注与训练”里用 SAM 或画笔标出几个区域里的颗粒，"
                                                     "训练一个适合这类图的模型，再回到这里看新结果。")[0])  # fmt: skip
        head.addStretch(1)
        self.seg_page_btn = QPushButton(tr("分割"))
        self.train_page_btn = QPushButton(tr("标注与训练"))
        self._page_group = QButtonGroup(self)
        for b, page in ((self.seg_page_btn, "segment"), (self.train_page_btn, "train")):
            b.setObjectName("toggle")
            b.setCheckable(True)
            self._page_group.addButton(b)
            b.clicked.connect(lambda _c=False, p=page: self.set_seg_page(p))
            head.addWidget(b)
        self.seg_page_btn.setChecked(True)
        v.addLayout(head)
        outer = v

        # == the 分割 sub-page ==========================================================================
        self.seg_page = QWidget()
        sp = QVBoxLayout(self.seg_page)
        sp.setContentsMargins(0, 0, 0, 0)
        sp.setSpacing(6)
        self.prep_summary = PreprocessSummaryBar(self)
        self.prep_summary.edit_requested.connect(lambda: self.jump_workflow(WorkflowStep.PREPROCESS))
        self.prep_summary.hide()  # the calibration banner and the workflow line say this; kept for scripts
        sp.addWidget(self.prep_summary)
        self._build_my_model_card(sp)
        self.my_model_card.hide()  # replaced by ② 分割模型 and the 标注与训练 page
        # the former AI side: plan card for auto_plan (scripts, open-time planning)
        self.seg_ai_btn = QPushButton(tr("AI"))
        self.seg_preset_btn = QPushButton(tr("预设流程"))
        self._seg_group = QButtonGroup(self)
        for b in (self.seg_ai_btn, self.seg_preset_btn):
            b.setCheckable(True)
            self._seg_group.addButton(b)
            b.hide()
        self.seg_ai = QWidget()
        av = QVBoxLayout(self.seg_ai)
        av.setContentsMargins(0, 0, 0, 0)
        self.autoplan_on = QCheckBox(tr("打开图片时自动规划"))
        self.autoplan_on.setChecked(bool(_config().get("sem_autoplan", True)))
        self.autoplan_on.toggled.connect(lambda on: _set_config("sem_autoplan", bool(on)))
        self.autoplan_on.hide()
        av.addWidget(self.autoplan_on)
        from vexel.ui.sem_cards import PlanCard

        self.plan_card = PlanCard()
        self.plan_card.accepted.connect(lambda: self._decide_plan("accept"))
        self.plan_card.adjust.connect(lambda: self._decide_plan("adjust"))
        self.plan_card.dismissed.connect(lambda: self._decide_plan("dismiss"))
        av.addWidget(self.plan_card)
        self._ai_model_btn = QPushButton(tr("用模型找颗粒"))
        self._ai_model_btn.clicked.connect(lambda: self.run_model_particles())
        self._ai_model_btn.hide()
        av.addWidget(self._ai_model_btn)
        self.model_info = muted("")
        self.model_info.hide()
        av.addWidget(self.model_info)
        self.seg_ai.setVisible(False)
        sp.addWidget(self.seg_ai)
        self.seg_preset = QWidget()  # kept as the container of steps ① - ④ (scripts toggle it)
        v = QVBoxLayout(self.seg_preset)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)

        # ① 工作流 --------------------------------------------------------------------------------------
        v.addWidget(self._step_head("①", "工作流", "点一个图标选择预设的工作流（标“推荐”的是按这张图的特征推荐的），或点“用文字描述”，"
                                                  "用一句话说明要测什么，由 AI 生成工作流。选定后下面一行是它的步骤；参数在 视图 → 专家模式 里。"))  # fmt: skip
        mrow = QHBoxLayout()
        self.method_box = QComboBox()
        self.method_box.setToolTip(tr("保存过的方案：方法、设置、区域与图像处理"))
        self.method_box.currentIndexChanged.connect(lambda _i: self._method_selected())
        self.method_apply_btn = QPushButton(tr("应用方案"))
        self.method_apply_btn.clicked.connect(lambda: self.apply_method())
        mrow.addWidget(self.method_box, 1)
        mrow.addWidget(self.method_apply_btn)
        self.method_row = QWidget()
        self.method_row.setLayout(mrow)
        mrow.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.method_row)
        self.method_hint, _b = with_info(muted(tr("还没有保存的方案")), "方案是一次满意的自动测量：方法、设置、预处理和区域。选一种方法运行后，点“存为方案…”；"
                                                                               "以后在别的图上一键应用，或用它批量测量。")  # fmt: skip
        self.method_hint.hide()  # no text when there is nothing saved: the row appears once there is
        v.addWidget(self.method_hint)
        methods_row, self.recipe_info = with_info(muted(tr("方法：")), "")
        methods_row.hide()
        v.addWidget(methods_row)
        self.recipe = QComboBox()  # the method chosen; shown as the tiles below
        from vexel.ui.launcher import preview_enabled

        from vexel.packs.sem.analysis import PRESETS

        for key, pr in PRESETS.items():
            if pr.recipe in PREVIEW_RECIPES and not preview_enabled():
                continue  # 0.8: new, not yet checked on real images (VEXEL_PREVIEW=1 shows them)
            self.recipe.addItem(tr(pr.label), key)
        self.recipe.currentIndexChanged.connect(self._recipe_changed)
        self.recipe.hide()
        v.addWidget(self.recipe)
        self.recipe_tiles = QWidget()
        self._tile_grid = QGridLayout(self.recipe_tiles)
        self._tile_grid.setContentsMargins(0, 0, 0, 0)
        self._tile_grid.setSpacing(4)
        self._tile_group = QButtonGroup(self)
        self._tile_group.setExclusive(True)
        self.recipe_tile: dict[str, Any] = {}
        for i in range(self.recipe.count()):
            self._add_recipe_tile(self.recipe.itemData(i))
        v.addWidget(self.recipe_tiles)
        self._add_ai_tile()
        # describing the workflow in words (the AI tile)
        self.ai_box = QFrame()
        self.ai_box.setObjectName("card")
        al = QVBoxLayout(self.ai_box)
        al.setContentsMargins(8, 6, 8, 8)
        prow = QHBoxLayout()
        self.goal = QLineEdit()
        self.goal.setPlaceholderText(tr("例如：统计亮颗粒的粒径分布，忽略边缘的颗粒"))
        self.goal.returnPressed.connect(lambda: self.generate_workflow())
        self.plan_btn = QPushButton(tr("生成"))
        self.plan_btn.setObjectName("primary")
        self.plan_btn.setToolTip(tr("识别这张图，按描述选择方法、设置、预处理和区域，先试运行再填到下面；联网时用 AI，离线时按关键词规则"))
        self.plan_btn.clicked.connect(lambda: self.generate_workflow())
        prow.addWidget(self.goal, 1)
        prow.addWidget(self.plan_btn)
        al.addLayout(prow)
        self.ai_status = muted("")
        self.ai_status.setWordWrap(True)
        self.ai_status_row = QWidget()
        asr = QHBoxLayout(self.ai_status_row)
        asr.setContentsMargins(0, 0, 0, 0)
        asr.addWidget(self.ai_status, 1)
        self.ai_info = InfoButton("")
        asr.addWidget(self.ai_info, 0, Qt.AlignmentFlag.AlignTop)
        self.ai_status_row.hide()
        al.addWidget(self.ai_status_row)
        self.ai_box.hide()
        v.addWidget(self.ai_box)
        self.workflow_label = muted("")
        self.workflow_label.setWordWrap(True)
        wf_row = QHBoxLayout()
        wf_row.addWidget(self.workflow_label, 1)
        self.workflow_info = InfoButton("")
        wf_row.addWidget(self.workflow_info, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(wf_row)
        self.advanced_btn = QPushButton("")
        self.advanced_btn.setCheckable(True)
        self.advanced_btn.setFlat(True)
        self.advanced_btn.setObjectName("disclosure")
        self.advanced_btn.setToolTip(tr("这个方法的全部参数，显示的是默认值，可以直接改。选中一项自动测量时，改动会立即重算它"))
        self.advanced_btn.setChecked(bool(_config().get("sem_params_open", True)))
        self.advanced_btn.toggled.connect(lambda on: (_set_config("sem_params_open", bool(on)), self._mark_params()))
        v.addWidget(self.advanced_btn)
        self.auto_box = QWidget()
        box_v = QVBoxLayout(self.auto_box)
        box_v.setContentsMargins(0, 0, 0, 0)
        self.prep_title = QLabel(tr("预处理"))
        self.prep_title.setStyleSheet("font-weight: 600;")
        box_v.addWidget(with_info(self.prep_title, "分割前依次执行，只作用于这项测量的区域，不改变显示的图和手动测量。"
                                                   "每一步可以勾掉、改设置、点 ✕ 去掉；“＋ 添加预处理步骤…”在末尾加一步。")[0])  # fmt: skip
        self.prep_list = QVBoxLayout()
        self.prep_list.setContentsMargins(0, 0, 0, 0)
        self.prep_list.setSpacing(4)
        box_v.addLayout(self.prep_list)
        self.prep_empty = muted(tr("无：直接在原图上分割"))
        box_v.addWidget(self.prep_empty)
        self.prep_add = QComboBox()
        self.prep_add.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.prep_add.setMinimumContentsLength(8)
        self.prep_add.setToolTip(tr("在分割前加一步图像处理"))
        self.prep_add.activated.connect(self._prep_add_chosen)
        box_v.addWidget(self.prep_add)
        self._prep_rows: list[Any] = []
        self.seg_title = QLabel(tr("分割与测量"))
        self.seg_title.setStyleSheet("font-weight: 600;")
        box_v.addWidget(self.seg_title)
        self.auto_form = QFormLayout()
        self.auto_form.setContentsMargins(0, 0, 0, 0)
        self.auto_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        box_v.addLayout(self.auto_form)
        self.reset_params_btn = QPushButton(tr("恢复默认设置"))
        self.reset_params_btn.clicked.connect(self.reset_params)
        box_v.addWidget(self.reset_params_btn)
        self.auto_box.hide()
        v.addWidget(self.auto_box)

        # 分割模型 (an option of ①, shown for particle methods) ------------------------------------------------------------------------------------
        self.model_step = QWidget()
        ml = QVBoxLayout(self.model_step)
        ml.setContentsMargins(0, 4, 0, 0)
        ml.addWidget(self._step_head("", "分割模型", "经典方法用这个工作流自己的算法；也可以选导入的或在“标注与训练”里训练的颗粒模型。"
                                                   "只有颗粒类的工作流可以用模型。"))  # fmt: skip
        self.seg_model = QComboBox()
        self.seg_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.seg_model.setMinimumContentsLength(8)
        self.seg_model.currentIndexChanged.connect(lambda _i: self._seg_model_chosen())
        ml.addWidget(self.seg_model)
        self.model_step.hide()
        v.addWidget(self.model_step)

        # ② 区域 ----------------------------------------------------------------------------------------
        v.addWidget(self._step_head("②", "区域", "整张图：信息栏以上的全部；框选区域：在图上点两个对角，只分割框里的部分。"))
        rrow = QHBoxLayout()
        self.whole_btn = QPushButton(tr("整张图"))
        self.whole_btn.clicked.connect(lambda: self.set_region(None))
        self.region_btn = QPushButton(tr("框选区域"))
        self.region_btn.setToolTip(tr("在图上点击区域的两个对角"))
        self.region_btn.clicked.connect(lambda: self.set_tool("region"))
        rrow.addWidget(self.whole_btn)
        rrow.addWidget(self.region_btn)
        v.addLayout(rrow)
        self.region_label = muted(tr("区域：整张图（信息栏以上）"))
        v.addWidget(self.region_label)

        # ③ 运行 ----------------------------------------------------------------------------------------
        v.addWidget(self._step_head("③", "运行"))
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(int(self._prefs.get("live_debounce_ms", 120)))
        self._live_timer.timeout.connect(self._live_update)
        arow = QHBoxLayout()
        self.run_btn = QPushButton(tr("运行"))
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(lambda: self.run_analysis())
        self.rerun_btn = QPushButton(tr("用当前设置重算所选"))
        self.rerun_btn.clicked.connect(self._rerun_selected)
        self.live_on = QCheckBox(tr("实时预览"))
        self.live_on.setToolTip(tr("改方法、参数、滚轮调阈值或框选区域后，实时更新图上结果（未加入记录，点“运行”加入）"))
        self.live_on.setChecked(bool(_config().get("sem_live_preview", True)))
        self.live_on.toggled.connect(self._sync_live_toggle)
        self.live_toolbar_act.toggled.connect(self._sync_live_toggle)
        self.sam_refine = QCheckBox(tr("SAM 精修轮廓"))
        self.sam_refine.setToolTip(tr("找出颗粒后，用 Segment Anything 按每个颗粒的中心和外框重画轮廓：在真实电镜图上直径误差约从 9% 降到 3%。"
                                      "需要在 文件 → 模型 导入 SAM；每个颗粒约 20 毫秒"))  # fmt: skip
        self.sam_refine.toggled.connect(self._sam_refine_toggled)
        self.sam_refine.hide()
        arow.addWidget(self.run_btn, 1)
        arow.addWidget(self.rerun_btn)
        arow.addWidget(self.live_on)
        arow.addWidget(self.sam_refine)
        v.addLayout(arow)
        self.preview_info = muted("")
        self.preview_info.setWordWrap(True)
        self.preview_info.hide()
        v.addWidget(self.preview_info)
        # the newest training's outcome, shown with its result: go on fine-tuning or keep the model
        self.train_outcome = QFrame()
        self.train_outcome.setObjectName("card")
        tol = QVBoxLayout(self.train_outcome)
        tol.setContentsMargins(8, 6, 8, 8)
        self.train_outcome_text = QLabel("")
        self.train_outcome_text.setWordWrap(True)
        tol.addWidget(self.train_outcome_text)
        orow = QHBoxLayout()
        self.finetune_btn = QPushButton(tr("继续微调"))
        self.finetune_btn.setToolTip(tr("回到“标注与训练”：再加区域或修正标注，从这个模型继续训练"))
        self.finetune_btn.clicked.connect(lambda: self.set_seg_page("train", mode=self.train_mode))
        self.keep_model_btn = QPushButton(tr("保存模型"))
        self.keep_model_btn.setObjectName("primary")
        self.keep_model_btn.setToolTip(tr("把这个模型设为“我的模型”：以后在 ② 分割模型 里默认选它"))
        self.keep_model_btn.clicked.connect(lambda: self.keep_trained_model())
        orow.addWidget(self.finetune_btn)
        orow.addWidget(self.keep_model_btn)
        tol.addLayout(orow)
        self.train_outcome.hide()
        v.addWidget(self.train_outcome)
        self.auto_summary = QLabel("")
        self.auto_summary.setWordWrap(True)
        self.auto_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.auto_summary)
        self.auto_notes = QLabel("")
        self.auto_notes.setObjectName("notes")
        self.auto_notes.setWordWrap(True)
        self.auto_notes.hide()
        v.addWidget(self.auto_notes)
        self.improve_row = QWidget()
        irow = QHBoxLayout(self.improve_row)
        irow.setContentsMargins(0, 0, 0, 0)
        irow.addWidget(muted(tr("结果不满意？")))
        self.finetune_result_btn = QPushButton(tr("微调这个结果 ›"))
        self.finetune_result_btn.setToolTip(tr("保留自动分割的结果：框选至少 3 个区域，删掉错的、补上漏的，没动的颗粒也一起用来训练"))
        self.finetune_result_btn.clicked.connect(lambda: self.start_finetune())
        self.improve_btn = QPushButton(tr("从零标注 ›"))
        self.improve_btn.setToolTip(tr("打开“标注与训练”：隐藏现在的分割结果，框选至少 3 个区域，用 SAM 或画笔标出颗粒，再训练"))
        self.improve_btn.clicked.connect(lambda: self.set_seg_page("train"))
        irow.addWidget(self.finetune_result_btn)
        irow.addWidget(self.improve_btn)
        irow.addStretch(1)
        self.improve_row.hide()
        v.addWidget(self.improve_row)
        # details: every measurement of this image, its table and distribution, and what to do with them
        self.details_section = Section("seg_details", "详细结果")
        self.auto_list = QListWidget()
        self.auto_list.setMaximumHeight(110)
        self.auto_list.currentRowChanged.connect(lambda _r: self._show_auto_detail())
        self.details_section.addWidget(self.auto_list)
        drow = QHBoxLayout()
        self.auto_delete = QPushButton(tr("删除所选"))
        self.auto_delete.clicked.connect(self._delete_analysis)
        self.auto_clear_all = QPushButton(tr("清空分割"))
        self.auto_clear_all.setToolTip(tr("一键清除本图全部分割结果与预览（可撤销）（Ctrl+Shift+S）"))
        self.auto_clear_all.clicked.connect(self.clear_analyses)
        self.method_save_btn = QPushButton(tr("存为方案…"))
        self.method_save_btn.setToolTip(tr("把所选自动测量（连同本图的图像处理）存为方案，以后可以一键用在别的图上"))
        self.method_save_btn.clicked.connect(self._save_method_dialog)
        drow.addWidget(self.auto_delete)
        drow.addWidget(self.auto_clear_all)
        drow.addWidget(self.method_save_btn)
        self.details_section.addLayout(drow)
        self.auto_show = QCheckBox(tr("在图上显示"))
        self.auto_show.setChecked(True)
        self.auto_show.toggled.connect(self.view.set_show_auto)
        self.auto_show.hide()  # ◉ 标注 → 分割结果 shows and hides the segmentation outlines
        self.details_section.addWidget(self.auto_show)
        self.auto_summary_full = QLabel("")
        self.auto_summary_full.setWordWrap(True)
        self.auto_summary_full.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details_section.addWidget(self.auto_summary_full)
        self.auto_table = QTableWidget(0, 0)
        self.auto_table.verticalHeader().setVisible(False)
        self.auto_table.verticalHeader().setDefaultSectionSize(20)
        self.auto_table.setMinimumHeight(180)
        self.auto_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.auto_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.auto_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.auto_table.itemSelectionChanged.connect(self._object_picked)
        self.view.object_clicked.connect(self._pick_object_at)
        self.details_section.addWidget(self.auto_table)
        _hide_when_empty(self.auto_table)
        from vexel.ui.sem_charts import DistributionChart

        self.auto_chart = DistributionChart()
        self.auto_chart.hide()
        self.details_section.addWidget(self.auto_chart)
        brow = QHBoxLayout()
        self.pool_btn = QPushButton(tr("多张图合并统计…"))
        self.pool_btn.setToolTip(tr("用所选自动测量的方法和设置（及本图的图像处理）测量其他图片，把所有对象合在一起统计；每张图用自己的标定"))
        self.pool_btn.clicked.connect(self._pool_dialog)
        self.batch_btn = QPushButton(tr("批量测量…"))
        self.batch_btn.setToolTip(tr("用所选方案测量一批图片：每张用自己的标定；只把需要看的（出错、未确认标定、有提示、与其余相差很大）排在前面"))
        self.batch_btn.clicked.connect(self._batch_dialog)
        brow.addWidget(self.pool_btn)
        brow.addWidget(self.batch_btn)
        self.details_section.addLayout(brow)
        self.method_auto = QCheckBox(tr("打开图片时自动套用这个方案"))
        self.method_auto.toggled.connect(self._method_auto_toggled)
        self.method_auto.hide()  # opening never runs anything (2026-12-07); kept for scripts
        self.details_section.addWidget(self.method_auto)
        v.addWidget(self.details_section)
        self.details_section.hide()
        # expert mode: correct the result itself (by example, or particle by particle)
        self.fix_section = Section("fix", "修正与纠错", info="点选纠错：在图上点几个应该测到（左键）和不该测到（右键）的对象，Vexel 换设置重测，给出几个候选。\n"
                                   "修正颗粒：直接加、画、删、合并、切开、擦除颗粒；修正记在这项测量里，可撤销。")  # fmt: skip
        xrow = QHBoxLayout()
        self.example_btn = QPushButton(tr("点选纠错"))
        self.example_btn.setCheckable(True)
        self.example_btn.setToolTip(tr("在图上点例子：左键点应该测到的对象，右键（或 Shift+左键）点不该测到的；Vexel 据此换设置重测，给出几个候选"))
        self.example_btn.toggled.connect(lambda on: self.set_tool("example" if on else "pan"))
        self.tune_btn = QPushButton(tr("按例子调整"))
        self.tune_btn.setObjectName("primary")
        self.tune_btn.clicked.connect(lambda: self.tune_examples())
        self.clear_examples_btn = QPushButton(tr("清除例子"))
        self.clear_examples_btn.clicked.connect(self.clear_examples)
        xrow.addWidget(self.example_btn)
        xrow.addWidget(self.tune_btn)
        xrow.addWidget(self.clear_examples_btn)
        self.fix_section.addLayout(xrow)
        self.example_info = muted("")
        self.fix_section.addWidget(self.example_info)
        self.fix_box = QWidget()
        fl = QVBoxLayout(self.fix_box)
        fl.setContentsMargins(0, 4, 0, 4)
        fl.addWidget(QLabel(tr("<b>修正颗粒</b>")))
        grid = QGridLayout()
        self.fix_buttons: dict[str, QPushButton] = {}
        for i, (tool, label) in enumerate(FIX_TOOLS):
            b = QPushButton(tr(label))
            b.setCheckable(True)
            b.setToolTip(TOOL_HINTS[tool])
            b.toggled.connect(lambda on, t=tool: self._fix_toggled(t, on))
            grid.addWidget(b, i // 2, i % 2)
            self.fix_buttons[tool] = b
        fl.addLayout(grid)
        self.fix_info = muted("")
        self.fix_info.setWordWrap(True)
        self.fix_checked = QCheckBox(tr("已逐个核对"))
        self.fix_checked.setToolTip(tr("每个颗粒都看过、都对了：这次测量可以导出为训练数据（文件 → 导出训练包）"))
        self.fix_checked.toggled.connect(self._fix_checked)
        fl.addWidget(self.fix_info)
        fl.addWidget(self.fix_checked)
        self.fix_section.addWidget(self.fix_box)
        self.fix_box.hide()
        v.addWidget(self.fix_section)
        self.fix_section.hide()
        sp.addWidget(self.seg_preset)
        outer.addWidget(self.seg_page)
        self.seg_preset_btn.setChecked(True)

        # == the 标注与训练 sub-page =====================================================================
        self.train_page = QWidget()
        tp = QVBoxLayout(self.train_page)
        tp.setContentsMargins(0, 0, 0, 0)
        tp.setSpacing(6)
        self._build_train_section(tp)
        self.train_page.hide()
        outer.addWidget(self.train_page)
        self._examples: dict[str, list[list[float]]] = {"yes": [], "no": []}
        self._fill_methods()
        self._show_recipe()

    def _recipe_changed(self, _i: int = 0) -> None:
        """The method shown changed. Choosing it (a tile, a plan, code) makes it the workflow; a
        record's earlier result shown while an image opens does not (nothing previews or runs
        until the person picks a method on ④)."""
        if not (getattr(self, "_loading_params", False) and self._opening):
            self._method_chosen = True
        self._show_recipe()

    _opening = False  # an image is being opened: its earlier results are shown, not chosen again

    def _add_ai_tile(self) -> None:
        """The last tile: describe the measurement in words, AI generates the workflow."""
        from qtpy.QtCore import QSize
        from qtpy.QtWidgets import QToolButton

        b = QToolButton()
        b.setObjectName("recipeTile")
        b.setCheckable(True)
        b.setText("✦\n" + tr("用文字描述"))
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        b.setMinimumSize(QSize(0, 52))
        b.setToolTip(tr("用一句话描述要测什么，由 AI 生成工作流（方法、设置、预处理和区域）"))
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        b.toggled.connect(lambda on: self._ai_tile_toggled(on))
        n = len(self.recipe_tile)
        self._tile_grid.addWidget(b, n // 4, n % 4)
        self.ai_tile = b

    def _ai_tile_toggled(self, on: bool) -> None:
        self.ai_box.setVisible(on)
        if on:
            self.goal.setFocus()

    def _build_3d(self, v: QVBoxLayout) -> None:
        v.addWidget(with_info(heading(tr("倾转三维（2.5D 高度图）")), "同一位置在不同样品台倾角下拍的图：本图为参考图（高度图画在它上面），再添加其他倾角的图。")[0])
        self.tilt_table = QTableWidget(0, 2)
        self.tilt_table.setHorizontalHeaderLabels([tr("图像"), tr("倾角 (°)")])
        self.tilt_table.verticalHeader().setVisible(False)
        self.tilt_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tilt_table.setMaximumHeight(130)
        v.addWidget(self.tilt_table)
        row = QHBoxLayout()
        self.tilt_add_btn = QPushButton(tr("添加倾转图…"))
        self.tilt_add_btn.clicked.connect(self._choose_tilt_views)
        self.tilt_remove_btn = QPushButton(tr("移除所选"))
        self.tilt_remove_btn.clicked.connect(self._remove_tilt_view)
        row.addWidget(self.tilt_add_btn)
        row.addWidget(self.tilt_remove_btn)
        v.addLayout(row)
        form = QFormLayout()
        self.tilt_axis = QDoubleSpinBox()
        self.tilt_axis.setRange(-180, 180)
        self.tilt_axis.setDecimals(1)
        self.tilt_axis.setSuffix("°")
        self.tilt_axis.setToolTip(tr("倾转轴在图像中的方向（与水平方向的夹角）：通常为 0°（水平）；扫描旋转过时按实际方向填写"))
        form.addRow(tr("倾转轴方向"), self.tilt_axis)
        self.tilt_level = QComboBox()
        for k, label in ((1, tr("扣除平面")), (2, tr("扣除二次曲面")), (0, tr("不校平"))):
            self.tilt_level.addItem(label, k)
        form.addRow(tr("校平"), self.tilt_level)
        self.tilt_smooth = QDoubleSpinBox()
        self.tilt_smooth.setRange(0, 10)
        self.tilt_smooth.setValue(1.5)
        self.tilt_smooth.setSuffix(tr(" 像素"))
        self.tilt_smooth.setToolTip(tr("对高度做高斯平滑：降低噪声，细节变模糊"))
        form.addRow(tr("平滑"), self.tilt_smooth)
        self.tilt_conf = QDoubleSpinBox()
        self.tilt_conf.setRange(0, 1)
        self.tilt_conf.setSingleStep(0.05)
        self.tilt_conf.setValue(0.3)
        self.tilt_conf.setToolTip(tr("匹配置信度低于此值的像素标为不可靠（缺少纹理的平坦区域），不参与粗糙度和台阶高度"))
        form.addRow(tr("最低置信度"), self.tilt_conf)
        self.tilt_cutoff = QDoubleSpinBox()
        self.tilt_cutoff.setRange(0, 1e7)
        self.tilt_cutoff.setDecimals(1)
        self.tilt_cutoff.setSpecialValueText(tr("自动（剖面长度的 1/5）"))
        self.tilt_cutoff.setToolTip(tr("剖面粗糙度（ISO 21920）的截止波长 λc：比它长的起伏算作波纹度，从粗糙度中扣除"))
        self.tilt_cutoff.valueChanged.connect(self._tilt_cutoff_edited)
        form.addRow(tr("剖面 λc"), self.tilt_cutoff)
        v.addLayout(form)
        self.tilt_run_btn = QPushButton(tr("重建高度图"))
        self.tilt_run_btn.setObjectName("primary")
        self.tilt_run_btn.clicked.connect(lambda: self.run_tilt3d())
        v.addWidget(self.tilt_run_btn)
        srow = QHBoxLayout()
        srow.addWidget(QLabel(tr("显示")))
        self.tilt_show = QComboBox()
        for k, label in (("image", tr("原图")), ("height", tr("高度图（彩色）")), ("confidence", tr("置信度")), ("surface", tr("三维（拖动转动）")),
                         ("stereo_height", tr("红青立体（高度图）")), ("stereo_tilt", tr("红青立体（倾转图）"))):  # fmt: skip
            self.tilt_show.addItem(label, k)
        self.tilt_show.setToolTip(tr("三维和红青立体画在图像区：拖动转动，滚轮调高度放大。红青立体要戴红青眼镜（红色镜片在左眼）；"
                                     "倾转图立体直接用两张倾转图，不经过重建"))  # fmt: skip
        self.tilt_show.currentIndexChanged.connect(lambda _i: self._show_tilt_picture())
        srow.addWidget(self.tilt_show, 1)
        v.addLayout(srow)
        self.tilt3d_row = QWidget()  # what the 3D and stereo pictures are made of
        trow = QHBoxLayout(self.tilt3d_row)
        trow.setContentsMargins(0, 0, 0, 0)
        trow.addWidget(QLabel(tr("表面")))
        self.tilt_texture = QComboBox()
        self.tilt_texture.addItem(tr("原图贴在表面上"), "image")
        self.tilt_texture.addItem(tr("按高度着色"), "height")
        self.tilt_texture.currentIndexChanged.connect(lambda _i: self._show_tilt_picture())
        trow.addWidget(self.tilt_texture, 1)
        self.tilt_swap = QCheckBox(tr("左右互换"))
        self.tilt_swap.setToolTip(tr("红青立体看起来凹凸反了，或者要交叉眼看并排图时，交换左右两眼的图"))
        self.tilt_swap.toggled.connect(lambda on: self.surface_view.set_swap(on))
        trow.addWidget(self.tilt_swap)
        self.tilt3d_row.hide()
        v.addWidget(self.tilt3d_row)
        mrow = QHBoxLayout()
        self.hprofile_btn = QPushButton(tr("画高度剖面"))
        self.hprofile_btn.clicked.connect(lambda: self.set_tool("hprofile"))
        self.step_btn = QPushButton(tr("测台阶高度"))
        self.step_btn.setToolTip(tr("先框选下平面，再框选上平面；按 ISO 5436-1 用两个平行平面拟合，不受整体倾斜影响"))
        self.step_btn.clicked.connect(lambda: self._start_step())
        mrow.addWidget(self.hprofile_btn)
        mrow.addWidget(self.step_btn)
        v.addLayout(mrow)
        self.tilt_info = QLabel("")
        self.tilt_info.setWordWrap(True)
        self.tilt_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.tilt_info)
        self.tilt_notes = QLabel("")
        self.tilt_notes.setObjectName("notes")
        self.tilt_notes.setWordWrap(True)
        self.tilt_notes.hide()
        v.addWidget(self.tilt_notes)
        self.height_plot = ProfilePlot()
        self.height_plot.hide()
        v.addWidget(self.height_plot)
        erow = QHBoxLayout()
        self.tilt_export_btn = QPushButton(tr("导出…"))
        self.tilt_export_btn.setToolTip(tr("高度图 TIFF（高度、置信度、不确定度）、STL / OBJ / GLB 三维模型、彩色高度图、三维视图、红青立体、并排立体 PNG、摆动立体 GIF、剖面 CSV"))
        self.tilt_export_btn.clicked.connect(self._export_tilt)
        self.tilt_clear_btn = QPushButton(tr("清除三维"))
        self.tilt_clear_btn.clicked.connect(self._clear_tilt)
        erow.addWidget(self.tilt_export_btn)
        erow.addWidget(self.tilt_clear_btn)
        v.addLayout(erow)

    # -- opening & calibration: implemented in SemCalibrationMixin (vexel.ui.sem.calibration_panel) --

    # -- measuring ------------------------------------------------------------------------

    def set_tool(self, tool: str) -> None:
        if tool == "calibrate":
            self.tabs.setCurrentIndex(TAB_CALIBRATION)
        elif tool == "crop":
            self.tabs.setCurrentIndex(TAB_DATABAR)
        elif tool in ("region", "example", "train_roi") or tool.startswith("fix_"):
            self.tabs.setCurrentIndex(TAB_AUTO)
        elif tool in ("hprofile", "box_lower", "box_upper"):
            self._update_3d_tab()
            self.tabs.setCurrentIndex(TAB_3D)
        elif tool != "pan":
            self.tabs.setCurrentIndex(TAB_MEASURE)  # the results appear there
        if self._prompt is not None and tool != self.view.tool:
            self._prompt_discard()
        if self._brush is not None and tool != self._brush.get("tool"):
            self._brush_confirm()
        for b, t in ((self.area_sam_btn, "outline"), (self.area_brush_btn, "brush"), (self.bar_adjust_btn, "crop")):
            if b.isChecked() != (t == tool):
                b.blockSignals(True)
                b.setChecked(t == tool)
                b.blockSignals(False)
        self._update_databar_panel()
        for t, b in list(getattr(self, "fix_buttons", {}).items()) + list(getattr(self, "annot_buttons", {}).items()):
            if b.isChecked() != (t == tool):
                b.blockSignals(True)
                b.setChecked(t == tool)
                b.blockSignals(False)
        self.view.set_tool(tool)
        if tool in self.tool_actions:
            self.tool_actions[tool].setChecked(True)
            self._tool_chosen(self.tool_actions[tool])
        else:
            for act in self.tool_actions.values():
                act.setChecked(False)
        self._update_tool_settings(tool)
        if tool in BRUSH_TOOLS:
            self.view.brush_radius = self._brush_radius()
        if tool in ("outline", "brush"):
            self.area_info.setText(self._area_text(tool))
        self.view.setFocus()
        self.say(TOOL_HINTS.get(tool, ""))

    # -- click-to-outline (Segment Anything, or the magic wand without it) -------------------

    def _sam_engine(self) -> Any:
        if self._sam is None:
            from vexel.runtime import prompt

            try:
                self._sam = prompt.load() or False
            except Exception as e:  # noqa: BLE001 - fall back to the magic wand, say why
                self._sam = False
                self.say(tr(f"Segment Anything 无法加载（{type(e).__name__}），改用魔棒"))
        return self._sam or None

    def _prompt_image(self) -> Any:
        res = self._processed()
        return res.seg if res is not None else self.image  # what segmentation sees (and the picture shows)

    def prompt_click(self, x: float, y: float, label: int = 1, add: bool = False) -> None:
        """A click with the outline tool: a new outline (the one waiting is confirmed first), or,
        with ``add``, one more point for it (``label`` 0: "not this")."""
        if self.ms is None or self.image is None:
            return
        if self._prompt is not None and not add:
            self._prompt_confirm()
        if self._prompt is None:
            if label == 0:
                self.say(tr("先点击要勾出的颗粒"))
                return
            sam = None if self.view.tool == "wand" else self._sam_engine()
            img = self._prompt_image()
            crop = None
            if sam is not None:
                from vexel.runtime.prompt import square_crop

                crop = square_crop(self.view.visible_rect(), img.shape[:2], (x, y))
            mode = {"fix_outline": "fix", "wand": "wand"}.get(self.view.tool, "measure")
            self._prompt = {"mode": mode, "sam": sam is not None, "crop": crop,
                            "points": [], "labels": [], "threshold": 0.0, "tolerance": 0.5, "index": None, "result": None}  # fmt: skip
        pr = self._prompt
        if not pr["sam"] and label == 0:
            self.say(tr("魔棒不支持“不是这里”：导入 Segment Anything 模型后可用（文件 → 模型）"))
            return
        if not pr["sam"] and pr["points"]:
            pr["points"], pr["labels"] = [], []  # the wand has one seed: the newest click
        pr["points"].append((float(x), float(y)))
        pr["labels"].append(int(label))
        self._prompt_run()

    def _prompt_run(self) -> None:
        pr = self._prompt
        if pr is None:
            return
        if not pr["points"]:
            self._prompt_discard()
            return
        if pr["sam"]:
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                pr["result"] = self._sam_engine().predict(self._prompt_image(), pr["points"], pr["labels"], crop=pr["crop"])
            finally:
                QGuiApplication.restoreOverrideCursor()
        self._prompt_show()

    def _prompt_mask(self) -> Any:
        pr = self._prompt
        img = self._prompt_image()
        if pr is None or img is None:
            return None
        if pr["sam"]:
            return pr["result"].mask(img.shape[:2], pr["threshold"], pr["index"]) if pr["result"] is not None else None
        from vexel.packs.sem.measure import wand_region

        try:
            return wand_region(img, pr["points"][0], pr["tolerance"])
        except ValueError:
            return None

    def _prompt_outline(self, mask: Any) -> list[list[float]]:
        from skimage.measure import approximate_polygon

        from vexel.packs.sem.measure import mask_outline

        if mask is None or not mask.any():
            return []
        poly = mask_outline(mask)
        if len(poly) > 8:
            poly = approximate_polygon(poly, tolerance=0.4)[:-1]
        return poly.tolist()

    def _prompt_show(self) -> None:
        pr = self._prompt
        if pr is None:
            self.view.show_prompt(None)
            return
        self.view.show_prompt(self._prompt_outline(self._prompt_mask()), pr["points"], pr["labels"])
        self.statusBar().showMessage(self._prompt_text())

    def _prompt_text(self) -> str:
        pr = self._prompt
        if pr is None:
            return ""
        m = self._prompt_mask()
        area = int(m.sum()) if m is not None else 0
        if pr["sam"]:
            k = pr["result"].best if pr["index"] is None and pr["result"] is not None else (pr["index"] or 0)
            how = tr(f"Segment Anything：轮廓阈值 {pr['threshold']:+.1f}，候选 {k + 1}/3")
        else:
            how = tr(f"魔棒：容差 {pr['tolerance']:.2f}")
        return tr(f"{how}，{area} 像素 — 滚轮放大或缩小，回车确认，Esc 放弃")

    def prompt_wheel(self, steps: int) -> None:
        """Wheel up: a larger outline (a lower SAM threshold, a wider wand tolerance), or a larger brush."""
        if self.view.tool in BRUSH_TOOLS:
            self._brush_size = float(np.clip(self._brush_radius() * BRUSH_STEP**steps, 1.0, 500.0))
            self.view.brush_radius = self._brush_size
            self.statusBar().showMessage(tr(f"笔刷半径 {self._brush_size:.0f} 像素"))
            return
        pr = self._prompt
        if pr is None:
            return
        if pr["sam"]:
            pr["threshold"] = float(np.clip(pr["threshold"] - steps * SAM_STEP, -12.0, 12.0))
        else:
            pr["tolerance"] = float(np.clip(pr["tolerance"] + steps * WAND_STEP, 0.05, 1.5))
        self._prompt_show()

    def _prompt_key(self, what: str) -> None:
        if self.view.tool in BRUSH_TOOLS:
            {"confirm": self._brush_confirm, "discard": self._brush_discard, "undo": self._brush_undo}.get(what, lambda: None)()
            return
        pr = self._prompt
        if pr is None:
            return
        if what == "confirm":
            self._prompt_confirm()
        elif what == "discard":
            self._prompt_discard()
        elif what == "next" and pr["sam"] and pr["result"] is not None:
            current = pr["result"].best if pr["index"] is None else pr["index"]
            pr["index"] = (current + 1) % len(pr["result"].iou)
            self._prompt_show()
        elif what == "undo":
            pr["points"].pop()
            pr["labels"].pop()
            self._prompt_run()

    def _prompt_discard(self) -> None:
        self._prompt = None
        self.view.show_prompt(None)

    def _prompt_confirm(self) -> Any:
        """The outline becomes an area measurement, or (correcting particles) an added particle."""
        pr = self._prompt
        if pr is None:
            return None
        outline = self._prompt_outline(self._prompt_mask())
        self._prompt_discard()
        if pr["mode"] == "wand" and len(outline) >= 3:  # recomputable from the seed and the tolerance
            return self.add_measurement("wand", [list(pr["points"][0])], params={"tolerance": round(pr["tolerance"], 3)})
        if len(outline) < 3:
            self.say(tr("轮廓是空的：滚轮放大一些，或换个位置点击"))
            return None
        if pr["sam"]:
            source = f"sam:{self._sam_engine().ref} threshold={pr['threshold']:+.1f}"
        else:
            source = f"wand@tolerance={pr['tolerance']:.2f}"
        if pr["mode"] == "fix":
            return self.add_particle_edit({"kind": "add", "polygon": [tuple(p) for p in outline], "source": source})
        return self.add_measurement("polygon", outline, params={"source": source})

    # -- the brush: paint an area, measure its area and perimeter ------------------------------

    _brush_size: float | None = None

    def _brush_radius(self) -> float:
        if self._brush_size is None:
            h, w = self.image.shape[:2] if self.image is not None else (1000, 1000)
            return max(3.0, round(min(h, w) / 120))
        return self._brush_size

    def _area_text(self, tool: str) -> str:
        if tool == "brush":
            return tr("画笔：按住涂满区域，滚轮调大小，Alt 或右键擦除，回车测量")
        from vexel.runtime.model_store import prompt_models, supported

        models = prompt_models() if supported() is None else []
        if models:
            return tr(f"点击对象自动勾出轮廓（{models[-1][0].ref}），滚轮放大或缩小，回车测量")
        return tr("没有导入 Segment Anything 模型：点击使用魔棒（文件 → 模型 可导入）")

    def brush_paint(self, x: float, y: float, erase: bool = False, start: bool = False) -> None:
        """One brush dab at (x, y), joined to the stroke's last dab (``start``: a new stroke)."""
        if self.image is None or self.ms is None:
            return
        h, w = self.image.shape[:2]
        if self._brush is None:
            self._brush = {"mask": np.zeros((h, w), bool), "strokes": [], "box": None, "tool": self.view.tool}
        b = self._brush
        r = self._brush_radius()
        if start or not b["strokes"]:
            b["strokes"].append({"r": r, "erase": bool(erase), "points": []})
        stroke = b["strokes"][-1]
        pts = stroke["points"]
        last = pts[-1] if pts else (x, y)
        pts.append((float(x), float(y)))
        self._dab(b, last, (x, y), stroke["r"], stroke["erase"])
        self.view.show_brush(b["mask"], b["box"])

    @staticmethod
    def _dab(b: dict[str, Any], a: tuple[float, float], c: tuple[float, float], r: float, erase: bool) -> None:
        from skimage.draw import disk

        mask = b["mask"]
        h, w = mask.shape
        n = max(1, int(np.hypot(c[0] - a[0], c[1] - a[1]) / max(r / 3, 0.5)))
        for t in np.linspace(0, 1, n + 1):
            px, py = a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t
            rr, cc = disk((py, px), r, shape=(h, w))
            mask[rr, cc] = not erase
        if not erase:
            box = (max(int(min(a[0], c[0]) - r - 1), 0), max(int(min(a[1], c[1]) - r - 1), 0),
                   min(int(max(a[0], c[0]) + r + 2), w), min(int(max(a[1], c[1]) + r + 2), h))  # fmt: skip
            old = b["box"]
            b["box"] = box if old is None else (min(old[0], box[0]), min(old[1], box[1]), max(old[2], box[2]), max(old[3], box[3]))

    def _brush_undo(self) -> None:
        b = self._brush
        if b is None or not b["strokes"]:
            return
        b["strokes"].pop()
        b["mask"][:] = False
        b["box"] = None
        for st in b["strokes"]:
            pts = st["points"]
            for a, c in zip([pts[0]] + pts[:-1], pts):
                self._dab(b, a, c, st["r"], st["erase"])
        self.view.show_brush(b["mask"], b["box"])

    def _brush_discard(self) -> None:
        self._brush = None
        self.view.show_brush(None)

    def _brush_confirm(self) -> list[Any]:
        """Each painted piece becomes an area measurement (area, perimeter, equivalent diameter); with
        the correction brushes, a particle added to (画笔添加) or erased from (画笔擦除) the selected
        particle measurement."""
        from scipy import ndimage as ndi

        b = self._brush
        self._brush_discard()
        if b is None or not b["mask"].any():
            return []
        if b.get("tool") in ("fix_brush", "fix_brush_erase", "fix_background"):
            mask = ndi.binary_fill_holes(b["mask"]) if b["tool"] == "fix_brush" else b["mask"]
            lab, n = ndi.label(mask)
            done = []
            for k in range(1, n + 1):
                piece = lab == k
                if piece.sum() < 9:
                    continue
                outline = self._prompt_outline(piece)
                if len(outline) >= 3:
                    kind = {"fix_brush": "add", "fix_brush_erase": "erase", "fix_background": "background"}[b["tool"]]
                    edit = {"kind": kind, "polygon": [tuple(q) for q in outline]} | ({"source": "brush"} if kind == "add" else {})
                    if kind == "background":  # a ring painted around a particle leaves the particle alone
                        inner, nh = ndi.label(ndi.binary_fill_holes(piece) & ~piece)
                        holes = [self._prompt_outline(inner == j) for j in range(1, nh + 1)]
                        holes = [[tuple(q) for q in h] for h in holes if len(h) >= 3]
                        if holes:
                            edit["holes"] = holes
                    done.append(self.add_particle_edit(edit))
            if not done:
                self.say(tr("涂的区域太小"))
            return done
        mask = ndi.binary_fill_holes(b["mask"])
        lab, n = ndi.label(mask)
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        out = []
        for k in np.argsort(-np.asarray(sizes)):
            if sizes[k] < 9:
                continue
            outline = self._prompt_outline(lab == k + 1)
            if len(outline) >= 3:
                item = self.add_measurement("polygon", outline, params={"source": "brush"})
                if item is not None:
                    out.append(item)
        if not out:
            self.say(tr("涂的区域太小"))
        return out

    # -- segmentation: AI or a predefined workflow ---------------------------------------------

    def set_seg_mode(self, mode: str) -> None:
        """Kept for scripts: the segmentation page is now always the methods side ("ai" is ignored)."""
        mode = "preset"
        self.seg_ai.setVisible(False)
        self.seg_preset.setVisible(True)
        if mode == "preset":
            self._want_preview()
        else:
            self.clear_live_preview()
        if not self.analyses and self.ms is not None:
            self.auto_summary.setText("")  # how to start is in the 分割 heading's ⓘ
        b = self.seg_ai_btn if mode == "ai" else self.seg_preset_btn
        if not b.isChecked():
            b.setChecked(True)
        _set_config("sem_seg_mode", mode)

    _pmodel: Any = False  # cached: the particle model's ref (False: not looked up yet)

    def _particle_model(self) -> str | None:
        from vexel.runtime.model_store import supported, with_head

        if self._pmodel is False:
            from vexel.ui.train_panel import my_model

            models = with_head("particles") if supported() is None else []
            self._pmodel = my_model() or (models[-1].ref if models else None)  # trained here and switched in, else the newest imported
        return self._pmodel

    def run_model_particles(self) -> Any:
        """Particles found by the newest imported particle model (the particles recipe, kind "model")."""
        ref = self._particle_model()
        if ref is None or self.ms is None:
            self.say(tr("还没有导入颗粒模型（文件 → 模型）"))
            return None
        i = self.recipe.findData("particles")
        if i >= 0:
            self.recipe.setCurrentIndex(i)
        params = {**self._recipe_params(), "model": ref}
        an = self.run_analysis("particles", **params)
        if an is not None:
            self.start_correcting(an.spec.id)
        return an

    def start_correcting(self, spec_id: int) -> None:
        """After an AI result (an accepted plan, or particles found by a model): the correction tools
        open on it with click-to-add (SAM) ready, and training follows once particles are corrected."""
        row = next((i for i, a in enumerate(self.ms.analyses) if a.id == spec_id), -1) if self.ms is not None else -1
        if row < 0:
            return
        if self.auto_list.currentRow() != row:
            self.auto_list.setCurrentRow(row)
        self._train_hint = True
        self._update_fix_box()
        spec = self.ms.analyses[row]
        if spec.purpose == "train":
            self.set_tool("fix_outline")
            return
        if spec.recipe != "particles" or self.fix_box.isHidden() or not self._advanced():
            return
        self.fix_section.set_open(True)
        self.set_tool("fix_outline")
        self.say(tr("核对颗粒：点选添加（SAM）漏掉的，画笔添加或擦除，删除误检，合并、切开粘连的；修正后在“训练模型”里训练"))

    # -- particle corrections & training: implemented in SemTrainMixin (vexel.ui.sem.train_controller) --

    # -- the two sub-pages of 分割 ---------------------------------------------------------------------

    seg_page_name = "segment"
    train_mode = "scratch"  # "scratch": regions start empty, no automatic result shown; "finetune": they start from it
    _finetune_source: int | None = None  # the automatic measurement being fine-tuned

    def start_finetune(self, spec_id: int | None = None) -> Any:
        """微调这个结果: 标注与训练 with the automatic particle result kept on the image; each new
        training region starts from that result (same method and settings), the person deletes
        wrong particles and adds missed ones, and the untouched ones are training labels too."""
        if self.ms is None:
            return None
        cands = [a for a in self.ms.analyses if a.recipe == "particles" and a.purpose != "train"]
        src = next((a for a in cands if a.id == spec_id), None) if spec_id is not None else (cands[-1] if cands else None)
        if src is None:
            self.say(tr("先运行一个颗粒工作流，再微调它的结果"))
            return None
        self._finetune_source = src.id
        self.set_seg_page("train", mode="finetune")
        return src

    def _finetune_spec(self) -> Any:
        if self.train_mode != "finetune" or self.ms is None:
            return None
        return next((a for a in self.ms.analyses if a.id == self._finetune_source), None)

    def set_seg_page(self, page: str, *, mode: str = "scratch") -> None:
        """分割 or 标注与训练. 标注与训练 from the tab starts from scratch: the segmentation results are
        hidden (only the training regions show) and new regions start empty. ``mode="finetune"``
        (微调这个结果) keeps the automatic result on the image and new regions start from it.
        A first region is asked for when there is none."""
        if page not in ("segment", "train"):
            raise ValueError(page)
        if page == "train":
            self.train_mode = mode if mode in ("scratch", "finetune") else "scratch"
            if self.train_mode == "scratch":
                self._finetune_source = None
            elif self._finetune_spec() is None:
                self.train_mode = "scratch"
        if self.tabs.currentIndex() != TAB_AUTO:
            self.tabs.setCurrentIndex(TAB_AUTO)
        self.seg_page_name = page
        train = page == "train"
        self.seg_page.setVisible(not train)
        self.train_page.setVisible(train)
        (self.train_page_btn if train else self.seg_page_btn).setChecked(True)
        if train:
            self.clear_live_preview()
            self._train_hint = True
            self._adopt_shared_classes()
        elif self.view.tool in ("train_roi",) or self.view.tool.startswith("fix_"):
            self.set_tool("pan")
        self._redraw_auto()
        self._update_train_section()
        if train and self.ms is not None and not self._rois() and self.view.tool != "train_roi":
            self.set_tool("train_roi")
            self.say(tr("框选一个训练区域（约 10–30 个颗粒）：在图上点两个对角"))

    def _adopt_shared_classes(self) -> None:
        """A record without its own classes starts from the list last used on this computer (so
        images annotated one after another name the same classes)."""
        from vexel.packs.sem.classes import shared

        if self.ms is not None and not self.ms.classes:
            got = shared()
            if len(got) >= 2:
                self.ms.classes = list(got)
                for a in self.ms.analyses:
                    if a.recipe == "particles" and a.purpose == "train":
                        a.classes = list(got)
                self._changed()
        self._sync_class_pick()

    def _auto_shapes(self) -> list[Any]:
        """The automatic measurements drawn on the image: on 标注与训练 only the training regions,
        on 分割 everything else."""
        train = self.seg_page_name == "train"
        sel = self._selected_roi() if train else None
        out = []
        src = self._finetune_spec() if train else None
        if src is not None:  # 微调: the automatic result stays on the image outside the training regions
            boxes = [r.region for r in self._rois() if r.region]
            inside = lambda pt: any(b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3] for b in boxes)  # noqa: E731
            an = next((a for a in self.analyses if a.spec.id == src.id and not a.error), None)
            if an is not None:
                out += [sh for sh in _framed(an) if sh[0] != "polygon" or not inside(sh[3])]
        for an in self.analyses:
            if an.error or (an.spec.purpose == "train") != train:
                continue
            shapes = _framed(an)
            if sel is None:
                out += shapes
            else:  # the selected region: its frame and its particles stand out (in their class colours); the others step back
                mine = an.spec.id == sel.id
                colour = ROI_SELECTED if mine else ROI_OTHER
                out += [(kind, geom, c if mine and kind in ("classed", "polyline") else colour, anchor, label)
                        for kind, geom, c, anchor, label in shapes]  # fmt: skip
        return out

    def _redraw_auto(self) -> None:
        self.view.show_analysis(self._auto_shapes() + (self._preview_shapes if self.seg_page_name == "segment" else []))

    # -- ② 分割模型: the particle methods' model setting, shown as its own step ---------------------------

    def _sync_seg_model(self) -> None:
        """② shows the method's ``model`` setting (no model = the classical method); hidden for
        methods that cannot use a model."""
        item = getattr(self, "_auto_widgets", {}).get("model")
        self.model_step.setVisible(item is not None and self._method_chosen)
        if item is None:
            return
        w = item[1]
        self.seg_model.blockSignals(True)
        self.seg_model.clear()
        for i in range(w.count()):
            data = w.itemData(i)
            self.seg_model.addItem(tr("经典方法（工作流自带）") if not data else w.itemText(i), data)
        self.seg_model.setCurrentIndex(w.currentIndex())
        self.seg_model.setToolTip(w.toolTip())
        self.seg_model.blockSignals(False)

    def _seg_model_chosen(self) -> None:
        item = getattr(self, "_auto_widgets", {}).get("model")
        if item is not None and item[1].currentIndex() != self.seg_model.currentIndex():
            item[1].setCurrentIndex(self.seg_model.currentIndex())  # its own signal updates the preview

    def select_seg_model(self, ref: str | None) -> bool:
        """Choose a model in ② (None: the classical method)."""
        i = self.seg_model.findData(ref or "")
        if i < 0:
            return False
        self.seg_model.setCurrentIndex(i)
        return True

    # -- ① a workflow described in words ---------------------------------------------------------------

    _ai_generate = False

    def generate_workflow(self, goal: str | None = None, *, wait: bool | None = None) -> Any:
        """用文字描述: the description (and the image) planned into a workflow - method, settings,
        preprocessing and region - which is filled into the steps below, ready to run."""
        text = (self.goal.text() if goal is None else goal).strip()
        if goal is not None:
            self.goal.setText(goal)
        if not text:
            self.ai_status.setText(tr("先用一句话描述要测什么"))
            self.ai_status_row.show()
            return None
        if self.ms is None:
            return None
        self._ai_generate = True
        self.ai_status.setText(tr("正在生成工作流…"))
        self.ai_status_row.show()
        return self.auto_plan(text, wait=wait)

    def _ai_workflow_ready(self, plan: Any) -> Any:
        from vexel.packs.sem.analysis import RECIPES

        self._ai_generate = False
        self.plan_card.hide()
        if plan.recipe is None or plan.status == "needs_user":
            self.ai_status.setText(tr("没能从描述生成工作流：换一种说法，或直接点一个图标"))
            self.ai_info.set_text("\n".join(tr(r) for r in plan.reasons))
            return plan
        who = tr("离线规则") if plan.planner == "rules" else (plan.model or plan.planner)
        self._decide_plan("adjust")
        self._picked = True
        self.ai_status.setText(tr(f"已生成：{tr(RECIPES[plan.recipe].label)}（{who}）"))
        self.ai_info.set_text("\n".join(tr(r) for r in plan.reasons))
        return plan

    def show_model_lineage(self, ref: str | None = None, *, show: bool = True) -> str:
        """模型履历: where the model came from (parent, training set, held-back scores)."""
        from vexel.ui.train_panel import lineage_text

        ref = ref or self._particle_model()
        if not ref:
            return ""
        text = lineage_text(ref)
        if show:
            QMessageBox.information(self, tr("模型履历"), tr(text))
        return text

    def disable_my_model(self, *, ask: bool = True) -> str | None:
        """停用: 我的模型 is switched off; the model before it (still installed) is used again, or the
        classical method when there is none. Returns the model now in use."""
        from vexel.ui.train_panel import disable, my_model

        ref = my_model()
        if ref is None:
            return None
        if ask and QMessageBox.question(self, tr("停用模型"), tr(f"停用 {ref.split('@')[-1]}？模型仍保留在 文件 → 模型 里，可以再启用。")) != QMessageBox.StandardButton.Yes:
            return ref
        now = disable(ref)
        self._pmodel = False
        self._models_changed()
        if now:
            self.select_seg_model(now)
        self.say(tr(f"已停用，现在用 {now.split('@')[-1]}") if now else tr("已停用，现在用经典方法"))
        self._update_my_model_card()
        return now

    suggestions: list[tuple[int, int, int, int, float, str]] = []

    def suggest_regions(self, k: int = 3) -> list[Any]:
        """建议标哪里 (Q5): boxes on this image where the particle model and the classical method
        disagree most, or the model is least sure (``vexel.train.suggest``), away from the training
        regions already drawn; shown as dashed boxes. ``add_suggested_region`` makes one a region."""
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.annotate import classical_labels, classical_params
        from vexel.train.suggest import suggest

        from qtpy.QtWidgets import QApplication

        if self.ms is None or self.image is None:
            return []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = measure_io.processed(self.ms, self.image)
            img = np.asarray(res.seg, np.float32)
            crop = self.ms.image.get("crop_rows")
            if crop:
                img = img[:crop]
            roi = next((r for r in self._rois()), None)
            base = classical_labels(img, classical_params(roi) if roi is not None else self._recipe_params())
            ref = self.seg_model.currentData() or self._particle_model()
            other = prob = None
            how = "model"
            if ref:
                from vexel.plugins import load_model
                from vexel.train.evaluate import model_instances

                m = load_model(ref)
                other = model_instances(m, img, pixel_size=getattr(self.ms.scale, "pixel_size", None))
                if hasattr(m, "predict") and other.shape == img.shape[-2:]:
                    prob = m.predict(img)[0]
            else:  # no model yet: a second classical opinion (the plain grey threshold, as 检查漏圈 uses)
                from vexel.packs.sem.analysis import RECIPES
                from vexel.packs.sem.objects import particles

                cp = RECIPES["particles"].resolve({k: v for k, v in (roi.params if roi is not None else self._recipe_params()).items() if k != "model"})
                other = particles(img, feature=cp["feature"], split=True, min_diameter=cp["min_diameter"])["labels"]
                how = "threshold"
            avoid = [tuple(int(v) for v in (r.region or [])) for r in self._rois() if r.region]
            self.suggestions = suggest(base, other, prob=prob, k=k, avoid=avoid)
        finally:
            QApplication.restoreOverrideCursor()
        self.view.show_suggestions([list(b[:4]) for b in self.suggestions])
        if not self.suggestions:
            self.say(tr("没有找到明显值得标注的地方：模型和经典方法在这张图上基本一致"))
        else:
            who = tr("模型和经典方法") if how == "model" else tr("两种经典方法")
            self.say(tr(f"虚线框是建议标注的 {len(self.suggestions)} 个区域（{who}分歧最大的地方）：点“加为训练区域”或自己框选"))
        self._suggest_add_btn_update()
        return self.suggestions

    def add_suggested_region(self, i: int = 0) -> Any:
        """The ``i``-th suggested box becomes a training region."""
        if not self.suggestions or i >= len(self.suggestions):
            return None
        x0, y0, x1, y1 = self.suggestions[i][:4]
        self.suggestions = self.suggestions[:i] + self.suggestions[i + 1 :]
        self.view.show_suggestions([list(b[:4]) for b in self.suggestions])
        self._suggest_add_btn_update()
        if self.seg_page_name != "train":
            self.set_seg_page("train")
        return self.add_training_roi([float(x0), float(y0), float(x1), float(y1)])

    def _suggest_add_btn_update(self) -> None:
        if hasattr(self, "roi_suggest_add_btn"):
            self.roi_suggest_add_btn.setVisible(bool(self.suggestions))
            self.roi_suggest_add_btn.setText(tr(f"加为训练区域（{len(self.suggestions)}）"))

    def keep_trained_model(self) -> str | None:
        """保存模型: the newest trained model becomes 我的模型 (even when it did not beat the classical
        method on the held-back regions: the person looked at the result and wants it)."""
        from vexel.ui.train_panel import enable

        res = self.last_training
        if not res:
            return None
        enable(res["ref"])
        self._pmodel = False
        self._models_changed()
        self.select_seg_model(res["ref"])
        self.train_outcome_text.setText(self.train_outcome_text.text() + "<br>" + tr("已保存为我的模型"))
        self.keep_model_btn.setEnabled(False)
        self.say(tr("已保存为我的模型"))
        return res["ref"]

    # training regions -----------------------------------------------------------------------

    def _rois(self) -> list[Any]:
        from vexel.packs.sem.annotate import train_rois

        return train_rois(self.ms) if self.ms is not None else []

    def _has_training_data(self) -> bool:
        """At least MIN_TRAIN_ROIS usable training regions (complete, or partial: some particles
        and some painted background), one of them complete (only complete ones are held back)."""
        from vexel.packs.sem.annotate import usable

        if self.ms is None:
            return False
        use = [usable(r) for r in self._rois()]
        return sum(bool(u) for u in use) >= self.MIN_TRAIN_ROIS and "complete" in use

    # -- particle classes & ground truth outlines: implemented in SemTrainMixin (vexel.ui.sem.train_controller) --

    def _update_tool_settings(self, tool: str) -> None:
        """Only the settings of the tool in use: the count category for counting, width and edge
        definition for line profiles."""
        form = self.meas_form
        form.setRowVisible(self.category, tool == "point")
        for w in (self.profile_width, self.edge_method, self.edge_level):
            form.setRowVisible(w, tool == "profile")

    def _update_tabs(self, show_processing: bool | None = None) -> None:
        """Image processing shows when it is asked for (视图 → 图像处理) or the record has
        processing steps; 3D as a preview (``_update_3d_tab``)."""
        ms = getattr(self, "ms", None)
        has_steps = ms is not None and bool(ms.processing.steps)
        want = self.processing_act.isChecked() if show_processing is None else show_processing
        if has_steps and not self.processing_act.isChecked():
            self.processing_act.blockSignals(True)
            self.processing_act.setChecked(True)
            self.processing_act.blockSignals(False)
            want = True
        self.tabs.setTabVisible(TAB_PROCESSING, bool(want or has_steps))
        if not (want or has_steps) and self.tabs.currentIndex() == TAB_PROCESSING:
            self.tabs.setCurrentIndex(TAB_MEASURE)
        if show_processing:
            self.tabs.setCurrentIndex(TAB_PROCESSING)
        self._update_3d_tab()

    def _profile_params(self) -> dict[str, Any]:
        return {"width": int(self.profile_width.value()), "method": self.edge_method.currentData(), "level": self.edge_level.value() / 100}

    def _shape_done(self, tool: str, points: list[list[float]]) -> None:
        if tool in ("hprofile", "box_lower", "box_upper"):
            self._tilt_shape(tool, points)
            return
        if tool in ("example_yes", "example_no"):
            self.add_example(points[0], tool == "example_yes")
            return
        if tool.startswith("fix_"):
            pts = [(float(x), float(y)) for x, y in points]
            edit = {"fix_delete": {"kind": "delete", "at": pts[0]}, "fix_merge": {"kind": "merge", "points": pts},
                    "fix_split": {"kind": "split", "line": pts}, "fix_draw": {"kind": "add", "polygon": pts, "source": "drawn"},
                    "fix_erase": {"kind": "erase", "polygon": pts}, "fix_classify": {"kind": "classify", "at": pts[0], "cls": self.current_class()},
                    "fix_confirm": {"kind": "confirm", "at": pts[0]}}[tool]  # fmt: skip
            self.add_particle_edit(edit)
            if tool == "fix_confirm":
                self.show_unreviewed()
            return
        if tool == "crop":
            self.set_tool("pan")
            self.set_databar(points[0][1])
            return
        if tool == "region":
            self.set_tool("pan")
            (x0, y0), (x1, y1) = points
            self.set_region([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
            return
        if tool == "train_roi":
            (x0, y0), (x1, y1) = points
            if abs(x1 - x0) < 16 or abs(y1 - y0) < 16:
                self.say(tr("区域太小：至少 16 × 16 像素"))
                return
            self.add_training_roi([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
            return
        if tool == "calibrate":
            self.set_tool("pan")
            length_px = float(np.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]))
            if length_px < 2:
                return
            text, ok = QInputDialog.getText(self, tr("比例尺长度"), tr(f"两点相距 {length_px:.1f} 像素。它代表的长度（例如 500 nm、2 µm）："))
            if ok and text.strip():
                (ax, ay), (bx, by) = points
                if abs(by - ay) <= max(2.0, 0.02 * length_px):  # along a horizontal bar: keep its ends, to drag later
                    self.apply_manual(bar_length=text, bar_ends=(min(ax, bx), max(ax, bx), (ay + by) / 2))
                else:
                    self.apply_manual(bar_length=text, bar_px=length_px)
            return
        self.add_measurement(tool, points)

    def add_measurement(self, kind: str, points: list[list[float]], **kw: Any) -> Any:
        """Add one measurement (also used by tests and scripts); returns the item, or None if refused."""
        if self.ms is None:
            return None
        params: dict[str, Any] = dict(kw.pop("params", {}))
        if kind == "profile":
            params = {**self._profile_params(), **params}
        if kind == "point":
            kw.setdefault("category", self.category.currentText().strip())
        self._push_undo()
        try:
            item = self.ms.add(kind, points, params=params, **kw)
            from vexel.packs.sem.measure import compute

            res = self._processed()
            compute(item, self.ms.scale, res.analysis if res is not None else self.image, res.mask if res is not None else None)
        except ValueError as e:
            self._pop_undo()
            self.say(tr(f"无法测量：{e}"))
            return None
        self.tabs.setCurrentIndex(TAB_MEASURE)
        self._changed(select=item.id)
        return item

    def _point_moved(self, item_id: int, index: int, x: float, y: float) -> None:
        if self.ms is None:
            return
        self._push_undo()
        item = self.ms.get(item_id)
        pts = list(item.points)
        pts[index] = (float(x), float(y))
        item.points = pts
        self._changed(select=item_id)

    def _profile_settings_changed(self) -> None:
        """New profile settings apply to the selected profile (and to the next ones drawn)."""
        if self.ms is None or self.view.selected is None:
            return
        item = self.ms.get(self.view.selected)
        if item.kind != "profile":
            return
        self._push_undo()
        item.params = {**item.params, **self._profile_params()}
        self._changed(select=item.id)

    def delete_selected(self) -> None:
        if self.ms is None or self.view.selected is None:
            return
        self.delete_item(self.view.selected)

    def delete_item(self, item_id: int) -> None:
        """Delete one manual measurement (the ✕ on its row)."""
        if self.ms is None or item_id not in [i.id for i in self.ms.items]:
            return
        self._push_undo()
        self.ms.remove(item_id)
        self._changed(select=None)
        self.say(tr(f"已删除 #{item_id}（可撤销）"))

    def delete_all(self) -> None:
        """Delete every manual measurement of this image (undo brings them back)."""
        if self.ms is None or not self.ms.items:
            return
        n = len(self.ms.items)
        self._push_undo()
        for item_id in [i.id for i in self.ms.items]:
            self.ms.remove(item_id)
        self._changed(select=None)
        msg = tr(f"已删除全部 {n} 项测量")
        self.say(msg + tr("（可撤销）"))
        self.view.toast.show_message(msg, action_text=tr("撤销 (Ctrl+Z)"), on_action=self.undo)

    def clear_analyses(self) -> None:
        """One-click clear all segmentation results, live preview, examples and highlights."""
        if self.ms is None:
            return
        had_saved = bool(self.ms.analyses)
        had_temp = bool(self._preview_shapes or self._examples.get("yes") or self._examples.get("no") or self._pending_region)
        if not had_saved and not had_temp:
            return
        n = len(self.ms.analyses)
        self.clear_live_preview()
        self.clear_examples()
        self._clear_object_selection()
        self.set_region(None)
        if had_saved:
            self._push_undo()
            self.ms.analyses.clear()
            self._auto_key = None
            self._changed(select=None)
            msg = tr(f"已清空全部 {n} 项分割结果")
            self.say(msg + tr("（可撤销）"))
            self.view.toast.show_message(msg, action_text=tr("撤销 (Ctrl+Z)"), on_action=self.undo)
        else:
            self._set_buttons()
            self.view.toast.show_message(tr("已清除分割预览与标注"))

    def clear_all_results(self) -> None:
        """One-click clear EVERY measurement, segmentation result, prompt, ROI and overlay on this
        image while preserving the image itself and its calibration (single undo snapshot)."""
        if self.ms is None:
            return
        n_items = len(self.ms.items)
        n_auto = len(self.ms.analyses)
        had_temp = bool(
            self._preview_shapes
            or self._pending_region
            or self._examples.get("yes")
            or self._examples.get("no")
            or self._prompt is not None
            or self._brush is not None
        )
        if not n_items and not n_auto and not had_temp:
            return
        self.clear_live_preview()
        self.clear_examples()
        self._clear_object_selection()
        if self._prompt is not None:
            self._prompt = None
            self.view.show_prompt(None)
        if self._brush is not None:
            self._brush = None
            self.view.show_brush(None)
        self.set_region(None)
        self.view.cancel()
        if n_items or n_auto:
            self._push_undo()
            for item_id in [i.id for i in self.ms.items]:
                self.ms.remove(item_id)
            self.ms.analyses.clear()
            self._auto_key = None
            self._changed(select=None)
            msg = tr(f"已清空本图全部结果与标注（测量 {n_items} 项、分割 {n_auto} 项）")
            self.say(msg + tr("（可撤销）"))
            self.view.toast.show_message(msg, action_text=tr("撤销 (Ctrl+Z)"), on_action=self.undo)
        else:
            self.view.highlight(None)
            self._set_buttons()
            self.view.toast.show_message(tr("已清空本图全部临时叠加层"))

    def _name_edited(self, cell: QTableWidgetItem) -> None:
        if self.ms is None or cell.column() != 3 or self._filling:
            return
        item_id = int(self.table.item(cell.row(), 0).text())
        item = self.ms.get(item_id)
        if item.name != cell.text():
            self._push_undo()
            item.name = cell.text()
            self._changed(select=item_id)

    # -- undo, redo, autosave -------------------------------------------------------------------

    def _push_undo(self, label: str = "") -> None:
        if self.ms is not None:
            self._cmd_stack.push(self.ms.model_dump_json(), label=label)

    def _pop_undo(self) -> None:
        self._cmd_stack.pop_last()

    def undo(self) -> None:
        if self.ms is None:
            return
        prev = self._cmd_stack.undo(self.ms.model_dump_json())
        if prev is not None:
            self._restore_snapshot(prev)

    def redo(self) -> None:
        if self.ms is None:
            return
        nxt = self._cmd_stack.redo(self.ms.model_dump_json())
        if nxt is not None:
            self._restore_snapshot(nxt)

    def _restore_snapshot(self, raw_json: str) -> None:
        from vexel.packs.sem.measure import MeasurementSet

        self.ms = MeasurementSet.model_validate_json(raw_json)
        self.tilt_on.blockSignals(True)
        self.tilt.blockSignals(True)
        self.tilt_on.setChecked(bool(self.ms.scale.tilt))
        self.tilt.setEnabled(bool(self.ms.scale.tilt))
        if self.ms.scale.tilt:
            self.tilt.setValue(self.ms.scale.tilt)
        self.tilt_on.blockSignals(False)
        self.tilt.blockSignals(False)
        self._changed(select=None, record=False)

    def _changed(self, select: int | None = -1, record: bool = True) -> None:
        from vexel.packs.sem import measure_io

        if self.ms is not None:
            measure_io.autosave(self.ms)
        self._refresh(select)

    # -- display ---------------------------------------------------------------------------

    _filling = False

    def _refresh(self, select: int | None = -1) -> None:
        if self.ms is not None:  # particle models trained at a fixed pixel size resample this image (Q6)
            from vexel.packs.sem.analysis import PIXEL_SIZE

            PIXEL_SIZE.set(getattr(self.ms.scale, "pixel_size", None))
        self._image_layer_note()
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.measure import KIND_NAMES, compute_all

        if select == -1:
            select = self.view.selected
        if self.ms is None:
            self.table.setRowCount(0)
            self.view.draw([], None)
            self._set_buttons()
            return
        if select is not None and select not in [i.id for i in self.ms.items]:
            select = None
        res = self._processed()
        values = compute_all(self.ms, res.analysis if res is not None else self.image, res.mask if res is not None else None)
        self.values = {v["id"]: v for v in values}
        shapes = measure_io._shapes(self.ms, values)
        self.view.draw([(item.id, *shape) for item, shape in zip(self.ms.items, shapes)], select)
        picked = next((shape for item, shape in zip(self.ms.items, shapes) if item.id == select), None)
        if picked is not None:
            self.view.highlight((picked[0], picked[1]), "measure")
        elif self.view._highlight_layer == "measure":
            self.view.highlight(None)
        sel_item = self.ms.get(select) if select is not None else None
        self.view.show_handles(select, list(sel_item.points) if sel_item is not None else None)
        unit, f = measure_io.display_unit(self.ms)
        self._filling = True
        self.table.setRowCount(len(self.ms.items))
        for row, item in enumerate(self.ms.items):
            v = self.values[item.id]
            label = measure_io.label_of(v, unit, f).split(" ", 1)
            result = v.get("error") or (label[1] if len(label) > 1 else "")
            if "error" not in v and v.get("circularity") is not None and item.kind in ("polygon", "wand"):
                result += " · " + tr(f"圆度 {v['circularity']:.2f}")
            cells = [str(item.id), tr(KIND_NAMES.get(item.kind, item.kind)), result, item.name]
            for col, text in enumerate(cells):
                cell = QTableWidgetItem(text)
                if col != 3:
                    cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, col, cell)
            self.table.setCellWidget(row, 4, self._row_delete(lambda _c=False, i=item.id: self.delete_item(i), tr(f"删除 #{item.id}")))
            if item.id == select:
                self.table.selectRow(row)
        if select is None:
            self.table.clearSelection()
        self._filling = False
        n = len(self.ms.items)
        unit_note = "" if self.ms.scale.pixel_size else tr("（未标定：以像素为单位）")
        tilt_note = tr(f"；倾斜校正 {self.ms.scale.tilt:.1f}°") if self.ms.scale.tilt else ""
        self.summary.setText(tr(f"{n} 项测量{unit_note}{tilt_note}。自动保存，重新打开这张图时恢复。") if n else tr(f"还没有测量{unit_note}。"))
        self._show_item_detail(self.values.get(select) if select is not None else None, unit, f)
        self._show_profile(self.values.get(select) if select is not None else None, unit, f)
        self._refresh_auto(res, unit, f)
        self._refresh_tilt()
        self._fill_steps()
        self._set_buttons()

    @staticmethod
    def _row_delete(slot: Any, tip: str) -> Any:
        from qtpy.QtWidgets import QToolButton

        b = QToolButton()
        b.setObjectName("rowDelete")
        b.setText("✕")
        b.setToolTip(tip)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(slot)
        return b

    def _show_item_detail(self, v: dict[str, Any] | None, unit: str, f: float) -> None:
        """The selected measurement's common values: for an outline its area, perimeter,
        circularity and equivalent diameter; for a line its length and angle; and so on."""
        from vexel.packs.sem.measure_io import num

        if not v or "error" in v:
            self.item_detail.hide()
            return
        rows: list[tuple[str, str]] = []
        L = lambda key: f"{num(v[key] / f)} {unit}"  # noqa: E731
        if v.get("area") is not None:
            rows.append((tr("面积"), f"{num(v['area'] / f**2)} {unit}²"))
        if v.get("perimeter") is not None:
            rows.append((tr("周长"), L("perimeter")))
        if v.get("circularity") is not None:
            rows.append((tr("圆形度"), f"{v['circularity']:.3f}"))
        if v.get("eq_diameter") is not None:
            rows.append((tr("等效圆直径"), L("eq_diameter")))
        if v.get("diameter") is not None:
            rows.append((tr("直径"), L("diameter")))
        if v.get("major") is not None:
            rows += [(tr("长轴"), L("major")), (tr("短轴"), L("minor")), (tr("长短轴比"), f"{v['major'] / max(v['minor'], 1e-30):.3f}")]
        if v.get("length") is not None:
            rows.append((tr("长度"), L("length")))
        if v.get("angle") is not None:
            rows.append((tr("角度"), f"{v['angle']:.2f}°"))
        if v.get("count") is not None:
            rows.append((tr("数量"), str(v["count"])))
        if v.get("cx") is not None and v.get("cy") is not None:
            rows.append((tr("中心"), f"({num(v['cx'] / f)}, {num(v['cy'] / f)}) {unit}"))
        if not rows:
            self.item_detail.hide()
            return
        head = f"<b>#{v['id']}</b>" + (f" {v['name']}" if v.get("name") else "")
        body = "".join(f"<tr><td style='color:#8a8f98; padding-right:12px'>{k}</td><td><b>{val}</b></td></tr>" for k, val in rows)
        self.item_detail.setText(f"{head}<table>{body}</table>")
        self.item_detail.show()

    def _show_profile(self, v: dict[str, Any] | None, unit: str, f: float) -> None:
        if not v or v.get("kind") != "profile" or "error" in v:
            self.profile_plot.hide()
            self.profile_info.setText("")
            return
        self.profile_plot.show()
        self.profile_plot.show_profile(v)
        num = __import__("vexel.packs.sem.measure_io", fromlist=["num"]).num
        definition = tr(f"阈值 {v['level']:.0%}") if v["method"] == "threshold" else dict(EDGE_METHODS)[v["method"]]
        lines = [tr(f"边缘定义：{definition}；找到 {len(v['edges'])} 个边缘")]
        if v.get("width_mean") is not None:
            lines.append(tr(f"线宽 {num(v['width_mean'] / f)} ± {num((v['width_sd'] or 0) / f)} {unit}（{len(v['widths'])} 条）"))
        if v.get("space_mean") is not None:
            lines.append(tr(f"间隔 {num(v['space_mean'] / f)} {unit}"))
        if v.get("pitch") is not None:
            lines.append(tr(f"周期 {num(v['pitch'] / f)} {unit}（自相关）") + (tr(f"；按边缘 {num(v['pitch_edges'] / f)} {unit}") if v.get("pitch_edges") else ""))
        if v.get("peak_spacing") is not None:
            lines.append(tr(f"峰间距 {num(v['peak_spacing'] / f)} {unit}"))
        self.profile_info.setText("\n".join(lines))

    def _select(self, item_id: int) -> None:
        if item_id >= 0:
            self.tabs.setCurrentIndex(TAB_MEASURE)
        self._refresh(None if item_id < 0 else item_id)

    def _table_selected(self) -> None:
        if self._filling:
            return
        rows = self.table.selectionModel().selectedRows()
        if rows:
            item_id = int(self.table.item(rows[0].row(), 0).text())
            if item_id != self.view.selected:
                self._refresh(item_id)

    # -- exports --------------------------------------------------------------------------

    def _export(self) -> None:
        if self.ms is None or self.path is None:
            return
        stem = self.path.with_suffix("").name + "_measurements"
        path, chosen = QFileDialog.getSaveFileName(self, tr("导出测量"), str(self.path.parent / stem),
                                                   tr("Excel (*.xlsx);;CSV (*.csv);;报告 HTML (*.html);;标注图 PNG (*.png);;标注图 SVG (*.svg);;测量记录 (*.json)"))  # fmt: skip
        if path:
            self.export(path)

    def export(self, path: str | Path) -> list[Path]:
        from vexel.packs.sem import measure_io

        path = Path(path)
        crop = self.cal.crop_rows if self.cal is not None else None
        suffix = path.suffix.lower()
        res = self._processed(block=True)
        if suffix == ".xlsx":
            out = [measure_io.export_xlsx(self.ms, self.image, path, result=res)]
            if self.tilt_result is not None:
                self._tilt_sheet(path)
        elif suffix == ".csv":
            out = measure_io.export_csv(self.ms, self.image, path, result=res)
        elif suffix == ".png":
            out = [measure_io.export_png(self.image, self.ms, path, crop_rows=crop, result=res)]
        elif suffix == ".svg":
            out = [measure_io.export_svg(self.image, self.ms, path, crop_rows=crop, result=res)]
        elif suffix == ".json":
            out = [self.ms.save(path)]
        elif suffix in (".html", ".htm"):
            from vexel.packs.sem.report import write_report

            out = [write_report(self.ms, self.image, path, tilt=self.tilt_result, result=res)]
        else:
            raise ValueError(f"unknown export type: {suffix}")
        self._audit(
            "export",
            reason=f"export {suffix}",
            after={"files": [p.name for p in out], "digest": self.ms.digest()},
        )
        self.say(tr("已导出：") + tr("、").join(p.name for p in out))
        return out

    def _bugreport(self) -> None:
        from qtpy.QtWidgets import QInputDialog

        if self.path is None:
            return
        note, ok = QInputDialog.getMultiLineText(self, tr("诊断包"), tr("发生了什么？（可以不填）"))
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("保存诊断包"), str(self.path.with_name(self.path.stem + tr("_诊断包.zip"))), "Zip (*.zip)")
        if path:
            out = self.bugreport(path, note)
            self.say(tr(f"已保存诊断包：{out.name}（发送前可以解压查看）"))

    def bugreport(self, path: str | Path, note: str = "") -> Path:
        from vexel.bugreport import write_bundle

        if self.ms is not None:
            from vexel.packs.sem import measure_io

            measure_io.autosave(self.ms)
        return write_bundle(path, note=note, sem_images=[self.path] if self.path else [])

    def _load_record_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("载入测量记录"), str(self.path.parent if self.path else ""), tr("测量记录 (*.json)"))
        if path:
            self.load_record(path)

    def load_record(self, path: str | Path) -> bool:
        from vexel.packs.sem.measure import MeasurementSet

        try:
            ms = MeasurementSet.load(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, tr("无法载入"), str(e))
            return False
        if self.cal is not None and ms.image.get("sha256") and ms.image["sha256"] != self.cal.sha256:
            answer = QMessageBox.question(self, tr("不是同一张图"), tr(f"这份记录属于 {ms.image.get('file', '另一张图')}，不是当前图片。仍要载入它的测量吗？"))
            if answer != QMessageBox.StandardButton.Yes:
                return False
            ms.image = self.ms.image if self.ms is not None else ms.image
        self._push_undo()
        keep_scale = self.ms.scale if self.ms is not None else ms.scale
        self.ms = ms
        self.ms.scale = keep_scale  # values follow the calibration in force for this image
        self._changed(select=None)
        return True


    # -- automatic measurements ----------------------------------------------------------------

    def _add_recipe_tile(self, name: str) -> None:
        """A method as a tile: an icon of the image it is for and what it measures, and its short name."""
        from qtpy.QtCore import QSize
        from qtpy.QtWidgets import QToolButton

        from vexel.ui.recipe_icons import recipe_icon

        pr = self._preset(name)
        label = tr(pr.label)
        short = tr(pr.short) if pr.short else label.split("（")[0].split(" (")[0]
        b = QToolButton()
        b.setObjectName("recipeTile")
        b.setCheckable(True)
        b.setIcon(recipe_icon(name, pr.recipe))
        b.setIconSize(QSize(32, 32))
        b.setText(short)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        b.setToolTip(f"<b>{label}</b><br>" + self._preset_help(pr).replace("\n", "<br>"))
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        b.clicked.connect(lambda _c=False, n=name: self.choose_method(n))
        n = len(self.recipe_tile)
        self._tile_grid.addWidget(b, n // 4, n % 4)
        self._tile_group.addButton(b)
        self.recipe_tile[name] = b

    def _preset(self, key: str | None = None) -> Any:
        """The preset shown in the panel (or ``key``): a recipe with its settings and preprocessing."""
        from vexel.packs.sem.analysis import PRESETS, RECIPES, Preset

        key = key if key is not None else self.recipe.currentData()
        if key in PRESETS:
            ad = self._adaptation(key)
            return ad.preset if ad is not None else PRESETS[key]
        return Preset(key, RECIPES[key].label, key)  # a preview method in a record made with it

    # -- advanced mode and workflows adjusted to the image ----------------------------------------

    @staticmethod
    def _advanced() -> bool:
        """专家模式: every step's settings shown and editable (off: models, adjusted workflows, corrections)."""
        return bool(_config().get("sem_advanced", False))

    @staticmethod
    def _auto_adapt() -> bool:
        return bool(_config().get("sem_auto_adapt", True))

    def _apply_advanced(self) -> None:
        adv = self._advanced()
        if hasattr(self, "train_quality"):
            self.train_quality.setVisible(adv)
        if hasattr(self, "proc_expert"):
            self.proc_expert.setVisible(adv)
        if getattr(self, "_auto_widgets", None) is not None and hasattr(self, "advanced_btn"):
            self._mark_params()

    def _image_profile(self) -> Any:
        """Brightness, contrast and noise of the image segmentation works on (cached per result)."""
        from vexel.packs.sem.adapt import profile

        res = self.result
        if res is None or self.ms is None:
            return None
        key = ("image-profile", self._result_key)
        if key not in self._adapt_cache:
            crop = self.ms.image.get("crop_rows")
            seg, m = res.seg, res.mask
            self._adapt_cache[key] = profile(seg[:crop] if crop else seg, (m[:crop] if crop else m) if m is not None else None)
        return self._adapt_cache[key]

    def _image_appearance(self) -> Any:
        """How the particles look (``appearance.Appearance``) on the micrograph segmentation works
        on (without the data bar; cached per result), or None."""
        from vexel.packs.sem.appearance import appearance

        res = self.result
        if res is None or self.ms is None:
            return None
        key = ("image-appearance", self._result_key)
        if key not in self._adapt_cache:
            crop = self.ms.image.get("crop_rows")
            seg, m = res.seg, res.mask
            try:
                self._adapt_cache[key] = appearance(seg[:crop] if crop else seg, mask=(m[:crop] if crop else m) if m is not None else None)
            except Exception:  # noqa: BLE001 - the appearance is optional
                self._adapt_cache[key] = None
        return self._adapt_cache[key]

    def _adaptation(self, key: str) -> Any:
        """The preset ``key`` adjusted to this image (``adapt.Adapted``), or None (switched off, no image)."""
        from vexel.packs.sem.adapt import adapt
        from vexel.packs.sem.analysis import PRESETS

        if not self._auto_adapt() or self.result is None or self.ms is None:
            return None
        ck = ("preset", key, self._result_key)
        if ck not in self._adapt_cache:
            if len(self._adapt_cache) > 64:
                self._adapt_cache.clear()
            try:
                app = (self._image_appearance() or False) if PRESETS[key].recipe == "particles" else None
                self._adapt_cache[ck] = adapt(PRESETS[key], self.result.seg, prof=self._image_profile(), app=app)
            except ValueError:
                self._adapt_cache[ck] = None
        return self._adapt_cache[ck]

    def _show_workflow(self, pr: Any) -> None:
        """One line: the workflow's steps in order, and how many settings were adjusted to the image
        (the changes and the image's measurements behind the ⓘ)."""
        from vexel.packs.sem.analysis import RECIPES
        from vexel.packs.sem.process import OPS

        if pr is None or not hasattr(self, "workflow_label"):
            return
        if not self._method_chosen:
            self.workflow_label.setText(tr("工作流：先在上面选择一种方法"))
            self.workflow_info.set_text(tr("打开图片时不预选方法，也不在图上预览：点一个方法图标后才显示它的工作流和实时预览。"))
            return
        whole = [tr(OPS[s.op].label) for s in self.ms.processing.active() if s.op in OPS and OPS[s.op].role != "display"] if self.ms else []
        own = [tr(OPS[s.op].label) for s in self._prep_steps() if s.enabled and s.op in OPS]
        steps = ([tr("整图：") + " + ".join(whole)] if whole else []) + own + [tr(RECIPES[pr.recipe].label)]
        ad = self._adaptation(self.recipe.currentData()) if self.recipe.currentData() else None
        n = len(ad.changes) if ad is not None else 0
        self.workflow_label.setText(tr("工作流：") + " → ".join(steps) + (tr(f" · 已按这张图调整 {n} 项") if n else ""))
        lines = []
        if ad is not None:
            lines.append(tr("这张图：") + tr(ad.profile.describe()))
            lines += ["• " + tr(c.text()) for c in ad.changes] or [tr("预设的参数已适合这张图，没有调整。")]
        elif not self._auto_adapt():
            lines.append(tr("按图像自动调整已关闭（视图菜单）。"))
        lines.append(tr("分割在“预处理”这一步处理后的图上进行，再依次执行这个方法自己的预处理。")
                     + ("" if self._advanced() else tr("要查看或修改每一步的参数，打开 视图 → 专家模式。")))  # fmt: skip
        self.workflow_info.set_text("\n".join(lines))

    # -- choosing a workflow --------------------------------------------------------------------------

    _method_chosen = False  # the person picked a method for this image (nothing is preselected or previewed before)

    def _unchoose_method(self) -> None:
        """A newly opened image: no method selected, no preview on the picture."""
        self._method_chosen = False
        self._picked = False
        if hasattr(self, "_tile_group"):
            self._tile_group.setExclusive(False)
            for b in self.recipe_tile.values():
                b.setChecked(False)
            self._tile_group.setExclusive(True)
        self.clear_live_preview()
        if hasattr(self, "run_btn"):
            self.run_btn.setEnabled(False)
        if hasattr(self, "workflow_label"):
            self.workflow_label.setText(tr("工作流：先在上面选择一种方法"))
        if hasattr(self, "train_outcome"):
            self.train_outcome.hide()
            self.model_step.hide()
            self.seg_page_name = "segment"
            self.seg_page.show()
            self.train_page.hide()
            self.seg_page_btn.setChecked(True)

    def _ask(self, title: str, text: str) -> bool:
        """A yes/no question (tests replace it)."""
        return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes

    def _results_of(self, key: str) -> list[Any]:
        """Automatic measurements made with workflow ``key`` (training regions are not results)."""
        if self.ms is None:
            return []
        return [a for a in self.ms.analyses if a.preset == key and a.purpose != "train"]

    def choose_method(self, key: str) -> bool:
        """The person picks workflow ``key`` (a tile). Switching away from a workflow that has
        results - its preview on the picture, or measurements already run with it - first asks
        whether to remove them; "no" keeps the old workflow selected."""
        from vexel.packs.sem.analysis import PRESETS

        old = self.recipe.currentData() if self._method_chosen else None
        if old is not None and old != key:
            done = self._results_of(old)
            preview = bool(self._preview_shapes or self.live_result is not None)
            if done or preview:
                what = ([tr("图上的实时预览")] if preview else []) + ([tr(f"{len(done)} 项已运行的分割")] if done else [])
                name_old = tr(PRESETS[old].label) if old in PRESETS else old
                name_new = tr(PRESETS[key].label) if key in PRESETS else key
                if not self._ask(tr("切换工作流"), tr(f"切换到“{name_new}”会移除“{name_old}”的结果：") + tr("、").join(what) + tr("。继续吗？（可撤销）")):
                    if old in self.recipe_tile:
                        self.recipe_tile[old].setChecked(True)
                    return False
                self.clear_live_preview()
                if done:
                    self._push_undo()
                    ids = {a.id for a in done}
                    self.ms.analyses = [a for a in self.ms.analyses if a.id not in ids]
                    self._shown_spec = None
                    self._changed()
                self.say(tr(f"已移除“{name_old}”的结果（可撤销）"))
        self._picked = True
        self._method_chosen = True
        i = self.recipe.findData(key)
        if i == self.recipe.currentIndex():
            self._show_recipe()  # the same method as shown before nothing was chosen: show it and preview
        else:
            self.recipe.setCurrentIndex(i)
        if hasattr(self, "nav_bar"):
            self._update_nav()  # 下一步 now runs this method
        return True

    def _cur_recipe(self) -> str:
        return self._preset().recipe

    @staticmethod
    def _preset_help(pr: Any) -> str:
        """What the preset measures and, when it has any, what it does to the image first (translated)."""
        from vexel.packs.sem.analysis import RECIPES

        return tr(RECIPES[pr.recipe].help) + (("\n" + tr(pr.help)) if pr.help else "")

    def _show_recipe(self) -> None:
        from vexel.packs.sem.analysis import RECIPES

        name = self.recipe.currentData()
        if name not in self.recipe_tile and hasattr(self, "_tile_grid"):
            self._add_recipe_tile(name)  # a preview method in a record made with it
        if self._method_chosen and name in self.recipe_tile and not self.recipe_tile[name].isChecked():
            self.recipe_tile[name].setChecked(True)
        self.run_btn.setEnabled(self._method_chosen)
        pr = self._preset()
        self._shown_preset = pr
        rec = RECIPES[pr.recipe]
        self._want_preview()
        self.recipe_info.set_text(self._preset_help(pr))
        while self.auto_form.rowCount():
            self.auto_form.removeRow(0)
        self._auto_widgets = {}
        self._auto_labels: dict[str, QLabel] = {}
        for prm in rec.params:
            w = _param_widget(prm, pr.params.get(prm.name, prm.default))
            self._auto_widgets[prm.name] = (prm, w)
            lab = QLabel(tr(prm.label))
            lab.setWordWrap(True)
            self._auto_labels[prm.name] = lab
            self.auto_form.addRow(with_info(lab, prm.help)[0] if prm.help else lab, w)
            for sig in ("currentIndexChanged", "toggled", "valueChanged"):
                if hasattr(w, sig):
                    getattr(w, sig).connect(lambda *_a: self._param_edited())
                    break
        self._build_prep(pr.steps())
        self._mark_params()
        self._sync_sam_refine()
        self._sync_seg_model()

    def _sync_sam_refine(self) -> None:
        """The “SAM 精修轮廓” box: shown for the particle methods when a SAM is imported, mirroring
        the method's ``refine_sam`` setting (also in expert mode's settings)."""
        from vexel.runtime.model_store import prompt_models, supported

        if not hasattr(self, "sam_refine"):
            return
        item = getattr(self, "_auto_widgets", {}).get("refine_sam")
        show = item is not None and supported() is None and bool(prompt_models())
        self.sam_refine.setVisible(show)
        if item is not None:
            self.sam_refine.blockSignals(True)
            self.sam_refine.setChecked(bool(item[1].isChecked()))
            self.sam_refine.blockSignals(False)

    def _sam_refine_toggled(self, on: bool) -> None:
        item = getattr(self, "_auto_widgets", {}).get("refine_sam")
        if item is not None and item[1].isChecked() != on:
            item[1].setChecked(on)  # the setting's own signal updates the preview

    def _show_relevant_params(self) -> None:
        """Only the settings that matter for the chosen mode (the ring settings only for the ring
        mode, and so on)."""
        from vexel.packs.sem.analysis import relevant

        if not getattr(self, "_auto_widgets", None):
            return
        rec = self._cur_recipe()
        values = {n: _param_value(prm, w) for n, (prm, w) in self._auto_widgets.items()}
        for n, (_prm, w) in self._auto_widgets.items():
            self.auto_form.setRowVisible(w, relevant(rec, n, values))

    # -- the preset's preprocessing, before it segments ------------------------------------------

    def _build_prep(self, steps: list[Any]) -> None:
        """One row per preprocessing step: on/off, its settings, ✕; then a list to add one."""
        from qtpy.QtWidgets import QToolButton

        from vexel.packs.sem.process import OPS

        while self.prep_list.count():
            w = self.prep_list.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._prep_rows = []
        for i, st in enumerate(steps):
            op = OPS.get(st.op)
            if op is None:
                continue
            box = QFrame()
            box.setObjectName("prepStep")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(2)
            head = QHBoxLayout()
            cb = QCheckBox(f"{i + 1}. {tr(op.label)}")
            cb.setChecked(st.enabled)
            step_info = InfoButton()
            rm = QToolButton()
            rm.setObjectName("rowDelete")
            rm.setText("✕")
            rm.setToolTip(tr("去掉这一步"))
            rm.setAutoRaise(True)
            rm.clicked.connect(lambda _c=False, j=i: QTimer.singleShot(0, lambda: self._remove_prep(j)))
            head.addWidget(cb)
            head.addWidget(step_info)
            head.addStretch(1)
            head.addWidget(rm)
            bl.addLayout(head)
            step_info.inline_label = muted("")
            bl.addWidget(step_info.inline_label)
            step_info.set_text(tr(op.help) + (("\n" + tr(op.caution)) if op.caution else ""))
            form = QFormLayout()
            form.setContentsMargins(18, 0, 0, 0)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            widgets: dict[str, Any] = {}
            vals = op.resolve(st.params)
            for prm in op.params:
                w = _param_widget(prm, vals[prm.name])
                lab = QLabel(tr(prm.label))
                lab.setWordWrap(True)
                form.addRow(with_info(lab, prm.help)[0] if prm.help else lab, w)
                widgets[prm.name] = (prm, w)
                for sig in ("currentIndexChanged", "toggled", "valueChanged"):
                    if hasattr(w, sig):
                        getattr(w, sig).connect(lambda *_a: self._param_edited())
                        break
            bl.addLayout(form)
            cb.toggled.connect(lambda on, ws=widgets: ([w.setEnabled(on) for _p, w in ws.values()], self._param_edited()))
            for _p, w in widgets.values():
                w.setEnabled(st.enabled)
            self.prep_list.addWidget(box)
            self._prep_rows.append((st.op, cb, widgets))
        self.prep_empty.setVisible(not self._prep_rows)
        self.prep_add.blockSignals(True)
        self.prep_add.clear()
        self.prep_add.addItem(tr("＋ 添加预处理步骤…"), None)
        for name, op in OPS.items():
            if op.role in ("correct", "prep"):
                self.prep_add.addItem(tr(op.label), name)
        self.prep_add.setCurrentIndex(0)
        self.prep_add.blockSignals(False)

    def _prep_steps(self) -> list[Any]:
        """The panel's preprocessing (settings that differ from the step's defaults)."""
        from vexel.packs.sem.process import OPS, Step

        out = []
        for name, cb, widgets in getattr(self, "_prep_rows", []):
            d = OPS[name].defaults()
            vals = {k: _param_value(prm, w) for k, (prm, w) in widgets.items()}
            out.append(Step(op=name, params={k: v for k, v in vals.items() if v != d[k]}, enabled=cb.isChecked()))
        return out

    @staticmethod
    def _prep_key(steps: list[Any]) -> list[Any]:
        from vexel.packs.sem.process import OPS

        return [(s.op, s.enabled, OPS[s.op].resolve(s.params) if s.op in OPS else s.params) for s in steps]

    def _prep_add_chosen(self, index: int) -> None:
        from vexel.packs.sem.process import Step

        name = self.prep_add.itemData(index)
        if not name:
            return
        self._build_prep(self._prep_steps() + [Step(op=name)])
        self._param_edited()

    def _remove_prep(self, index: int) -> None:
        steps = self._prep_steps()
        if 0 <= index < len(steps):
            steps.pop(index)
            self._build_prep(steps)
            self._param_edited()

    def _default_text(self, prm: Any, value: Any = None) -> str:
        v = prm.default if value is None else value
        if prm.kind == "model":
            return tr("阈值（不用模型）")
        if prm.kind == "choice":
            return tr(dict(prm.choices).get(v, str(v)))
        if prm.kind == "bool":
            return tr("是") if v else tr("否")
        return f"{v:g}"

    def _mark_params(self) -> None:
        """Changed settings in bold with their default in the tooltip; the drawer's button
        says how many are changed."""
        self._show_relevant_params()
        pr = self._preset() if self._auto_widgets else None
        changed = {name for name, (prm, w) in self._auto_widgets.items() if _param_value(prm, w) != pr.params.get(name, prm.default)}
        prep_changed = pr is not None and self._prep_key(self._prep_steps()) != self._prep_key(pr.steps())
        self.prep_title.setText(tr("预处理") + (tr("（已改）") if prep_changed else ""))
        from vexel.ui.theme import colors

        self.prep_title.setStyleSheet("font-weight: 600;" + (f" color: {colors()['accent']};" if prep_changed else ""))
        for name, (prm, _w) in self._auto_widgets.items():
            lab = self._auto_labels[name]
            on = name in changed
            lab.setText(("● " if on else "") + tr(prm.label))
            lab.setStyleSheet(f"font-weight: 600; color: {colors()['accent']};" if on else "")
            lab.setToolTip(tr(f"默认：{self._default_text(prm, pr.params.get(name, prm.default))}"))
        n = len(changed) + int(prep_changed)
        adv = self._advanced()
        opened = self.advanced_btn.isChecked() and adv
        self.advanced_btn.setVisible(adv)
        self.auto_box.setVisible(opened)
        self._params_changed = n
        self._show_workflow(pr)
        self.advanced_btn.setText(("▾ " if opened else "▸ ") + tr("参数") + (tr(f"（{n} 项已改）") if n else tr("（默认值，可修改）")))
        self.reset_params_btn.setEnabled(bool(n))
        self._update_prep_summary()  # the 分割 page's summary names this method's own preprocessing

    def _param_edited(self) -> None:
        self._mark_params()
        self._sync_sam_refine()
        self._sync_seg_model()
        if not getattr(self, "_loading_params", False):
            self._live_timer.start()

    # -- live preview of the method and settings in the panel ---------------------------------

    _preview_thread: QThread | None = None
    _preview_job: Any = None
    _preview_again = False
    _preview_shapes: list[Any] = []
    live_result: Any = None  # the last preview (an analysis result), for tests and the panel

    def _previewing(self) -> bool:
        """Previews run on the preset side of the segmentation step, with 实时预览 on, and no
        recorded measurement selected (changes to that one recompute it instead)."""
        return (self.ms is not None and self.image is not None and self.live_on.isChecked() and self.seg_preset.isVisibleTo(self)
                and self.tabs.currentIndex() == TAB_AUTO and not getattr(self, "_loading_params", False) and self._method_chosen)  # fmt: skip

    def _want_preview(self) -> None:
        if hasattr(self, "live_on") and self._previewing():
            self._live_timer.start()

    def _live_update(self) -> None:
        if not self._live_apply():
            self.live_preview()

    def live_preview(self, wait: bool | None = None) -> Any:
        """Compute the panel's method, settings and region on this image (on a copy of the record)
        and draw the result over the picture; nothing enters the record."""
        if not self._previewing():
            return None
        from vexel.packs.sem import measure_io

        m = self.ms.model_copy(deep=True)
        m.analyses = []
        try:
            m.add_analysis(self._cur_recipe(), self._pending_region, prep=self._prep_steps(), preset=self.recipe.currentData(),
                           **self._recipe_params())  # type: ignore[arg-type]
        except ValueError as e:
            self._show_preview(None, str(e))
            return None
        self._preview_rev += 1
        rev = self._preview_rev
        if wait if wait is not None else self._sync:
            res = measure_io.analyses_of(m, self.image)
            return self._preview_ready(res[-1] if res else None, rev=rev)
        if self._preview_thread is not None:
            self._preview_again = True  # settings changed while computing: preempt when done
            return None
        self.preview_info.setText(tr("预览计算中…"))
        self.preview_info.show()
        self.task_bar.begin("preview", tr("正在预览：") + tr(self._preset().label) + (tr("（框选区域）") if self._pending_region else tr("（整张图）")))
        self._preview_thread = QThread()
        self._preview_job = _PreviewJob(m, self.image, rev)
        self._preview_job.moveToThread(self._preview_thread)
        self._preview_thread.started.connect(self._preview_job.run)
        # a bound method of the window, never a lambda: Qt then runs it in the window's thread (a
        # lambda would run in the worker's, where waiting for the worker aborts the program)
        self._preview_job.done.connect(self._preview_ready)
        self._preview_thread.start()
        return None

    def _preview_ready(self, res: Any, rev: int | None = None) -> Any:
        self.task_bar.end("preview")
        if self._preview_thread is not None:
            self._preview_thread.quit()
            self._preview_thread.wait()
            self._preview_thread, self._preview_job = None, None
        if self._preview_again:
            self._preview_again = False
            self.live_preview()
            return None
        if rev is not None and rev != self._preview_rev:
            return None  # stale superseded preview: discard
        if not self._previewing():
            self.clear_live_preview()
            return None
        if isinstance(res, Exception):
            self._show_preview(None, str(res))
            return None
        self._show_preview(res, res.error if res is not None and res.error else "")
        return res

    def _show_preview(self, res: Any, error: str) -> None:
        from vexel.packs.sem import measure_io

        self.live_result = None if error else res
        self._preview_shapes = list(res.shapes) if res is not None and not error else []
        self.view.show_analysis(self._auto_shapes() + self._preview_shapes)
        if error:
            self.preview_info.setText(tr("预览：") + tr(error))
        elif res is not None:
            unit, f = measure_io.display_unit(self.ms)
            vals = [(lab, v, kind) for k, lab, v, kind in res.summary if v is not None and k != "at_border" and not k.startswith("class_")]
            picked = [x for x in vals if x[2] == "count"][:1] + [x for x in vals if x[2] in ("length", "angle")][:2]
            nums = " · ".join(f"{tr(lab)} {self._fmt(v, kind, unit, f)}" for lab, v, kind in picked)
            self.preview_info.setText(tr("预览（未加入记录，点“运行”加入）：") + (nums or tr("没有结果")))
        self.preview_info.setVisible(bool(self.preview_info.text()))

    def clear_live_preview(self) -> None:
        """Take the preview off the picture (after 运行, or when leaving the preset side)."""
        self._preview_again = False
        self.live_result = None
        if hasattr(self, "preview_info"):
            self.preview_info.hide()
            self.preview_info.setText("")
        if self._preview_shapes:
            self._preview_shapes = []
            self.view.show_analysis(self._auto_shapes())

    def _live_apply(self, refresh: bool = True) -> bool:
        """Changed settings apply at once to the automatic measurement shown in the panel (the
        selected one) when it uses the same method."""
        if self.ms is None or self._shown_spec is None:
            return False
        spec = next((a for a in self.ms.analyses if a.id == self._shown_spec), None)
        new = self._recipe_params()
        prep = self._prep_steps()
        if spec is None or spec.recipe != self._cur_recipe() or (spec.params == new and self._prep_key(spec.prep) == self._prep_key(prep)):
            return False
        self._push_undo()
        spec.params = new
        spec.prep = prep
        spec.preset = self.recipe.currentData()
        if refresh:
            self._auto_select = spec.id
            self._changed()
        return True

    def reset_params(self) -> None:
        """The preset's own settings and preprocessing."""
        self._load_params(dict(self._preset().params))
        self._live_apply()

    def _load_params(self, params: dict[str, Any], recipe: str | None = None, prep: list[Any] | None = None, preset: str | None = None) -> None:
        """Show a method, its settings (those that differ from the recipe's defaults) and its
        preprocessing (None: the preset's) in the panel, without re-running anything."""
        from vexel.packs.sem.analysis import RECIPES

        self._loading_params = True
        try:
            target = None
            if preset and self.recipe.findData(preset) >= 0 and (recipe is None or self._preset(preset).recipe == recipe):
                target = preset
            elif recipe and recipe != self._cur_recipe():
                target = recipe
            if target and target != self.recipe.currentData():
                if self.recipe.findData(target) < 0 and target in RECIPES:  # a preview method in a record made with it
                    self.recipe.addItem(tr(RECIPES[target].label) + tr("（预览）"), target)
                self.recipe.setCurrentIndex(self.recipe.findData(target))
            for name, (prm, w) in self._auto_widgets.items():
                v = params.get(name, prm.default)
                if prm.kind in ("choice", "model"):
                    w.setCurrentIndex(max(0, w.findData(v)))
                elif prm.kind == "bool":
                    w.setChecked(bool(v))
                else:
                    w.setValue(v)
            self._build_prep(list(prep) if prep is not None else self._preset().steps())
        finally:
            self._loading_params = False
        self._mark_params()

    def _recipe_params(self) -> dict[str, Any]:
        out = {}
        for name, (prm, w) in self._auto_widgets.items():
            v = _param_value(prm, w)
            if v != prm.default:
                out[name] = v
        return out

    def set_region(self, region: list[float] | None) -> None:
        self._pending_region = region
        self.view.show_region(region)
        self._want_preview()
        if region:
            x0, y0, x1, y1 = region
            self.region_label.setText(tr(f"区域：x {x0:.0f}–{x1:.0f}，y {y0:.0f}–{y1:.0f}（{x1 - x0:.0f}×{y1 - y0:.0f} 像素）"))
        else:
            self.region_label.setText(tr("区域：整张图（信息栏以上）"))

    def run_analysis(self, recipe: str | None = None, region: list[float] | None | str = "pending", **params: Any) -> Any:
        """Add an automatic measurement (the panel's recipe, region and settings unless given) and run it."""
        if self.ms is None:
            return None
        recipe = recipe or self._cur_recipe()
        region = self._pending_region if region == "pending" else region
        panel = recipe == self._cur_recipe()  # the panel's preprocessing goes with its method
        params = params or (self._recipe_params() if panel else {})
        self.clear_live_preview()
        self._push_undo()
        try:
            spec = self.ms.add_analysis(recipe, region, prep=self._prep_steps() if panel else [], preset=self.recipe.currentData() if panel else "",
                                        **params)  # type: ignore[arg-type]
        except ValueError as e:
            self._pop_undo()
            QMessageBox.warning(self, tr("无法测量"), str(e))
            return None
        self.tabs.setCurrentIndex(TAB_AUTO)
        self._auto_select = spec.id
        self.set_region(None)
        self._changed()
        return next((a for a in self.analyses if a.spec.id == spec.id), None)

    _auto_select: int | None = None
    _plan_thread: QThread | None = None
    _plan_job: _PlanJob | None = None
    last_plan: Any = None

    def auto_plan(self, goal: str | None = None, *, accept: bool | None = None, wait: bool | None = None) -> Any:
        """Recognise the image and plan its measurement (tried first). The plan is shown with its
        reasons; it enters the record only when accepted (``accept``: decide without asking)."""
        from vexel.packs.sem.plan import memory_store

        if self.ms is None or self.image is None:
            return None
        if not self.seg_ai_btn.isChecked():
            self.set_seg_mode("ai")  # the plan card shows on the AI side
        kwargs = {"image": self.image, "cal": self.cal, "goal": self.goal.text().strip() if goal is None else goal, "scale": self.ms.scale,
                  "crop_rows": self.ms.image.get("crop_rows"), "base_steps": list(self.ms.processing.steps), "memory": memory_store()}  # fmt: skip
        self._plan_accept = accept
        if wait if wait is not None else self._sync:
            from vexel.packs.sem.plan import make_plan

            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                plan = make_plan(**kwargs)
                preview = plan_preview(plan, self.ms, self.image) if accept is None else None
            finally:
                QGuiApplication.restoreOverrideCursor()
            return self._plan_ready((plan, preview))
        if self._plan_thread is not None:
            return None
        self.plan_card.busy(tr("正在识别图像并试运行…"))
        self._plan_thread = QThread()
        self._plan_job = _PlanJob(kwargs, self.ms.model_copy(deep=True))
        self._plan_job.moveToThread(self._plan_thread)
        self._plan_thread.started.connect(self._plan_job.run)
        self._plan_job.done.connect(self._plan_ready)
        self._plan_job.failed.connect(self._plan_failed)  # a method: queued to the window's thread
        self._plan_thread.start()
        self._set_buttons()
        return None

    def _plan_failed(self, msg: str) -> None:
        self._end_plan()
        self.plan_card.set_plan(f"<b>{tr('自动规划')}</b>", "needs_user", [], [("✗", tr(f"规划失败：{msg}"))], [], False)

    def _calibration_failed(self, msg: str) -> None:
        self.state.setText(tr(f"标定失败：{msg}"))

    def _tilt_failed(self, msg: str, _key: str) -> None:
        self._end_tilt()
        self.tilt_info.setText(tr(f"无法重建：{msg}"))

    def _end_plan(self) -> None:
        if self._plan_thread is not None:
            self._plan_thread.quit()
            self._plan_thread.wait()
            self._plan_thread, self._plan_job = None, None
        self._set_buttons()

    def _plan_ready(self, result: Any) -> Any:
        """Show the plan on its card and its trial on the image; it enters the record only
        when accepted (``auto_plan(accept=...)`` decides without asking)."""
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import RECIPES
        from vexel.packs.sem.recognize import KIND_NAMES

        plan, preview = result if isinstance(result, tuple) else (result, None)
        self._end_plan()
        self.last_plan = plan
        self.plan_preview = preview
        if self._ai_generate:
            return self._ai_workflow_ready(plan)
        fp = plan.fingerprint
        usable = plan.recipe is not None and plan.status != "needs_user"
        who = tr("离线规则") if plan.planner == "rules" else (plan.model or plan.planner)
        what = tr(RECIPES[plan.recipe].label) if plan.recipe else tr("无")
        title = f"<b>{tr(KIND_NAMES.get(fp.kind, fp.kind))}</b> → <b>{what}</b><br><span style='color:#6b7280'>" + tr(
            f"识别置信度 {fp.confidence:.2f} · 规划：{who}") + "</span>"
        numbers = []
        if preview is not None and not preview.error and self.ms is not None:
            unit, f = measure_io.display_unit(self.ms)
            # the main count first, then the first two lengths or angles
            vals = [(lab, v, kind) for k, lab, v, kind in preview.summary if v is not None and k != "at_border" and not k.startswith("class_")]
            picked = [x for x in vals if x[2] == "count"][:1] + [x for x in vals if x[2] in ("length", "angle")][:2]
            numbers = [f"{tr(lab)} <b>{self._fmt(v, kind, unit, f)}</b>" for lab, v, kind in picked]
        best = plan.best
        checks: list[tuple[str, str]] = []
        if best is not None:
            checks += [("✗", tr(t)) for t in ([best.error] if best.error else []) + best.problems]
            checks += [("!", tr(t)) for t in best.warnings[:3]]
            if not checks:
                checks.append(("✓", tr("试运行通过全部检查")))
        reasons = [tr(r) for r in plan.reasons if not r.startswith("试运行通过")]
        self.plan_card.set_plan(title, plan.status, numbers, checks, reasons, usable)
        if preview is not None and not preview.error:
            self.view.show_analysis(self._auto_shapes() + preview.shapes)
        self.tabs.setCurrentIndex(TAB_AUTO)
        accept = self._plan_accept
        self._plan_accept = None
        if accept is not None:
            return self._decide_plan("accept" if accept else "dismiss")
        return plan

    _plan_accept: bool | None = None
    plan_preview: Any = None

    def _decide_plan(self, choice: str) -> Any:
        """accept: into the record; adjust: method, settings and region into the panel;
        dismiss: neither (remembered as not accepted)."""
        from vexel.packs.sem.plan import memory_store, remember

        plan = self.last_plan
        self.plan_card.hide()
        if plan is None or self.ms is None:
            return plan
        usable = plan.recipe is not None and plan.status != "needs_user"
        if choice == "accept" and usable:
            self._push_undo()
            spec = plan.apply(self.ms)
            remember(memory_store(), plan, True, str(self.path) if self.path else None)
            self.tabs.setCurrentIndex(TAB_AUTO)
            self._auto_select = spec.id
            self._changed()
            self.start_correcting(spec.id)
            return plan
        if choice == "adjust" and plan.recipe:
            from vexel.packs.sem.process import Step

            self.auto_list.setCurrentRow(-1)
            plan_prep = [s if isinstance(s, Step) else Step(**s) for s in plan.prep] if getattr(plan, "prep", None) else None
            self._load_params(plan.params, plan.recipe, prep=plan_prep)
            self.set_region(plan.region)
            self.advanced_btn.setChecked(True)
            self.set_seg_mode("preset")  # the plan's method and settings, ready to change
            self._train_hint = True
        elif usable:
            remember(memory_store(), plan, False)
        if choice == "dismiss":
            self.set_seg_mode("preset")  # the person picks the method themselves
            self._train_hint = True
        if self._train_hint:
            self.say(tr("运行后结果不满意，可以在“标注与训练”里标注颗粒、训练模型"))
            self._update_train_section()
        self.view.show_analysis(self._auto_shapes())
        return plan

    # -- correct by example ----------------------------------------------------------------

    def add_example(self, point: list[float], positive: bool) -> None:
        self._examples["yes" if positive else "no"].append([float(point[0]), float(point[1])])
        self.view.show_examples(self._examples["yes"], self._examples["no"])
        self.example_info.setText(tr(f"例子：这个 {len(self._examples['yes'])} 个，不是这个 {len(self._examples['no'])} 个"))
        self._set_buttons()

    def clear_examples(self) -> None:
        self._examples = {"yes": [], "no": []}
        self.view.show_examples([], [])
        self.example_info.setText("")
        self._set_buttons()

    def tune_examples(self, choose: int | None = None) -> list[Any]:
        """Search the selected measurement's settings for the clicked examples; show the best
        candidates side by side (``choose``: take that one without asking)."""
        from vexel.packs.sem.examples import tune

        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return []
        spec = self.ms.analyses[row]
        res = self._processed(block=True)
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cands = tune(res.seg, spec, self.ms.scale, [tuple(p) for p in self._examples["yes"]], [tuple(p) for p in self._examples["no"]],
                         mask=res.mask, crop_rows=self.ms.image.get("crop_rows"))  # fmt: skip
        except ValueError as e:
            QMessageBox.warning(self, tr("无法调整"), str(e))
            return []
        finally:
            QGuiApplication.restoreOverrideCursor()
        if choose is not None:
            if 0 <= choose < len(cands):
                self.choose_candidate(cands[choose])
            return cands
        self._candidates_dialog(cands, res)
        return cands

    def choose_candidate(self, cand: Any) -> None:
        from vexel.packs.sem.analysis import RECIPES

        row = self.auto_list.currentRow()
        spec = self.ms.analyses[row]
        defaults = {p.name: p.default for p in RECIPES[spec.recipe].params}
        self._push_undo()
        spec.params = {k: v for k, v in cand.params.items() if defaults.get(k) != v}
        self._shown_spec = None  # the panel shows the new settings
        self._auto_select = spec.id
        self.clear_examples()
        if self.example_btn.isChecked():
            self.example_btn.setChecked(False)
        self._changed()

    def _thumbnail(self, cand: Any, res: Any, width: int = 300) -> Any:
        from PIL import Image, ImageDraw
        from qtpy.QtGui import QImage, QPixmap

        img = Image.fromarray(res.display).convert("RGB")
        x0, y0, x1, y1 = cand.analysis.extra.get("region") or [0, 0, img.width, img.height]
        dr = ImageDraw.Draw(img)
        lw = max(1, img.width // 400)
        for kind, geom, colour, _a, label in cand.analysis.shapes:
            if kind in ("polygon", "polyline") and len(geom) >= 2 and not str(label).startswith("A"):
                dr.line([tuple(p) for p in geom] + ([tuple(geom[0])] if kind == "polygon" else []), fill=colour, width=lw)
        for x, y in self._examples["yes"]:
            dr.ellipse([x - 8, y - 8, x + 8, y + 8], outline="#16a34a", width=lw + 1)
        for x, y in self._examples["no"]:
            dr.line([x - 7, y - 7, x + 7, y + 7], fill="#dc2626", width=lw + 1)
            dr.line([x - 7, y + 7, x + 7, y - 7], fill="#dc2626", width=lw + 1)
        img = img.crop((int(x0), int(y0), int(x1), int(y1)))
        img.thumbnail((width, width))
        data = img.tobytes()
        q = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(q)

    def _candidates_dialog(self, cands: list[Any], res: Any) -> None:
        from qtpy.QtWidgets import QDialog, QDialogButtonBox

        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import RECIPES

        if not cands:
            QMessageBox.information(self, tr("按例子调整"), tr("没有找到符合例子的设置：再多点几个例子，或换一种方法"))
            return
        unit, f = measure_io.display_unit(self.ms)
        n_ex = len(self._examples["yes"]) + len(self._examples["no"])
        labels = {p.name: tr(p.label) for p in RECIPES[cands[0].analysis.spec.recipe].params}
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("按例子调整：选一个"))
        lay = QHBoxLayout(dlg)
        for i, c in enumerate(cands):
            col = QVBoxLayout()
            pic = QLabel()
            pic.setPixmap(self._thumbnail(c, res))
            col.addWidget(pic)
            main = next(((lab, v, kind) for _k, lab, v, kind in c.analysis.summary if kind in ("length", "ratio") and v is not None), None)
            lines = [tr(f"<b>符合 {c.satisfied}/{n_ex} 个例子</b>"), tr(f"对象 {len(c.analysis.objects)} 个")]
            if main:
                lines.append(f"{tr(main[0])}：{self._fmt(main[1], main[2], unit, f)}")
            changes = [f"{labels.get(k, k)} = {tr(str(c.params[k]))}" for k in c.changes]
            lines.append(tr("改动：") + ("，".join(changes) if changes else tr("无")))
            text = QLabel("<br>".join(lines))
            text.setWordWrap(True)
            col.addWidget(text)
            pick = QPushButton(tr("用这个"))
            if i == 0:
                pick.setObjectName("primary")
            pick.clicked.connect(lambda _c=False, cand=c: (self.choose_candidate(cand), dlg.accept()))
            col.addWidget(pick)
            lay.addLayout(col)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        close.rejected.connect(dlg.reject)
        lay.addWidget(close)
        self._candidates = dlg
        dlg.exec()

    # -- saved methods and batches: implemented in SemBatchMixin (vexel.ui.sem.batch_panel) --

    def _rerun_selected(self) -> None:
        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return
        spec = self.ms.analyses[row]
        if spec.recipe != self._cur_recipe():
            self.say(tr("所选自动测量用的是另一种方法：先在上方选同一方法"))
            return
        self._push_undo()
        spec.params = self._recipe_params()
        spec.prep = self._prep_steps()
        spec.preset = self.recipe.currentData()
        if self._pending_region:
            spec.region = self._pending_region
            self.set_region(None)
        self._auto_select = spec.id
        self._changed()

    def _delete_analysis(self) -> None:
        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return
        self._push_undo()
        self.ms.analyses.pop(row)
        self._changed()

    def _refresh_auto(self, res: Any, unit: str, f: float) -> None:
        from vexel.packs.sem.analysis import RECIPES, run

        if self.ms is None:
            return
        key = json.dumps([[a.model_dump() for a in self.ms.analyses], self._result_key, self.ms.scale.model_dump()], sort_keys=True, default=str)
        if key != self._auto_key:
            img = res.seg if res is not None else self.image  # the corrections plus the whole-image segmentation preprocessing
            mask = res.mask if res is not None else None
            # each measurement is recomputed only when its own settings, the processed image or the
            # scale changed: adding a measurement does not redo the others (on a 50 MP image each
            # takes seconds)
            crop = self.ms.image.get("crop_rows")
            base = json.dumps([self._result_key, self.ms.scale.model_dump(), crop], sort_keys=True, default=str)
            cache = getattr(self, "_an_cache", {})
            keys = [(base + json.dumps(spec.model_dump(), sort_keys=True, default=str), spec) for spec in self.ms.analyses]
            todo = [(k, spec) for k, spec in keys if k not in cache]
            pending = False
            if todo and not self._sync and img is not None and img.size > BACKGROUND_PIXELS:
                self._start_auto(todo, img, mask, crop)  # the list says "计算中…" until it is done
                pending = True
            else:
                QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    for i, (k, spec) in enumerate(todo):
                        if not self._sync:  # a test's synchronous run does not repaint
                            self.task_bar.begin("auto", tr("正在分割：") + _spec_name(spec), len(todo), repaint=True)
                            self.task_bar.progress("auto", i, len(todo))
                        cache[k] = run(spec, img, self.ms.scale, mask, crop)
                finally:
                    self.task_bar.end("auto")
                    QGuiApplication.restoreOverrideCursor()
            from vexel.packs.sem.analysis import Analysis

            self.analyses = [cache.get(k) or Analysis(spec=spec, extra={"pending": True}) for k, spec in keys]
            self._an_cache = {k: cache[k] for k, _ in keys if k in cache}
            if pending:
                key = None  # computed again when the job is done
            self._auto_key = key
            self.view.show_analysis(self._auto_shapes())
        want = self._auto_select
        row = self.auto_list.currentRow()
        self.auto_list.blockSignals(True)
        self.auto_list.clear()
        for an in self.analyses:
            text = f"A{an.spec.id} {tr(RECIPES[an.spec.recipe].label) if an.spec.recipe in RECIPES else an.spec.recipe}"
            if an.spec.purpose == "train":
                text = f"A{an.spec.id} {tr(an.spec.name) or tr('训练区域')}" + (" ✓" if an.spec.checked else "")
            main = next(((lab, v, kind) for k, lab, v, kind in an.summary if kind in ("length", "angle") and v is not None), None)
            if an.error:
                text += tr(f"：{an.error}")
            elif an.extra.get("pending"):
                text += tr("：计算中…")
            elif main:
                text += tr(f"：{tr(main[0])} {self._fmt(main[1], main[2], unit, f)}")
            self.auto_list.addItem(text)
        if want is not None:
            row = next((i for i, a in enumerate(self.analyses) if a.spec.id == want), row)
            self._auto_select = None
        self.auto_list.setCurrentRow(min(row, self.auto_list.count() - 1) if row >= 0 or want is not None else -1)
        self.auto_list.blockSignals(False)
        self._show_auto_detail(unit, f)

    @staticmethod
    def _fmt(v: Any, kind: str, unit: str, f: float) -> str:
        from vexel.packs.sem.measure_io import num

        if v is None:
            return "–"
        if kind == "length":
            return f"{num(v / f)} {unit}"
        if kind == "area":
            return f"{num(v / f**2)} {unit}²"
        if kind == "angle":
            return f"{v:.2f}°"
        if kind == "ratio":
            return f"{v:.3f}"
        return tr(str(v))

    _shown_spec: int | None = None

    def _show_auto_detail(self, unit: str | None = None, f: float | None = None) -> None:
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import objects_table

        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.analyses):
            self._shown_spec = None
            self.auto_summary.setText("")
            self.auto_notes.hide()
            self.auto_table.setRowCount(0)
            self.auto_table.setColumnCount(0)
            self.auto_chart.hide()
            self._update_fix_box()
            self._set_buttons()
            return
        if unit is None or f is None:
            unit, f = measure_io.display_unit(self.ms)
        an = self.analyses[row]
        if self._shown_spec != an.spec.id and self._live_timer.isActive():  # a setting was just changed: keep it
            self._live_timer.stop()
            if self._live_apply(refresh=False):
                QTimer.singleShot(0, lambda: self._changed())
        if self._shown_spec != an.spec.id:  # the panel shows the selected measurement's method and settings
            self._shown_spec = an.spec.id
            self._load_params(an.spec.params, an.spec.recipe, prep=list(an.spec.prep), preset=an.spec.preset)
        if an.error:
            self.auto_summary.setText(tr(f"无法测量：{an.error}"))
        else:
            head = f"<b>A{an.spec.id}</b>" + (tr(f"（区域 {an.extra.get('region')}）") if an.spec.region else tr("（整张图）"))
            values = [tr(f"{tr(lab)}：<b>{self._fmt(v, kind, unit, f)}</b>") for k, lab, v, kind in an.summary if v is not None]
            self.auto_summary_full.setText("<br>".join(values))  # every number under 详细结果
            lines = [head + "&nbsp; " + " · ".join(values[:3])]  # the panel: the first three on one line
            if an.spec.recipe in SYNTHETIC_ONLY:
                lines.append(f"<span style='color:#b45309'>{tr('这种测量只在合成图像上验收过：请与你们现有的测量结果对照后再使用')}</span>")
            elif an.spec.recipe in PREVIEW_RECIPES:
                lines.append(f"<span style='color:#b45309'>{tr('预览：新的测量，还没有在真实图像上验收')}</span>")
            self.auto_summary.setText("<br>".join(lines))
        self.auto_notes.setText("\n".join(f"• {tr(w)}" for w in an.warnings))
        self.auto_notes.setVisible(bool(an.warnings))
        df = objects_table([an], unit, f).drop(columns=["analysis", "recipe"], errors="ignore").head(500)
        deletable = an.spec.recipe == "particles" and not an.error
        if self.view._highlight_layer == "auto":
            self.view.highlight(None)
        self.auto_table.blockSignals(True)
        self.auto_table.clearSelection()
        self.auto_table.setRowCount(len(df))
        self.auto_table.setColumnCount(len(df.columns) + (1 if deletable else 0))
        self.auto_table.setHorizontalHeaderLabels([str(c) for c in df.columns] + ([""] if deletable else []))
        for i, r in enumerate(df.itertuples(index=False)):
            for j, val in enumerate(r):
                text = f"{val:.4g}" if isinstance(val, float) else str(val)
                self.auto_table.setItem(i, j, QTableWidgetItem(text))
            if deletable:
                self.auto_table.setCellWidget(i, len(df.columns), self._row_delete(lambda _c=False, k=i: self.delete_object(k), tr("删除这个颗粒（记为人工修正）")))
        if deletable:
            self.auto_table.horizontalHeader().setSectionResizeMode(len(df.columns), QHeaderView.ResizeMode.Fixed)
            self.auto_table.horizontalHeader().resizeSection(len(df.columns), 28)
        self.auto_table.blockSignals(False)
        self._fill_chart(an, unit, f)
        self._update_fix_box()
        self._set_buttons()

    # -- picking one object of a segmentation -------------------------------------------------

    def _shown_result(self) -> Any:
        row = self.auto_list.currentRow()
        an = self.analyses[row] if self.ms is not None and 0 <= row < len(self.analyses) else None
        return None if an is None or an.error or an.objects.empty else an

    def _object_pixel(self, an: Any, row: int) -> tuple[float, float] | None:
        obj = an.objects.iloc[row]
        if "x" not in obj or "y" not in obj:
            return None
        return float(obj["x"]) / self.ms.scale.sx, float(obj["y"]) / self.ms.scale.sy

    def _object_shape(self, an: Any, row: int) -> tuple[str, Any] | None:
        """The outline drawn for object ``row`` (the one whose label point is its centre)."""
        at = self._object_pixel(an, row)
        if at is None:
            return None
        best, dist = None, 3.0
        for kind, geom, _colour, anchor, _label in an.shapes:
            d = float(np.hypot(anchor[0] - at[0], anchor[1] - at[1]))
            if kind in ("polygon", "ellipse", "points") and d <= dist:
                best, dist = (kind, geom), d
        return best

    def _object_badge(self, an: Any, row: int) -> str:
        """Short callout badge for a segmented object (index + primary size)."""
        from vexel.packs.sem import measure_io

        if an is None or row < 0 or row >= len(an.objects):
            return ""
        obj = an.objects.iloc[row]
        parts = [f"#{row + 1}"]
        if self.ms is not None:
            unit, f = measure_io.display_unit(self.ms)
            for col, label in (("diameter", "直径"), ("equiv_diameter", "直径"), ("width", "宽"), ("thickness", "厚")):
                if col in obj and obj[col] is not None and not np.isnan(float(obj[col])):
                    parts.append(f"{tr(label)} {self._fmt(float(obj[col]), 'length', unit, f)}")
                    break
            if "circularity" in obj and obj["circularity"] is not None and not np.isnan(float(obj["circularity"])):
                parts.append(f"{tr('圆度')} {float(obj['circularity']):.2f}")
        return " · ".join(parts)

    def _object_at(self, x: float, y: float, *, max_shapes: int | None = None) -> int | None:
        """Return the object row index whose polygon contains (x, y), or None."""
        from skimage.measure import points_in_poly

        an = self._shown_result()
        if an is None or self.ms is None or "x" not in an.objects or "y" not in an.objects:
            return None
        if max_shapes is not None and len(an.shapes) > max_shapes:
            return None
        xs = an.objects["x"].to_numpy(float) / self.ms.scale.sx
        ys = an.objects["y"].to_numpy(float) / self.ms.scale.sy
        best: tuple[float, int] | None = None
        for kind, geom, _c, (ax, ay), _l in an.shapes:
            if kind != "polygon" or len(geom) < 3:
                continue
            pts = np.asarray(geom, float)
            if x < pts[:, 0].min() or x > pts[:, 0].max() or y < pts[:, 1].min() or y > pts[:, 1].max():
                continue
            if not points_in_poly([(x, y)], geom)[0]:
                continue
            d = np.hypot(xs - ax, ys - ay)
            i = int(np.argmin(d))
            if d[i] <= 3 and (best is None or _area(geom) < best[0]):
                best = (_area(geom), i)
        return best[1] if best is not None else None

    def _clear_object_selection(self) -> None:
        self._selected_objects.clear()
        self._hover_row = None
        self.view.show_hover_shape(None)
        if self.view._highlight_layer == "auto":
            self.view.highlight(None)
        if hasattr(self, "auto_table"):
            self.auto_table.blockSignals(True)
            self.auto_table.clearSelection()
            self.auto_table.blockSignals(False)

    def _highlight_selected_objects(self, *, centre: bool = False) -> None:
        an = self._shown_result()
        if an is None or not self._selected_objects:
            if self.view._highlight_layer == "auto":
                self.view.highlight(None)
            self._set_buttons()
            return
        ordered = sorted(r for r in self._selected_objects if 0 <= r < len(an.objects))
        shapes = [s for r in ordered if (s := self._object_shape(an, r)) is not None]
        if not shapes:
            self.view.highlight(None)
            self._set_buttons()
            return
        badge = (
            self._object_badge(an, ordered[0])
            if len(ordered) == 1
            else tr(f"已选 {len(ordered)} 个目标（M 合并 / Delete 删除）")
        )
        self.view.highlight(shapes[0], "auto", centre=centre, spotlight=True, extra_shapes=shapes[1:], badge=badge)
        self._set_buttons()

    def _object_picked(self) -> None:
        an = self._shown_result()
        rows = self.auto_table.selectionModel().selectedRows()
        if an is None or not rows or rows[0].row() >= len(an.objects):
            self._selected_objects.clear()
            if self.view._highlight_layer == "auto":
                self.view.highlight(None)
            self._set_buttons()
            return
        row = rows[0].row()
        if row not in self._selected_objects or len(self._selected_objects) <= 1:
            self._selected_objects = {row}
        self._highlight_selected_objects(centre=True)

    def _pick_object_at(self, x: float, y: float, multi: bool = False) -> None:
        """Click on a segmented object on the image: spotlight-highlight it (dimming others) and
        select its row in the results table. Shift+click toggles multi-selection."""
        an = self._shown_result()
        if an is None or self.tabs.currentIndex() not in (TAB_AUTO, TAB_MEASURE):
            return
        row = self._object_at(x, y)
        if row is None:
            if not multi and self._selected_objects:
                self._clear_object_selection()
                self._set_buttons()
            return
        if multi:
            if row in self._selected_objects:
                self._selected_objects.discard(row)
            else:
                self._selected_objects.add(row)
            self._highlight_selected_objects(centre=False)
            if row in self._selected_objects and row < self.auto_table.rowCount():
                self.auto_table.blockSignals(True)
                self.auto_table.selectRow(row)
                self.auto_table.scrollToItem(self.auto_table.item(row, 0))
                self.auto_table.blockSignals(False)
            return
        self._selected_objects = {row}
        if row < self.auto_table.rowCount():
            self.auto_table.selectRow(row)
            self.auto_table.scrollToItem(self.auto_table.item(row, 0))
        self._highlight_selected_objects(centre=False)

    def merge_selected_objects(self) -> Any:
        """Merge multi-selected segmented particle objects (shortcut M)."""
        an = self._shown_result()
        if an is None or an.spec.recipe != "particles" or len(self._selected_objects) < 2:
            return None
        pts: list[list[float]] = []
        for row in sorted(self._selected_objects):
            if not 0 <= row < len(an.objects):
                continue
            at = self._object_pixel(an, row)
            shape = self._object_shape(an, row)
            if at is not None and shape is not None and shape[0] == "polygon":
                at = _inside(shape[1], at)
            if at is not None:
                pts.append([float(at[0]), float(at[1])])
        if len(pts) < 2:
            return None
        self._selected_objects.clear()
        res = self.add_particle_edit({"kind": "merge", "points": pts})
        if res is not None:
            self.view.toast.show_message(tr(f"已合并 {len(pts)} 个目标"), action_text=tr("撤销 (Ctrl+Z)"), on_action=self.undo)
        return res

    def delete_object(self, row: int) -> Any:
        """Delete one particle of the shown segmentation (the ✕ on its row): recorded as a
        correction, so it can be undone and the corrected particles can become training data."""
        an = self._shown_result()
        if an is None or an.spec.recipe != "particles" or not 0 <= row < len(an.objects):
            return None
        at = self._object_pixel(an, row)
        shape = self._object_shape(an, row)
        if at is not None and shape is not None and shape[0] == "polygon":
            at = _inside(shape[1], at)  # the centre of a crescent is outside it: a point of the particle itself
        if at is None:
            return None
        self._selected_objects.discard(row)
        return self.add_particle_edit({"kind": "delete", "at": (float(at[0]), float(at[1]))})

    def _fill_chart(self, an: Any, unit: str, f: float) -> None:
        import pandas as pd

        from vexel.packs.sem.analysis import objects_table
        from vexel.packs.sem.population import SIZE

        if an.error:
            self.auto_chart.hide()
            return
        if an.spec.recipe == "fibres" and an.extra.get("samples"):
            s = an.extra["samples"]
            d = f"diameter ({unit})"
            self.auto_chart.set_columns({d: np.asarray(s["diameter"]) / f, "angle (°)": np.asarray(s["angle"])}, d, np.asarray(s["length"]))
            return
        df = objects_table([an], unit, f)
        skip = {"analysis", "recipe", "particle", "pore", "hole", "line", "layer", "segment", "touching", "x (" + unit + ")", "y (" + unit + ")"}
        cols = {c: df[c].to_numpy(float) for c in df.columns if c not in skip and c.split(" (")[0] not in ("x", "y") and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])}
        size = SIZE.get(an.spec.recipe, "")
        prefer = next((c for c in cols if c.split(" (")[0] == size), next(iter(cols), ""))
        if len(df) < 2 or not cols:
            self.auto_chart.hide()
            return
        self.auto_chart.set_columns(cols, prefer)

    def pool_files(self, paths: list[str | Path], row: int | None = None) -> tuple[Any, list[Any]]:
        """Measure ``paths`` with the selected automatic measurement's recipe, settings and
        region (and this image's processing), each with its own calibration; with this
        image's result, pooled. Returns (pooled table, [(path, Analysis, calibrated)])."""
        from vexel.packs.sem import calibrate as semcal
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import AnalysisSpec, run
        from vexel.packs.sem.measure import scale_from
        from vexel.packs.sem.population import pooled

        row = self.auto_list.currentRow() if row is None else row
        if self.ms is None or not 0 <= row < len(self.analyses):
            raise ValueError("select an automatic measurement first")
        base = self.analyses[row]
        unit, f = measure_io.display_unit(self.ms)
        out = [(self.path, base, bool(self.ms.scale.pixel_size))]
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for p in paths:
                p = Path(p)
                if self.path is not None and p.resolve() == self.path.resolve():
                    continue
                try:
                    cal = semcal.for_file(p)
                    img = semcal.load_image(p)
                    ms = measure_io.load_record(cal.sha256) or measure_io.new_set(p, cal)
                    ms.scale = scale_from(cal, ms.scale.tilt)
                    ms.processing = self.ms.processing.model_copy(deep=True)
                    res = measure_io.processed(ms, img)
                    spec = AnalysisSpec(id=1, recipe=base.spec.recipe, region=base.spec.region, params=dict(base.spec.params))
                    an = run(spec, res.seg, ms.scale, res.mask, cal.crop_rows)
                except (ValueError, OSError) as e:
                    an = type(base)(spec=base.spec, error=f"{type(e).__name__}: {e}")
                    cal = None
                out.append((p, an, bool(cal is not None and cal.ok)))
        finally:
            QGuiApplication.restoreOverrideCursor()
        table = pooled([(str(Path(p).parent.name), an, ok) for p, an, ok in out], unit, f)
        return table, out

    def _pool_dialog(self) -> None:
        from qtpy.QtWidgets import QDialog, QDialogButtonBox

        from vexel.packs.sem import measure_io
        from vexel.packs.sem.population import sizes
        from vexel.ui.sem_charts import DistributionChart

        files, _ = QFileDialog.getOpenFileNames(self, tr("选择要合并统计的其他图片"), str(self.path.parent if self.path else ""),
                                                tr("图像 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"))  # fmt: skip
        if not files:
            return
        try:
            table, per = self.pool_files(files)
        except ValueError as e:
            QMessageBox.warning(self, tr("无法合并"), str(e))
            return
        unit, f = measure_io.display_unit(self.ms)
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("多张图合并统计"))
        lay = QVBoxLayout(dlg)
        lines = []
        for p, an, ok in per:
            n = len(sizes(an)[0])
            state = tr(f"错误：{an.error}") if an.error else tr(f"{n} 个对象") + ("" if ok else tr("（未标定，不计入）"))
            lines.append(f"{Path(p).name}：{state}")
        info = QLabel("<br>".join(lines))
        info.setWordWrap(True)
        lay.addWidget(info)
        if len(table):
            r = table.iloc[0]
            count = r.get("objects", r.get("samples"))
            lay.addWidget(QLabel(tr(f"合并：{int(r['images'])} 张图，{int(count)} 个；平均 {r['mean']:.4g} {r['unit']}，标准差 {r['sd']:.4g}，"
                                    f"d10 / d50 / d90 = {r['d10']:.4g} / {r['d50']:.4g} / {r['d90']:.4g} {r['unit']}")))  # fmt: skip
            vals, wts = [], []
            for _, an, ok in per:
                if ok or not any(o for _, _, o in per):
                    v, w = sizes(an)
                    vals.append(v)
                    wts.append(w)
            chart = DistributionChart()
            k = f if any(o for _, _, o in per) else 1.0
            name = f"size ({r['unit']})"
            chart.set_columns({name: np.concatenate(vals) / k}, name, np.concatenate(wts))
            lay.addWidget(chart)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        save = buttons.addButton(tr("保存 Excel…"), QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(dlg.reject)

        def _save() -> None:
            path, _ = QFileDialog.getSaveFileName(dlg, tr("保存合并统计"), str(self.path.with_name(self.path.stem + "_pooled.xlsx")), "Excel (*.xlsx)")
            if path:
                self.save_pool(path, table, per)
                self.say(tr(f"已导出：{Path(path).name}"))

        save.clicked.connect(_save)
        lay.addWidget(buttons)
        dlg.resize(560, 480)
        dlg.exec()

    def save_pool(self, path: str | Path, table: Any, per: list[Any]) -> Path:
        import pandas as pd

        from vexel.packs.sem import measure_io
        from vexel.packs.sem.analysis import objects_table

        unit, f = measure_io.display_unit(self.ms)
        objs = []
        for p, an, _ok in per:
            df = objects_table([an], unit, f)
            if len(df):
                df.insert(0, "file", Path(p).name)
                objs.append(df)
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            (table if len(table) else pd.DataFrame({"": []})).to_excel(xw, sheet_name="合并统计", index=False)
            pd.DataFrame([{"file": Path(p).name, "error": an.error, "calibrated": ok} for p, an, ok in per]).to_excel(xw, sheet_name="图片", index=False)
            (pd.concat(objs, ignore_index=True) if objs else pd.DataFrame({"": []})).to_excel(xw, sheet_name="对象", index=False)
        return Path(path)

    # -- tilt 3D: implemented in SemTilt3DMixin (vexel.ui.sem.tilt3d_panel) --------------------

    # -- image processing & Phase 3 shortcuts/prefs: implemented in SemProcessMixin (vexel.ui.sem.process_panel) --

