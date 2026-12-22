"""荧光's image tools on the toolbar (plan §3.6, UI9): 选择 · 点选轮廓 · 长度 · 改轮廓.

- 点选轮廓 (S): a click inside a cell outlines it (Segment Anything when one is imported, otherwise
  the magic wand on the channel the cells were found in) and adds it to the result's outlines, as
  “添加” does; the changes wait under 标注与训练 until 应用.
- 长度 (L): drag a line; its length (µm when the image has a scale) is drawn on the image and the
  channels' intensity along it is plotted under the image (线剖面), with 导出 to CSV.
- 改轮廓 (E): the other outline tools (删除, 合并, 切开, 添加) on ③ 分析 → 标注与训练.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QAction, QColor, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from vexel.i18n import tr


class LineProfile(QWidget):
    """Under the image: each channel's intensity along the 长度 line, in the channel's colour."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("zBar")
        self.setMinimumHeight(150)
        self.setMaximumHeight(170)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 4, 8, 4)
        head = QHBoxLayout()
        self.title = QLabel(tr("线剖面"))
        head.addWidget(self.title, 1)
        self.export_btn = QPushButton(tr("导出…"))
        self.export_btn.setToolTip(tr("把线剖面存成 CSV：距离和每个通道的强度"))
        head.addWidget(self.export_btn)
        self.close_btn = QPushButton("×")
        self.close_btn.setObjectName("ghost")
        self.close_btn.setToolTip(tr("关闭线剖面（Esc 也会清除这条线）"))
        head.addWidget(self.close_btn)
        v.addLayout(head)
        self.plot = _ProfilePlot(self)
        v.addWidget(self.plot, 1)
        self.distance: np.ndarray = np.zeros(0)
        self.unit = "px"
        self.curves: list[tuple[str, str, np.ndarray]] = []  # (name, colour, values)
        self.hide()

    def set_profile(self, distance: np.ndarray, unit: str, curves: list[tuple[str, str, np.ndarray]]) -> None:
        self.distance, self.unit, self.curves = distance, unit, curves
        self.title.setText(tr(f"线剖面 · {len(distance)} 个点 · 长 {distance[-1]:.4g} {unit}") if len(distance) else tr("线剖面"))
        self.plot.update()
        self.show()

    def csv_text(self) -> str:
        head = [f"distance_{self.unit}"] + [name for name, _c, _v in self.curves]
        rows = [",".join(head)]
        for i, d in enumerate(self.distance):
            rows.append(",".join([f"{d:.6g}"] + [f"{v[i]:.6g}" for _n, _c, v in self.curves]))
        return "\n".join(rows) + "\n"


class _ProfilePlot(QWidget):
    def __init__(self, owner: LineProfile) -> None:
        super().__init__(owner)
        self.owner = owner

    def paintEvent(self, _ev: Any) -> None:  # noqa: N802 - Qt
        o = self.owner
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(4, 4, -4, -16)
        p.setPen(QPen(QColor("#4b5563"), 1))
        p.drawRect(r)
        if len(o.distance) < 2 or not o.curves:
            p.end()
            return
        span_d = max(float(o.distance[-1]), 1e-12)
        x = r.left() + o.distance / span_d * r.width()
        legend_x = r.left() + 6
        for name, colour, values in o.curves:
            lo, hi = float(np.min(values)), float(np.max(values))
            y = r.bottom() - (values - lo) / max(hi - lo, 1e-12) * r.height()  # each channel scaled to its own range
            path = QPainterPath(QPointF(x[0], y[0]))
            for a, b in zip(x[1:], y[1:]):
                path.lineTo(a, b)
            p.setPen(QPen(QColor(colour), 1.5))
            p.drawPath(path)
            p.drawText(QPointF(legend_x, r.top() + 14), name)
            legend_x += p.fontMetrics().horizontalAdvance(name) + 14
        p.setPen(QPen(QColor("#9ca3af"), 1))
        p.drawText(QPointF(r.left(), self.height() - 2), "0")
        end = f"{o.distance[-1]:.4g} {o.unit}"
        p.drawText(QPointF(r.right() - p.fontMetrics().horizontalAdvance(end), self.height() - 2), end)
        p.end()


class FluoToolsMixin:
    """The toolbar's tool group and what 点选轮廓 and 长度 do (see the module docstring)."""

    def _build_tool_group(self: Any, bar: Any) -> None:
        from qtpy.QtGui import QActionGroup

        from vexel.ui.icons import icon

        group = QActionGroup(self)
        tools = (
            ("select_act", "pan", "选择", "选择、平移和缩放图像（V）", "V"),
            ("pick_act", "wand", "点选轮廓", "在没有轮廓的细胞里点一下，自动勾出它（S）；导入了 Segment Anything 时用它，否则用魔棒。运行一次之后可用", "S"),
            ("length_act", "line", "长度", "拖一条线量长度，图下面显示各通道沿线的强度（线剖面）（L）；Esc 清除", "L"),
            ("edit_act", "outline", "改轮廓", "在图上删除、合并、切开或添加细胞轮廓（E）；运行一次之后可用", "E"),
        )
        for name, glyph, text, tip, key in tools:
            act = QAction(icon(glyph), tr(text), self)
            act.setToolTip(tr(tip))
            act.setShortcut(key)
            act.setCheckable(True)
            group.addAction(act)
            bar.addAction(act)
            setattr(self, name, act)
        self.select_act.setChecked(True)
        self.select_act.triggered.connect(self._tool_select)
        self.pick_act.triggered.connect(self._tool_pick)
        self.length_act.triggered.connect(self._tool_length)
        self.edit_act.toggled.connect(self._tool_edit)
        self.edit_btn.toggled.connect(lambda on: (self.edit_act if on else self.select_act).setChecked(True))
        self.view.length_cleared.connect(self.line_profile.hide)
        self._tool_syncing = False
        self._fluo_sam: Any = None  # Segment Anything for 点选轮廓: None not tried yet, False none

    def _with_profile(self: Any, image: QWidget) -> QWidget:
        """The image with the 线剖面 strip under it (hidden until a line is measured)."""
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(image, 1)
        self.line_profile = LineProfile()
        self.line_profile.close_btn.clicked.connect(self._close_profile)
        self.line_profile.export_btn.clicked.connect(self._export_profile)
        v.addWidget(self.line_profile)
        return box

    # -- choosing a tool ---------------------------------------------------------------------------

    def _can_edit(self: Any) -> bool:
        if self.edit_btn.isEnabled() and not self.edit_box.isHidden():
            return True
        self.select_act.setChecked(True)  # nothing to edit yet: greyed rule, said in the status bar
        self.statusBar().showMessage(tr("先在 ③ 分析 里运行一次（二维图像）"), 8000)
        return False

    def _tool_select(self: Any) -> None:
        if self.view.edit_tool == "length":
            self.view.set_edit_tool(None)
            self.line_profile.hide()
        elif self._edit is not None:  # 选择: pan and zoom; unapplied changes wait
            self.view.set_edit_tool(None)
            self.edit_grid.none()

    def _tool_edit(self: Any, on: bool) -> None:
        if not on or self._tool_syncing or not self._can_edit():
            return
        from vexel.ui.shell.annotate import ANNOTATE

        if not (self.on_annotate() and self._edit is not None):
            self.show_analysis_page(ANNOTATE)  # UI5: the outline tools are on ③ 分析 → 标注与训练
        elif self.view.edit_tool in (None, "length", "pick"):
            self.set_edit_tool(self.edit_grid.current() if self.edit_grid.current() not in (None, "pick") else "delete")

    def _tool_pick(self: Any) -> None:
        if not self._can_edit():
            return
        from vexel.ui.shell.annotate import ANNOTATE

        if not (self.on_annotate() and self._edit is not None):
            self.show_analysis_page(ANNOTATE)
        self.set_edit_tool("pick")

    def _tool_length(self: Any) -> None:
        if self.img is None:
            self.select_act.setChecked(True)
            self.statusBar().showMessage(tr("先打开一张图"), 6000)
            return
        if self.side_by_side_act.isChecked():
            self.side_by_side_act.setChecked(False)  # the line is drawn on the single picture
        if self._edit is not None:
            self.edit_grid.none()
        self.view.set_edit_tool("length")
        self.statusBar().showMessage(tr("拖一条线量长度；Esc 清除"), 6000)

    def set_edit_tool(self: Any, tool: str) -> None:
        """As the mixin's, and the toolbar follows: 点选 is 点选轮廓, the others 改轮廓."""
        super().set_edit_tool(tool)
        if self._edit is not None:
            act = self.pick_act if tool == "pick" else self.edit_act
            if not act.isChecked():
                self._tool_syncing = True  # the tool is already chosen: only the button follows (not blockSignals: the group must see it)
                act.setChecked(True)
                self._tool_syncing = False

    def show_analysis_page(self: Any, key: str) -> None:
        """As the mixin's, and the toolbar follows: back on 分析, 选择 is on, not 改轮廓 (UI6)."""
        from vexel.ui.shell.annotate import ANNOTATE

        measuring = self.view.edit_tool == "length"
        super().show_analysis_page(key)
        if key != ANNOTATE and not measuring:
            self.select_act.setChecked(True)
        elif measuring and self._edit is not None and key != ANNOTATE:
            self.view.set_edit_tool("length")  # 长度 stays on across the page switch

    # -- 点选轮廓 -------------------------------------------------------------------------------

    def _edit_click(self: Any, y: int, x: int) -> None:
        if self._edit is None or self.view.edit_tool != "pick":
            super()._edit_click(y, x)
            return
        self._edit_shown(self._edit.draw_mask(self._pick_mask(y, x), y, x))

    def _pick_image(self: Any) -> np.ndarray:
        """The channel the cells were found in (cytoplasm or membrane, else the nuclear stain)."""
        img = self._analysis_image()
        s = self.result.settings if self.result is not None else None
        c = next((i for i in (getattr(s, "cytoplasm", None), getattr(s, "nuclear", None)) if i is not None), 0)
        return np.asarray(img.channels[min(int(c), len(img.channels) - 1)], np.float32)

    def _pick_mask(self: Any, y: int, x: int) -> np.ndarray | None:
        from vexel.packs.fluo.edit import cell_at, pick_region

        if cell_at(self._edit.cells, y, x):
            return None  # the editor says the cell is there already
        image = self._pick_image()
        sam = self._pick_sam()
        if sam is not None:
            from qtpy.QtGui import QGuiApplication

            from vexel.runtime.prompt import square_crop

            r = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
            crop = square_crop((r.left(), r.top(), r.right(), r.bottom()), image.shape[:2], (x, y))
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                mask = sam.predict(image, [(float(x), float(y))], [1], crop=crop).mask(image.shape[:2])
                if mask.any() and mask.mean() < 0.2:
                    return mask
            except Exception as e:  # noqa: BLE001 - the wand still works; say why
                self.statusBar().showMessage(tr(f"Segment Anything 出错（{type(e).__name__}），改用魔棒"), 8000)
            finally:
                QGuiApplication.restoreOverrideCursor()
        return pick_region(image, y, x)

    def _pick_sam(self: Any) -> Any:
        if self._fluo_sam is None:
            from vexel.runtime import prompt

            try:
                self._fluo_sam = prompt.load() or False
            except Exception:  # noqa: BLE001 - no model, or this computer cannot run it: the wand
                self._fluo_sam = False
        return self._fluo_sam or None

    # -- 长度 (线剖面) ----------------------------------------------------------------------------

    def _edit_split(self: Any, y0: float, x0: float, y1: float, x1: float) -> None:
        if self.view.edit_tool == "length":
            self.measure_line(y0, x0, y1, x1)
        elif self.view.edit_tool == "region":
            self.set_region((y0, x0, y1, x1))
        else:
            super()._edit_split(y0, x0, y1, x1)

    def measure_line(self: Any, y0: float, x0: float, y1: float, x1: float) -> float:
        """The line's length on the image and in the status bar, the channels along it under the
        image; returns the length (µm with a scale, else pixels)."""
        if self.img is None:
            return 0.0
        img = self._analysis_image()
        px = float(np.hypot(y1 - y0, x1 - x0))
        um = img.pixel_size
        length, unit = (px * um, "µm") if um else (px, "px")
        label = f"{length:.4g} {unit}"
        self.view.show_length((y0, x0, y1, x1), label)
        n = max(int(np.ceil(px)) + 1, 2)
        ys, xs = np.linspace(y0, y1, n), np.linspace(x0, x1, n)
        from scipy.ndimage import map_coordinates

        curves = [(str(name), str(colour), map_coordinates(np.asarray(ch, np.float32), [ys, xs], order=1, mode="nearest"))
                  for ch, name, colour in zip(img.channels, img.names, img.colours)]  # fmt: skip
        self.line_profile.set_profile(np.linspace(0, length, n), unit, curves)
        self.statusBar().showMessage(tr(f"长度 {label}（{px:.1f} 像素）") if um else tr(f"长度 {px:.1f} 像素（未标定）"))
        return length

    def _close_profile(self: Any) -> None:
        self.line_profile.hide()
        self.view.show_length(None)

    def _export_profile(self: Any) -> None:
        from pathlib import Path

        from qtpy.QtWidgets import QFileDialog

        stem = Path(self.path).stem if self.path else "fluo"
        path, _f = QFileDialog.getSaveFileName(self, tr("导出线剖面"), f"{stem}_profile.csv", "CSV (*.csv)")
        if path:
            Path(path).write_text(self.line_profile.csv_text(), encoding="utf-8")
            self.statusBar().showMessage(tr(f"已导出 {Path(path).name}"), 6000)


# -- ③ 分析 → 区域: 整张图 or 框选区域 ----------------------------------------------------------------


class FluoRegionMixin:
    """The 区域 row on ③ 分析 (plan §3.5): the whole image, or a box dragged on the image. Only the
    cells whose centre is inside the box are measured; segmentation still sees the whole image, so
    cells on the box's edge are not cut. The box belongs to the image it was drawn on."""

    def _build_region_row(self: Any) -> QWidget:
        from vexel.ui.info import with_info
        from vexel.ui.widgets import heading, muted

        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(with_info(heading(tr("区域")), "整张图：图上的全部细胞；框选区域：在图上拖一个框，只测量中心在框里的细胞（分割仍看整张图，框边上的细胞不会被切开）。")[0])
        row = QHBoxLayout()
        self.region_whole_btn = QPushButton(tr("整张图"))
        self.region_whole_btn.clicked.connect(lambda: self.set_region(None))
        self.region_box_btn = QPushButton(tr("框选区域"))
        self.region_box_btn.setToolTip(tr("在图上拖一个框；Esc 取消"))
        self.region_box_btn.clicked.connect(self._choose_region)
        row.addWidget(self.region_whole_btn)
        row.addWidget(self.region_box_btn)
        v.addLayout(row)
        self.region_label = muted(tr("区域：整张图"))
        v.addWidget(self.region_label)
        self._region: tuple[Any, tuple[int, int, int, int]] | None = None  # (the image it was drawn on, y0, x0, y1, x1)
        return box

    def region(self: Any) -> tuple[int, int, int, int] | None:
        """The box for this image (y0, x0, y1, x1), or None for the whole image."""
        if self._region is None or self._region[0] is not self.img:
            return None
        return self._region[1]

    def _choose_region(self: Any) -> None:
        if self.img is None:
            return
        if self.side_by_side_act.isChecked():
            self.side_by_side_act.setChecked(False)
        if self._edit is not None:
            self.edit_grid.none()
        self.view.set_edit_tool("region")
        self.select_act.setChecked(True)
        self.statusBar().showMessage(tr("在图上拖一个框：只测量中心在框里的细胞"), 8000)

    def set_region(self: Any, rect: tuple[float, float, float, float] | None) -> None:
        """框选区域 (y0, x0, y1, x1 in pixels), or None for the whole image; the result is out of date."""
        if self.view.edit_tool == "region":
            self.view.set_edit_tool(None)
        if rect is not None and self.img is not None:
            h, w = self.img.shape
            y0, x0, y1, x1 = rect
            y0, y1 = sorted((int(max(0, min(h, y0))), int(max(0, min(h, y1)))))
            x0, x1 = sorted((int(max(0, min(w, x0))), int(max(0, min(w, x1)))))
            if y1 - y0 < 4 or x1 - x0 < 4:
                self.statusBar().showMessage(tr("框太小：拖一个大一点的框"), 6000)
                return
            self._region = (self.img, (y0, x0, y1, x1))
        else:
            self._region = None
        self._show_region()
        if self.result is not None:
            self._stale = True
            self._update_step_summaries()
            self.notes_label.setText(tr("区域已改变：点“运行”更新结果"))

    def _show_region(self: Any) -> None:
        r = self.region()
        self.view.show_region(r)
        self.region_box_btn.setText(tr("重新框选") if r else tr("框选区域"))
        if r is None:
            self.region_label.setText(tr("区域：整张图"))
        else:
            y0, x0, y1, x1 = r
            self.region_label.setText(tr(f"区域：框选 {x1 - x0} × {y1 - y0} 像素（从 x {x0}, y {y0}）"))

    def current_settings(self: Any) -> Any:
        """As the workflow panel's, with the box (2D analysis; a 3D analysis uses the whole stack)."""
        s = super().current_settings()
        r = self.region()
        s.region = list(r) if r is not None and not self._analyse_3d() else None
        return s

    def _clear_results(self: Any) -> None:
        super()._clear_results()
        self._show_region()  # a new image: the box of the last one is gone


__all__ = ["FluoRegionMixin", "FluoToolsMixin", "LineProfile"]
