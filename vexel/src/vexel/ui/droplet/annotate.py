"""③ 分析 → 标注与训练 in the droplet window (UI5): brush training on the shared page.

① 帧: paint on the frame shown in the image area (the 帧 slider under it moves to another frame;
several frames can be painted). ② 标注: 液滴画笔 · 背景画笔 · 橡皮, the brush size and 显示识别效果.
After every stroke the pixel classifier is trained again on all strokes and the frame shows what it
finds (``vexel.ui.brush.BrushSession``). ③ 训练: 用于分析 saves the training file next to the data,
chooses 画笔训练 under 液滴识别 and goes back to 分析. Training is on this computer, in a second.
"""

from __future__ import annotations

from qtpy.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

from vexel.i18n import tr
from vexel.ui.brush import BACKGROUND, ERASE, OBJECT, BrushSession
from vexel.ui.shell.annotate import ANALYZE, ANNOTATE, AnnotatePage, PageSwitch, ToolGrid, TrainRow
from vexel.ui.widgets import heading, muted

BRUSH_TOOLS = [
    ("object", "液滴画笔", "在液滴内部画几笔（蓝）"),
    ("background", "背景画笔", "在背景、流道壁、液滴之间的空隙画几笔（橙）"),
    ("erase", "橡皮", "擦掉画错的笔画"),
]
TOOL_CLASS = {"object": OBJECT, "background": BACKGROUND, "erase": ERASE}


class DropletAnnotateMixin:
    """Mixed into ``DropletWindow``; uses its ``frame_view``, ``path``, ``channel_combo``,
    ``seg_combo`` and ``_on_brush_trained``."""

    brush_session: BrushSession | None = None

    def _build_analysis_pages(self, v: QVBoxLayout) -> QVBoxLayout:
        """The switch at the top of ③ 分析 and its two sub-pages; returns the 分析 page's layout."""
        from vexel.ui.info import with_info

        self.page_switch = PageSwitch(with_info(heading(tr("分析")), "选工作流程和液滴识别方式，预览前几百帧，再运行全部帧。"
                                                                   "自动找圆不准时，到“标注与训练”用画笔标出液滴和背景。")[0])  # fmt: skip
        self.page_switch.switched.connect(self.show_analysis_page)
        v.addWidget(self.page_switch)
        self.analyze_page = QWidget()
        inner = QVBoxLayout(self.analyze_page)
        inner.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.analyze_page)
        v.addWidget(self._build_annotate())
        return inner

    def _build_annotate(self) -> AnnotatePage:
        train = TrainRow("用于分析")
        page = AnnotatePage(
            ("帧", "在图像区当前这一帧上画；拖动图像下方的帧滑块换一帧再画，几帧上的笔画一起训练。"),
            ("标注", "在液滴内部画几笔（蓝），在背景、流道壁、液滴之间的空隙画几笔（橙）。每画一笔，识别器马上重新训练："
                     "蓝色深浅是“是液滴”的把握，红线是由此得到的轮廓。哪里错了就在哪里补一笔。"),
            ("训练", "识别器在这台电脑上训练，每画一笔就更新。点“用于分析”保存训练文件（数据旁边的 _vexel/brush 文件夹），"
                     "液滴识别改为“画笔训练”。"),
            train,
        )  # fmt: skip
        self.annotate_page = page
        page.back.connect(lambda: self.show_analysis_page(ANALYZE))
        row = QHBoxLayout()
        self.brush_frames_label = muted("")
        self.brush_clear_btn = QPushButton(tr("清除本帧笔画"))
        self.brush_clear_btn.clicked.connect(lambda: self.clear_brush_frame())
        row.addWidget(self.brush_frames_label, 1)
        row.addWidget(self.brush_clear_btn)
        page.scope_box.addLayout(row)
        self.brush_tools = ToolGrid(BRUSH_TOOLS)
        self.brush_tools.toggled.connect(lambda _t, _on: self._brush_tool_changed())
        page.mark_box.addWidget(self.brush_tools)
        opts = QHBoxLayout()
        opts.addWidget(QLabel(tr("笔刷")))
        self.brush_size = QSpinBox()
        self.brush_size.setRange(1, 40)
        self.brush_size.setValue(4)
        self.brush_size.setSuffix(" px")
        opts.addWidget(self.brush_size)
        opts.addStretch(1)
        self.brush_preview_check = QCheckBox(tr("显示识别效果"))
        self.brush_preview_check.setChecked(True)
        self.brush_preview_check.toggled.connect(lambda _on: self._show_brush())
        opts.addWidget(self.brush_preview_check)
        page.mark_box.addLayout(opts)
        self.brush_use_btn = train.train_btn
        self.brush_use_btn.setToolTip(tr("保存训练文件，分析时用它识别液滴"))
        self.brush_use_btn.clicked.connect(lambda: self.use_brush())
        self.brush_status = train.info
        page.hide()
        self.frame_view.stroke.connect(self._brush_stroke)
        self.frame_view.stroke_done.connect(self._brush_stroke_done)
        self.frame_view.frame_changed.connect(lambda _t: self._show_brush() if self.on_annotate() else None)
        return page

    # -- the sub-pages ---------------------------------------------------------------------------

    def on_annotate(self) -> bool:
        return hasattr(self, "page_switch") and self.page_switch.page() == ANNOTATE

    def show_analysis_page(self, key: str) -> None:
        """分析 or 标注与训练 (painting on the image area only on the second)."""
        self.page_switch.show_page(key)
        annotate = key == ANNOTATE
        self.analyze_page.setVisible(not annotate)
        self.annotate_page.setVisible(annotate)
        if annotate:
            if getattr(self, "steps", None) is not None and getattr(self, "path", None) is not None:
                self.open_step("analysis")
            self.show_page("image")
            self._start_brush()
        else:
            self.frame_view.set_painting(False)
        self._sync_brush_controls()

    def open_brush(self) -> None:
        """画笔训练 / 训练…: the 标注与训练 page (it was a window of its own before UI5)."""
        if getattr(self, "path", None) is not None:
            self.show_analysis_page(ANNOTATE)

    def _start_brush(self) -> None:
        if getattr(self, "path", None) is None or self.frame_view.volume is None:
            return
        channel = int(self.channel_combo.currentData() or 0)
        if self.brush_session is None or getattr(self, "_brush_key", None) != (self.path, channel):
            volume = self.frame_view.volume
            c = min(channel, int(volume.sizes["C"]) - 1)
            out = self.path.parent / f"{self.path.name.split('.')[0]}_vexel" / "brush"
            self.brush_session = BrushSession(lambda t: volume.data[t, c, 0], out)
            self._brush_key = (self.path, channel)
        self.frame_view.set_channel(channel)
        self.frame_view.set_painting(True)
        if self.brush_tools.current() is None:
            self.brush_tools.check("object")
        self._show_brush()

    def reset_brush(self) -> None:
        """Another recording: the strokes belonged to the old one."""
        self._brush_stroking = False
        self.brush_session = None
        if self.on_annotate():
            self.show_analysis_page(ANALYZE)

    # -- painting --------------------------------------------------------------------------------

    def _brush_tool_changed(self) -> None:
        self._brush_stroking = False
        self.frame_view.set_painting(self.on_annotate() and self.brush_tools.current() is not None and self.brush_session is not None)

    def _brush_stroke(self, y0: float, x0: float, y1: float, x1: float) -> None:
        tool = self.brush_tools.current()
        if self.brush_session is None or tool is None:
            return
        if not getattr(self, "_brush_stroking", False):  # the drag's first segment: one 撤销 step per stroke
            self.brush_session.begin(self.frame_view.frame)
            self._brush_stroking = True
        self.brush_session.paint(self.frame_view.frame, TOOL_CLASS[tool], y0, x0, y1, x1, self.brush_size.value())
        self.frame_view.set_overlay(self.brush_session.overlay(self.frame_view.frame, preview=False))

    def _brush_stroke_done(self) -> None:
        self._brush_stroking = False
        if self.brush_session is None:
            return
        self.brush_session.retrain()
        self._show_brush()

    def paint_brush(self, tool: str, points: list[tuple[float, float]], size: int = 4) -> bool:
        """A stroke on the frame shown (image pixels), then training (tests, scripted demos)."""
        if self.brush_session is None:
            self._start_brush()
        assert self.brush_session is not None
        self.brush_tools.check(tool)
        self.brush_size.setValue(size)
        ok = self.brush_session.stroke(self.frame_view.frame, TOOL_CLASS[tool], points, size)
        self._show_brush()
        return ok

    def brush_undo(self, redo: bool = False) -> int | None:
        """编辑 → 撤销 / 重做 on 标注与训练: the last brush stroke (or 清除本帧笔画), on its frame."""
        self._brush_stroking = False
        s = self.brush_session
        if s is None or not self.on_annotate():
            return None
        t = s.redo() if redo else s.undo()
        if t is not None and t != self.frame_view.frame:
            self.frame_view.show_frame(t)
        self._show_brush()
        return t

    def clear_brush_frame(self) -> None:
        if self.brush_session is not None:
            self.brush_session.clear(self.frame_view.frame)
            self._show_brush()

    def _show_brush(self) -> None:
        s = self.brush_session
        if s is not None and self.on_annotate():
            self.frame_view.set_overlay(s.overlay(self.frame_view.frame, self.brush_preview_check.isChecked()))
        self._sync_brush_controls()

    def _sync_brush_controls(self) -> None:
        if not hasattr(self, "brush_tools"):
            return
        s = self.brush_session
        has = getattr(self, "path", None) is not None
        self.brush_tools.set_enabled(has)
        self.brush_clear_btn.setEnabled(s is not None and self.frame_view.frame in s.strokes)
        self.brush_use_btn.setEnabled(s is not None and s.model is not None)
        if hasattr(self, "undo_act"):
            here = s is not None and self.on_annotate()
            self.undo_act.setEnabled(here and s.can_undo())
            self.redo_act.setEnabled(here and s.can_redo())
            tip = tr("撤销、重做画笔笔画（每一笔一步）") if here else tr("液滴分析的设置直接改回即可；复核里的修改在复核页撤销")
            for a in (self.undo_act, self.redo_act):
                a.setToolTip(tip)
        painted = len(s.painted()) if s is not None else 0
        if not has:
            self.brush_frames_label.setText(tr("先打开一段录像"))
            self.brush_status.setText("")
        else:
            self.brush_frames_label.setText(tr(f"第 {self.frame_view.frame + 1} 帧 · 已在 {painted} 帧上画"))
            self.brush_status.setText(s.message if s is not None else "")

    def use_brush(self) -> tuple[str, str] | None:
        """用于分析: save the training file and analyse with it."""
        if self.brush_session is None or (got := self.brush_session.save()) is None:
            return None
        path, sha, n = got
        self._on_brush_trained(path, sha, n)
        self.show_analysis_page(ANALYZE)
        return path, sha


__all__ = ["BRUSH_TOOLS", "DropletAnnotateMixin"]
