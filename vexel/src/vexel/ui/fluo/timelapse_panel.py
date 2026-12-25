"""荧光细胞 time series: ③ 分析's 所有时间点 runs the workflow on every frame and links the cells
(``vexel.packs.fluo.timelapse``); the T slider then shows each frame's cells coloured by track with
their numbers and short trails, and ④ 结果 the counts per frame and the lineages. Outline edits
are off while tracks are shown (corrections of links are planned, ``docs/plan_fluo_tracking.md``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QObject, Qt, QThread, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import timelapse as tlm
from vexel.packs.fluo.io import FluoImage, read
from vexel.ui.widgets import heading, muted

TRAIL_FRAMES = 5  # a track's last centres drawn as a line


class _TrackJob(QObject):
    step = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, frame_image: Any, frames: list[int], settings: an.Settings, n_timepoints: int, divisions: bool, keep: int) -> None:
        super().__init__()
        self.args = (frame_image, frames, settings)
        self.kw = {"n_timepoints": n_timepoints, "divisions": divisions, "keep": keep}
        self.stopped = False

    def run(self) -> None:
        try:
            tl = tlm.run_frames(*self.args, progress=self.step.emit, stop=lambda: self.stopped, **self.kw)
        except Exception as e:  # noqa: BLE001  shown to the person, the window stays usable
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.done.emit(tl)


class FluoTimeLapseMixin:
    timelapse: tlm.TimeLapse | None = None
    _link_tool: str | None = None  # 修改连接: "break", "join", "divide" (None: clicks pick a track)
    _link_first: tuple[int, int] | None = None  # 接上 / 标为分裂: the first cell clicked (track, frame)
    _track_thread: Any = None
    _track_job: Any = None

    # -- ③: the switch --------------------------------------------------------------------------------

    def _build_track_row(self: Any) -> QWidget:
        """③ 分析, above 运行 (only for a time series analysed in 2D)."""
        self.track_row = QWidget()
        lay = QHBoxLayout(self.track_row)
        lay.setContentsMargins(0, 0, 0, 0)
        self.track_box = QCheckBox(tr("跟踪所有时间点"))
        self.track_box.setToolTip(tr("运行时用同样的参数分析每个时间点，再按细胞中心逐帧连成轨迹"))
        self.division_box = QCheckBox(tr("分裂"))
        self.division_box.setChecked(True)
        self.division_box.setToolTip(tr("一个细胞分成两个时，两个子细胞各开一条新轨迹，记下母细胞（谱系）"))
        self.track_box.toggled.connect(self.division_box.setEnabled)
        self.track_stop = QPushButton(tr("停止"))
        self.track_stop.setToolTip(tr("做完这一帧就停；已分析的帧照样连接"))
        self.track_stop.clicked.connect(self.stop_tracking)
        self.track_stop.hide()
        for w in (self.track_box, self.division_box):
            lay.addWidget(w)
        lay.addStretch(1)
        lay.addWidget(self.track_stop)
        self.division_box.setEnabled(False)
        self.track_row.hide()
        return self.track_row

    def _track_row_refresh(self: Any) -> None:
        img = self.img
        ok = img is not None and int(getattr(img, "n_timepoints", 1)) > 1 and not self._analyse_3d()
        self.track_row.setVisible(bool(ok))
        if not ok and self.track_box.isChecked():
            self.track_box.setChecked(False)

    def _setup_ts(self: Any, img: FluoImage) -> None:
        super()._setup_ts(img)  # type: ignore[misc]
        self._track_row_refresh()

    def _analysis_choice_changed(self: Any) -> None:
        super()._analysis_choice_changed()  # type: ignore[misc]
        self._track_row_refresh()

    # -- running ----------------------------------------------------------------------------------------

    def _tracking_wanted(self: Any) -> bool:
        return self.track_row.isVisible() and self.track_box.isChecked() if hasattr(self, "track_row") else False

    def run(self: Any, wait: bool = False) -> bool:
        if not self._tracking_wanted():
            return super().run(wait)  # type: ignore[misc]
        return self.run_tracking(wait)

    def _frame_reader(self: Any) -> Any:
        """``t -> FluoImage`` as 运行 would measure it (projection or plane), safe off the UI thread."""
        path, scene, how = str(self.path), self.current_scene(), self.analysis_how()
        colours, names = list(self.img.colours), list(self.img.names)
        px, z = self.img.pixel_size, self.img.z_step  # as shown: from the file or typed in the window

        def frame(t: int) -> FluoImage:
            img = read(path, timepoint=int(t), scene=scene)
            img.colours, img.names = list(colours), list(names)
            img.pixel_size, img.z_step = px, (z if img.stack is not None or img.z_planes > 1 else None)
            return img.analysed_as(how) if how is not None else img

        return frame

    def run_tracking(self: Any, wait: bool = False) -> bool:
        """Every time point with 运行's settings, then the cells linked (``fluo.timelapse``)."""
        if self.img is None or not self._method_chosen or self.workflow is None:
            return self._refuse_run(tr("先选择一个工作流程") if self.img is not None else tr("先打开一张图像"))
        if not self.path or not Path(self.path).is_file():
            return self._refuse_run(tr("找不到图像文件：时间序列要从文件逐帧读取"))
        if self.busy() or self._track_thread is not None:
            return self._refuse_run(tr("上一次运行还没结束"))
        try:
            s = self.current_settings()
        except (KeyError, IndexError, ValueError) as e:
            return self._refuse_run(tr("参数") + f": {e}")
        n = int(self.img.n_timepoints)
        frames = list(range(n))
        name = tr(an.WORKFLOWS[self.workflow].name)
        self.task_bar.begin("analyze", f"{name} · {tr('所有时间点')}", n, repaint=wait)
        self.run_button.setEnabled(False)
        self.run_status("running", tr(f"运行中… {n} 个时间帧"))
        job = _TrackJob(self._frame_reader(), frames, s, n, self.division_box.isChecked(), int(self.img.timepoint))
        job.step.connect(lambda i, k: self.task_bar.progress("analyze", i, k, text=tr(f"{name} · 时间帧 {min(i + 1, k)} / {k}")))
        if wait:
            job.done.connect(self._tracking_done)
            job.failed.connect(self._tracking_failed)
            job.run()
            return self.timelapse is not None
        self._track_job = job
        self._track_thread = QThread(self)
        job.moveToThread(self._track_thread)
        self._track_thread.started.connect(job.run)
        job.done.connect(self._tracking_done)
        job.failed.connect(self._tracking_failed)
        job.done.connect(self._track_thread.quit)
        job.failed.connect(self._track_thread.quit)
        self._track_thread.finished.connect(self._track_thread_finished)
        self.track_stop.show()
        self._track_thread.start()
        return True

    def stop_tracking(self: Any) -> None:
        if self._track_job is not None:
            self._track_job.stopped = True
            self.track_stop.setEnabled(False)

    def _track_thread_finished(self: Any) -> None:
        for obj in (self._track_thread, self._track_job):
            if obj is not None:
                obj.deleteLater()
        self._track_thread = self._track_job = None
        self.track_stop.hide()
        self.track_stop.setEnabled(True)

    def _stop_run(self: Any, wait_ms: int = 5000) -> None:
        if self._track_thread is not None:
            self.stop_tracking()
            self._track_thread.quit()
            self._track_thread.wait(wait_ms)
        super()._stop_run(wait_ms)  # type: ignore[misc]

    def wait_for_job(self: Any, timeout_ms: int = 120000) -> None:
        from qtpy.QtCore import QCoreApplication, QElapsedTimer

        t = QElapsedTimer()
        t.start()
        while self._track_thread is not None and t.elapsed() < timeout_ms:
            QCoreApplication.processEvents()
            QThread.msleep(10)
        super().wait_for_job(timeout_ms)  # type: ignore[misc]

    def _tracking_failed(self: Any, message: str) -> None:
        self._failed(message)

    def _tracking_done(self: Any, tl: tlm.TimeLapse) -> None:
        if not tl.frames:
            self.task_bar.end("analyze")
            self.run_button.setEnabled(self._method_chosen)
            self._tell(tr("停止了：没有分析完的时间帧"))
            self.run_status("stopped", tr("停止了：没有分析完的时间帧"))
            return
        if self.result is not None:
            self._clear_results()
        t = int(self.img.timepoint) if self.img is not None and int(self.img.timepoint) in tl.cells else tl.frames[0]
        res = tl.frame_result(t, self.img if self.img is not None and int(self.img.timepoint) == t else None)
        self.timelapse = tl
        self._fill_track_results()
        self._done(res)  # ④ for the frame shown; the overrides below add the tracks
        self.edit_box.hide()  # outline edits would not reach the tracks (links are corrected in ④ instead)
        sm = tl.summary()
        stopped = "" if tl.complete else " · " + tr(f"停在第 {len(tl.frames)} 帧")
        line = tr(f"{sm['frames']} 个时间帧，{sm['tracks']} 条轨迹，{sm['divisions']} 次分裂") + stopped
        self.statusBar().showMessage(line)
        self.run_status("ok" if tl.complete else "stopped", (tr("完成") + " · " if tl.complete else "") + line)
        self._audit("run_tracking", reason=str(self.workflow or "custom"), after={"frames": sm["frames"], "tracks": sm["tracks"],
                                                                                  "divisions": sm["divisions"], **tl.link})  # fmt: skip
        if t != int(self.img.timepoint):
            self.go_to_timepoint(t)

    # -- the window's own steps, with tracks ------------------------------------------------------------

    def _clear_results(self: Any) -> None:
        super()._clear_results()  # type: ignore[misc]
        if self.timelapse is not None:
            self.timelapse = None
            self._track_pick = None
            self._fill_track_results()
            self._fill_track_chart()

    def _keep_last_result(self: Any) -> None:
        if self.timelapse is None:  # 载入上次分析结果 offers single runs only
            super()._keep_last_result()  # type: ignore[misc]

    def show_timepoint(self: Any, nxt: FluoImage) -> None:
        tl = self.timelapse
        if tl is None or self.img is None or nxt.shape != self.img.shape or nxt.n_channels != self.img.n_channels:
            super().show_timepoint(nxt)  # type: ignore[misc]
            return
        self.result = None  # the tracks stay: the frame's own result follows
        super().show_timepoint(nxt)  # type: ignore[misc]
        if self.timelapse is not tl:
            return
        res = tl.frame_result(int(nxt.timepoint), nxt)
        self.result = res
        self._result_serial += 1
        if res is None:
            self.view.clear_results()
            self.statusBar().showMessage(tr(f"时间帧 {nxt.timepoint + 1} 没有分析：停止得早"))
        else:
            self._show_result_labels()
            self._show_summary(res)
            self._show_cells(res)
        self.track_plot.set_marker(nxt.timepoint + 1)
        self._update_step_summaries()

    def _show_result_labels(self: Any) -> None:
        tl, res = self.timelapse, self.result
        if tl is None or res is None or res.dims != 2:
            super()._show_result_labels()  # type: ignore[misc]
            return
        t = int(res.image.timepoint)
        lab = tl.track_labels(t)
        if lab is None:
            self.view.clear_results()
            return
        self.view.set_outlines(lab, tl.nuclei.get(t), by_id=True)
        self.view.set_tracks(*self._track_marks(t))
        self.view.set_selection(lab == self._track_pick + 1 if self._track_pick is not None else None)

    def _track_marks(self: Any, t: int) -> tuple[list[tuple[int, float, float]], list[tuple[int, np.ndarray]]]:
        """Frame ``t``'s track numbers at the cell centres and each track's last centres."""
        tl = self.timelapse
        df = tl.table
        now = df[df["frame"] == t]
        marks = [(int(k) + 1, float(y), float(x)) for k, y, x in zip(now["track_id"], now["y"], now["x"])]
        recent = df[(df["frame"] <= t) & (df["frame"] > t - TRAIL_FRAMES) & df["track_id"].isin(now["track_id"])]
        trails = [(int(k) + 1, g.sort_values("frame")[["y", "x"]].to_numpy(float)) for k, g in recent.groupby("track_id")]
        return marks, trails

    def _show_summary(self: Any, res: an.Result) -> None:
        super()._show_summary(res)  # type: ignore[misc]
        if self.timelapse is None:
            return
        sm = self.timelapse.summary()
        rows = [(tr("时间帧"), f"{int(res.image.timepoint) + 1} / {sm['n_timepoints']}" + ("" if self.timelapse.complete else tr(f"（分析了 {sm['frames']} 帧）"))),
                (tr("轨迹"), str(sm["tracks"])), (tr("分裂"), str(sm["divisions"])), (tr("谱系"), str(sm["lineages"])),
                (tr("细胞数 · 第一帧 → 最后一帧"), f"{sm['cells_first']} → {sm['cells_last']}")]  # fmt: skip
        n = self.summary_table.rowCount()
        self.summary_table.setRowCount(n + len(rows))
        for r, (k, v) in enumerate(rows, start=n):
            self.summary_table.setItem(r, 0, QTableWidgetItem(k))
            self.summary_table.setItem(r, 1, QTableWidgetItem(v))

    # -- ④: counts and lineages -------------------------------------------------------------------------

    def _build_track_results(self: Any) -> QWidget:
        """④ 结果, under the summary: cells per frame and the lineage tree (time series only)."""
        self.track_results = QWidget()
        v = QVBoxLayout(self.track_results)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        v.addWidget(heading(tr("每个时间帧")))
        self.counts_table = QTableWidget(0, 5)
        self.counts_table.setHorizontalHeaderLabels([tr("帧"), tr("细胞数"), tr("分裂"), tr("新出现"), tr("消失")])
        self.counts_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.counts_table.verticalHeader().setVisible(False)
        self.counts_table.setMinimumHeight(140)
        self.counts_table.setToolTip(tr("分裂：这一帧出现子细胞的母细胞数。新出现、消失：不算分裂（进出视野、分割漏掉）"))
        self.counts_table.cellClicked.connect(lambda r, _c: self._go_to_frame(self.timelapse.frames[r] if self.timelapse else None))
        v.addWidget(self.counts_table)
        v.addWidget(heading(tr("谱系")))
        self.lineage_tree = QTreeWidget()
        self.lineage_tree.setColumnCount(3)
        self.lineage_tree.setHeaderLabels([tr("轨迹编号"), tr("时间帧"), tr("子细胞")])
        self.lineage_tree.header().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.lineage_tree.setMinimumHeight(160)
        self.lineage_tree.setToolTip(tr("每条轨迹从哪一帧到哪一帧；分裂的细胞下面是它的两个子细胞。点一条跳到它出现的那一帧"))
        self.lineage_tree.itemClicked.connect(self._lineage_clicked)
        v.addWidget(self.lineage_tree)
        v.addWidget(self._build_link_tools())
        self.over_time_link = QPushButton(tr("强度随时间 ›"))
        self.over_time_link.setToolTip(tr("在图像区的“图表”里看每条轨迹的强度随时间的变化（Ctrl+2）"))
        self.over_time_link.clicked.connect(lambda: self.show_page("charts"))
        v.addWidget(self.over_time_link)
        self.track_note = muted("")
        self.track_note.setWordWrap(True)
        v.addWidget(self.track_note)
        self.track_results.hide()
        return self.track_results

    def _fill_track_results(self: Any) -> None:
        tl = self.timelapse
        self.track_results.setVisible(tl is not None)
        if tl is None:
            self.counts_table.setRowCount(0)
            self.lineage_tree.clear()
            self.set_link_tool(None)
            return
        counts = tl.counts()
        self.counts_table.setRowCount(len(counts))
        for r, row in enumerate(counts.itertuples(index=False)):
            for c, v in enumerate((row.frame + 1, row.cells, row.divisions, row.tracks_started, row.tracks_ended)):
                self.counts_table.setItem(r, c, QTableWidgetItem(str(int(v))))
        tracks = tl.tracks().set_index("track_id")
        self.lineage_tree.clear()

        def add(parent: Any, node: tuple[int, list[Any]]) -> None:
            k, kids = node
            row = tracks.loc[k]
            item = QTreeWidgetItem([str(k), f"{int(row.first_frame) + 1}–{int(row.last_frame) + 1}", str(len(kids)) if kids else ""])
            item.setData(0, Qt.ItemDataRole.UserRole, int(row.first_frame))
            item.setData(1, Qt.ItemDataRole.UserRole, int(k))
            parent.addChild(item) if isinstance(parent, QTreeWidgetItem) else parent.addTopLevelItem(item)
            for kid in kids:
                add(item, kid)

        trees = tl.lineages()
        trees.sort(key=lambda n: (not n[1], n[0]))  # the lineages that divided first
        for node in trees:
            add(self.lineage_tree, node)
        self.lineage_tree.expandAll()
        link = tl.link
        self.track_note.setText(tr(f"连接：相邻帧最远 {link.get('max_distance_px', 0):.0f} 像素（约一个细胞直径），可跳过 {link.get('max_gap_frames', 0)} 帧；")
                                + (tr("跟踪分裂") if link.get("divisions") else tr("不跟踪分裂")))  # fmt: skip

    def _lineage_clicked(self: Any, item: QTreeWidgetItem, _column: int = 0) -> None:
        """A lineage row: that track picked out (image and 图表), and its first frame shown."""
        self.select_track(item.data(1, Qt.ItemDataRole.UserRole))
        self._go_to_frame(item.data(0, Qt.ItemDataRole.UserRole))

    def _go_to_frame(self: Any, t: Any) -> None:
        if t is not None:
            self.go_to_timepoint(int(t))

    # -- 图表: intensity over time ------------------------------------------------------------------------

    def _build_track_chart(self: Any) -> QWidget:
        """Above the distribution on the 图表 page (time series with tracks only): a quantity of every
        track over time, the picked track's lineage bold, a dashed line from a mother to her daughters."""
        from vexel.ui.shared.series_chart import SeriesChart

        self._track_pick = None
        self.track_chart_box = QWidget()
        v = QVBoxLayout(self.track_chart_box)
        v.setContentsMargins(0, 0, 0, 8)
        v.setSpacing(6)
        row = QHBoxLayout()
        row.addWidget(heading(tr("随时间")))
        self.track_measure = QComboBox()
        self.track_measure.setToolTip(tr("每条轨迹随时间画哪个量"))
        self.track_measure.currentIndexChanged.connect(lambda _i: self._draw_track_chart())
        row.addWidget(self.track_measure, 1)
        self.track_relative = QCheckBox(tr("相对首帧 F/F₀"))
        self.track_relative.setToolTip(tr("每条轨迹除以它出现的第一帧的值：看变化，不看细胞之间的高低"))
        self.track_relative.toggled.connect(lambda _on: self._draw_track_chart())
        row.addWidget(self.track_relative)
        v.addLayout(row)
        self.track_pick_note = muted("")
        self.track_pick_note.setWordWrap(True)
        v.addWidget(self.track_pick_note)
        self.track_plot = SeriesChart()
        self.track_plot.picked.connect(self.select_track)
        v.addWidget(self.track_plot, 1)
        self.track_chart_box.hide()
        return self.track_chart_box

    def _chart_cells(self: Any, res: an.Result | None) -> None:
        super()._chart_cells(res)  # type: ignore[misc]
        if self.timelapse is not None and res is not None:
            self.set_charts_ready(True)  # intensity over time, even with fewer than two cells in this frame
        self._fill_track_chart()

    def _fill_track_chart(self: Any) -> None:
        tl = self.timelapse
        self.track_chart_box.setVisible(tl is not None)
        if tl is None:
            self.track_measure.clear()
            self.track_plot.set_data([])
            return
        from vexel.ui.fluo.common import column_label

        cols = tl.measures()
        keep = self.track_measure.currentData()
        if [self.track_measure.itemData(i) for i in range(self.track_measure.count())] != cols:
            self.track_measure.blockSignals(True)
            self.track_measure.clear()
            for c in cols:
                self.track_measure.addItem(column_label(c), c)
            self.track_measure.blockSignals(False)
        prefer = keep if keep in cols else self._preferred_measure(cols)
        self.track_measure.setCurrentIndex(max(0, self.track_measure.findData(prefer)))
        if self._track_pick is None or self._track_pick not in set(tl.tracks()["track_id"]):
            divided = tl.tracks().query("daughters > 0")
            self._track_pick = int(divided["track_id"].iloc[0]) if len(divided) else None
        self._draw_track_chart()

    def _preferred_measure(self: Any, cols: list[str]) -> str | None:
        """A marker channel's mean intensity (not the nuclear stain's) when there is one."""
        means = [c for c in cols if c.endswith("_mean") and "|" not in c]
        s = getattr(self.result, "settings", None)
        nuclear = self.img.names[s.nuclear] if s is not None and s.nuclear is not None and self.img is not None and s.nuclear < len(self.img.names) else None
        other = [c for c in means if nuclear is None or not c.startswith(nuclear + "_")]
        return (other or means or cols or [None])[0]

    def _draw_track_chart(self: Any) -> None:
        from vexel.ui.fluo.common import column_label
        from vexel.ui.fluo_canvas import track_colour
        from vexel.ui.shared.series_chart import Series

        tl, col = self.timelapse, self.track_measure.currentData()
        if tl is None or col is None:
            self.track_plot.set_data([])
            return
        relative = self.track_relative.isChecked()
        wide = tl.series(col, relative=relative)
        x = wide.index.to_numpy(float) + 1
        lineage = set(tl.lineage_of(self._track_pick)) if self._track_pick is not None else set()
        series = [Series(int(k), x, wide[k].to_numpy(float), track_colour(int(k) + 1), int(k) in lineage) for k in wide.columns]
        tracks = tl.tracks().set_index("track_id")
        links = []
        for k in lineage:
            m = int(tracks.loc[k, "parent_id"])
            if m < 0 or m not in wide.columns:
                continue
            fm, fd = int(tracks.loc[m, "last_frame"]), int(tracks.loc[k, "first_frame"])
            links.append((fm + 1.0, float(wide.loc[fm, m]), fd + 1.0, float(wide.loc[fd, k]), track_colour(k + 1)))
        name = column_label(col) + (" / F₀" if relative else "")
        t = int(self.img.timepoint) + 1 if self.img is not None else None
        self.track_plot.set_data(series, links=links, marker=t, xlabel=tr("时间帧"), ylabel=name, empty="没有可显示的数据")
        if self._track_pick is None:
            self.track_pick_note.setText(tr("点图像里的细胞、谱系里的一行或这里的一条线，突出它的谱系"))
        else:
            row = tracks.loc[self._track_pick]
            self.track_pick_note.setText(tr(f"轨迹 {self._track_pick} · 时间帧 {int(row.first_frame) + 1}–{int(row.last_frame) + 1} · 谱系 {len(lineage)} 条轨迹；虚线：母细胞到子细胞"))
        self.chart_page.set_info(tr("强度随时间与分布"), tr(f"{len(wide.columns)} 条轨迹 · 上：每条轨迹随时间；下：这一帧每个细胞的分布"))

    def select_track(self: Any, track: Any) -> None:
        """Pick out ``track`` (None: none): its cell in the frame shown and its lineage in 图表."""
        tl = self.timelapse
        self._track_pick = None if track is None or tl is None else int(track)
        if tl is None:
            return
        self._draw_track_chart()
        if self.result is not None:
            lab = tl.track_labels(int(self.result.image.timepoint))
            self.view.set_selection(lab == self._track_pick + 1 if lab is not None and self._track_pick is not None else None)

    def tracking_shown(self: Any) -> bool:
        """The picture shows a frame of a tracked time-lapse (outlines by track)."""
        return self.timelapse is not None and self.result is not None and self.result.dims == 2

    def pick_track_at(self: Any, y: int, x: int) -> None:
        """Pick the track of the cell at (``y``, ``x``) in the frame shown (cell_pick: a table row)."""
        self.select_track(self.timelapse.track_at(int(self.result.image.timepoint), y, x))

    def _picture_clicked(self: Any, y: int, x: int) -> None:
        super()._picture_clicked(y, x)  # type: ignore[misc]
        if self.timelapse is None or self.result is None or self.view.edit_tool is not None:
            return
        t = int(self.result.image.timepoint)
        track = self.timelapse.track_at(t, y, x)
        if self._link_tool is not None:
            self._link_click(track, t)
        else:
            self.select_track(track)

    # -- ④: correcting links -------------------------------------------------------------------------------

    LINK_TOOLS = (("break", "断开", "点一个细胞：从这一帧起它是一条新轨迹。点子细胞出现的第一帧：把它和母细胞断开"),
                  ("join", "接上", "点一个细胞，再到另一帧点另一个：两条轨迹是同一个细胞，中间丢了几帧或者连错了"),
                  ("divide", "标为分裂", "先点分裂前一帧的母细胞，再到下一帧点子细胞"))  # fmt: skip
    LINK_HINTS = {"break": "点要断开的细胞", "join": "点第一个细胞", "divide": "点分裂前一帧的母细胞"}

    def _build_link_tools(self: Any) -> QWidget:
        """修改连接: 断开 · 接上 · 标为分裂, applied by clicking cells in the picture (Ctrl+Z undoes)."""
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(4)
        v.addWidget(heading(tr("修改连接")))
        row = QHBoxLayout()
        self._link_tool = None
        self._link_first = None
        self.link_buttons: dict[str, QPushButton] = {}
        for key, label, tip in self.LINK_TOOLS:
            b = QPushButton(tr(label))
            b.setObjectName("toggle")
            b.setCheckable(True)
            b.setToolTip(tr(tip))
            b.clicked.connect(lambda on, k=key: self.set_link_tool(k if on else None))
            row.addWidget(b)
            self.link_buttons[key] = b
        v.addLayout(row)
        self.link_hint = muted(tr("连错了的地方：选一个工具，再点图像里的细胞；Ctrl+Z 撤销"))
        self.link_hint.setWordWrap(True)
        v.addWidget(self.link_hint)
        return box

    def set_link_tool(self: Any, tool: str | None) -> None:
        self._link_tool = tool
        self._link_first = None
        for k, b in self.link_buttons.items():
            b.setChecked(k == tool)
        self.link_hint.setText(tr(self.LINK_HINTS[tool]) if tool else tr("连错了的地方：选一个工具，再点图像里的细胞；Ctrl+Z 撤销"))

    def _link_click(self: Any, track: int | None, t: int) -> None:
        if track is None:
            self.link_hint.setText(tr("这里没有细胞"))
            return
        tool = self._link_tool
        if tool == "break":
            self._correct_links("break", track=track, frame=t)
            return
        if self._link_first is None:
            self._link_first = (track, t)
            self.select_track(track)
            nxt = "再到另一帧点同一个细胞" if tool == "join" else "再到下一帧点子细胞"
            self.link_hint.setText(tr(f"轨迹 {track} · 时间帧 {t + 1}") + tr("；") + tr(nxt))
            return
        first, _t0 = self._link_first
        self._link_first = None
        if tool == "join":
            self._correct_links("join", first=first, second=track)
        else:
            self._correct_links("divide", mother=first, daughter=track)

    LINK_DONE = {"break": "已断开", "join": "已接上", "divide": "已标为分裂"}

    def _correct_links(self: Any, op: str, **kw: int) -> bool:
        """One link edit on the tracks (``TimeLapse.correct``), undoable; a refusal says why."""
        tl = self.timelapse
        try:
            tlm.CORRECTIONS[op](tl.table, **kw)  # does it apply? (cheap, nothing changes yet)
        except ValueError as e:
            self.link_hint.setText(tr(str(e)))
            self.statusBar().showMessage(tr(str(e)))
            return False
        self.push_undo(label=f"tracks: {op}")
        tl.correct(op, **kw)
        self._audit("correct_links", reason=op, after={**kw, "tracks": tl.summary()["tracks"]})
        self._tracks_changed()
        nxt = tr(self.LINK_HINTS[self._link_tool]) if self._link_tool else ""
        self.link_hint.setText(tr(self.LINK_DONE[op]) + (tr("；") + nxt if nxt else ""))
        self.statusBar().showMessage(tr(self.LINK_DONE[op]) + tr("；") + tr("Ctrl+Z 撤销"))
        return True

    def _tracks_changed(self: Any) -> None:
        """The tracks were edited (or an edit undone): the frame shown, ④ and 图表 again."""
        tl = self.timelapse
        if tl is None or self.img is None:
            return
        res = tl.frame_result(int(self.img.timepoint), self.img)
        self.result = res
        self._result_serial += 1
        self._fill_track_results()
        if res is not None:
            self._show_result_labels()
            self._show_summary(res)
            self._show_cells(res)
        self._update_step_summaries()

    def _snapshot_tracks(self: Any, snap: dict[str, Any]) -> dict[str, Any]:
        """The window's undo snapshot, with tracks: the tracks instead of the frame's result (undo
        must not remeasure a frame)."""
        if self.timelapse is not None:
            for k in ("result", "used", "cell_labels", "nuclear_labels"):
                snap.pop(k, None)
            snap["tracks"] = (self.timelapse, self.timelapse.table.copy(), [dict(c) for c in self.timelapse.corrections])
        return snap

    def _restore_tracks(self: Any, state: dict[str, Any]) -> None:
        tracks = state.get("tracks")
        if tracks is not None and tracks[0] is self.timelapse:
            self.timelapse.restore(tracks[1].copy(), tracks[2])
            self._link_first = None
            self._tracks_changed()

    # -- exports ------------------------------------------------------------------------------------------

    def export_csv(self: Any, path: str | Path) -> Path:
        """With tracks: every frame's cells (track columns), ``_tracks.csv`` and ``_counts.csv``, and
        the run record of the frame shown with a ``timelapse`` entry."""
        p = super().export_csv(path)  # type: ignore[misc]
        if self.timelapse is not None:
            files = tlm.export(self.timelapse, p, record_path=Path(p).with_suffix(".summary.json"))
            self.statusBar().showMessage(tr(f"已导出 {', '.join(f.name for f in files)}"))
        return p


__all__ = ["FluoTimeLapseMixin"]
