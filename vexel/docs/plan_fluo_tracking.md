# Fluorescence: cells over time (tracking) — plan

Status 2026-12-25: **2D tracking with counts, lineages and intensity over time built (items 1–3,
4 (corrections), 5 without TrackMate XML, 6 written but not replayed). 4D not started.**

Decided 2026-12-25: 2D first; counts and lineages before intensity over time; divisions on by
default (a lineage needs them), with a switch (③ 分裂).

## What exists now

- Time series (T) open as before (`packs/fluo/io.read(..., timepoint=t)`, one frame read at a time).
- Under the image: 时间帧 T slider, ▶ (plays the time points in a loop, 4 per second) and `3 / 10`.
  Moving to another time point keeps the workflow, the channels' colours and display ranges and
  the ② preprocessing; the last 16 frames read stay in memory. A result belongs to the frame it was
  run on and is removed when the frame changes (the status bar says so).
- The linker exists and is shared: `ops/track.py` (`track.link`, laptrack, gap closing, optional
  global-flow removal), used by the droplet module.

## What was built (2026-12-25)

- `packs/fluo/timelapse.py`: `run_frames` (the workflow on every frame with 运行's settings, not
  fitted again per frame; `stop()` keeps the frames done), `link_cells` (`track.link` on the cell
  centres, at most one median cell diameter between frames, gaps of 1 frame bridged; laptrack's
  split linking for divisions), `split_continuations` (a division the linker took for the mother
  going on: a new track starting next to a cell that was there the frame before), `TimeLapse`
  (`counts`, `tracks`, `lineages`, `summary`, `track_labels`, `frame_result`), `export`.
- `ops/track.py`: `LinkParams.divisions` (default off, so droplets link as before): `parent_id`,
  `lineage_id` columns.
- Window (`ui/fluo/timelapse_panel.py`): ③ 分析 → 所有时间点（跟踪细胞）and 分裂 (time series
  analysed in 2D only), 停止 while it runs; the picture shows each frame's cells coloured by track
  (the same colour in every frame), the track number on each cell and the last 5 centres as a
  trail; ④ 结果: 时间帧 / 轨迹 / 分裂 / 谱系 rows, a table per time point (cells, divisions, appeared,
  gone) and the lineage tree (a click goes to the frame the track starts in). Outline edits are off
  while tracks are shown. 导出表格 writes every frame's cells (track columns), `_tracks.csv`,
  `_counts.csv`, and a `timelapse` entry (frames, link settings, summary, table digest) in the record.
- Intensity over time (图表, above the frame's distribution): any per-cell quantity of every track
  against the time point (`TimeLapse.series`), optionally relative to the track's first frame
  (F/F₀); the picked track's lineage bold with a dashed line from a mother to each daughter, the
  time point shown marked. A track is picked by clicking its cell in the image, its row under 谱系
  or its line (`ui/shared/series_chart.SeriesChart`, shared). Export adds, per channel mean,
  `<stem>_<channel>_mean_over_time.csv` (frames × tracks).
- Corrections (④ 修改连接): `break_link`, `join_tracks`, `mark_division` on the table
  (`TimeLapse.correct`, recorded in `corrections`, `apply_corrections` repeats them on a rebuild,
  skipping the ones that no longer apply); undo through the window's snapshot stack (the tracks,
  not the frame's result). Track ids stay; lineages are recomputed from the mothers.
- Not yet: replaying the `timelapse` entry (`vexel fluo rerun` and 载入记录 run the frame recorded),
  the HTML report's tracking section, TrackMate XML, 4D.

## What tracking would add (proposal)

1. **Run on every frame** (③ 分析 → 区域 gets "所有时间点"): the chosen workflow on each frame in
   the background (the task bar shows frame i / n; cancel keeps the frames done). Per frame: the
   label image and the per-cell table, as today. Memory: labels as uint16/uint32 per frame,
   ~0.1 MB per 256² frame; tables small. Large files: frames are read one by one (the reader
   session's lazy T slicing helps; no change to `readers/` from here).
2. **Link** the cells frame to frame with `track.link` on the cell centroids (`max_distance_px`
   from the median nucleus diameter, gap closing 1 frame). Divisions: laptrack's split linking
   (on by default for cells; a parent with two daughters). Output: `track_id`, `parent_id`
   columns in the cell table; one row per cell per frame.
3. **Show**: outlines coloured by track (the same colour across frames), the current frame's cells
   labelled with their track number, and a thin trail of the last N centroids per track. Clicking
   a cell selects its track; ④ 结果 shows the track's intensity per channel over time (a line
   chart in 图表) and its lineage if it divided.
4. **Corrections**: break a link, join two tracks, mark a division — the same edit mechanism as the
   outline edits (`ui/fluo/edit_controller.py`), recorded in the record so a rebuild repeats them.
5. **Export**: per-cell-per-frame CSV with track columns, a per-track summary (lifetime, mean and
   final intensity, division frame), TrackMate-compatible XML as an option.
6. **Record**: the frames analysed, the link settings and the corrections in the `.summary.json`,
   replayed by `packs/fluo/record.py` (old records without tracking load as before).

## Sizes

- 1–2 (batch over frames + linking, tests on a synthetic moving-cell series): about 2 days.
- 3 (display by track, selection, intensity over time): about 2 days.
- 4–6 (corrections, exports, record): about 2–3 days.

## Decisions needed

- Divisions on by default? (yes for proliferating cell lines; off for fixed-cell time courses.)
- Should frame-by-frame analysis also be offered for z-stacks over time (4D), or 2D only first?
- Which output matters most first: intensity over time per cell, or counts and lineages?
