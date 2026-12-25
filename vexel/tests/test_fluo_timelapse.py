"""Cells over time (2D): the workflow on every frame, linking with divisions, counts, lineages,
the window's 所有时间点 and its exports (``vexel.packs.fluo.timelapse``, ``ui/fluo/timelapse_panel``)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tifffile  # noqa: E402

from vexel.packs.fluo import analysis as an  # noqa: E402
from vexel.packs.fluo import timelapse as tlm  # noqa: E402
from vexel.packs.fluo.io import FluoImage  # noqa: E402
from vexel.synthetic.fluo import dividing_series  # noqa: E402


def _frames(arr: np.ndarray):
    def frame(t: int) -> FluoImage:
        return FluoImage(arr[t].astype(np.float32), ["DAPI", "Actin"], ["#3b82f6", "#ef4444"], saturation=4095.0,
                         n_timepoints=len(arr), timepoint=t)  # fmt: skip

    return frame


@pytest.fixture(scope="module")
def series():
    arr, truth = dividing_series(frames=8, n_cells=6, divide={0: 4}, seed=3)
    frame = _frames(arr)
    s, _ = an.adapt(an.workflow_settings("cells", frame(0)), frame(0))
    return arr, truth, frame, s


def test_link_finds_the_division_and_keeps_the_other_cells(series):
    arr, truth, frame, s = series
    tl = tlm.run_frames(frame, list(range(len(arr))), s, n_timepoints=len(arr))
    assert tl.complete and tl.link["divisions"] and tl.base is not None
    tracks = tl.tracks()
    true_tracks = {k for _t, k, _p, _y, _x in truth}
    assert len(tracks) == len(true_tracks) == 8
    mother = tracks[tracks["daughters"] == 2]
    assert len(mother) == 1 and int(mother["divided_into"].iloc[0]) == 4 and int(mother["last_frame"].iloc[0]) == 3
    kids = tracks[tracks["parent_id"] == int(mother["track_id"].iloc[0])]
    assert len(kids) == 2 and set(kids["first_frame"]) == {4} and set(kids["generation"]) == {1}
    assert set(kids["lineage_id"]) == set(mother["lineage_id"])
    counts = tl.counts()
    assert counts["cells"].tolist() == [6, 6, 6, 6, 7, 7, 7, 7]
    assert counts["divisions"].tolist() == [0, 0, 0, 0, 1, 0, 0, 0] and counts["tracks_ended"].sum() == 0
    sm = tl.summary()
    assert sm["tracks"] == 8 and sm["divisions"] == 1 and sm["lineages"] == 6 and (sm["cells_first"], sm["cells_last"]) == (6, 7)
    lineage = next(n for n in tl.lineages() if n[1])
    assert lineage[0] == int(mother["track_id"].iloc[0]) and len(lineage[1]) == 2
    # a cell's colour value is its track in every frame
    lab4 = tl.track_labels(4)
    rows4 = tl.frame_table(4)
    for k, y, x in zip(rows4["track_id"], rows4["y"], rows4["x"]):
        assert lab4[int(round(y)), int(round(x))] == k + 1


def test_without_divisions_the_daughters_are_not_linked_to_the_mother(series):
    arr, _truth, frame, s = series
    tl = tlm.run_frames(frame, list(range(len(arr))), s, divisions=False)
    tracks = tl.tracks()
    assert (tracks["parent_id"] == -1).all() and (tracks["daughters"] == 0).all() and tl.summary()["divisions"] == 0
    assert tl.summary()["lineages"] == len(tracks)


def test_stop_links_the_frames_done(series):
    arr, _truth, frame, s = series
    seen = []
    tl = tlm.run_frames(frame, list(range(len(arr))), s, n_timepoints=len(arr), progress=lambda i, n: seen.append(i), stop=lambda: len(seen) > 3)
    assert tl.frames == [0, 1, 2, 3] and not tl.complete and tl.summary()["tracks"] == 6
    assert tl.frame_result(5) is None and tl.frame_result(2).cells["frame"].eq(2).all()


def test_series_follow_each_track_over_time(series):
    arr, _truth, frame, s = series
    tl = tlm.run_frames(frame, list(range(len(arr))), s, n_timepoints=len(arr))
    assert "Actin_mean" in tl.measures() and "track_id" not in tl.measures() and "frame" not in tl.measures()
    wide = tl.series("Actin_mean")
    assert list(wide.index) == list(range(8)) and set(wide.columns) == set(tl.tracks()["track_id"])
    mother = int(tl.tracks().query("daughters > 0")["track_id"].iloc[0])
    assert wide[mother].notna().sum() == 4  # frames 0-3, then her daughters
    rel = tl.series("Actin_mean", relative=True)
    first = rel.apply(lambda c: c.dropna().iloc[0])
    assert np.allclose(first, 1.0)
    family = tl.lineage_of(mother)
    assert family[0] == mother and len(family) == 3
    rows = tl.frame_table(5)
    k, y, x = int(rows["track_id"].iloc[0]), int(round(rows["y"].iloc[0])), int(round(rows["x"].iloc[0]))
    assert tl.track_at(5, y, x) == k and tl.track_at(5, 0, 0) is None


def test_droplet_linking_is_unchanged_without_divisions():
    from vexel.ops.registry import Context
    from vexel.ops.track import LinkParams, link

    det = pd.DataFrame({"frame": [0, 1, 2, 0, 1, 2], "centroid_y_px": [5, 6, 7, 40, 40, 41], "centroid_x_px": [5, 5, 5, 40, 41, 41]})
    out = link(LinkParams(max_distance_px=5), Context(frame_shape=(64, 64), n_frames=3), table=det).outputs["table"]
    assert "parent_id" not in out and out["track_id"].tolist() == [0, 0, 0, 1, 1, 1]


def test_export_writes_three_tables_and_the_record_entry(series, tmp_path):
    from vexel.packs.fluo import record

    arr, _truth, frame, s = series
    tl = tlm.run_frames(frame, list(range(len(arr))), s, n_timepoints=len(arr))
    p = tmp_path / "cells.csv"
    rec = record.save(tl.frame_result(0), p, workflow="cells")
    files = tlm.export(tl, p, record_path=rec)
    names = [f.name for f in files]
    assert names[:3] == ["cells.csv", "cells_tracks.csv", "cells_counts.csv"] and names[-1] == "cells.summary.json"
    wide = [n for n in names if n.endswith("_over_time.csv")]
    assert "cells_Actin_mean_over_time.csv" in wide
    over = pd.read_csv(tmp_path / "cells_Actin_mean_over_time.csv")
    assert len(over) == 8 and over.columns[0] == "frame" and len(over.columns) == 1 + len(tl.tracks())
    table = pd.read_csv(p)
    assert len(table) == len(tl.table) and {"frame", "track_id", "parent_id", "lineage_id"} <= set(table.columns)
    assert len(pd.read_csv(tmp_path / "cells_counts.csv")) == 8
    js = json.loads(rec.read_text(encoding="utf-8"))
    assert js["timelapse"]["link"]["divisions"] and js["timelapse"]["frames"] == list(range(8)) and js["timelapse"]["summary"]["divisions"] == 1
    assert record.load(rec)["workflow"] == "cells"  # the record still loads


def test_window_tracks_cells_over_all_time_points(tmp_path, monkeypatch):
    from qtpy.QtWidgets import QApplication

    from vexel.ui.fluo_window import FluoWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(FluoWindow, "_ask", lambda self, title, text: True)  # no modal questions
    app = QApplication.instance() or QApplication([])
    arr, _truth = dividing_series(frames=6, n_cells=4, divide={1: 3}, seed=5)
    path = tmp_path / "series.ome.tif"
    tifffile.imwrite(path, arr, ome=True, metadata={"axes": "TCYX", "Channel": {"Name": ["DAPI", "Actin"]}})
    w = FluoWindow()
    w.show()
    try:
        assert w.open_path(path, offer=False)
        w.choose_workflow("cells")
        assert w.track_row.isVisibleTo(w) and not w.track_box.isChecked() and w.division_box.isChecked()
        w.track_box.setChecked(True)
        assert w.run(wait=True)
        tl = w.timelapse
        assert tl is not None and tl.complete and tl.summary()["divisions"] == 1
        assert w.result is not None and w.result.image.timepoint == 0 and w.edit_box.isHidden()
        assert w.track_results.isVisibleTo(w) and w.counts_table.rowCount() == 6 and w.lineage_tree.topLevelItemCount() == 4
        top = w.lineage_tree.topLevelItem(0)
        assert top.childCount() == 2  # the lineage that divided comes first
        labels = [w.summary_table.item(r, 0).text() for r in range(w.summary_table.rowCount())]
        assert "轨迹" in labels and "分裂" in labels
        assert w.view._by_id and len(w.view._track_items) >= 4
        # another frame: its own cells and table, the tracks stay
        w.t_slider.setValue(4)
        app.processEvents()
        assert w.timelapse is tl and w.result is not None and w.result.image.timepoint == 4
        assert w.result.cells["frame"].eq(4).all() and len(w.result.cells) == 5
        assert any(it.__class__.__name__ == "QGraphicsPathItem" for it in w.view._track_items)  # trails
        # a lineage row jumps to the frame its track starts in and picks the track out
        w._lineage_clicked(top.child(0))
        assert w.t_slider.value() == 3 and w._track_pick == top.child(0).data(1, 256)
        # 图表: every track over time, the picked lineage bold, a dashed line to each daughter
        w.show_page("charts")
        app.processEvents()
        assert w.track_chart_box.isVisibleTo(w) and w.track_measure.currentData() == "Actin_mean"
        bold = [s.key for s in w.track_plot.series if s.bold]
        assert len(w.track_plot.series) == len(tl.tracks()) and len(bold) == 3 and len(w.track_plot.links) == 2
        assert w.track_plot.marker == 4
        w.track_relative.setChecked(True)
        assert "F₀" in w.track_plot.ylabel
        # a click on a cell in the picture picks its track
        w.show_page("image")
        rows = tl.frame_table(3)
        lone = int(tl.tracks().query("daughters == 0 and parent_id < 0")["track_id"].iloc[0])
        r = rows[rows["track_id"] == lone].iloc[0]
        w._picture_clicked(int(round(r["y"])), int(round(r["x"])))
        assert w._track_pick == lone and [s.key for s in w.track_plot.series if s.bold] == [lone]
        # 修改连接: 断开 a daughter from her mother, 撤销, then 标为分裂 puts it back by hand
        def click(track: int, t: int) -> None:
            w.go_to_timepoint(t)
            r = tl.frame_table(t).query(f"track_id == {track}").iloc[0]
            w._picture_clicked(int(round(r["y"])), int(round(r["x"])))

        mother = int(tl.tracks().query("daughters > 0")["track_id"].iloc[0])
        daughter = int(tl.tracks().query(f"parent_id == {mother}")["track_id"].iloc[0])
        w.link_buttons["break"].click()
        assert w._link_tool == "break" and w.link_buttons["break"].isChecked()
        click(daughter, 3)
        assert tl.corrections == [{"op": "break", "track": daughter, "frame": 3}] and w.timelapse.tracks().query(f"track_id == {mother}")["daughters"].iloc[0] == 1
        assert w.lineage_tree.topLevelItem(0).childCount() == 1 and "已断开" in w.link_hint.text()
        assert w.undo_any() and tl.corrections == [] and tl.tracks().query(f"track_id == {mother}")["daughters"].iloc[0] == 2
        assert w.redo_any() and tl.corrections and tl.tracks().query(f"track_id == {mother}")["daughters"].iloc[0] == 1
        w.link_buttons["divide"].click()
        click(mother, 2)
        assert "子细胞" in w.link_hint.text()
        click(daughter, 3)
        assert tl.corrections[-1] == {"op": "divide", "mother": mother, "daughter": daughter}
        assert tl.tracks().query(f"track_id == {mother}")["daughters"].iloc[0] == 2
        click(daughter, 3)  # 标为分裂 the wrong way round: refused, nothing changes
        click(mother, 2)
        assert "母细胞要比子细胞早出现" in w.link_hint.text() and len(tl.corrections) == 2
        w.link_buttons["divide"].click()  # off again: clicks pick tracks
        assert w._link_tool is None
        # exports: every frame, tracks, counts, the record with the link settings
        out = w.export_csv(tmp_path / "out.csv")
        assert len(pd.read_csv(out)) == len(tl.table) and (tmp_path / "out_tracks.csv").is_file()
        assert "timelapse" in json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
        # another workflow drops the tracks
        w.choose_workflow("positivity")
        assert w.timelapse is None and w.track_results.isHidden()
        # in the background, with 停止 after the first frames
        w.choose_workflow("cells")
        assert w.run() and w.track_stop.isVisibleTo(w)
        w._track_job.step.connect(lambda i, _n: w.stop_tracking() if i >= 2 else None)  # 停止 during frame 3
        w.wait_for_job()
        assert w.timelapse is not None and 3 <= len(w.timelapse.frames) <= 5 and not w.timelapse.complete
        assert w.track_stop.isHidden() and "停" in w.statusBar().currentMessage()
    finally:
        w.close()


def test_a_daughter_taken_for_the_mother_going_on_is_a_division():
    # frame 0-1: one cell at x=50; frame 2: daughters at x=44 (linked on as the mother) and x=58 (new)
    df = pd.DataFrame({"frame": [0, 1, 2, 2, 3, 3], "y": [50.0] * 6, "x": [50, 50, 44, 58, 43, 59],
                       "track_id": [0, 0, 0, 1, 0, 1], "parent_id": [-1] * 6, "lineage_id": [0, 0, 0, 1, 0, 1]})  # fmt: skip
    out, added = tlm.split_continuations(df, 20.0)
    assert added == 1
    mother = out.loc[out["frame"] == 0, "track_id"].iloc[0]
    assert set(out.loc[out["frame"] < 2, "track_id"]) == {mother}
    kids = out[out["frame"] >= 2]
    assert kids["track_id"].nunique() == 2 and (kids["parent_id"] == mother).all() and (out["lineage_id"] == 0).all()
    # a cell coming in far from every other one is no division
    far = df.assign(x=[50, 50, 50, 150, 51, 151])
    assert tlm.split_continuations(far, 20.0)[1] == 0


def test_a_click_on_a_line_picks_its_series():
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    from vexel.ui.shared.series_chart import Series, SeriesChart

    QApplication.instance() or QApplication([])
    chart = SeriesChart()
    chart.resize(400, 260)
    x = np.arange(1, 6, dtype=float)
    chart.set_data([Series(3, x, np.full(5, 10.0), (255, 0, 0)), Series(7, x, np.full(5, 20.0), (0, 0, 255), bold=True)],
                   links=[(2.0, 10.0, 3.0, 20.0, (0, 0, 255))], marker=3.0, xlabel="t", ylabel="v")  # fmt: skip
    chart.grab()  # paints, which places the lines
    got: list[int] = []
    chart.picked.connect(got.append)
    pts = dict(chart._points)
    p = pts[7][1]
    QTest.mouseClick(chart, Qt.MouseButton.LeftButton, pos=QPoint(int(p.x()), int(p.y())))
    q = pts[3][2]
    QTest.mouseClick(chart, Qt.MouseButton.LeftButton, pos=QPoint(int(q.x()), int(q.y())))
    assert got == [7, 3]
    chart.set_data([])
    assert chart.series == []


def _toy() -> pd.DataFrame:
    """Track 0: frames 0-4 (goes on through a division the linker missed: track 1 starts at 2 next
    to it); track 2: frames 0-1; track 3: frames 3-4 (the same cell as 2, lost for a frame)."""
    rows = [(f, 0, 50.0, 50.0 - f) for f in range(5)] + [(f, 1, 50.0, 60.0 + f) for f in (2, 3, 4)]
    rows += [(f, 2, 10.0, 10.0) for f in (0, 1)] + [(f, 3, 10.0, 12.0) for f in (3, 4)]
    df = pd.DataFrame(rows, columns=["frame", "track_id", "y", "x"])
    df["cell"] = range(len(df))
    df["parent_id"] = -1
    return tlm._relineage(df)


def test_link_corrections_break_join_and_divide():
    df = _toy()
    # 标为分裂: track 0 goes on past frame 2, so it is cut there; both parts after are daughters
    d = tlm.mark_division(df, mother=0, daughter=1)
    kids = d[(d["frame"] >= 2) & (d["y"] == 50)].groupby("track_id")["parent_id"].first()
    assert set(kids) == {0} and len(kids) == 2 and d.loc[d["frame"] < 2, "track_id"].eq(0).any()
    assert d.loc[d["track_id"].isin(kids.index), "lineage_id"].nunique() == 1
    # 接上: 2 and 3 are one cell (in either order of clicks)
    for a, b in ((2, 3), (3, 2)):
        j = tlm.join_tracks(df, first=a, second=b)
        assert set(j.loc[j["x"] <= 12, "track_id"]) == {2} and 3 not in set(j["track_id"])
    # 断开: from frame 3 on, track 0 is a new track without a mother
    b = tlm.break_link(df, track=0, frame=3)
    new = int(b.loc[(b["frame"] == 3) & (b["y"] == 50) & (b["x"] < 50), "track_id"].iloc[0])
    assert new not in (0, 1, 2, 3) and b.loc[b["track_id"] == new, "parent_id"].eq(-1).all()
    assert b["lineage_id"].nunique() == df["lineage_id"].nunique() + 1
    # 断开 a daughter at her first frame: cut from her mother
    c = tlm.break_link(d, track=1, frame=2)
    assert c.loc[c["track_id"] == 1, "parent_id"].eq(-1).all()
    # what cannot be done says why
    for bad in (lambda: tlm.join_tracks(df, first=0, second=1), lambda: tlm.mark_division(df, mother=1, daughter=0),
                lambda: tlm.break_link(df, track=2, frame=0), lambda: tlm.join_tracks(d, first=0, second=3)):
        with pytest.raises(ValueError):
            bad()


def test_corrections_are_recorded_undone_and_replayed(series):
    arr, _truth, frame, s = series
    tl = tlm.run_frames(frame, list(range(len(arr))), s, n_timepoints=len(arr))
    before, n = tl.table.copy(), tl.summary()["divisions"]
    daughter = int(tl.tracks().query("parent_id >= 0")["track_id"].iloc[0])
    tl.correct("break", track=daughter, frame=4)
    assert tl.corrections == [{"op": "break", "track": daughter, "frame": 4}] and tl.summary()["divisions"] == n  # one daughter left
    assert int(tl.tracks().query("daughters > 0")["daughters"].iloc[0]) == 1
    tl.restore(before, [])
    assert tl.corrections == [] and tl.tracks().query("daughters > 0")["daughters"].iloc[0] == 2
    again = tlm.run_frames(frame, list(range(len(arr))), s, n_timepoints=len(arr))
    assert tlm.apply_corrections(again, [{"op": "break", "track": daughter, "frame": 4}, {"op": "join", "first": 0, "second": 0}]) != []
    assert len(again.corrections) == 1 and int(again.tracks().query("daughters > 0")["daughters"].iloc[0]) == 1
