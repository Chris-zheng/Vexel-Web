"""Cells over time, 2D (``docs/plan_fluo_tracking.md``): the chosen workflow on every frame of a time
series with the same settings, the cells linked frame to frame by their centres (``track.link``,
laptrack), divisions optional, then the counts per frame and the lineages.

A cell is one row per frame it appears in: ``frame``, ``cell`` (its number in that frame's label
image), the measurements of the workflow, ``track_id`` (the same cell over time), ``parent_id``
(the track it divided from, -1: none) and ``lineage_id`` (every track descending from one cell).
A daughter starts a new track; its mother's track ends at the division."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from vexel.packs.fluo import analysis as an
from vexel.packs.fluo.io import FluoImage

DISTANCE_PER_DIAMETER = 1.0  # a cell moves at most about its own diameter between frames
MIN_DISTANCE_PX = 5.0
TRACK_COLUMNS = ("track_id", "parent_id", "lineage_id")


@dataclass
class TimeLapse:
    frames: list[int]  # the time points analysed, in order (all of them unless stopped)
    n_timepoints: int  # in the file
    cells: dict[int, np.ndarray]  # frame -> label image (the value is the table's ``cell``)
    nuclei: dict[int, np.ndarray | None]
    table: pd.DataFrame  # one row per cell per frame, with the track columns
    summaries: dict[int, dict[str, Any]]  # each frame's summary, as a single run gives it
    link: dict[str, Any] = field(default_factory=dict)  # max_distance_px, max_gap_frames, divisions
    qc: dict[str, float] = field(default_factory=dict)
    base: an.Result | None = None  # the whole result of one frame (``keep``): settings, QC, corrections
    corrections: list[dict[str, Any]] = field(default_factory=list)  # link edits, in order (``correct``)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)  # tracks, counts, summary

    def correct(self, op: str, **kw: int) -> None:
        """A link edit by hand (``CORRECTIONS``: break, join, divide); recorded so a rebuild repeats it.
        Raises ``ValueError`` (a sentence for the person) when it does not apply."""
        self.table = CORRECTIONS[op](self.table, **kw)
        self.corrections.append({"op": op, **{k: int(v) for k, v in kw.items()}})
        self._cache.clear()

    def restore(self, table: pd.DataFrame, corrections: list[dict[str, Any]]) -> None:
        """Back to an earlier table and corrections (undo)."""
        self.table = table
        self.corrections = [dict(c) for c in corrections]
        self._cache.clear()

    def frame_result(self, t: int, image: FluoImage | None = None) -> an.Result | None:
        """Frame ``t`` as a single run's result (labels, table with the track columns, summary) on
        ``base``'s settings and corrections; its channel arrays are ``base``'s (not for remeasuring)."""
        import dataclasses

        from vexel.packs.fluo import segment as sg

        if self.base is None or t not in self.cells:
            return None
        b = self.base.segmentation
        nuc, cel = self.nuclei.get(t), self.cells[t]
        seg = sg.Segmentation(nuc if b.cells is not None else cel, cel if b.cells is not None else None, b.used, b.note, b.details)
        return dataclasses.replace(self.base, image=image or self.base.image, segmentation=seg, cells=self.frame_table(t),
                                   summary=self.summaries[t], meas_base=None)  # fmt: skip

    @property
    def complete(self) -> bool:
        return len(self.frames) == self.n_timepoints

    def frame_table(self, t: int) -> pd.DataFrame:
        return self.table[self.table["frame"] == t].reset_index(drop=True)

    def track_labels(self, t: int) -> np.ndarray | None:
        """Frame ``t``'s label image with each cell's value its ``track_id`` + 1 (the same value,
        hence the same colour, in every frame)."""
        lab = self.cells.get(t)
        if lab is None:
            return None
        rows = self.frame_table(t)
        lut = np.zeros(int(lab.max()) + 1, np.int64)
        lut[rows["cell"].to_numpy(int)] = rows["track_id"].to_numpy(int) + 1
        return lut[lab]

    def counts(self) -> pd.DataFrame:
        if "counts" not in self._cache:
            self._cache["counts"] = self._counts()
        return self._cache["counts"]

    def _counts(self) -> pd.DataFrame:
        """Per frame: cells, divisions (mothers dividing into this frame), tracks that start
        (not daughters, not the first frame) and tracks that end (not by dividing, not the last frame)."""
        tr = self.tracks()
        first, last = self.frames[0], self.frames[-1]
        out = []
        for t in self.frames:
            n = int((self.table["frame"] == t).sum())
            divided = int(((tr["divided_into"] == t)).sum())
            started = int(((tr["first_frame"] == t) & (tr["parent_id"] < 0)).sum()) if t != first else 0
            ended = int(((tr["last_frame"] == t) & (tr["daughters"] == 0)).sum()) if t != last else 0
            out.append({"frame": t, "cells": n, "divisions": divided, "tracks_started": started, "tracks_ended": ended})
        return pd.DataFrame(out)

    def tracks(self) -> pd.DataFrame:
        if "tracks" not in self._cache:
            self._cache["tracks"] = self._tracks()
        return self._cache["tracks"]

    def _tracks(self) -> pd.DataFrame:
        """One row per track: its lineage, mother, first and last frame, frames seen, how many
        daughters and the frame they appear in (-1: it did not divide)."""
        df = self.table
        if df.empty:
            return pd.DataFrame(columns=["track_id", "lineage_id", "parent_id", "first_frame", "last_frame", "frames", "daughters", "divided_into", "generation"])
        g = df.groupby("track_id")
        out = pd.DataFrame({
            "track_id": g.size().index.to_numpy(int),
            "lineage_id": g["lineage_id"].first().to_numpy(int),
            "parent_id": g["parent_id"].first().to_numpy(int),
            "first_frame": g["frame"].min().to_numpy(int),
            "last_frame": g["frame"].max().to_numpy(int),
            "frames": g.size().to_numpy(int),
        })  # fmt: skip
        kids = out[out["parent_id"] >= 0].groupby("parent_id")["first_frame"]
        out["daughters"] = out["track_id"].map(kids.size()).fillna(0).astype(int)
        out["divided_into"] = out["track_id"].map(kids.min()).fillna(-1).astype(int)
        parent = dict(zip(out["track_id"], out["parent_id"]))

        def generation(t: int) -> int:
            n = 0
            while parent.get(t, -1) >= 0 and n < len(parent):
                t, n = parent[t], n + 1
            return n

        out["generation"] = [generation(int(t)) for t in out["track_id"]]
        return out

    def lineages(self) -> list[tuple[int, list[Any]]]:
        """Each lineage as a tree: [(track_id, [children trees])] for the tracks without a mother."""
        tr = self.tracks()
        kids: dict[int, list[int]] = {}
        for t, p in zip(tr["track_id"], tr["parent_id"]):
            if p >= 0:
                kids.setdefault(int(p), []).append(int(t))

        def tree(t: int) -> tuple[int, list[Any]]:
            return t, [tree(c) for c in sorted(kids.get(t, []))]

        return [tree(int(t)) for t in tr.loc[tr["parent_id"] < 0, "track_id"]]

    def measures(self) -> list[str]:
        """The table's per-cell quantities that can be followed over time (numbers, not ids or positions)."""
        skip = {"frame", "cell", "y", "x", *TRACK_COLUMNS}
        return [c for c in self.table.columns if c not in skip and pd.api.types.is_numeric_dtype(self.table[c])
                and not pd.api.types.is_bool_dtype(self.table[c])]  # fmt: skip

    def series(self, column: str, *, relative: bool = False) -> pd.DataFrame:
        """``column`` over time: one row per frame analysed, one column per track (NaN where the
        track is not there). ``relative``: each track divided by its first value (F/F₀)."""
        key = f"series:{column}:{relative}"
        if key not in self._cache:
            self._cache[key] = self._series(column, relative)
        return self._cache[key]

    def _series(self, column: str, relative: bool) -> pd.DataFrame:
        wide = self.table.pivot_table(index="frame", columns="track_id", values=column, aggfunc="mean").reindex(self.frames)
        if relative:
            first = wide.apply(lambda col: col.dropna().iloc[0] if col.notna().any() else np.nan)
            wide = wide / first.replace(0, np.nan)
        return wide

    def lineage_of(self, track: int) -> list[int]:
        """Every track of ``track``'s lineage (its first cell and all that descend from it), mothers first."""
        tr = self.tracks()
        if track not in set(tr["track_id"]):
            return []
        lin = int(tr.loc[tr["track_id"] == track, "lineage_id"].iloc[0])
        part = tr[tr["lineage_id"] == lin].sort_values(["generation", "track_id"])
        return [int(t) for t in part["track_id"]]

    def track_at(self, t: int, y: int, x: int) -> int | None:
        """The track of the cell at pixel (``y``, ``x``) in frame ``t``."""
        lab = self.track_labels(t)
        if lab is None or not (0 <= y < lab.shape[0] and 0 <= x < lab.shape[1]) or lab[y, x] == 0:
            return None
        return int(lab[y, x]) - 1

    def summary(self) -> dict[str, Any]:
        if "summary" not in self._cache:
            self._cache["summary"] = self._summary()
        return dict(self._cache["summary"])

    def _summary(self) -> dict[str, Any]:
        tr = self.tracks()
        c = self.counts()
        return {
            "frames": len(self.frames), "n_timepoints": self.n_timepoints, "tracks": int(len(tr)),
            "lineages": int(tr["lineage_id"].nunique()) if len(tr) else 0, "divisions": int((tr["daughters"] > 0).sum()) if len(tr) else 0,
            "cells_first": int(c["cells"].iloc[0]) if len(c) else 0, "cells_last": int(c["cells"].iloc[-1]) if len(c) else 0,
            "median_track_frames": float(tr["frames"].median()) if len(tr) else 0.0,
        }  # fmt: skip


def link_distance(table: pd.DataFrame) -> float:
    """How far a cell may move between frames: about one median cell diameter (from the areas)."""
    if table.empty or "area_px" not in table:
        return 30.0
    d = float(np.median(2.0 * np.sqrt(table["area_px"].to_numpy(float) / np.pi)))
    return max(MIN_DISTANCE_PX, DISTANCE_PER_DIAMETER * d)


def link_cells(table: pd.DataFrame, *, divisions: bool = True, max_distance_px: float | None = None,
               max_gap_frames: int = 1) -> tuple[pd.DataFrame, dict[str, Any], dict[str, float]]:  # fmt: skip
    """``table`` (rows of every frame, ``frame``, ``y``, ``x``) with the track columns; the link
    settings used; the linker's QC."""
    from vexel.ops.registry import Context
    from vexel.ops.track import LinkParams, link

    dist = float(max_distance_px) if max_distance_px else link_distance(table)
    params = LinkParams(max_distance_px=dist, max_gap_frames=int(max_gap_frames), divisions=bool(divisions))
    det = table.rename(columns={"y": "centroid_y_px", "x": "centroid_x_px"})
    n = int(table["frame"].max()) + 1 if len(table) else 1
    res = link(params, Context(frame_shape=(1, 1), n_frames=n), table=det)
    out = res.outputs["table"].rename(columns={"centroid_y_px": "y", "centroid_x_px": "x"})
    qc = dict(res.qc)
    if not divisions:  # one lineage per track
        out["parent_id"] = -1
        out["lineage_id"] = out["track_id"]
    else:
        out, fixed = split_continuations(out, dist)
        qc["divisions_from_continuations"] = float(fixed)
    settings = {"max_distance_px": round(dist, 2), "max_gap_frames": int(max_gap_frames), "divisions": bool(divisions)}
    return out, settings, qc


def split_continuations(df: pd.DataFrame, max_distance_px: float) -> tuple[pd.DataFrame, int]:
    """Divisions the linker took for a mother going on: a track without a mother that starts at
    frame ``f`` (not the first) within ``max_distance_px`` of a track that was there at ``f - 1``
    and goes on at ``f`` within ``max_distance_px`` of it, too. The mother's track then ends at
    ``f - 1``; what went on becomes a new track; both are her daughters. Ids are then renumbered
    by first appearance. Returns the table and how many divisions were added."""
    if df.empty:
        return df, 0
    df = df.copy()
    first = int(df["frame"].min())
    pos = {(int(f), int(k)): (y, x) for f, k, y, x in zip(df["frame"], df["track_id"], df["y"], df["x"])}
    starts = df.groupby("track_id")["frame"].min()
    parent = df.groupby("track_id")["parent_id"].first()
    next_id = int(df["track_id"].max()) + 1
    added = 0
    for k, f in sorted(starts.items(), key=lambda kv: (kv[1], kv[0])):
        if f == first or parent[k] >= 0:
            continue
        y0, x0 = pos[(f, k)]
        best, best_d = None, max_distance_px
        for (ff, m), (y, x) in pos.items():
            if ff != f - 1 or m == k or (f, m) not in pos:
                continue
            d = float(np.hypot(y - y0, x - x0))
            yn, xn = pos[(f, m)]
            if d <= best_d and float(np.hypot(yn - y0, xn - x0)) <= max_distance_px:
                best, best_d = m, d
        if best is None:
            continue
        later = (df["track_id"] == best) & (df["frame"] >= f)
        df.loc[later, "track_id"] = next_id
        df.loc[df["parent_id"] == best, "parent_id"] = next_id  # her later daughters are her continuation's
        df.loc[later, "parent_id"] = best
        df.loc[df["track_id"] == k, "parent_id"] = best
        lineage = int(df.loc[df["track_id"] == best, "lineage_id"].iloc[0])
        df.loc[df["track_id"].isin([k, next_id]), "lineage_id"] = lineage
        for (ff, m) in [key for key in pos if key[1] == best and key[0] >= f]:
            pos[(ff, next_id)] = pos.pop((ff, m))
        parent[next_id] = best
        parent[k] = best
        next_id += 1
        added += 1
    if added:  # ids by first appearance again, as track.link gives them
        order = df.sort_values(["frame"], kind="stable")["track_id"].drop_duplicates().tolist()
        new = {old: i for i, old in enumerate(order)}
        df["track_id"] = df["track_id"].map(new).astype(np.int64)
        df["parent_id"] = df["parent_id"].map(lambda p: new.get(p, -1)).astype(np.int64)
        lin = df.sort_values(["frame"], kind="stable")["lineage_id"].drop_duplicates().tolist()
        df["lineage_id"] = df["lineage_id"].map({old: i for i, old in enumerate(lin)}).astype(np.int64)
    return df, added


# -- correcting links by hand -----------------------------------------------------------------------


def _span(df: pd.DataFrame, track: int) -> tuple[int, int]:
    f = df.loc[df["track_id"] == track, "frame"]
    if f.empty:
        raise ValueError(f"没有轨迹 {track}")
    return int(f.min()), int(f.max())


def _parent(df: pd.DataFrame, track: int) -> int:
    return int(df.loc[df["track_id"] == track, "parent_id"].iloc[0])


def _relineage(df: pd.DataFrame) -> pd.DataFrame:
    """``lineage_id`` again from the mothers: every track gets its first ancestor's lineage, numbered
    by first appearance."""
    parent = df.groupby("track_id")["parent_id"].first().to_dict()

    def root(k: int) -> int:
        seen = set()
        while parent.get(k, -1) >= 0 and parent[k] in parent and k not in seen:
            seen.add(k)
            k = parent[k]
        return k

    roots = df["track_id"].map(lambda k: root(int(k)))
    order = {r: i for i, r in enumerate(pd.unique(roots[df["frame"].sort_values(kind="stable").index]))}
    df = df.copy()
    df["lineage_id"] = roots.map(order).astype(np.int64)
    return df


def break_link(df: pd.DataFrame, *, track: int, frame: int) -> pd.DataFrame:
    """Cut ``track`` before ``frame``: from there it is a new track (her later daughters go with it).
    At the track's first frame, a daughter is cut from her mother."""
    first, last = _span(df, track)
    df = df.copy()
    if frame <= first:
        if _parent(df, track) < 0:
            raise ValueError("这条轨迹在这一帧开始，前面没有连着的细胞")
        df.loc[df["track_id"] == track, "parent_id"] = -1
        return _relineage(df)
    if frame > last:
        raise ValueError("这条轨迹在这一帧之前已经结束")
    new = int(df["track_id"].max()) + 1
    later = (df["track_id"] == track) & (df["frame"] >= frame)
    df.loc[df["parent_id"] == track, "parent_id"] = new
    df.loc[later, "track_id"] = new
    df.loc[later, "parent_id"] = -1
    return _relineage(df)


def join_tracks(df: pd.DataFrame, *, first: int, second: int) -> pd.DataFrame:
    """One cell: ``second`` goes on from ``first`` (in either order of time); the later one's
    number goes, its daughters come along. Not when both have a cell in one frame, or when the
    earlier one already divided."""
    if first == second:
        raise ValueError("点了同一条轨迹")
    (a0, a1), (b0, b1) = _span(df, first), _span(df, second)
    if a1 < b0:
        early, late = first, second
    elif b1 < a0:
        early, late = second, first
    else:
        raise ValueError("两条轨迹在同一帧都有细胞，不能接成一条")
    if (df["parent_id"] == early).any():
        raise ValueError("前一条轨迹已经分裂，不能再往后接；先断开它的子细胞")
    df = df.copy()
    rows = df["track_id"] == late
    df.loc[df["parent_id"] == late, "parent_id"] = early
    df.loc[rows, "parent_id"] = _parent(df, early)
    df.loc[rows, "track_id"] = early
    return _relineage(df)


def mark_division(df: pd.DataFrame, *, mother: int, daughter: int) -> pd.DataFrame:
    """``daughter`` came from ``mother`` dividing. If the mother's track goes on where the daughter
    starts, it is cut there and what goes on becomes her other daughter."""
    if mother == daughter:
        raise ValueError("点了同一条轨迹")
    (m0, m1), (d0, _d1) = _span(df, mother), _span(df, daughter)
    if m0 >= d0:
        raise ValueError("母细胞要比子细胞早出现：先点分裂前一帧的母细胞，再点子细胞")
    k = mother
    while k >= 0:  # no cell can be its own ancestor
        if k == daughter:
            raise ValueError("子细胞是这个母细胞的祖先")
        k = _parent(df, k)
    df = df.copy()
    if m1 >= d0:  # she goes on: that part is her other daughter
        new = int(df["track_id"].max()) + 1
        later = (df["track_id"] == mother) & (df["frame"] >= d0)
        df.loc[df["parent_id"] == mother, "parent_id"] = new
        df.loc[later, "track_id"] = new
        df.loc[later, "parent_id"] = mother
    df.loc[df["track_id"] == daughter, "parent_id"] = mother
    return _relineage(df)


CORRECTIONS = {"break": break_link, "join": join_tracks, "divide": mark_division}


def apply_corrections(tl: TimeLapse, corrections: list[dict[str, Any]]) -> list[str]:
    """``corrections`` (a record's) on ``tl`` in order; the ones that no longer apply are skipped
    and returned as messages."""
    skipped = []
    for c in corrections:
        kw = {k: int(v) for k, v in c.items() if k != "op"}
        try:
            tl.correct(str(c["op"]), **kw)
        except (KeyError, ValueError) as e:
            skipped.append(f"{c}: {e}")
    return skipped


def run_frames(frame_image: Callable[[int], FluoImage], frames: list[int], settings: an.Settings, *, n_timepoints: int | None = None,
               divisions: bool = True, max_distance_px: float | None = None, progress: Callable[[int, int], None] | None = None,
               stop: Callable[[], bool] | None = None, run_model: Any = None, keep: int | None = None) -> TimeLapse:  # fmt: skip
    """``settings`` (already fitted to the image, as 运行 uses them) on each of ``frames``, then the
    linking. ``stop()`` true ends after the frame running; the frames done are linked. The whole
    result of frame ``keep`` (default the first) is kept as ``base``."""
    keep = frames[0] if keep is None and frames else keep
    base = None
    cells: dict[int, np.ndarray] = {}
    nuclei: dict[int, np.ndarray | None] = {}
    summaries: dict[int, dict[str, Any]] = {}
    tables = []
    done: list[int] = []
    for i, t in enumerate(frames):
        if stop is not None and stop():
            break
        if progress is not None:
            progress(i, len(frames))
        res = an.run(frame_image(t), settings, adapt_to_image=False, run_model=run_model)
        seg = res.segmentation
        lab = seg.cells if seg.cells is not None else seg.nuclei
        cells[t] = np.asarray(lab, np.uint32)
        nuclei[t] = None if seg.cells is None or seg.nuclei is None else np.asarray(seg.nuclei, np.uint32)
        summaries[t] = res.summary
        if t == keep or base is None:
            base = res
        df = res.cells.copy()
        df.insert(0, "frame", t)
        tables.append(df)
        done.append(t)
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["frame", "cell", "y", "x", "area_px"])
    table, link, qc = link_cells(table, divisions=divisions, max_distance_px=max_distance_px)
    if progress is not None:
        progress(len(frames), len(frames))
    return TimeLapse(done, int(n_timepoints or len(frames)), cells, nuclei, table, summaries, link, qc, base)


def export(tl: TimeLapse, path: str | Path, record_path: str | Path | None = None) -> list[Path]:
    """Three CSV files: ``path`` (one row per cell per frame, with the track columns),
    ``<stem>_tracks.csv`` (one row per track), ``<stem>_counts.csv`` (one row per frame) and, for
    each channel's mean intensity, ``<stem>_<column>_over_time.csv`` (one row per frame, one column per track).
    ``record_path`` (a run record, ``fluo.record.save``) gets a ``timelapse`` entry: the frames,
    the link settings, the summary and the table's digest."""
    from vexel.engine import provenance as prov

    path = Path(path)
    tracks = path.with_name(path.stem + "_tracks.csv")
    counts = path.with_name(path.stem + "_counts.csv")
    tl.table.to_csv(path, index=False)
    tl.tracks().to_csv(tracks, index=False)
    tl.counts().to_csv(counts, index=False)
    out = [path, tracks, counts]
    for col in [c for c in tl.measures() if c.endswith("_mean")]:  # each channel's mean over time: frames × tracks
        wide = path.with_name(f"{path.stem}_{_safe(col)}_over_time.csv")
        tl.series(col).rename(columns=lambda k: f"track_{k}").to_csv(wide, index_label="frame")
        out.append(wide)
    if record_path is not None and Path(record_path).is_file():
        js = Path(record_path)
        rec = json.loads(js.read_text(encoding="utf-8"))
        rec["timelapse"] = {"frames": [int(t) for t in tl.frames], "n_timepoints": tl.n_timepoints, "link": tl.link,
                            "corrections": tl.corrections, "summary": tl.summary(), "table": prov.table_digest(tl.table)}  # fmt: skip
        js.write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        out.append(js)
    return out


def _safe(name: str) -> str:
    """A column name as part of a file name."""
    import re

    return re.sub(r"[^\w.-]+", "_", name).strip("_") or "value"


__all__ = ["CORRECTIONS", "TRACK_COLUMNS", "TimeLapse", "apply_corrections", "break_link", "join_tracks", "mark_division", "export", "link_cells", "link_distance", "run_frames", "split_continuations"]
