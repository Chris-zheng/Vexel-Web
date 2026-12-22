"""What a droplet run left for the frame layers 细胞, 荧光阳性 and 流道区域 (plan §3.7), read from its
folder without Qt:

- 细胞: each counted cell's centre per frame (``tables/<step>.cells.csv``, written by
  ``droplet.inclusions`` / ``droplet.model_inclusions`` since UI9) and each droplet's count;
- 荧光阳性: the droplets called positive (a per-droplet table with ``track_id`` and ``positive``),
  found in the frames through the tracking table;
- 流道区域: the channel across the flow. Runs do not record the walls, so it is found in the
  recording's still background (``channel_band``: the stretch around the droplets' path whose
  brightness stays near the path's, up to the walls); when no edge stands out, the band the
  droplets travelled through (their outer edges, 1st to 99th percentile).

Frame numbers are the recording's (``start`` added for a 帧范围 run).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class RunLayers:
    cells: Any = None  # DataFrame frame, y_px, x_px, weight (None: the run counted no cells or is older)
    counts: dict[tuple[int, int], float] = field(default_factory=dict)  # (frame, label) -> cells in that droplet
    positive: set[tuple[int, int]] = field(default_factory=set)  # (frame, rounded centre x) of positive droplets
    has_positivity: bool = False  # the run called droplets positive or negative
    channel: tuple[float, float] | None = None  # the band across the flow (low, high) in pixels
    channel_from_walls: bool = False  # True: found in the still background; False: the droplets' path


def _table_with(folder: Path, columns: set[str], prefer: str = "") -> Path | None:
    """The first table holding ``columns`` (``prefer`` first: flags.table also has frame and track_id)."""
    import pandas as pd

    files = sorted(folder.glob("*.csv"))
    for p in sorted(files, key=lambda f: f.name != prefer):
        try:
            head = set(pd.read_csv(p, nrows=0).columns)
        except Exception:  # noqa: BLE001 - an unreadable table is just not a layer
            continue
        if columns <= head:
            return p
    return None


def channel_band(profile: np.ndarray, path: tuple[float, float], tolerance: float = 0.5) -> tuple[float, float] | None:
    """The channel across the flow from ``profile`` (the still background averaged along the flow,
    one value per row or column) and ``path`` (where the droplets travelled): grown out from the
    path's middle while the brightness stays within ``tolerance`` of the way from the path's level
    to the most different level. None when no edge stands out (the band would not be wider than
    the path, or nothing differs)."""
    p = np.asarray(profile, np.float64)
    if p.size < 8:
        return None
    lo_i, hi_i = max(0, int(np.floor(path[0]))), min(p.size - 1, int(np.ceil(path[1])))
    if hi_i <= lo_i:
        return None
    c = (lo_i + hi_i) // 2
    level = float(np.median(p[lo_i : hi_i + 1]))
    far = float(p[np.argmax(np.abs(p - level))])
    if abs(far - level) < 1e-6 or abs(far - level) < 4 * float(np.std(p[lo_i : hi_i + 1])):
        return None
    inside = np.abs(p - level) <= tolerance * abs(far - level)
    a = c
    while a > 0 and inside[a - 1]:
        a -= 1
    b = c
    while b < p.size - 1 and inside[b + 1]:
        b += 1
    if b - a + 1 <= hi_i - lo_i + 1:
        return None
    return float(a), float(b + 1)


def read_run_layers(run_dir: Path, rows: Any, flow_axis: str = "x", start: int = 0, background: np.ndarray | None = None) -> RunLayers:
    """The layers of the run in ``run_dir``; ``rows`` are its per-frame droplets (frame with
    ``start`` added, centroid_y_px, centroid_x_px, diameter_px and, when present, label);
    ``background``: the recording's still image (median of some frames) to find the channel in."""
    import pandas as pd

    out = RunLayers()
    tables = Path(run_dir) / "tables"
    if not tables.is_dir():
        return out
    p = _table_with(tables, {"frame", "y_px", "x_px"})
    if p is not None:
        out.cells = pd.read_csv(p).assign(frame=lambda d: d["frame"] + start)
    p = _table_with(tables, {"frame", "label", "n_inclusions"})
    if p is not None:
        c = pd.read_csv(p, usecols=["frame", "label", "n_inclusions"])[["frame", "label", "n_inclusions"]]  # usecols keeps the file's order
        out.counts = {(int(f) + start, int(lab)): float(n) for f, lab, n in c.itertuples(index=False) if pd.notna(n)}
    calls = _table_with(tables, {"track_id", "positive"})
    tracks = _table_with(tables, {"frame", "track_id", "centroid_x_px"}, prefer="track.table.csv")
    if calls is not None and tracks is not None:
        out.has_positivity = True
        d = pd.read_csv(calls, usecols=["track_id", "positive"])
        pos_ids = set(d.loc[d["positive"].astype(str).str.lower().isin(("true", "1", "1.0")), "track_id"].astype(int))
        t = pd.read_csv(tracks, usecols=["frame", "track_id", "centroid_x_px"])
        t = t[t["track_id"].isin(pos_ids)]
        out.positive = {(int(f) + start, int(round(x))) for f, x in t[["frame", "centroid_x_px"]].itertuples(index=False)}
    if rows is not None and len(rows) >= 3:
        cross = rows["centroid_y_px" if flow_axis == "x" else "centroid_x_px"].to_numpy(np.float64)
        r = rows["diameter_px"].to_numpy(np.float64) / 2
        out.channel = (float(np.percentile(cross - r, 1)), float(np.percentile(cross + r, 99)))
        if background is not None:
            profile = np.asarray(background, np.float64).mean(axis=1 if flow_axis == "x" else 0)
            walls = channel_band(profile, out.channel)
            if walls is not None:
                out.channel, out.channel_from_walls = walls, True
    return out


__all__ = ["RunLayers", "channel_band", "read_run_layers"]
