"""Production Hot-Folder Watch Service for SEM and Fluorescence images (P2 M2.2).

Monitors an acquisition drop folder for newly arrived images, enforces file-write stability
(size + mtime stability + readable header check), deduplicates idempotently in a local SQLite
ledger, evaluates rolling SPC control limits / Nelson rules, and emits OOC alerts to a local
JSONL log and optional webhook callback.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from vexel.batch.spc import SpcReport, SpcSpec, analyze_spc

WATCH_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".dm3", ".dm4")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _header_readable(path: Path) -> bool:
    """Confirm the image file is completely written and readable before consuming it."""
    suf = path.suffix.lower()
    try:
        if path.stat().st_size <= 0:
            return False
        if suf in (".tif", ".tiff"):
            import tifffile

            with tifffile.TiffFile(path) as tf:
                return len(tf.pages) > 0 and tf.pages[0].size > 0
        if suf in (".dm3", ".dm4"):
            from vexel.readers.dm import DmReader

            DmReader().open(path)
            return True
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001 - still being written or corrupted
        return False


def _default_analyzer(mode: str) -> Callable[[Path], dict[str, float]]:
    def run_sem(path: Path) -> dict[str, float]:
        from vexel.packs.sem.calibrate import for_file, load_image

        img = load_image(path)
        cal = for_file(path, use_ocr=False)
        arr = np.asarray(img, dtype=np.float64)
        return {
            "mean_intensity": float(np.nanmean(arr)),
            "std_intensity": float(np.nanstd(arr)),
            "pixel_size_nm": float(cal.pixel_size * 1e9) if cal.pixel_size else float("nan"),
        }

    def run_fluo(path: Path) -> dict[str, float]:
        from vexel.packs.fluo.io import read

        img = read(path)
        arr = np.asarray(img.channels, dtype=np.float64)
        return {
            "mean_intensity": float(np.nanmean(arr)),
            "max_intensity": float(np.nanmax(arr)),
            "n_channels": float(img.n_channels),
        }

    return run_fluo if mode == "fluo" else run_sem


@dataclass
class WatchConfig:
    folder: Path
    out_dir: Path
    mode: str = "sem"  # "sem" | "fluo"
    metric: str = "mean_intensity"
    spc_spec: SpcSpec | None = None
    poll_s: float = 0.25
    stability_polls: int = 2
    webhook_cb: Callable[[dict[str, Any]], None] | None = None


@dataclass
class WatchEvent:
    file: str
    sha256: str
    metrics: dict[str, float]
    spc: SpcReport | None = None
    alert: dict[str, Any] | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


class HotFolderWatcher:
    """Idempotent hot-folder processor with SQLite ledger and rolling SPC alerting."""

    def __init__(
        self,
        config: WatchConfig,
        *,
        analyzer: Callable[[Path], dict[str, float]] | None = None,
    ) -> None:
        self.config = config
        self.folder = Path(config.folder)
        self.out_dir = Path(config.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.analyzer = analyzer or _default_analyzer(config.mode)
        self.ledger_path = self.out_dir / "watch_ledger.db"
        self.alerts_path = self.out_dir / "ooc_alerts.jsonl"
        self._seen_stats: dict[Path, tuple[int, int, int]] = {}  # path -> (size, mtime_ns, stable_count)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.ledger_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_name TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    in_control INTEGER,
                    UNIQUE(file_name, sha256)
                )
                """
            )
            conn.commit()

    def processed_keys(self) -> set[tuple[str, str]]:
        with sqlite3.connect(self.ledger_path) as conn:
            rows = conn.execute("SELECT file_name, sha256 FROM runs").fetchall()
        return {(str(r[0]), str(r[1])) for r in rows}

    def processed_hashes(self) -> set[str]:
        with sqlite3.connect(self.ledger_path) as conn:
            rows = conn.execute("SELECT sha256 FROM runs").fetchall()
        return {r[0] for r in rows}

    def metric_history(self, metric: str | None = None) -> list[float]:
        key = metric or self.config.metric
        with sqlite3.connect(self.ledger_path) as conn:
            rows = conn.execute("SELECT metrics_json FROM runs ORDER BY id ASC").fetchall()
        out: list[float] = []
        for (raw,) in rows:
            d = json.loads(raw)
            v = d.get(key)
            if v is not None and np.isfinite(float(v)):
                out.append(float(v))
        return out

    def _is_stable(self, path: Path) -> bool:
        try:
            st = path.stat()
        except OSError:
            return False
        prev = self._seen_stats.get(path)
        if prev is not None and prev[0] == st.st_size and prev[1] == st.st_mtime_ns:
            cnt = prev[2] + 1
        else:
            cnt = 1
        self._seen_stats[path] = (st.st_size, st.st_mtime_ns, cnt)
        if cnt < max(1, int(self.config.stability_polls)):
            return False
        return _header_readable(path)

    def poll_once(self) -> list[WatchEvent]:
        """Scan folder once, process newly stable & unseen images, update ledger and rolling SPC."""
        if not self.folder.is_dir():
            return []
        known = self.processed_keys()
        candidates = sorted(
            p for p in self.folder.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in WATCH_SUFFIXES
        )
        events: list[WatchEvent] = []
        for p in candidates:
            if not self._is_stable(p):
                continue
            sha = _file_sha256(p)
            key = (p.name, sha)
            if key in known:
                continue
            metrics = {k: float(v) for k, v in self.analyzer(p).items()}
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with sqlite3.connect(self.ledger_path) as conn:
                conn.execute(
                    "INSERT INTO runs (file_name, sha256, ts, metrics_json, in_control) VALUES (?, ?, ?, ?, ?)",
                    (p.name, sha, ts, json.dumps(metrics, ensure_ascii=False), 1),
                )
                conn.commit()
            known.add(key)

            spc_rep: SpcReport | None = None
            alert: dict[str, Any] | None = None
            if self.config.spc_spec is not None:
                hist = self.metric_history(self.config.spc_spec.metric)
                if len(hist) >= 2:
                    spc_rep = analyze_spc(hist, self.config.spc_spec)
                    if not spc_rep.in_control:
                        with sqlite3.connect(self.ledger_path) as conn:
                            conn.execute("UPDATE runs SET in_control = 0 WHERE sha256 = ?", (sha,))
                            conn.commit()
                        alert = {
                            "timestamp": ts,
                            "file": p.name,
                            "sha256": sha,
                            "metric": self.config.spc_spec.metric,
                            "value": hist[-1],
                            "oos_count": spc_rep.oos_count,
                            "violations": [
                                {"rule": v.rule, "index": v.index, "description": v.description}
                                for v in spc_rep.violations
                            ],
                        }
                        with self.alerts_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(alert, ensure_ascii=False) + "\n")
                        if self.config.webhook_cb is not None:
                            self.config.webhook_cb(alert)
            events.append(WatchEvent(file=p.name, sha256=sha, metrics=metrics, spc=spc_rep, alert=alert, timestamp=ts))
        return events

    def run_loop(self, stop_event: threading.Event, *, max_polls: int | None = None) -> list[WatchEvent]:
        """Run polling loop until ``stop_event`` is set or ``max_polls`` iterations finish."""
        all_events: list[WatchEvent] = []
        polls = 0
        while not stop_event.is_set():
            all_events.extend(self.poll_once())
            polls += 1
            if max_polls is not None and polls >= max_polls:
                break
            stop_event.wait(self.config.poll_s)
        return all_events


__all__ = ["HotFolderWatcher", "WATCH_SUFFIXES", "WatchConfig", "WatchEvent"]
