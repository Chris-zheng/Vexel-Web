"""What a run used, for models that are not Vexel ONNX exports (docs/plan_dl_platform.md D4, gap G6).

Third-party models (fluorescence: CellSAM, StarDist, InstanSeg) keep their weights where their own
package puts them, so they have no ``card.json``. ``record`` gives them the same provenance a
Vexel model has: id, version, licence, whether commercial use is allowed, where the weights came
from, and the SHA-256 of every weight file. A run stores it next to its results, so a result can
always be traced to the exact weights.

SHA-256 of large files is kept in ``~/.vexel/cache/sha256.json`` by path, size and modification
time, so it is computed once per file, not on every run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

MAX_FILES = 200


def _cache_path() -> Path:
    return Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "cache" / "sha256.json"


def file_sha256(path: str | Path, cache: dict[str, Any] | None = None) -> str:
    from vexel.runtime.model_store import sha256

    path = Path(path).resolve()
    st = path.stat()
    key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
    if cache is not None and key in cache:
        return cache[key]
    got = sha256(path)
    if cache is not None:
        cache[key] = got
    return got


def _files(paths: Iterable[str | Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.is_file() and not q.name.startswith("."))
        elif p.is_file():
            out.append(p)
    return out[:MAX_FILES]


def record(model_id: str, *, name: str, version: str, licence: str, commercial: bool, weights: Iterable[str | Path] = (),
           source: str = "", package: str = "") -> dict[str, Any]:  # fmt: skip
    """The provenance of a third-party model for a run record. ``weights``: files or folders
    (folders are read recursively, at most ``MAX_FILES`` files); ``package``: the Python package
    that ran it (its installed version is recorded)."""
    from importlib import metadata

    path = _cache_path()
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    before = len(cache)
    files = _files(weights)
    out = {
        "id": model_id,
        "name": name,
        "version": version,
        "license": licence,
        "commercial_use": bool(commercial),
        "source": source,
        "weights": [{"file": f.name, "path": str(f), "bytes": f.stat().st_size, "sha256": file_sha256(f, cache)} for f in files],
    }
    if package:
        try:
            out["package"] = {"name": package, "version": metadata.version(package)}
        except metadata.PackageNotFoundError:
            out["package"] = {"name": package, "version": None}
    if not files:
        out["note"] = "weights not found on this computer: the record has no checksums"
    if len(cache) != before:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=0), encoding="utf-8")
    return out


__all__ = ["file_sha256", "record"]
