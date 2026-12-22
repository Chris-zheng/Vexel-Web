"""文件 → 最近打开 (UI5): the files each module opened last, newest first.

The list is ``~/.vexel/recent.json`` (``{module: [path, …]}``), at most ``LIMIT`` a module. Files
that no longer exist are left out when it is read; 示例数据 (made again on demand) is not kept.
"""

from __future__ import annotations

import json
from pathlib import Path

LIMIT = 10


def recent_path() -> Path:
    from vexel.core.config import vexel_home

    return vexel_home() / "recent.json"


def _read() -> dict[str, list[str]]:
    try:
        data = json.loads(recent_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: [str(p) for p in v] for k, v in data.items() if isinstance(v, list)} if isinstance(data, dict) else {}


def load(module: str) -> list[Path]:
    """The module's recent files that still exist, newest first."""
    return [Path(p) for p in _read().get(module, []) if Path(p).exists()]


def remember(module: str, path: str | Path) -> None:
    """``path`` first in the module's list (示例数据 is not kept)."""
    from vexel.core.config import vexel_home

    p = Path(path).resolve()
    if not module or vexel_home().resolve() / "samples" in p.parents:
        return
    data = _read()
    data[module] = ([str(p)] + [q for q in data.get(module, []) if q != str(p)])[:LIMIT]
    try:
        recent_path().parent.mkdir(parents=True, exist_ok=True)
        recent_path().write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    except OSError:  # a read-only home: no list, nothing else changes
        pass


def clear(module: str) -> None:
    data = _read()
    if data.pop(module, None) is not None:
        recent_path().write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


__all__ = ["LIMIT", "clear", "load", "recent_path", "remember"]
