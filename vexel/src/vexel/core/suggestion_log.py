"""Local log of workflow suggestions and what the user chose, to measure how often they are right.

One JSON line per suggestion in ``vexel_home()/suggestions.jsonl``: the module, a summary of the
metadata (channel count and names, z planes), the suggested workflows with their scores and
reasons, whether one question was asked, and the workflow the user ended up with and how
(``via``: "suggestion", "words", "tile"). No pixels and no file paths. Nothing leaves the
computer. Off when ``config.json`` has ``"suggestion_log": false`` (Preferences → 工作流).

Used by every module that suggests workflows (shared code: it imports no pack and no UI).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from vexel.core.config import get_config, vexel_home

CONFIG_KEY = "suggestion_log"
FILE_NAME = "suggestions.jsonl"
_FORBIDDEN = ("path", "source", "file", "pixels", "image")  # keys never written, wherever they appear


def enabled() -> bool:
    return bool(get_config(CONFIG_KEY, True))


def log_path() -> Path:
    return vexel_home() / FILE_NAME


def _clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items() if str(k).lower() not in _FORBIDDEN}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def append(module: str, record: dict[str, Any]) -> Path | None:
    """Add one line (when the log is on); returns the file, or None when off or not writable."""
    if not enabled():
        return None
    line = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "module": module, **_clean(record)}
    p = log_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError:
        return None
    return p


def read(module: str | None = None) -> list[dict[str, Any]]:
    """Every logged line (of one module), skipping lines that do not parse."""
    try:
        text = log_path().read_text(encoding="utf-8")
    except OSError:
        return []
    out = []
    for raw in text.splitlines():
        try:
            d = json.loads(raw)
        except ValueError:
            continue
        if isinstance(d, dict) and (module is None or d.get("module") == module):
            out.append(d)
    return out


__all__ = ["CONFIG_KEY", "append", "enabled", "log_path", "read"]
