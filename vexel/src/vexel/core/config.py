"""Unified application home and JSON configuration store shared across SEM, Droplet, and Fluo."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def vexel_home() -> Path:
    """Return the active Vexel data/config directory (``$VEXEL_HOME`` or ``~/.vexel``)."""
    return Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel"))


def config_path() -> Path:
    """Path to the single shared ``config.json`` under :func:`vexel_home`."""
    return vexel_home() / "config.json"


def load_config() -> dict[str, Any]:
    """Read ``config.json`` safely, returning an empty dict on missing or invalid JSON."""
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def get_config(key: str, default: Any = None) -> Any:
    return load_config().get(key, default)


def set_config(key: str, value: Any) -> None:
    """Persist a single key into ``config.json`` atomically."""
    update_config({key: value})


def update_config(values: dict[str, Any]) -> None:
    """Merge ``values`` into ``config.json`` and write atomically via temp file + replace."""
    cfg = load_config()
    cfg.update(values)
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


__all__ = ["config_path", "get_config", "load_config", "set_config", "update_config", "vexel_home"]
