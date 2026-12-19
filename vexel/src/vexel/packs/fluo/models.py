"""Segmentation models for fluorescence images, run in a separate process.

| id | model | task | licence of the weights | in Vexel |
| -- | -- | -- | -- | -- |
| ``instanseg`` | InstanSeg ``fluorescence_nuclei_and_cells`` | nuclei and cells, any number of channels | Apache-2.0 code | default commercial-safe choice for cells & nuclei |
| ``stardist`` | StarDist ``2D_versatile_fluo`` | nuclei | BSD-3 code; trained on DSB 2018 data | default commercial-safe choice for nuclei |
| ``cellsam`` | CellSAM (Van Valen lab, Caltech) | cells and nuclei | **non-commercial academic use** (DeepCell terms) | opt-in academic model (requires accepting terms + DeepCell token) |

Weights are never shipped with Vexel: each model's own package downloads them to the user's
folder the first time (CellSAM to ``~/.deepcell`` with the token). The packages are optional
(``uv pip install cellSAM@git+https://github.com/vanvalenlab/cellSAM``, ``stardist``,
``instanseg-torch``).

Models run in a child process (``python -m vexel.packs.fluo.models``) so that their libraries,
licences and crashes stay out of the window; images go to the child as a temporary ``.npy``
on this computer.

CellSAM is used only when all of these hold:

- the organisation policy allows non-commercial models (``allow_noncommercial_models``);
- the user has accepted "non-commercial academic use only" (recorded with the date in
  ``~/.vexel/config.json``, ``fluo_cellsam_terms``);
- a DeepCell access token is set (``DEEPCELL_ACCESS_TOKEN``, the system keychain via
  ``keyring``, or ``~/.vexel/secrets/deepcell_token``);
- the ``cellSAM`` package is installed, and the policy is not offline (first download).
"""

from __future__ import annotations

import datetime as _dt
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class ModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    package: str  # importable module that must exist
    install: str  # how to install it
    task: str  # "cells", "nuclei", "both"
    licence: str
    commercial: bool
    needs_token: bool = False
    homepage: str = ""


MODELS: dict[str, ModelInfo] = {
    "cellsam": ModelInfo("cellsam", "CellSAM", "cellSAM", "uv pip install git+https://github.com/vanvalenlab/cellSAM.git",
                         "both", "仅限非商业学术使用（DeepCell 条款）", False, True, "https://github.com/vanvalenlab/cellSAM"),
    "stardist": ModelInfo("stardist", "StarDist", "stardist", "uv pip install stardist tensorflow",
                          "nuclei", "BSD-3（代码）", True, False, "https://github.com/stardist/stardist"),
    "instanseg": ModelInfo("instanseg", "InstanSeg", "instanseg", "uv pip install instanseg-torch",
                           "both", "Apache-2.0（代码）", True, False, "https://github.com/instanseg/instanseg"),
}  # fmt: skip

TERMS_KEY = "fluo_cellsam_terms"
TOKEN_ENV = "DEEPCELL_ACCESS_TOKEN"


# -- user acceptance and token --------------------------------------------------------------------


def _config_path() -> Path:
    from vexel.i18n import _config_path as p

    return p()


def _config() -> dict[str, Any]:
    try:
        return json.loads(_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def terms_accepted() -> str | None:
    """The date the user accepted CellSAM's non-commercial terms, or None."""
    v = _config().get(TERMS_KEY)
    return str(v.get("accepted")) if isinstance(v, dict) and v.get("accepted") else None


def accept_terms(accepted: bool = True) -> None:
    cfg = _config()
    if accepted:
        cfg[TERMS_KEY] = {"accepted": _dt.date.today().isoformat(), "terms": "non-commercial academic use only"}
    else:
        cfg.pop(TERMS_KEY, None)
    p = _config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def _token_file() -> Path:
    return Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "secrets" / "deepcell_token"


def get_token() -> str | None:
    if os.environ.get(TOKEN_ENV):
        return os.environ[TOKEN_ENV]
    try:
        import keyring  # type: ignore[import-not-found]

        t = keyring.get_password("vexel", "deepcell")
        if t:
            return t
    except Exception:  # noqa: BLE001  no keyring package or no backend
        pass
    f = _token_file()
    try:
        return f.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def set_token(token: str | None) -> str:
    """Store (or with None remove) the DeepCell token: the system keychain when ``keyring`` is
    installed, else a file only this user can read. Returns where it went."""
    try:
        import keyring  # type: ignore[import-not-found]

        if token:
            keyring.set_password("vexel", "deepcell", token)
        else:
            try:
                keyring.delete_password("vexel", "deepcell")
            except Exception:  # noqa: BLE001
                pass
        if token:
            return "keychain"
    except Exception:  # noqa: BLE001
        pass
    f = _token_file()
    if not token:
        f.unlink(missing_ok=True)
        return "removed"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(token, encoding="utf-8")
    os.chmod(f, 0o600)
    return str(f)


# -- availability ----------------------------------------------------------------------------------


def installed(model_id: str) -> bool:
    return importlib.util.find_spec(MODELS[model_id].package) is not None


def available(model_id: str) -> tuple[bool, str]:
    """Whether a model can run now, and if not, why (shown to the user)."""
    from vexel.policy import load_policy

    info = MODELS[model_id]
    pol = load_policy()
    if not info.commercial and not getattr(pol, "allow_noncommercial_models", True):
        return False, "组织策略不允许非商业模型"
    if not info.commercial and not terms_accepted():
        return False, "尚未确认“仅限非商业学术使用”"
    if info.needs_token and not get_token():
        return False, "没有 DeepCell 访问令牌"
    if not installed(model_id):
        return False, f"未安装（{info.install}）"
    if pol.offline and not _weights_cached(model_id):
        return False, "离线策略下不能下载模型权重"
    return True, ""


def _weights_cached(model_id: str) -> bool:
    home = Path.home()
    return {
        "cellsam": (home / ".deepcell" / "models").exists(),
        "stardist": (home / ".keras" / "models" / "StarDist2D").exists(),
        "instanseg": True,  # InstanSeg keeps its models inside the package folder after the first use
    }.get(model_id, False)


def _weights_paths(model_id: str) -> list[Path]:
    """Where each package keeps the weights it downloaded (only model files: never the package's code)."""
    home = Path.home()
    if model_id == "cellsam":
        return [home / ".deepcell" / "models"]
    if model_id == "stardist":
        return [home / ".keras" / "models" / "StarDist2D" / "2D_versatile_fluo"]
    if model_id == "instanseg":
        env = os.environ.get("INSTANSEG_BIOIMAGEIO_PATH")
        if env:
            return [Path(env)]
        spec = importlib.util.find_spec("instanseg")
        if spec and spec.origin:
            return [Path(spec.origin).parent / "bioimageio_models"]
    return []


def provenance(model_id: str) -> dict[str, Any]:
    """What a run used (``vexel.runtime.weights.record``): licence, package version and the
    SHA-256 of every weight file, stored with the run's results."""
    from vexel.runtime.weights import record

    info = MODELS[model_id]
    version = {"stardist": "2D_versatile_fluo", "instanseg": "fluorescence_nuclei_and_cells"}.get(model_id, "")
    pkg = {"cellsam": "cellSAM", "stardist": "stardist", "instanseg": "instanseg-torch"}[model_id]
    return record(model_id, name=info.name, version=version, licence=info.licence, commercial=info.commercial,
                  weights=_weights_paths(model_id), source=info.homepage, package=pkg)  # fmt: skip


def status() -> list[dict[str, Any]]:
    """Every model with its licence and whether it can run (for the settings and the window)."""
    out = []
    for mid, info in MODELS.items():
        ok, why = available(mid)
        out.append({"id": mid, "name": info.name, "task": info.task, "licence": info.licence, "commercial": info.commercial,
                    "installed": installed(mid), "available": ok, "why": why})  # fmt: skip
    return out


# -- running ---------------------------------------------------------------------------------------


def run(model_id: str, channels: np.ndarray, *, nuclear: int | None, cytoplasm: int | None,
        pixel_size: float | None = None, diameter: float | None = None, timeout: float = 900.0) -> dict[str, np.ndarray | None]:  # fmt: skip
    """Run a model in a child process. Returns ``{"nuclei": labels or None, "cells": labels or None}``.
    ``channels`` ``(C, Y, X)``, or ``(C, Z, Y, X)`` for a z-stack: every plane on its own, in one
    process (the model loads once), labels ``(Z, Y, X)`` numbered per plane."""
    ok, why = available(model_id)
    if not ok:
        raise ModelUnavailable(f"{MODELS[model_id].name}: {why}")
    if np.ndim(channels) == 4:  # a stack: allow up to two minutes a plane (CellSAM on a CPU)
        timeout = max(timeout, 120.0 * np.shape(channels)[1])
    env = dict(os.environ)
    if MODELS[model_id].needs_token:
        env[TOKEN_ENV] = get_token() or ""
    with tempfile.TemporaryDirectory(prefix="vexel-fluo-") as d:
        src, nuc_out, cell_out = Path(d) / "in.npy", Path(d) / "nuclei.npy", Path(d) / "cells.npy"
        np.save(src, np.asarray(channels, np.float32))
        args = [sys.executable, "-m", "vexel.packs.fluo.models", model_id, str(src), str(d),
                "--nuclear", str(-1 if nuclear is None else nuclear), "--cytoplasm", str(-1 if cytoplasm is None else cytoplasm),
                "--pixel-size", str(pixel_size or 0), "--diameter", str(diameter or 0)]  # fmt: skip
        p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=timeout)
        if p.returncode != 0:
            tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
            raise RuntimeError(f"{MODELS[model_id].name} failed: {' '.join(tail)}")
        return {"nuclei": np.load(nuc_out) if nuc_out.exists() else None, "cells": np.load(cell_out) if cell_out.exists() else None}


def _norm(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, (1, 99.8))
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


_LOADED: dict[str, object] = {}  # in the child process: models loaded once for all planes of a stack


def _loaded(key: str, make):  # noqa: ANN001, ANN202
    if key not in _LOADED:
        _LOADED[key] = make()
    return _LOADED[key]


def _child_stack(model_id: str, c: np.ndarray, nuclear: int, cytoplasm: int, pixel_size: float, diameter: float) -> dict[str, np.ndarray]:
    """``_child`` on every plane of ``(C, Z, Y, X)``; outputs stacked ``(Z, Y, X)``."""
    outs = [_child(model_id, c[:, z], nuclear, cytoplasm, pixel_size, diameter) for z in range(c.shape[1])]
    keys = set().union(*(o.keys() for o in outs)) if outs else set()
    return {k: np.stack([np.asarray(o[k], np.int32) if k in o else np.zeros(c.shape[2:], np.int32) for o in outs]) for k in keys}


def _child(model_id: str, c: np.ndarray, nuclear: int, cytoplasm: int, pixel_size: float, diameter: float) -> dict[str, np.ndarray]:
    """In the child process: the model's own code."""
    if c.ndim == 4:
        return _child_stack(model_id, c, nuclear, cytoplasm, pixel_size, diameter)
    h, w = c.shape[1:]
    if model_id == "cellsam":
        from cellSAM import cellsam_pipeline  # type: ignore[import-not-found]

        img = np.zeros((h, w, 3), np.float32)  # (blank, nuclear, whole-cell)
        if nuclear >= 0:
            img[..., 1] = _norm(c[nuclear])
        if cytoplasm >= 0:
            img[..., 2] = _norm(c[cytoplasm])
        cells = np.asarray(cellsam_pipeline(img, use_wsi=max(h, w) > 1024), np.int32)
        return {"cells": cells} if cytoplasm >= 0 else {"nuclei": cells}
    if model_id == "stardist":
        from stardist.models import StarDist2D  # type: ignore[import-not-found]

        if nuclear < 0:
            raise ValueError("StarDist needs a nuclear channel")
        model = _loaded("stardist", lambda: StarDist2D.from_pretrained("2D_versatile_fluo"))
        lab, _ = model.predict_instances(_norm(c[nuclear]))
        return {"nuclei": np.asarray(lab, np.int32)}
    if model_id == "instanseg":
        from instanseg import InstanSeg  # type: ignore[import-not-found]

        chans = [i for i in (nuclear, cytoplasm) if i >= 0]
        model = _loaded("instanseg", lambda: InstanSeg("fluorescence_nuclei_and_cells", verbosity=0))
        lab, _ = model.eval_small_image(np.stack([_norm(c[i]) for i in chans]), pixel_size=pixel_size or None)
        lab = np.asarray(lab.cpu().numpy() if hasattr(lab, "cpu") else lab).squeeze()
        if lab.ndim == 3:  # (nuclei, cells)
            return {"nuclei": lab[0].astype(np.int32), "cells": lab[1].astype(np.int32)}
        return {"cells": lab.astype(np.int32)}
    raise ValueError(f"unknown model {model_id!r}")


def _main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m vexel.packs.fluo.models")
    ap.add_argument("model")
    ap.add_argument("input")
    ap.add_argument("outdir")
    ap.add_argument("--nuclear", type=int, default=-1)
    ap.add_argument("--cytoplasm", type=int, default=-1)
    ap.add_argument("--pixel-size", type=float, default=0.0)
    ap.add_argument("--diameter", type=float, default=0.0)
    a = ap.parse_args(argv)
    out = _child(a.model, np.load(a.input), a.nuclear, a.cytoplasm, a.pixel_size, a.diameter)
    for k, v in out.items():
        np.save(Path(a.outdir) / f"{k}.npy", np.asarray(v, np.int32))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = ["MODELS", "ModelInfo", "ModelUnavailable", "accept_terms", "available", "get_token", "installed", "provenance", "run", "set_token", "status", "terms_accepted"]
