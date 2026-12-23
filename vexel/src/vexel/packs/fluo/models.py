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
    "cellsam": ModelInfo("cellsam", "CellSAM", "cellSAM", "vexel fluo models --install cellsam",
                         "both", "仅限非商业学术使用（DeepCell 条款）", False, True, "https://github.com/vanvalenlab/cellSAM"),
    "stardist": ModelInfo("stardist", "StarDist", "stardist", "vexel fluo models --install stardist",
                          "nuclei", "BSD-3（代码）", True, False, "https://github.com/stardist/stardist"),
    "instanseg": ModelInfo("instanseg", "InstanSeg", "instanseg", "vexel fluo models --install instanseg",
                           "both", "Apache-2.0（代码）", True, False, "https://github.com/instanseg/instanseg"),
}  # fmt: skip

# Pinned package sets for isolated model environments ($VEXEL_HOME/fluo/envs/<id>).
# InstanSeg relies on torch.jit.load, which PyTorch >= 2.12/2.16 removed, so it is isolated with torch < 2.12.
ENV_PACKAGES: dict[str, tuple[str, ...]] = {
    "instanseg": ("numpy>=1.26,<3", "torch>=2.4,<2.12", "instanseg-torch"),
    "stardist": ("numpy>=1.26,<3", "stardist", "tensorflow"),
    "cellsam": ("numpy>=1.26,<3", "git+https://github.com/vanvalenlab/cellSAM.git"),
}

TERMS_KEY = "fluo_cellsam_terms"
TOKEN_ENV = "DEEPCELL_ACCESS_TOKEN"
MODEL_PYTHON_CONFIG_KEY = "fluo_model_python"
_PROBE_CACHE: dict[tuple[str, str], tuple[bool, str]] = {}


# -- user acceptance and token --------------------------------------------------------------------


def _config_path() -> Path:
    from vexel.core.config import config_path

    return config_path()


def _config() -> dict[str, Any]:
    from vexel.core.config import load_config

    return load_config()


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


# -- isolated model environments & availability ----------------------------------------------------


def env_dir(model_id: str) -> Path:
    """Default folder for an isolated model virtual environment (``$VEXEL_HOME/fluo/envs/<id>``)."""
    return Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "fluo" / "envs" / model_id


def _venv_python(root: Path) -> Path:
    return root / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")


def _site_packages_dirs(python_exe: Path) -> list[Path]:
    """Candidate ``site-packages`` directories of a virtual environment (fast, no subprocess)."""
    root = python_exe.parent.parent
    out: list[Path] = []
    if os.name == "nt":
        sp = root / "Lib" / "site-packages"
        if sp.is_dir():
            out.append(sp)
    else:
        lib = root / "lib"
        if lib.is_dir():
            out.extend(p for p in sorted(lib.glob("python*/site-packages")) if p.is_dir())
    return out


def _package_in_venv(python_exe: Path, package: str) -> bool:
    for sp in _site_packages_dirs(python_exe):
        if (sp / package).is_dir() or (sp / f"{package}.py").is_file():
            return True
    key = (str(python_exe), f"spec:{package}")
    if key not in _PROBE_CACHE:
        try:
            r = subprocess.run(
                [str(python_exe), "-c", f"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({package!r}) else 1)"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            _PROBE_CACHE[key] = (r.returncode == 0, "")
        except (OSError, subprocess.SubprocessError):
            _PROBE_CACHE[key] = (False, "")
    return _PROBE_CACHE[key][0]


def _configured_python(model_id: str) -> Path | None:
    """User- or env-configured Python interpreter for ``model_id`` (if it exists on disk)."""
    for var in (f"VEXEL_{model_id.upper()}_PYTHON", "VEXEL_FLUO_MODEL_PYTHON"):
        val = os.environ.get(var, "").strip()
        if val and Path(val).is_file():
            return Path(val)
    cfg = _config().get(MODEL_PYTHON_CONFIG_KEY)
    if isinstance(cfg, dict):
        val = str(cfg.get(model_id) or cfg.get("default") or "").strip()
        if val and Path(val).is_file():
            return Path(val)
    elif isinstance(cfg, str) and cfg.strip() and Path(cfg.strip()).is_file():
        return Path(cfg.strip())
    return None


def set_model_python(model_id: str, python_path: str | Path | None) -> None:
    """Persist a custom Python interpreter path for ``model_id`` in ``config.json`` (None removes it)."""
    if model_id not in MODELS and model_id != "default":
        raise ValueError(f"unknown model {model_id!r}")
    cfg = _config()
    cur = cfg.get(MODEL_PYTHON_CONFIG_KEY)
    mapping = dict(cur) if isinstance(cur, dict) else ({"default": cur} if isinstance(cur, str) and cur else {})
    if python_path is None:
        mapping.pop(model_id, None)
    else:
        p = Path(python_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"python interpreter not found: {p}")
        mapping[model_id] = str(p)
    if mapping:
        cfg[MODEL_PYTHON_CONFIG_KEY] = mapping
    else:
        cfg.pop(MODEL_PYTHON_CONFIG_KEY, None)
    p_cfg = _config_path()
    p_cfg.parent.mkdir(parents=True, exist_ok=True)
    p_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    _PROBE_CACHE.clear()


def model_python(model_id: str) -> str | None:
    """Python interpreter that has ``model_id`` installed, preferring isolated environments.

    Resolution order:
    1. Explicit env var (``VEXEL_<MODEL>_PYTHON`` / ``VEXEL_FLUO_MODEL_PYTHON``) or ``config.json``;
    2. Isolated venv ``$VEXEL_HOME/fluo/envs/<model_id>`` (or shared ``$VEXEL_HOME/fluo/envs/models``);
    3. Current ``sys.executable`` when running unfrozen and the package is importable.
    """
    pkg = MODELS[model_id].package
    candidates: list[Path] = []
    cfg_py = _configured_python(model_id)
    if cfg_py is not None:
        candidates.append(cfg_py)
    for name in (model_id, "models"):
        p = _venv_python(env_dir(name))
        if p.is_file():
            candidates.append(p)
    for py in candidates:
        if _package_in_venv(py, pkg):
            return str(py)
    if not getattr(sys, "frozen", False) and importlib.util.find_spec(pkg) is not None:
        return sys.executable
    return None


def _check_runtime_compat(model_id: str, python_exe: str | None) -> tuple[bool, str]:
    """Verify runtime compatibility of an installed model (e.g. InstanSeg requires torch.jit.load / torch < 2.12)."""
    if model_id != "instanseg" or not python_exe:
        return True, ""
    key = (python_exe, "compat:instanseg")
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    code = (
        "import sys, torch; "
        "v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2] if x.isdigit()); "
        "ok = hasattr(getattr(torch, 'jit', None), 'load') and v < (2, 12); "
        "print(torch.__version__); sys.exit(0 if ok else 2)"
    )
    try:
        r = subprocess.run([python_exe, "-c", code], capture_output=True, text=True, timeout=20)
        if r.returncode == 0:
            res = (True, "")
        else:
            ver = (r.stdout or "").strip().splitlines()[-1:] or ["unknown"]
            res = (
                False,
                f"当前环境的 PyTorch {ver[0]} 不兼容 InstanSeg（需要 torch < 2.12 且含 torch.jit.load）；"
                f"请运行 {install_hint('instanseg')} 安装独立兼容环境",
            )
    except (OSError, subprocess.SubprocessError):
        res = (True, "")
    _PROBE_CACHE[key] = res
    return res


def install_hint(model_id: str) -> str:
    """The command that installs ``model_id`` here: ``vexel fluo models --install …`` from a checkout,
    the full path of the bundled ``vexel-cli`` in the packaged app (it is not on PATH there)."""
    from vexel.frozen import cli_command

    return f"{cli_command()} fluo models --install {model_id}"


def find_uv() -> str | None:
    """``uv``: ``VEXEL_UV``, then PATH, then where its installers put it. Apps started from the
    Finder or the Start menu get a short PATH that often misses ``~/.local/bin``."""
    import shutil

    env = os.environ.get("VEXEL_UV")
    if env and Path(env).is_file():
        return env
    found = shutil.which("uv")
    if found:
        return found
    exe = "uv.exe" if os.name == "nt" else "uv"
    home = Path.home()
    places = [home / ".local" / "bin", home / ".cargo" / "bin"]
    if os.name == "nt":
        places += [Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local")) / "Programs" / "uv"]
    else:
        places += [Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    for d in places:
        if (d / exe).is_file():
            return str(d / exe)
    return None


def install_env(
    model_id: str,
    *,
    python_version: str = "3.12",
    target_dir: str | Path | None = None,
    progress: Any = None,
) -> Path:
    """Create an isolated virtual environment for ``model_id`` with pinned compatible dependencies
    (for ``instanseg``: ``torch>=2.4,<2.12`` + ``instanseg-torch``). Returns the Python executable path."""
    if model_id not in ENV_PACKAGES:
        raise ValueError(f"unknown model {model_id!r}; expected one of {sorted(ENV_PACKAGES)}")
    from vexel.policy import load_policy

    if load_policy().offline:
        raise ModelUnavailable("离线策略下无法在线安装模型环境")

    say = progress or (lambda _m: None)
    dest = Path(target_dir) if target_dir else env_dir(model_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pkgs = list(ENV_PACKAGES[model_id])
    uv = find_uv()
    if uv:
        say(f"使用 uv 创建独立环境：{dest}")
        subprocess.run([uv, "venv", "--python", python_version, str(dest)], check=True)
        py = _venv_python(dest)
        say(f"安装 {model_id} 依赖：{', '.join(pkgs)}")
        subprocess.run([uv, "pip", "install", "--python", str(py), *pkgs], check=True)
    elif not getattr(sys, "frozen", False):
        say(f"创建独立虚拟环境：{dest}")
        subprocess.run([sys.executable, "-m", "venv", str(dest)], check=True)
        py = _venv_python(dest)
        say(f"安装 {model_id} 依赖：{', '.join(pkgs)}")
        subprocess.run([str(py), "-m", "pip", "install", *pkgs], check=True)
    else:
        raise ModelUnavailable(
            "未找到 uv：安装版需要 uv 才能创建模型环境（https://docs.astral.sh/uv/ ；也可设置 VEXEL_UV 指向 uv），"
            "或用 --set-python 指定已有的 Python 环境。中国大陆可设置 UV_INDEX_URL 使用 PyPI 镜像"
        )
    _PROBE_CACHE.clear()
    return py


def installed(model_id: str) -> bool:
    return model_python(model_id) is not None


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
        return False, f"未安装（{install_hint(model_id)}）"
    ok_compat, why_compat = _check_runtime_compat(model_id, model_python(model_id))
    if not ok_compat:
        return False, why_compat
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
        py = model_python("instanseg")
        if py and py != sys.executable:
            for sp in _site_packages_dirs(Path(py)):
                cand = sp / "instanseg" / "bioimageio_models"
                if cand.exists():
                    return [cand]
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
                    "installed": installed(mid), "available": ok, "why": why, "python": model_python(mid)})  # fmt: skip
    return out


def _worker_command(python_exe: str) -> list[str]:
    """Command prefix to invoke this module as a standalone child worker.

    When running inside the current unfrozen interpreter, uses ``-m vexel.packs.fluo.models``.
    When running inside an isolated model venv (which does not install ``vexel``) or from a
    PyInstaller frozen executable, passes the ``models.py`` script path directly because this
    file's top-level imports are stdlib + numpy only.
    """
    if python_exe == sys.executable and not getattr(sys, "frozen", False):
        return [python_exe, "-m", "vexel.packs.fluo.models"]
    script = Path(__file__).with_suffix(".py")
    if not script.is_file() and getattr(sys, "_MEIPASS", None):
        bundled = Path(getattr(sys, "_MEIPASS")) / "vexel" / "packs" / "fluo" / "models.py"
        if bundled.is_file():
            script = bundled
    return [python_exe, str(script.resolve())]


# -- running ---------------------------------------------------------------------------------------


def run(model_id: str, channels: np.ndarray, *, nuclear: int | None, cytoplasm: int | None,
        pixel_size: float | None = None, diameter: float | None = None, timeout: float = 900.0) -> dict[str, np.ndarray | None]:  # fmt: skip
    """Run a model in a child process. Returns ``{"nuclei": labels or None, "cells": labels or None}``.
    ``channels`` ``(C, Y, X)``, or ``(C, Z, Y, X)`` for a z-stack: every plane on its own, in one
    process (the model loads once), labels ``(Z, Y, X)`` numbered per plane."""
    ok, why = available(model_id)
    if not ok:
        raise ModelUnavailable(f"{MODELS[model_id].name}: {why}")
    py = model_python(model_id)
    if not py:
        raise ModelUnavailable(f"{MODELS[model_id].name}: 未找到可用的 Python 模型环境")
    if np.ndim(channels) == 4:  # a stack: allow up to two minutes a plane (CellSAM on a CPU)
        timeout = max(timeout, 120.0 * np.shape(channels)[1])
    env = dict(os.environ)
    if MODELS[model_id].needs_token:
        env[TOKEN_ENV] = get_token() or ""
    with tempfile.TemporaryDirectory(prefix="vexel-fluo-") as d:
        src, nuc_out, cell_out = Path(d) / "in.npy", Path(d) / "nuclei.npy", Path(d) / "cells.npy"
        np.save(src, np.asarray(channels, np.float32))
        args = [*_worker_command(py), model_id, str(src), str(d),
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


__all__ = [
    "ENV_PACKAGES",
    "MODELS",
    "ModelInfo",
    "ModelUnavailable",
    "accept_terms",
    "available",
    "env_dir",
    "get_token",
    "install_env",
    "installed",
    "model_python",
    "provenance",
    "run",
    "set_model_python",
    "set_token",
    "status",
    "terms_accepted",
]
