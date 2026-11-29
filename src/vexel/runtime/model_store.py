"""Models trained by ``vexel train`` (or delivered to a customer), imported into this computer.

An exported model is a folder (or a zip of one) with:

- ``model.onnx``: the network;
- ``card.json``: the model card (``vexel.plugins.ModelCard`` fields), with the SHA-256 of
  ``model.onnx`` and an ``acceptance`` entry;
- ``acceptance.npz``: a few test images and what the model gave on them when it was exported
  (probability maps, objects per head).

``import_model`` checks the card, the checksum, and then runs the model here on the acceptance
images through the same tiled inference as an analysis: the maps must agree within the card's
tolerance and every head must find the same objects. Only then is the folder copied to
``models_dir()/<id>/<version>/`` and the model registered (the same registry plugins use), so a
recipe can name it as ``<id>@<version>``.

Imported models are registered whenever plugins are loaded (``register_installed``). Weights are
never downloaded; nothing is sent anywhere.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vexel.plugins import Dataset, ModelCard, models_dir

CARD, WEIGHTS, ACCEPTANCE = "card.json", "model.onnx", "acceptance.npz"
CARD_FIELDS = {"id", "version", "task", "framework", "license", "training_data", "file", "sha256", "url", "input", "output", "description", "citation"}
TOLERANCE = 0.02  # largest allowed difference of a probability map (another CPU, another onnxruntime)
SAMPLE_PIXELS = 256  # acceptance images are this size (small: the check takes a second)


class ImportError_(ValueError):  # noqa: N801 (``ImportError`` is a builtin)
    """The model cannot be imported; the message says why, for the person importing it."""


def supported() -> str | None:
    """None when this computer can run models; otherwise why not (shown instead of the option)."""
    if sys.platform == "darwin" and platform.machine() == "x86_64":
        return "这台电脑（Intel 处理器的 Mac）不支持模型：请用阈值等经典方法，或换用 Apple 芯片的 Mac、Windows 电脑"
    try:
        import onnxruntime  # noqa: F401  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return "没有安装模型运行库（onnxruntime）：请安装完整版 Vexel"
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def card_from_json(d: dict[str, Any]) -> ModelCard:
    data = {k: v for k, v in d.items() if k in CARD_FIELDS}
    out = dict(data.get("output") or {})
    if "heads" not in out:  # cards exported before outputs were named: a Vexel model id says which task
        from vexel.train.tasks import TASKS

        task = next((t for t in TASKS.values() if t.model_id == data.get("id")), None)
        if task is not None:
            out.update(heads=list(task.heads), min_area_px=list(task.min_area))
            data["output"] = out
    data["training_data"] = tuple(Dataset(**{k: v for k, v in t.items() if k in ("name", "license", "url")}) for t in d.get("training_data", ()))
    return ModelCard(**data)


@dataclass
class OnnxInstances:
    """A registered instance model: ``predict(image)`` gives the probability maps of every head
    (3 per head), cached for the last image so that two operators on the same frame (droplets,
    then the cells inside them) run the network once."""

    card: ModelCard
    tile: int = 512
    overlap: int = 64
    _net: Any = None
    _last: tuple[bytes, np.ndarray] | None = field(default=None, repr=False)

    @property
    def heads(self) -> list[str]:
        return list(self.card.output.get("heads") or ["objects"])

    def min_area(self, head: int) -> int:
        areas = self.card.output.get("min_area_px") or []
        return int(areas[head]) if head < len(areas) else 12

    def predict(self, image: np.ndarray) -> np.ndarray:
        from vexel.runtime.instances import OnnxInstanceModel

        a = np.ascontiguousarray(image, np.float32)
        key = hashlib.blake2b(a.tobytes(), digest_size=16).digest() + str(a.shape).encode()
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        if self._net is None:
            self._net = OnnxInstanceModel(str(self.card.path()), tile=self.tile, overlap=self.overlap, device="cpu")
        maps = self._net.maps(a)
        self._last = (key, maps)
        return maps

    def instances(self, image: np.ndarray, head: int = 0, min_area: int | None = None) -> np.ndarray:
        from vexel.runtime.instances import to_instances

        maps = self.predict(image)
        return to_instances(maps[3 * head : 3 * head + 3], min_area=self.min_area(head) if min_area is None else min_area)


def _loader(card: ModelCard) -> OnnxInstances:
    return OnnxInstances(card)


def installed() -> list[tuple[ModelCard, Path]]:
    """Imported models on this computer (newest version last), with their folders."""
    root = models_dir()
    out = []
    for p in sorted(root.glob(f"*/*/{CARD}")) if root.exists() else []:
        try:
            card = card_from_json(json.loads(p.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001  a damaged folder is skipped (and shown by `vexel models list`)
            continue
        if card.framework == "onnx" and card.task == "segment.instances":
            out.append((card, p.parent))
    return out


def register_installed() -> list[str]:
    """Register every imported model that is not registered yet (called by ``load_plugins``)."""
    from vexel.plugins import _MODELS, register_model

    done = []
    for card, _ in installed():
        if card.ref not in _MODELS:
            register_model(card, _loader)
            done.append(card.ref)
    return done


def with_head(head: str) -> list[ModelCard]:
    """Installed models that have an output head named ``head`` ("particles", "droplets", "cells")."""
    return [c for c, _ in installed() if head in (c.output.get("heads") or [])]


def write_acceptance(out_dir: str | Path, task: str, *, n: int = 3, seed: int = 123_456_789) -> dict[str, Any]:
    """Make ``acceptance.npz`` for an exported model (synthetic images of its task, never seen in
    training) and record it in ``card.json``. Returns the card's ``acceptance`` entry."""
    from vexel.runtime.instances import OnnxInstanceModel, to_instances
    from vexel.train.tasks import TASKS

    out_dir = Path(out_dir)
    t = TASKS[task]
    model = OnnxInstanceModel(str(out_dir / WEIGHTS), tile=512, overlap=64, device="cpu")
    images, maps, counts = [], [], []
    for i in range(n):
        img, _ = t.sample(SAMPLE_PIXELS, seed + i)
        m = model.maps(img)
        images.append(img.astype(np.float32))
        maps.append(np.rint(m * 255).astype(np.uint8))
        counts.append([int(to_instances(m[3 * k : 3 * k + 3], min_area=t.min_area[k]).max()) for k in range(len(t.heads))])
    np.savez_compressed(out_dir / ACCEPTANCE, images=np.stack(images), maps=np.stack(maps), counts=np.array(counts, np.int32))
    entry = {"file": ACCEPTANCE, "sha256": sha256(out_dir / ACCEPTANCE), "tolerance": TOLERANCE, "images": n, "counts": counts}
    card_path = out_dir / CARD
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["acceptance"] = entry
    card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry


@dataclass
class Check:
    card: ModelCard
    max_difference: float
    counts: list[list[int]]
    seconds: float


def check(folder: str | Path) -> Check:
    """Everything ``import_model`` checks, without installing: card, checksums, licence of the
    training data, and a run on the acceptance images. Raises ``ImportError_`` with the reason."""
    import time

    from vexel.runtime.instances import OnnxInstanceModel, to_instances

    folder = Path(folder)
    why = supported()
    if why:
        raise ImportError_(why)
    try:
        raw = json.loads((folder / CARD).read_text(encoding="utf-8"))
        card = card_from_json(raw)
    except FileNotFoundError:
        raise ImportError_(f"缺少 {CARD}：这不是 Vexel 导出的模型") from None
    except Exception as e:  # noqa: BLE001
        raise ImportError_(f"模型卡无法读取：{e}") from None
    if card.task != "segment.instances" or card.framework != "onnx":
        raise ImportError_(f"不支持的模型类型：{card.task} / {card.framework}（目前只支持 ONNX 实例分割）")
    weights = folder / (card.file or WEIGHTS)
    if Path(card.file).is_absolute() or card.file not in ("", WEIGHTS) or not weights.exists():
        raise ImportError_(f"缺少权重文件 {WEIGHTS}")
    if not card.sha256 or sha256(weights) != card.sha256:
        raise ImportError_("权重文件与模型卡的 SHA-256 不一致：文件不完整或被改动过")
    if not card.training_data:
        raise ImportError_("模型卡没有列出训练数据及其许可证")
    acc = raw.get("acceptance") or {}
    acc_path = folder / acc.get("file", ACCEPTANCE)
    if not acc or not acc_path.exists():
        raise ImportError_(f"缺少验收图片（{ACCEPTANCE}）：无法确认模型在这台电脑上的结果")
    if sha256(acc_path) != acc.get("sha256"):
        raise ImportError_("验收图片与模型卡的 SHA-256 不一致")
    heads = card.output.get("heads") or ["objects"]
    min_area = card.output.get("min_area_px") or [12] * len(heads)
    with np.load(acc_path) as z:
        images, maps, counts = z["images"], z["maps"], z["counts"]
    t0 = time.perf_counter()
    try:
        model = OnnxInstanceModel(str(weights), tile=512, overlap=64, device="cpu")
        got = [model.maps(img) for img in images]
    except Exception as e:  # noqa: BLE001
        raise ImportError_(f"模型在这台电脑上无法运行：{type(e).__name__}: {e}") from None
    seconds = time.perf_counter() - t0
    if any(g.shape != m.shape for g, m in zip(got, maps)):
        raise ImportError_(f"模型输出 {got[0].shape[0]} 张图，模型卡说有 {len(heads)} 个输出（每个 3 张）")
    diff = max(float(np.abs(g - m.astype(np.float32) / 255).max()) for g, m in zip(got, maps))
    tol = float(acc.get("tolerance", TOLERANCE))
    if diff > tol + 0.5 / 255:
        raise ImportError_(f"验收图片上的结果与导出时不一致（最大差 {diff:.3f}，允许 {tol}）")
    found = [[int(to_instances(g[3 * k : 3 * k + 3], min_area=int(min_area[k])).max()) for k in range(len(heads))] for g in got]
    if found != counts.tolist():
        raise ImportError_(f"验收图片上找到的目标数与导出时不一致：{found} 对 {counts.tolist()}")
    return Check(card, diff, found, seconds)


def import_model(src: str | Path, *, replace: bool = False) -> Check:
    """Check and install an exported model (a folder or a .zip). Returns the check."""
    src = Path(src)
    tmp = None
    try:
        if src.is_file() and src.suffix.lower() == ".zip":
            tmp = Path(tempfile.mkdtemp(prefix="vexel-model-"))
            with zipfile.ZipFile(src) as zf:
                for name in zf.namelist():
                    if Path(name).is_absolute() or ".." in Path(name).parts:
                        raise ImportError_(f"压缩包里有不安全的路径：{name}")
                zf.extractall(tmp)
            cards = list(tmp.rglob(CARD))
            if len(cards) != 1:
                raise ImportError_(f"压缩包里应当正好有一个 {CARD}（找到 {len(cards)} 个）")
            folder = cards[0].parent
        else:
            folder = src
        result = check(folder)
        dest = models_dir() / result.card.id / result.card.version
        if dest.exists():
            if not replace:
                raise ImportError_(f"已经导入过 {result.card.ref}")
            unregister(result.card.ref)
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for name in (CARD, WEIGHTS, ACCEPTANCE):
            shutil.copy2(folder / name, dest / name)
        register_installed()
        return result
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def unregister(ref: str) -> None:
    from vexel.plugins import _LOADED, _MODELS

    _MODELS.pop(ref, None)
    _LOADED.pop(ref, None)


def remove(ref: str) -> None:
    """Delete an imported model from this computer (results made with it keep its card in their
    provenance)."""
    for card, folder in installed():
        if card.ref == ref:
            unregister(ref)
            shutil.rmtree(folder)
            if not any(folder.parent.iterdir()):
                folder.parent.rmdir()
            return
    raise KeyError(f"没有导入过 {ref}")


__all__ = ["ACCEPTANCE", "CARD", "WEIGHTS", "Check", "ImportError_", "OnnxInstances", "check", "import_model", "installed",
           "register_installed", "remove", "supported", "with_head", "write_acceptance"]  # fmt: skip
