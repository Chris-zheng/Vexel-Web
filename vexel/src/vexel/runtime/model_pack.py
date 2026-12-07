"""Model packs: installed models carried to a computer without network (docs/plan_dl_platform.md D4).

A pack is one zip (``vexel-model-pack/1``)::

    pack.json                       format, date, and per model: ref, licence, files with SHA-256
    models/<id>/<version>/...       each model's exported folder (card, weights, acceptance images,
                                    LICENSE, and the training checkpoint ``best.pt`` when there is one)

``export_pack`` writes it from the models installed here; only models whose licence allows passing
them on go in (``redistributable``): Vexel's own, the organisation's own (trained here: for use
inside the organisation), and open licences (Apache-2.0, MIT, BSD, CC0, CC BY). Non-commercial
weights (CellSAM) never go in: each user downloads them under their own terms.

``install_pack`` checks every file against ``pack.json`` and then imports each model with
``model_store.import_model``, the same checks as any import (card, SHA-256, a run on the
acceptance images). Nothing touches the network.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORMAT = "vexel-model-pack/1"
MANIFEST = "pack.json"
OPEN_LICENCES = re.compile(r"\b(apache[- ]?2\.0|mit|bsd(-[23]-clause|-[23])?|cc0|cc[- ]by( 4\.0)?)\b", re.IGNORECASE)
CLOSED = re.compile(r"non[- ]?commercial|\bnc\b|academic|research only|非商业|仅限", re.IGNORECASE)


class PackError(ValueError):
    pass


def redistributable(card: Any) -> tuple[bool, str]:
    """Whether a model (``ModelCard``) may go into a pack, and why (shown to the user)."""
    lic = (card.license or "").strip()  # the weights' licence decides (not the training data's)
    if CLOSED.search(lic):
        return False, f"许可证不允许转发（{lic}）：请在那台电脑上自己下载"
    if lic.startswith("Vexel (own"):
        return True, "Vexel 自己的模型"
    if lic == "Local-User-Owned":
        return True, "本组织训练的模型：只在本组织内使用"
    if OPEN_LICENCES.search(lic):
        return True, f"开放许可证（{lic}）"
    return False, f"许可证不明（{lic or '未写'}）：不放进模型包"


@dataclass
class PackEntry:
    ref: str
    included: bool
    reason: str
    files: dict[str, str] = field(default_factory=dict)  # name -> SHA-256


def _sha(path: Path) -> str:
    from vexel.runtime.model_store import sha256

    return sha256(path)


def _installed() -> dict[str, tuple[Any, Path]]:
    from vexel.runtime.model_store import installed, prompt_models

    return {card.ref: (card, folder) for card, folder in installed() + prompt_models()}


def export_pack(dest: str | Path, refs: list[str] | None = None, *, checkpoints: bool = True) -> tuple[str, list[PackEntry]]:
    """Write the installed models ``refs`` (all of them by default) into the pack ``dest``.
    Returns the pack's SHA-256 (to check it after carrying it) and what went in or not, and why."""
    from vexel.runtime.model_store import CARD, _files

    have = _installed()
    refs = list(have) if refs is None else refs
    unknown = [r for r in refs if r not in have]
    if unknown:
        raise PackError(f"这台电脑上没有这些模型：{', '.join(unknown)}")
    entries: list[PackEntry] = []
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for ref in refs:
            card, folder = have[ref]
            ok, why = redistributable(card)
            entry = PackEntry(ref, ok, why)
            entries.append(entry)
            if not ok:
                continue
            raw = json.loads((folder / CARD).read_text(encoding="utf-8"))
            for name in _files(raw, card):
                path = folder / name
                if not path.is_file() or (name == "best.pt" and not checkpoints):
                    continue
                entry.files[name] = _sha(path)
                zf.write(path, f"models/{card.id}/{card.version}/{name}")
        if not any(e.included for e in entries):
            raise PackError("没有可以放进模型包的模型：" + "；".join(f"{e.ref}：{e.reason}" for e in entries))
        manifest = {"format": FORMAT, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "models": [{"ref": e.ref, "reason": e.reason, "files": e.files} for e in entries if e.included],
                    "left_out": [{"ref": e.ref, "reason": e.reason} for e in entries if not e.included]}  # fmt: skip
        zf.writestr(MANIFEST, json.dumps(manifest, indent=1, ensure_ascii=False))
    tmp.replace(dest)
    return _sha(dest), entries


@dataclass
class Installed:
    ref: str
    status: str  # "installed" | "already installed" | "failed"
    detail: str = ""


def install_pack(src: str | Path, *, sha256: str | None = None, replace: bool = False) -> list[Installed]:
    """Check the pack and import each of its models. ``sha256``: the pack's checksum as
    ``export_pack`` gave it (recommended after carrying it on a USB stick)."""
    from vexel.runtime.model_store import ImportError_, import_model

    src = Path(src)
    if sha256 and _sha(src) != sha256.lower():
        raise PackError("模型包的 SHA-256 不对：文件不完整或被改动过")
    tmp = Path(tempfile.mkdtemp(prefix="vexel-pack-"))
    try:
        try:
            with zipfile.ZipFile(src) as zf:
                for name in zf.namelist():
                    if Path(name).is_absolute() or ".." in Path(name).parts:
                        raise PackError(f"模型包里有不安全的路径：{name}")
                zf.extractall(tmp)
        except zipfile.BadZipFile:
            raise PackError("这不是一个模型包（无法作为 zip 打开）") from None
        try:
            manifest = json.loads((tmp / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise PackError(f"缺少或无法读取 {MANIFEST}：这不是 Vexel 的模型包") from None
        if manifest.get("format") != FORMAT:
            raise PackError(f"不支持的模型包格式：{manifest.get('format')!r}")
        have = _installed()
        out: list[Installed] = []
        for m in manifest.get("models", []):
            ref = str(m.get("ref", ""))
            mid, _, ver = ref.partition("@")
            folder = tmp / "models" / mid / ver
            bad = [n for n, want in (m.get("files") or {}).items() if not (folder / n).is_file() or _sha(folder / n) != want]
            if not ref or not ver or bad:
                out.append(Installed(ref, "failed", f"文件缺失或与清单不符：{', '.join(bad) or '清单不完整'}"))
                continue
            if ref in have and not replace:
                out.append(Installed(ref, "already installed"))
                continue
            try:
                import_model(folder, replace=replace)
                out.append(Installed(ref, "installed"))
            except ImportError_ as e:
                out.append(Installed(ref, "failed", str(e)))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def describe(src: str | Path) -> dict[str, Any]:
    """The pack's manifest, without installing."""
    with zipfile.ZipFile(src) as zf:
        return json.loads(zf.read(MANIFEST).decode("utf-8"))


__all__ = ["FORMAT", "Installed", "PackEntry", "PackError", "describe", "export_pack", "install_pack", "redistributable"]
