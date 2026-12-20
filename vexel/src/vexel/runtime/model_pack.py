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
    verified: bool = False  # the pack's Ed25519 signature matched a trusted publisher key


def trusted_keys() -> list[bytes]:
    """Ed25519 public keys (raw 32 bytes) of publishers this computer trusts: each file in
    ``$VEXEL_HOME/trusted_keys/`` holds one, as base64 or hex text. Empty: no publisher trusted."""
    import base64
    import binascii
    import os

    folder = Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "trusted_keys"
    keys: list[bytes] = []
    for f in sorted(folder.glob("*")) if folder.is_dir() else []:
        text = f.read_text(encoding="utf-8", errors="ignore").strip()
        for decode in (bytes.fromhex, base64.b64decode):
            try:
                raw = decode(text)
            except (ValueError, binascii.Error):
                continue
            if len(raw) == 32:
                keys.append(raw)
                break
    return keys


def _check_signature(zf: zipfile.ZipFile, keys: list[bytes]) -> bool:
    """True when ``pack.sig`` is an Ed25519 signature of ``pack.json`` by one of ``keys``.
    False when the pack is unsigned, signed with HMAC (a shared secret: it cannot be checked on
    another computer) or there are no trusted keys. A signature that matches none of the trusted
    keys raises: the manifest was changed after signing, or the signer is not trusted."""
    import base64

    if SIGNATURE_FILE not in zf.namelist() or not keys:
        return False
    try:
        doc = json.loads(zf.read(SIGNATURE_FILE).decode("utf-8"))
    except ValueError:
        raise PackError(f"{SIGNATURE_FILE} 无法读取") from None
    if doc.get("algorithm") != "ed25519":
        return False
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        raise PackError("检查签名需要 cryptography 包（pip install cryptography）") from None

    manifest = zf.read(MANIFEST)
    sig = base64.b64decode(str(doc.get("signature", "")).encode("ascii"))
    for k in keys:
        try:
            Ed25519PublicKey.from_public_bytes(k).verify(sig, manifest)
            return True
        except InvalidSignature:
            continue
    raise PackError("模型包的签名与任何可信公钥都不符：清单在签名后被改动过，或签名者不在可信列表里")


def install_pack(src: str | Path, *, sha256: str | None = None, replace: bool = False, require_signed: bool = False,
                 keys: list[bytes] | None = None) -> list[Installed]:  # fmt: skip
    """Check the pack and import each of its models. ``sha256``: the pack's checksum as
    ``export_pack`` gave it (recommended after carrying it on a USB stick). A pack signed with
    Ed25519 is checked against ``keys`` (default: ``trusted_keys()``); a signature that does not
    match is refused. ``require_signed``: refuse packs whose signature is not verified (packs a
    user exported themselves are unsigned, so this is off by default)."""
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
                if MANIFEST not in zf.namelist():
                    raise PackError(f"缺少 {MANIFEST}：这不是 Vexel 的模型包")
                verified = _check_signature(zf, trusted_keys() if keys is None else keys)
                if require_signed and not verified:
                    raise PackError("模型包没有经过验证的签名（要求签名时只装可信发布方签名的包）")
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
                out.append(Installed(ref, "installed", "" if verified else "签名未验证", verified=verified))
            except ImportError_ as e:
                out.append(Installed(ref, "failed", str(e)))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def describe(src: str | Path) -> dict[str, Any]:
    """The pack's manifest, without installing."""
    with zipfile.ZipFile(src) as zf:
        return json.loads(zf.read(MANIFEST).decode("utf-8"))


SIGNATURE_FILE = "pack.sig"


def _compute_hmac(payload: bytes, key: bytes) -> str:
    import hashlib
    import hmac

    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def sign_pack(pack_zip: str | Path, secret_key: bytes | str, *, algorithm: str = "hmac-sha256") -> Path:
    """Attach a detached cryptographic signature (``pack.sig``) over ``pack.json`` inside ``pack_zip`` (P2 M2.4)."""
    import base64

    p = Path(pack_zip)
    key_bytes = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
    with zipfile.ZipFile(p, "r") as zf:
        manifest_bytes = zf.read(MANIFEST)
        existing = {n: zf.read(n) for n in zf.namelist() if n != SIGNATURE_FILE}

    if algorithm == "ed25519":
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        priv = Ed25519PrivateKey.from_private_bytes(key_bytes)
        sig_str = base64.b64encode(priv.sign(manifest_bytes)).decode("ascii")
    elif algorithm == "hmac-sha256":
        sig_str = _compute_hmac(manifest_bytes, key_bytes)
    else:
        raise PackError(f"unsupported signature algorithm: {algorithm!r}")

    sig_doc = json.dumps({"algorithm": algorithm, "signature": sig_str}, indent=1).encode("utf-8")
    tmp = p.with_suffix(p.suffix + ".signed")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in existing.items():
            zf.writestr(name, data)
        zf.writestr(SIGNATURE_FILE, sig_doc)
    tmp.replace(p)
    return p


def verify_pack_signature(
    pack_zip: str | Path,
    verify_key: bytes | str | None = None,
    *,
    require_signature: bool = True,
    reject_non_commercial: bool = True,
) -> dict[str, Any]:
    """Verify every member file SHA-256, licence policy, and cryptographic signature of a model pack."""
    import base64
    import hashlib
    import hmac

    p = Path(pack_zip)
    with zipfile.ZipFile(p, "r") as zf:
        names = set(zf.namelist())
        if MANIFEST not in names:
            raise PackError(f"missing {MANIFEST}")
        manifest_bytes = zf.read(MANIFEST)
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if manifest.get("format") != FORMAT:
            raise PackError(f"unsupported pack format: {manifest.get('format')!r}")

        # 1. Signature verification
        signed = SIGNATURE_FILE in names
        algo = None
        if require_signature and not signed:
            raise PackError("model pack is unsigned (missing pack.sig)")
        if signed and verify_key is None and require_signature:
            raise PackError("cannot verify the signature: no verification key given")
        if signed and verify_key is not None:
            sig_doc = json.loads(zf.read(SIGNATURE_FILE).decode("utf-8"))
            algo = str(sig_doc.get("algorithm", ""))
            sig_val = str(sig_doc.get("signature", ""))
            key_bytes = verify_key.encode("utf-8") if isinstance(verify_key, str) else bytes(verify_key)
            if algo == "hmac-sha256":
                expected = _compute_hmac(manifest_bytes, key_bytes)
                if not hmac.compare_digest(sig_val, expected):
                    raise PackError("model pack signature mismatch (tampered manifest)")
            elif algo == "ed25519":
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

                pub = Ed25519PublicKey.from_public_bytes(key_bytes)
                try:
                    pub.verify(base64.b64decode(sig_val.encode("ascii")), manifest_bytes)
                except Exception as e:
                    raise PackError(f"Ed25519 signature verification failed: {e}") from e
            else:
                raise PackError(f"unsupported signature algorithm: {algo!r}")

        # 2. Per-file SHA-256 + NC licence enforcement
        checked_files = 0
        for m in manifest.get("models", []):
            ref = str(m.get("ref", ""))
            mid, _, ver = ref.partition("@")
            reason = str(m.get("reason", ""))
            if reject_non_commercial and CLOSED.search(reason):
                raise PackError(f"non-commercial model rejected: {ref}")
            for fname, want_sha in (m.get("files") or {}).items():
                member = f"models/{mid}/{ver}/{fname}"
                if member not in names:
                    raise PackError(f"missing member {member}")
                raw = zf.read(member)
                got_sha = hashlib.sha256(raw).hexdigest()
                if got_sha != want_sha:
                    raise PackError(f"SHA-256 mismatch for {member} (tampered payload)")
                if reject_non_commercial and fname == "model.json":
                    card_doc = json.loads(raw.decode("utf-8"))
                    lic = str(card_doc.get("license", ""))
                    if CLOSED.search(lic):
                        raise PackError(f"non-commercial weight licence rejected: {ref} ({lic})")
                checked_files += 1

    return {"ok": True, "signed": signed, "verified": signed and verify_key is not None, "algorithm": algo,
            "checked_files": checked_files, "n_models": len(manifest.get("models", []))}  # fmt: skip


__all__ = [
    "FORMAT",
    "SIGNATURE_FILE",
    "Installed",
    "PackEntry",
    "PackError",
    "describe",
    "export_pack",
    "install_pack",
    "redistributable",
    "sign_pack",
    "trusted_keys",
    "verify_pack_signature",
]
