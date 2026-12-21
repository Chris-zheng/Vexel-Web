"""Tamper-evident hash-chained Audit Trail (21 CFR Part 11 / ISO 17025 foundation) (M1.3).

Every recorded event (import, calibration change, parameter change, manual particle/cell edit,
model rollback, report export) is appended to ``audit_log.jsonl`` with ``prev_hash`` linking to
the previous record's SHA-256 ``entry_hash``. Modifying, deleting or reordering any single byte
breaks the chain and is caught by :func:`verify_audit_log` / ``vexel audit verify``.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import socket
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import vexel

GENESIS_HASH = "0" * 64
AUDIT_FILENAME = "audit_log.jsonl"


def _canonical_digest(payload: Any) -> str:
    if payload is None:
        return ""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _entry_hash(record_without_hash: dict[str, Any]) -> str:
    raw = json.dumps(record_without_hash, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_log_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_dir() or p.suffix.lower() != ".jsonl":
        return p / AUDIT_FILENAME if not p.name.endswith(".jsonl") else p
    return p


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    utc_ts: str
    actor: str
    host: str
    app_version: str
    action: str
    target: str
    before_digest: str
    after_digest: str
    reason: str
    extra: dict[str, Any]
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditVerification:
    path: str
    ok: bool
    n_entries: int
    head_hash: str
    error: str = ""
    failed_line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AuditTrail:
    """Append-only hash-chained audit logger backed by ``audit_log.jsonl``."""

    def __init__(self, path: str | Path) -> None:
        self.path = _resolve_log_path(path)

    def _tail(self) -> tuple[int, str]:
        if not self.path.exists():
            return 0, GENESIS_HASH
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return 0, GENESIS_HASH
        last = json.loads(lines[-1])
        return int(last["seq"]), str(last["entry_hash"])

    def append(
        self,
        action: str,
        target: str,
        *,
        actor: str | None = None,
        reason: str = "",
        before: Any = None,
        after: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> AuditEntry:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        prev_seq, prev_hash = self._tail()
        try:
            who = actor or getpass.getuser()
        except Exception:  # noqa: BLE001
            who = "unknown"
        try:
            host = socket.gethostname()
        except Exception:  # noqa: BLE001
            host = "localhost"

        body: dict[str, Any] = {
            "seq": prev_seq + 1,
            "utc_ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "actor": str(who),
            "host": str(host),
            "app_version": str(getattr(vexel, "__version__", "0.0.0")),
            "action": str(action),
            "target": str(target),
            "before_digest": _canonical_digest(before),
            "after_digest": _canonical_digest(after),
            "reason": str(reason),
            "extra": dict(extra or {}),
            "prev_hash": prev_hash,
        }
        ehash = _entry_hash(body)
        record = {**body, "entry_hash": ehash}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return AuditEntry(**record)


def verify_audit_log(path: str | Path) -> AuditVerification:
    """Verify sequential numbering, ``prev_hash`` linkage and SHA-256 digest of every audit line."""
    log_path = _resolve_log_path(path)
    if not log_path.is_file():
        return AuditVerification(str(log_path), False, 0, "", error="audit log file does not exist")

    expected_prev = GENESIS_HASH
    expected_seq = 1
    head_hash = GENESIS_HASH
    count = 0

    for lineno, raw in enumerate(log_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as e:
            return AuditVerification(str(log_path), False, count, head_hash, error=f"invalid JSON: {e}", failed_line=lineno)
        if not isinstance(rec, dict) or "entry_hash" not in rec or "prev_hash" not in rec:
            return AuditVerification(str(log_path), False, count, head_hash, error="missing hash fields", failed_line=lineno)
        if rec.get("seq") != expected_seq:
            return AuditVerification(
                str(log_path), False, count, head_hash, error=f"sequence mismatch (expected {expected_seq}, got {rec.get('seq')})", failed_line=lineno
            )
        if rec.get("prev_hash") != expected_prev:
            return AuditVerification(str(log_path), False, count, head_hash, error="prev_hash chain break", failed_line=lineno)
        stored_hash = str(rec["entry_hash"])
        body = {k: v for k, v in rec.items() if k != "entry_hash"}
        computed = _entry_hash(body)
        if stored_hash != computed:
            return AuditVerification(str(log_path), False, count, head_hash, error="entry_hash tamper detected", failed_line=lineno)
        expected_prev = stored_hash
        head_hash = stored_hash
        expected_seq += 1
        count += 1

    return AuditVerification(str(log_path), True, count, head_hash)


def read_audit_log(path: str | Path) -> list[AuditEntry]:
    """Read all valid JSON entries from an audit log (for read-only inspection & export)."""
    log_path = _resolve_log_path(path)
    if not log_path.is_file():
        return []
    out: list[AuditEntry] = []
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
            out.append(AuditEntry(**rec))
        except Exception:  # noqa: BLE001
            continue
    return out


def audit_path_for(module: str, key: str) -> Path:
    """Canonical per-module audit log location under ``$VEXEL_HOME``.

    Keeps SEM's existing ``$VEXEL_HOME/sem/measurements/<sha>.audit.jsonl`` path for backward
    compatibility while providing uniform paths for ``fluo`` and ``droplet``.
    """
    from vexel.core.config import vexel_home

    mod = module.strip().lower()
    clean_key = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(key))[:64] or "session"
    if mod == "sem":
        return vexel_home() / "sem" / "measurements" / f"{clean_key}.audit.jsonl"
    return vexel_home() / mod / "audit" / f"{clean_key}.audit.jsonl"
