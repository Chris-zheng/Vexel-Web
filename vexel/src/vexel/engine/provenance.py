"""Provenance: what ran, on what, with which software, and a digest of the result."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import threading
from concurrent.futures import Future
from importlib import metadata
from pathlib import Path
from typing import Any

import vexel

_CHUNK = 4 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sha256_path(path: Path) -> tuple[str, int]:
    """Digest and total size of a file, or of a directory (relative names + contents, sorted).

    Sidecar calibration files are excluded: calibration is recorded separately.
    """
    path = Path(path)
    if path.is_file():
        return sha256_file(path), path.stat().st_size
    h = hashlib.sha256()
    total = 0
    for f in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "vexel.json"):
        h.update(f.relative_to(path).as_posix().encode("utf-8"))
        h.update(bytes.fromhex(sha256_file(f)))
        total += f.stat().st_size
    return h.hexdigest(), total


_CONTENT_CACHE: dict[tuple[str, int, int], str] = {}
_IN_FLIGHT: dict[tuple[str, int, int], Future[str]] = {}  # digests being worked out (content_sha256_async)
_IN_FLIGHT_LOCK = threading.Lock()


def _content_key(p: Path) -> tuple[str, int, int]:
    st = p.stat()
    return (str(p.resolve()), st.st_size, st.st_mtime_ns)


def content_sha256_async(path: str | Path) -> Future[str]:
    """Start working out ``content_sha256(path)`` on a background thread and return its future
    (already done when the digest is known). A ``content_sha256`` call for the same file while
    it runs waits for it instead of reading the file again. The thread is a daemon: quitting
    Vexel does not wait for a big file's digest."""
    p = Path(path)
    key = _content_key(p)
    with _IN_FLIGHT_LOCK:
        done: Future[str] = Future()
        if key in _CONTENT_CACHE:
            done.set_result(_CONTENT_CACHE[key])
            return done
        if key in _IN_FLIGHT:
            return _IN_FLIGHT[key]
        _IN_FLIGHT[key] = fut = done

    def work() -> None:
        try:
            digest = sha256_path(p)[0]
            _CONTENT_CACHE[key] = digest
            fut.set_result(digest)
        except BaseException as e:  # noqa: BLE001 - handed to whoever waits for it
            fut.set_exception(e)
        finally:
            with _IN_FLIGHT_LOCK:
                _IN_FLIGHT.pop(key, None)

    threading.Thread(target=work, name="vexel-sha256", daemon=True).start()
    return fut


def content_sha256(path: str | Path | None = None, array: Any = None) -> str | None:
    """SHA-256 of what was analysed: the file's (or folder's) contents, else the pixel array's
    bytes, shape and type. Never the path, so the same image moved elsewhere keeps its identity
    and a changed file at the same path does not. Files are cached by path, size and mtime."""
    if path is not None:
        p = Path(path)
        if p.exists():
            key = _content_key(p)
            if key not in _CONTENT_CACHE:
                with _IN_FLIGHT_LOCK:
                    running = _IN_FLIGHT.get(key)
                if running is not None:
                    try:
                        return running.result()  # being worked out already: wait for the rest of it
                    except Exception:  # noqa: BLE001 - read it here, which raises what went wrong
                        pass
                _CONTENT_CACHE[key] = sha256_path(p)[0]
            return _CONTENT_CACHE[key]
    if array is not None:
        import numpy as np

        a = np.ascontiguousarray(array)
        h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
        h.update(memoryview(a).cast("B"))
        return h.hexdigest()
    return None


def digest_files(files: dict[str, Path]) -> tuple[dict[str, str], str]:
    """Per-file digests and one combined digest over ``name -> file`` (order-independent)."""
    per_file = {name: sha256_file(path) for name, path in sorted(files.items())}
    combined = hashlib.sha256(json.dumps(per_file, sort_keys=True).encode("utf-8")).hexdigest()
    return per_file, combined


def environment() -> dict[str, Any]:
    """Interpreter, platform and the installed version of every declared dependency."""
    packages: dict[str, str] = {}
    try:
        requires = metadata.requires("vexel") or []
    except metadata.PackageNotFoundError:
        requires = []
    for req in requires:
        if "extra ==" in req:
            continue
        name = re.split(r"[\s\[<>=!~;]", req, maxsplit=1)[0]
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {
        "vexel": vexel.__version__,
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": dict(sorted(packages.items())),
    }


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


# --- run records: one shape for every module's single-image results (docs/review_modularity.md, M1)

RUN_RECORD_SCHEMA = "vexel.run/1"
TABLE_DIGITS = 6  # significant figures kept when a table is digested (same numbers on every machine)


def canonical_digest(payload: Any) -> str:
    """SHA-256 of JSON with sorted keys: the same settings always give the same digest."""
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=json_default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def json_default(v: Any) -> Any:
    import numpy as np

    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (set, tuple)):
        return list(v)
    if isinstance(v, Path):
        return str(v)
    raise TypeError(f"not JSON: {type(v).__name__}")


def table_digest(table: Any, digits: int = TABLE_DIGITS) -> str:
    """SHA-256 of a result table (pandas DataFrame) with numbers rounded to ``digits`` significant
    figures, so last-bit differences between machines and BLAS builds do not change it."""
    import numpy as np

    h = hashlib.sha256(",".join(map(str, table.columns)).encode("utf-8"))
    for col in table.columns:
        v = table[col].to_numpy()
        if v.dtype.kind in "fc":
            v = np.asarray(v, np.float64)
            finite = np.isfinite(v)
            r = np.where(finite, v, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                mag = np.where(r != 0, np.floor(np.log10(np.abs(r))), 0)
            scale = 10.0 ** (digits - 1 - mag)
            r = np.round(r * scale) / scale
            text = ";".join("nan" if not f else repr(float(x)) for x, f in zip(r, finite, strict=True))
        else:
            text = ";".join(map(str, v.tolist()))
        h.update(f"|{col}:{text}".encode("utf-8"))
    return h.hexdigest()


def device() -> dict[str, Any]:
    """Where it ran: CPU count, and the accelerator a model may have used."""
    import os

    info: dict[str, Any] = {"cpus": os.cpu_count()}
    try:
        from vexel.core.device import select_device

        info["accelerator"] = select_device()
    except Exception:  # noqa: BLE001  a missing runtime still leaves a valid record
        pass
    return info


def run_record(module: str, *, inputs: list[dict[str, Any]], settings: dict[str, Any], outputs: dict[str, str],
               models: list[dict[str, Any]] | None = None, edits: dict[str, Any] | None = None,
               read: dict[str, Any] | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """The record of one analysed image, in the shape every module uses.

    ``inputs``: ``[{"name", "file", "sha256", "bytes"}]``; ``settings``: the settings as run (after
    any automatic adaptation), enough to run again; ``outputs``: name -> digest
    (:func:`table_digest` for tables); ``models``: licence, version and weight digests of the
    models used; ``edits``: manual changes and where they are saved; ``read``: how the image was
    opened (projection, scene, time point, channel names)."""
    from datetime import datetime, timezone

    rec: dict[str, Any] = {
        "schema": RUN_RECORD_SCHEMA,
        "module": module,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "software": environment(),
        "device": device(),
        "inputs": inputs,
        "read": read or {},
        "settings": settings,
        "settings_sha256": canonical_digest(settings),
        "models": models or [],
        "edits": edits,
        "outputs": outputs,
    }
    rec.update(extra or {})
    return rec


def input_entry(name: str, path: str | Path | None, array: Any = None) -> dict[str, Any]:
    """One ``inputs`` entry: the file and its contents' digest (or the pixels', with no file)."""
    if path and Path(path).exists():
        return {"name": name, "file": str(path), "sha256": content_sha256(path), "bytes": Path(path).stat().st_size}
    return {"name": name, "file": str(path or ""), "sha256": content_sha256(None, array)}


def compare_outputs(record: dict[str, Any], outputs: dict[str, str]) -> list[str]:
    """Names of the recorded outputs whose digest differs from ``outputs`` (empty: reproduced)."""
    want = record.get("outputs") or {}
    return sorted(k for k in want if outputs.get(k) != want[k])

