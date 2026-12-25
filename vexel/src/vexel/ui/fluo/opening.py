"""Opening a big file without waiting for its digest (docs/eval_large_image_loading.md, G).

The file's SHA-256 names its audit trail and finds an earlier result of the same image. Working
it out reads the whole file again (about 0.4 s a GB; a 5 GB time series shows one time point).
For a file of ``DIGEST_AHEAD_BYTES`` or more it is worked out on a background thread while the
file is read and shown. Audit entries made meanwhile wait, in order, and are written to the
file's trail when the digest is known; the 载入上次分析结果 question is asked then, if the same
image is still open with no result yet. Smaller files are digested at once, as before.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

DIGEST_AHEAD_BYTES = 256 * 1024**2
DIGEST_POLL_MS = 50


class FluoOpenMixin:
    def _digest_ahead(self: Any, path: str | Path) -> None:
        """Before reading ``path``: start its digest on a thread when the file is big."""
        try:
            big = Path(path).is_file() and Path(path).stat().st_size >= DIGEST_AHEAD_BYTES
        except OSError:
            big = False
        if not big:
            return
        from vexel.engine.provenance import content_sha256_async

        fut = content_sha256_async(path)
        if fut.done():
            return
        pending = self.__dict__.setdefault("_digests", {})
        pending[str(path)] = {"fut": fut, "audits": [], "then": []}
        if getattr(self, "_digest_timer", None) is None:
            from qtpy.QtCore import QTimer

            self._digest_timer = QTimer(self)
            self._digest_timer.setInterval(DIGEST_POLL_MS)
            self._digest_timer.timeout.connect(lambda: self._settle_digests())
        self._digest_timer.start()

    def _digest_pending(self: Any) -> dict[str, Any] | None:
        p = self.__dict__.get("_digests", {}).get(str(self.path or ""))
        return p if p is not None and not p["fut"].done() and self.img is not None else None

    def _when_digested(self: Any, then: Callable[[], Any]) -> None:
        """Run ``then`` now, or once the open file's digest is known if the same image is still
        shown without a result by then (otherwise it is dropped)."""
        p = self._digest_pending()
        if p is None:
            then()
        else:
            p["then"].append((self.img, then))

    def _audit(self: Any, action: str, **kw: Any) -> Any:
        p = self._digest_pending()
        if p is not None:
            target = Path(self.path).name if self.path else "fluo_image"
            p["audits"].append((action, target, kw))
            return None
        self._settle_digests()  # entries still waiting go first
        return super()._audit(action, **kw)

    def _settle_digests(self: Any, wait: bool = False) -> None:
        """Write the waiting audit entries of every file whose digest is known (all of them with
        ``wait``, as when the window closes, which asks nothing) and ask what waited for it."""
        pending = self.__dict__.get("_digests", {})
        for path, p in list(pending.items()):
            if not (wait or p["fut"].done()):
                continue
            del pending[path]
            try:
                sha = p["fut"].result()
            except Exception:  # noqa: BLE001 - the file went away or cannot be read: as a failed append
                sha = None
            if sha:
                from vexel.engine.audit import AuditTrail, audit_path_for

                trail = AuditTrail(audit_path_for("fluo", str(sha)[:16]))
                for action, target, kw in p["audits"]:
                    try:
                        trail.append(action, target, **kw)
                    except OSError:
                        pass
            for img, then in p["then"]:
                if not wait and str(self.path or "") == path and self.img is img and self.result is None:
                    then()
        timer = getattr(self, "_digest_timer", None)
        if timer is not None and not pending:
            timer.stop()


__all__ = ["DIGEST_AHEAD_BYTES", "FluoOpenMixin"]
