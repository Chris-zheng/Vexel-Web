"""Shared tamper-evident Audit Trail and QC/MSA/SPC dialog mixin for SEM, Fluo, and Droplet windows."""

from __future__ import annotations

from typing import Any


class AuditQcMixin:
    """Uniform per-asset hash-chained AuditTrail + QcAuditDialog across all Vexel desktop modules.

    Subclasses implement ``_audit_identity() -> tuple[str, str, str] | None`` returning
    ``(module, stable_key, target_label)`` (e.g. ``("sem", sha256, filename)``).
    """

    def _audit_identity(self) -> tuple[str, str, str] | None:
        return None

    def audit_trail(self) -> Any:
        """Return the active asset's tamper-evident hash-chained ``AuditTrail`` (or None)."""
        from vexel.engine.audit import AuditTrail, audit_path_for

        ident = self._audit_identity()
        if ident is None:
            return None
        module, key, _target = ident
        if not key:
            return None
        return AuditTrail(audit_path_for(module, key))

    def _audit(
        self,
        action: str,
        *,
        reason: str = "",
        before: Any = None,
        after: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> Any:
        ident = self._audit_identity()
        if ident is None:
            return None
        trail = self.audit_trail()
        if trail is None:
            return None
        target = ident[2] or ident[0]
        try:
            return trail.append(action, target, reason=reason, before=before, after=after, extra=extra)
        except OSError:
            return None

    def verify_audit(self) -> Any:
        """Verify integrity of the active asset's hash-chained audit log."""
        from vexel.engine.audit import verify_audit_log

        trail = self.audit_trail()
        if trail is None:
            return None
        return verify_audit_log(trail.path)

    def open_qc_audit(self, *, show: bool = False) -> Any:
        """Create (and optionally show) the interactive Audit / MSA / SPC compliance dialog."""
        from vexel.ui.shared.qc_audit_dialog import QcAuditDialog

        trail = self.audit_trail()
        dlg = QcAuditDialog(self, audit_path=trail.path if trail is not None else None)
        self._qc_audit_dialog = dlg
        if show:
            dlg.show()
            dlg.raise_()
        return dlg


__all__ = ["AuditQcMixin"]
