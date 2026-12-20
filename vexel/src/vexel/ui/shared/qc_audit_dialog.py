"""Interactive Quality Control & Compliance Dialog: Audit Trail, MSA/Gage R&R, and SPC (P2 M2.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from vexel.batch.spc import SpcReport, SpcSpec, analyze_spc, render_spc_svg
from vexel.engine.audit import AuditVerification, read_audit_log, verify_audit_log
from vexel.engine.uncertainty import GageRRResult, Type1MsaResult, crossed_gage_rr, type1_msa
from vexel.i18n import tr


def _parse_floats(text: str) -> list[float]:
    out: list[float] = []
    for tok in text.replace(",", " ").replace(";", " ").replace("\n", " ").split():
        try:
            out.append(float(tok))
        except ValueError:
            continue
    return out


class QcAuditDialog(QDialog):
    """3-tab industrial QC & compliance dialog: Audit Trail verification, MSA/Gage R&R, and SPC."""

    def __init__(self, parent: Any = None, *, audit_path: Path | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("质控与审计（SPC / MSA / Audit）"))
        self.resize(780, 560)
        self._audit_path = Path(audit_path) if audit_path is not None else None
        self.last_audit: AuditVerification | None = None
        self.last_msa: Type1MsaResult | GageRRResult | None = None
        self.last_spc: SpcReport | None = None
        self.last_spc_svg: str = ""

        root = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_audit_tab(), tr("审计追踪"))
        self.tabs.addTab(self._build_msa_tab(), tr("MSA / Gage R&R"))
        self.tabs.addTab(self._build_spc_tab(), tr("SPC 过程控制"))

        if self._audit_path is not None:
            self.load_audit(self._audit_path)

    # -- Tab 1: Audit Trail --------------------------------------------------------------------

    def _build_audit_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.audit_status = QLabel(tr("尚未加载审计日志"))
        self.audit_verify_btn = QPushButton(tr("立即验签"))
        self.audit_verify_btn.clicked.connect(lambda: self.load_audit(self._audit_path) if self._audit_path else None)
        top.addWidget(self.audit_status, 1)
        top.addWidget(self.audit_verify_btn)
        lay.addLayout(top)

        self.audit_table = QTableWidget(0, 6)
        self.audit_table.setHorizontalHeaderLabels(
            [tr("序号"), tr("时间 (UTC)"), tr("操作者"), tr("动作"), tr("目标"), tr("哈希")]
        )
        self.audit_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        lay.addWidget(self.audit_table, 1)
        return w

    def load_audit(self, path: str | Path) -> AuditVerification:
        p = Path(path)
        self._audit_path = p
        v = verify_audit_log(p)
        self.last_audit = v
        if v.ok:
            self.audit_status.setText(tr(f"验签通过 · {v.n_entries} 条记录 · 尾哈希 {(v.head_hash or '')[:16]}"))
        else:
            self.audit_status.setText(tr(f"验签失败（疑似篡改）· 第 {v.failed_line} 行：{v.error}"))
        entries = read_audit_log(p) if p.is_file() else []
        self.audit_table.setRowCount(len(entries))
        for r, e in enumerate(entries):
            vals = [str(e.seq), e.utc_ts, e.actor, e.action, e.target, e.entry_hash[:16]]
            for c, txt in enumerate(vals):
                self.audit_table.setItem(r, c, QTableWidgetItem(txt))
        return v

    # -- Tab 2: MSA / Gage R&R -----------------------------------------------------------------

    def _build_msa_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.msa_metric = QLineEdit("cd_nm")
        self.msa_ref = QDoubleSpinBox()
        self.msa_ref.setRange(-1e9, 1e9)
        self.msa_ref.setDecimals(4)
        self.msa_ref.setValue(50.0)
        self.msa_tol = QDoubleSpinBox()
        self.msa_tol.setRange(1e-6, 1e9)
        self.msa_tol.setDecimals(4)
        self.msa_tol.setValue(6.0)
        self.msa_values = QLineEdit("50.01, 49.98, 50.04, 50.00, 49.97, 50.02, 50.01, 49.99")
        form.addRow(tr("指标名"), self.msa_metric)
        form.addRow(tr("标准值 (Reference)"), self.msa_ref)
        form.addRow(tr("公差宽度 (USL - LSL)"), self.msa_tol)
        form.addRow(tr("重复测量值"), self.msa_values)
        lay.addLayout(form)

        btn = QPushButton(tr("计算 Type 1 MSA"))
        btn.clicked.connect(lambda: self.run_type1_msa())
        lay.addWidget(btn)
        self.msa_output = QTextEdit()
        self.msa_output.setReadOnly(True)
        lay.addWidget(self.msa_output, 1)
        return w

    def run_type1_msa(
        self,
        values: Sequence[float] | None = None,
        *,
        reference: float | None = None,
        tolerance: float | None = None,
        metric: str | None = None,
    ) -> Type1MsaResult:
        vals = list(values) if values is not None else _parse_floats(self.msa_values.text())
        ref = float(reference) if reference is not None else float(self.msa_ref.value())
        tol = float(tolerance) if tolerance is not None else float(self.msa_tol.value())
        name = metric if metric is not None else self.msa_metric.text().strip() or "metric"
        res = type1_msa(vals, reference=ref, tolerance=tol)
        self.last_msa = res
        self.msa_output.setPlainText(
            f"Type 1 MSA ({name}, n={res.n})\n"
            f"Mean = {res.mean:.5g}, SD = {res.sd:.5g}, 3sigma = {res.three_sigma:.5g}\n"
            f"Bias = {res.bias:+.5g} (ref={res.reference})\n"
            f"Cg = {res.cg:.3f}, Cgk = {res.cgk:.3f}\n"
            f"Status = {res.status}"
        )
        return res

    def run_gage_rr(self, data: Any, *, tolerance: float | None = None, metric: str = "metric") -> GageRRResult:
        res = crossed_gage_rr(data, tolerance=tolerance)
        self.last_msa = res
        self.msa_output.setPlainText(
            f"Crossed Gage R&R ({metric})\n"
            f"EV = {res.sigma_repeatability:.5g}, AV = {res.sigma_reproducibility:.5g}, "
            f"GRR = {res.sigma_grr:.5g}, PV = {res.sigma_part:.5g}\n"
            f"%GRR (study) = {res.pct_grr_study:.2f}%, ndc = {res.ndc}\n"
            f"Status = {res.status}"
        )
        return res

    # -- Tab 3: SPC ----------------------------------------------------------------------------

    def _build_spc_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.spc_metric = QLineEdit("cd_nm")
        self.spc_lsl = QDoubleSpinBox()
        self.spc_lsl.setRange(-1e9, 1e9)
        self.spc_lsl.setDecimals(4)
        self.spc_lsl.setValue(47.0)
        self.spc_usl = QDoubleSpinBox()
        self.spc_usl.setRange(-1e9, 1e9)
        self.spc_usl.setDecimals(4)
        self.spc_usl.setValue(53.0)
        self.spc_subgroup = QSpinBox()
        self.spc_subgroup.setRange(1, 10)
        self.spc_subgroup.setValue(1)
        self.spc_values = QLineEdit("50.1, 49.9, 50.0, 50.2, 49.8, 50.0, 50.1, 49.9")
        form.addRow(tr("指标名"), self.spc_metric)
        form.addRow("LSL", self.spc_lsl)
        form.addRow("USL", self.spc_usl)
        form.addRow(tr("子组大小"), self.spc_subgroup)
        form.addRow(tr("时序测量值"), self.spc_values)
        lay.addLayout(form)

        btn = QPushButton(tr("计算 SPC 控制限与 Nelson 规则"))
        btn.clicked.connect(lambda: self.run_spc())
        lay.addWidget(btn)
        self.spc_output = QTextEdit()
        self.spc_output.setReadOnly(True)
        lay.addWidget(self.spc_output, 1)
        return w

    def run_spc(
        self,
        values: Sequence[float] | None = None,
        *,
        lsl: float | None = None,
        usl: float | None = None,
        target: float | None = None,
        subgroup_size: int | None = None,
        metric: str | None = None,
    ) -> SpcReport:
        vals = list(values) if values is not None else _parse_floats(self.spc_values.text())
        spec = SpcSpec(
            metric=metric if metric is not None else (self.spc_metric.text().strip() or "metric"),
            lsl=float(lsl) if lsl is not None else float(self.spc_lsl.value()),
            usl=float(usl) if usl is not None else float(self.spc_usl.value()),
            target=target,
            subgroup_size=int(subgroup_size) if subgroup_size is not None else int(self.spc_subgroup.value()),
        )
        rep = analyze_spc(vals, spec)
        self.last_spc = rep
        self.last_spc_svg = render_spc_svg(rep)
        lines = [
            f"SPC {rep.chart_type} ({spec.metric}, n={rep.n_points})",
            f"CL = {rep.cl:.5g}, UCL = {rep.ucl:.5g}, LCL = {rep.lcl:.5g}",
            f"Cp = {rep.cp}, Cpk = {rep.cpk}, Pp = {rep.pp}, Ppk = {rep.ppk}",
            f"Yield = {rep.yield_rate * 100:.2f}%, In-Control = {rep.in_control}",
            f"Nelson violations ({len(rep.violations)}):",
        ]
        for v in rep.violations:
            lines.append(f"  - Rule {v.rule} @ #{v.index + 1}: {v.description}")
        self.spc_output.setPlainText("\n".join(lines))
        return rep


__all__ = ["QcAuditDialog"]
