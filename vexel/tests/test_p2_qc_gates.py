"""P2 M2.2 acceptance gates (G2.2): GUM/Audit reports, Batch SPC HTML, QcAuditDialog, and Hot-Folder Watch."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.metrology_regression
_APP: dict = {}  # one QApplication for the whole run: one freed between tests aborts Qt on Linux


def test_g22_sem_html_and_xlsx_include_uncertainty_and_audit_tamper_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vexel.engine.audit import AuditTrail
    from vexel.packs.sem import analysis, calibrate, measure_io, report
    from vexel.synthetic import sem as S

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    img_path = tmp_path / "cd_lines.tif"
    S.write_sem(img_path, "thermo", pixel_size=2e-9, rows=200, cols=240, bar_height=24, seed=11)
    cal = calibrate.for_file(img_path)
    cal.confirm("metrology_engineer")
    img = calibrate.load_image(img_path)
    ms = measure_io.new_set(img_path, cal)
    ms.add_analysis("particles")

    # Write a valid audit trail for this image
    ap = measure_io.audit_path(cal.sha256)
    trail = AuditTrail(ap)
    trail.append("open_image", img_path.name)
    trail.append("confirm_calibration", img_path.name, reason="verified against reference")

    html_ok = report.build_report(ms, img)
    assert "(k=2)" in html_ok
    assert "审计链完整" in html_ok

    xlsx_ok = measure_io.export_xlsx(ms, img, tmp_path / "ok.xlsx")
    audit_df = pd.read_excel(xlsx_ok, sheet_name="审计")
    assert len(audit_df) == 2
    assert bool(audit_df["verified"].iloc[0]) is True

    # Tamper 1 byte in audit log -> HTML report must flag tamper and Excel marks verified=False
    lines = ap.read_text(encoding="utf-8").splitlines()
    tampered = lines[1].replace("verified against reference", "verified against referencX")
    ap.write_text("\n".join([lines[0], tampered]) + "\n", encoding="utf-8")

    html_bad = report.build_report(ms, img)
    assert "审计链校验失败" in html_bad
    xlsx_bad = measure_io.export_xlsx(ms, img, tmp_path / "bad.xlsx")
    audit_df_bad = pd.read_excel(xlsx_bad, sheet_name="审计")
    assert bool(audit_df_bad["verified"].iloc[0]) is False


def test_g22_batch_html_report_embeds_spc_svg_and_nelson_alerts(tmp_path: Path) -> None:
    from vexel.batch.design import Design
    from vexel.batch.report import build_report
    from vexel.batch.stats import Analysis

    out = tmp_path / "batch_out"
    out.mkdir()
    # 12 sequential measurements with a clear Rule-1 / OOS outlier at #11
    vals = [50.0, 50.1, 49.9, 50.0, 50.2, 49.8, 50.1, 49.9, 50.0, 50.1, 58.5, 50.0]
    df = pd.DataFrame({"id": [f"f{i}" for i in range(len(vals))], "droplets.diameter_mean": vals})
    df.to_csv(out / "results.csv", index=False)

    design = Design(rows=[], path=tmp_path / "design.csv")
    analysis = Analysis(units=pd.DataFrame(), groups=pd.DataFrame(), comparisons=pd.DataFrame(), metrics=[], notes=[], unit_column="file")
    record = {
        "recipe": {"name": "droplet_basic", "sha256": "abc123"},
        "design": {"sha256": "def456"},
        "files": [],
        "environment": {"vexel": "0.8.0b3", "python": "3.12", "platform": "test"},
    }
    html = build_report(
        out,
        design,
        analysis,
        record,
        ["方法中文"],
        ["Methods EN"],
        spc_specs={"droplets.diameter_mean": {"lsl": 47.0, "usl": 53.0, "target": 50.0, "unit": "um"}},
    )
    assert "统计过程控制（SPC）" in html
    assert "<svg" in html
    assert "Nelson 失控告警" in html
    assert "失控" in html


def test_g22_qc_audit_dialog_offscreen_audit_msa_and_spc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qtpy.QtWidgets import QApplication

    from vexel.synthetic import sem as S
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    _app = QApplication.instance() or _APP.setdefault("app", QApplication([]))

    img_path = tmp_path / "sample.tif"
    S.write_sem(img_path, "thermo", pixel_size=4e-9, rows=160, cols=180, bar_height=24, seed=3)
    win = SemWindow()
    win._sync = True
    win.open_path(img_path, wait=True)

    dlg = win.open_qc_audit()
    assert dlg.last_audit is not None and dlg.last_audit.ok and dlg.audit_table.rowCount() >= 1

    msa = dlg.run_type1_msa([50.01, 49.99, 50.00, 50.02, 49.98, 50.01, 50.00, 49.99], reference=50.0, tolerance=6.0)
    assert msa.status == "acceptable" and msa.cg >= 1.33

    # Balanced (operators=2, parts=5, replicates=2) crossed Gage R&R
    rng = np.random.default_rng(42)
    parts = np.linspace(10.0, 50.0, 5)
    grid = parts[None, :, None] + rng.normal(0.0, 0.05, size=(2, 5, 2))
    grr = dlg.run_gage_rr(grid, tolerance=40.0)
    assert grr.status == "acceptable" and grr.pct_grr_study < 10.0

    spc = dlg.run_spc([50.0, 50.1, 49.9, 50.0, 50.2, 49.8, 50.1, 50.0], lsl=47.0, usl=53.0)
    assert spc.in_control is True
    assert "<svg" in dlg.last_spc_svg

    dlg.close()
    win.close()


def test_g22_hot_folder_watch_50_images_idempotent_corrupt_guard_and_ooc_alert(tmp_path: Path) -> None:
    import tifffile

    from vexel.batch.spc import SpcSpec
    from vexel.cli import main as cli_main
    from vexel.engine.watch_service import HotFolderWatcher, WatchConfig

    drop = tmp_path / "drop"
    out = tmp_path / "out"
    drop.mkdir()

    # Drop a half-written corrupted TIFF first -> watcher must skip it safely without crashing
    (drop / "000_partial.tif").write_bytes(b"II*\x00broken_incomplete_header")

    # Drop 49 normal images (mean ~100) + 1 out-of-spec spike image (mean ~220)
    for i in range(49):
        arr = np.full((32, 32), 100 + (i % 3 - 1), dtype=np.uint8)
        tifffile.imwrite(drop / f"img_{i:03d}.tif", arr)
    tifffile.imwrite(drop / "img_049_spike.tif", np.full((32, 32), 220, dtype=np.uint8))

    webhooks: list[dict] = []
    cfg = WatchConfig(
        folder=drop,
        out_dir=out,
        mode="sem",
        metric="mean_intensity",
        spc_spec=SpcSpec("mean_intensity", lsl=90.0, usl=110.0),
        stability_polls=2,
        webhook_cb=lambda payload: webhooks.append(payload),
    )
    watcher = HotFolderWatcher(cfg)

    t0 = time.perf_counter()
    # Poll 1 records baseline size+mtime; Poll 2 confirms stability and consumes all 50 valid images
    ev1 = watcher.poll_once()
    assert ev1 == []
    ev2 = watcher.poll_once()
    elapsed = time.perf_counter() - t0

    assert len(ev2) == 50
    # 5 s on a real machine; shared CI runners (Windows especially, with slow file access) took up
    # to 22 s for the same work, so CI only checks it stays within 30 s
    assert elapsed < (30.0 if os.environ.get("CI") else 5.0)
    assert len(webhooks) >= 1
    assert webhooks[-1]["file"] == "img_049_spike.tif"
    assert watcher.alerts_path.is_file()
    alerts = [json.loads(ln) for ln in watcher.alerts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(a["file"] == "img_049_spike.tif" for a in alerts)

    # Restart watcher on same ledger: must be 100% idempotent (0 duplicate runs)
    watcher2 = HotFolderWatcher(cfg)
    assert watcher2.poll_once() == []
    assert watcher2.poll_once() == []
    assert len(watcher2.processed_keys()) == 50

    # CLI smoke test (`vexel hotfolder --once`)
    drop_cli = tmp_path / "drop_cli"
    drop_cli.mkdir()
    tifffile.imwrite(drop_cli / "a.tif", np.full((16, 16), 80, dtype=np.uint8))
    rc = cli_main(["hotfolder", str(drop_cli), "--out", str(tmp_path / "out_cli"), "--mode", "sem", "--once", "--json"])
    assert rc == 0
