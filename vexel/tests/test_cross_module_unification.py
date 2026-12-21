"""Cross-module modularization & unification gates across SEM, Fluorescence, and Droplet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.metrology_regression


def test_unified_core_config_shared_across_all_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vexel.core import config as core_cfg
    from vexel.packs.fluo import models as fluo_models
    from vexel.ui import layer_panel
    from vexel.ui.fluo.common import _config as fluo_cfg
    from vexel.ui.sem.common import _config as sem_cfg
    from vexel.ui.sem.common import _set_config as sem_set_cfg

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    sem_set_cfg("shared_check_key", "unified_ok")
    assert core_cfg.get_config("shared_check_key") == "unified_ok"
    assert sem_cfg()["shared_check_key"] == "unified_ok"
    assert fluo_cfg()["shared_check_key"] == "unified_ok"
    assert layer_panel._config()["shared_check_key"] == "unified_ok"
    assert fluo_models._config()["shared_check_key"] == "unified_ok"


def test_unified_morphometry_consistency_across_sem_fluo_and_ops() -> None:
    from vexel.core.morphometry import border_label_ids, circularity, equivalent_diameter, equivalent_diameter_3d, sphericity
    from vexel.packs.sem.measure import _circularity as sem_circ

    # Exact disk A=100, P=2*sqrt(100*pi) -> circularity == 1.0 everywhere
    area = 100.0
    perim = 2.0 * np.sqrt(area * np.pi)
    assert circularity(area, perim) == pytest.approx(1.0, abs=1e-9)
    assert sem_circ(area, perim) == pytest.approx(1.0, abs=1e-9)
    assert equivalent_diameter(area) == pytest.approx(2.0 * np.sqrt(100.0 / np.pi), abs=1e-9)
    assert circularity(0.0, 0.0) == 0.0
    assert circularity(np.array([100.0, 0.0]), np.array([perim, 0.0])).tolist() == pytest.approx([1.0, 0.0], abs=1e-9)

    # 3D sphere V = 4/3 pi R^3, S = 4 pi R^2 -> sphericity == 1.0, eq_diam_3d == 2R
    r = 5.0
    vol = 4.0 / 3.0 * np.pi * r**3
    surf = 4.0 * np.pi * r**2
    assert sphericity(vol, surf) == pytest.approx(1.0, abs=1e-9)
    assert equivalent_diameter_3d(vol) == pytest.approx(2.0 * r, abs=1e-9)

    lab = np.zeros((16, 16), dtype=np.int32)
    lab[0:4, 4:8] = 1  # touches top border
    lab[6:10, 6:10] = 2  # interior
    assert border_label_ids(lab) == {1}


def test_fluo_window_modularized_and_all_three_windows_share_audit_qc_and_interop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy.QtWidgets import QApplication

    from vexel.core.pyramid import build_pyramid
    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo.io import from_array
    from vexel.synthetic import sem as S
    from vexel.ui.fluo_window import FluoWindow
    from vexel.ui.main_window import MainWindow
    from vexel.ui.sem_window import SemWindow
    from vexel.ui.shared.interop_actions import export_labels_interop, import_labels_interop

    # 1. Modularization size gates for both SEM and Fluo coordinator shells
    ui_dir = Path(__file__).resolve().parents[1] / "src" / "vexel" / "ui"
    assert len((ui_dir / "sem_window.py").read_text(encoding="utf-8").splitlines()) < 1000
    assert len((ui_dir / "fluo_window.py").read_text(encoding="utf-8").splitlines()) < 650

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    _app = QApplication.instance() or QApplication([])

    # 2. SEM window: menus wired (sync_compare_act, qc_audit_act, interop_actions) + OME-Zarr auto-pyramid
    sw = SemWindow()
    sw._sync = True
    assert hasattr(sw, "qc_audit_act") and hasattr(sw, "sync_compare_act")
    assert set(sw.interop_actions.keys()) == {"imagej", "geojson", "ome_zarr"}

    zarr_dir = build_pyramid(np.zeros((256, 256), dtype=np.uint8), tmp_path / "big.ome.zarr", axes="YX", levels=3)
    assert sw.open_path(zarr_dir) is True
    assert sw.session_state().pyramid_active is True

    sem_tif = tmp_path / "p.tif"
    S.write_sem(sem_tif, "thermo", pixel_size=4e-9, rows=160, cols=180, bar_height=24, seed=4)
    assert sw.open_path(sem_tif, wait=True) is True
    sdlg = sw.open_qc_audit()
    assert sdlg.last_audit is not None and sdlg.last_audit.ok
    sdlg.close()
    sw.close()

    # 3. Fluorescence window: menus wired + HTML report with shared Audit badge + unified remeasuring edit_mask
    rng = np.random.default_rng(19)
    arr = rng.integers(5, 20, size=(2, 128, 128), dtype=np.uint16)
    yy, xx = np.ogrid[:128, :128]
    for cy, cx in ((36, 36), (36, 90), (92, 64)):
        arr[0][(yy - cy) ** 2 + (xx - cx) ** 2 <= 10**2] = 600
        arr[1][(yy - cy) ** 2 + (xx - cx) ** 2 <= 14**2] = 450
    img = from_array(arr, ["DAPI", "GFP"], pixel_size=0.325)

    fw = FluoWindow()
    assert hasattr(fw, "qc_audit_act") and hasattr(fw, "export_html_act")
    assert set(fw.interop_actions.keys()) == {"imagej", "geojson", "ome_zarr"}
    fw.set_image(img, str(tmp_path / "cells.ome.tif"))
    res = an.run(img, an.Settings(nuclear=0, cytoplasm=1, method="classical"))
    fw._done(res)
    before_cells = int(fw.result.summary["cells"])
    assert before_cells >= 2

    # Unified edit_mask_delete with remeasure=True removes both cell & nucleus and updates table
    fw.edit_mask_delete(1, remeasure=True)
    assert int(fw.result.summary["cells"]) == before_cells - 1
    assert not np.any(fw.result.segmentation.cells == 1)
    assert not np.any(fw.result.segmentation.nuclei == 1)

    # Export self-contained Fluorescence HTML report with shared Audit Trail verification badge
    html_out = fw.export_html_report(tmp_path / "fluo_report.html")
    html_text = html_out.read_text(encoding="utf-8")
    assert "审计链完整" in html_text
    assert "GFP" in html_text

    # Shared interop export/import round-trip from Fluo labels
    lab = fw.result.segmentation.cells
    gj = export_labels_interop(lab, tmp_path / "fluo.geojson", classification_name="Cell")
    lab_back = import_labels_interop(gj, lab.shape)
    assert len(np.unique(lab_back)) == len(np.unique(lab))

    fdlg = fw.open_qc_audit()
    assert fdlg.last_audit is not None and fdlg.last_audit.ok
    fdlg.close()
    fw.close()

    # 4. Droplet MainWindow: shares AuditQcMixin + qc_audit_act menu item
    mw = MainWindow()
    assert hasattr(mw, "qc_audit_act")
    mw.path = tmp_path / "droplets.tif"
    mw._audit("open_recording", after={"file": "droplets.tif"})
    av = mw.verify_audit()
    assert av is not None and av.ok and av.n_entries == 1
    mdlg = mw.open_qc_audit()
    assert mdlg.last_audit is not None and mdlg.last_audit.ok
    mdlg.close()
    mw.close()
