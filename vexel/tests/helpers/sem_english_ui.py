"""Open the SEM window in English, use every tab and 标注与训练, and print every visible text that still
contains Chinese (one per line). Run in its own process: the language is chosen at import."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["VEXEL_LANG"] = "en"
os.environ["VEXEL_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from english_texts import texts  # noqa: E402

from vexel.i18n import CJK, missing  # noqa: E402


def main(folder: str) -> int:
    from vexel.packs.sem import calibrate as C
    from vexel.synthetic import sem as S
    from vexel.ui.sem_window import SemWindow

    d = Path(folder)
    os.environ["VEXEL_HOME"] = str(d / "home")
    p = d / "thermo.tif"
    S.write_sem(p, "thermo", pixel_size=2.5e-9, rows=400, cols=500)
    app = QApplication.instance() or QApplication([])
    seen: list[str] = []
    w = SemWindow()
    w.show()
    w.open_path(p, wait=True)
    seen += texts(w)
    w.add_measurement("line", [[50, 50], [300, 80]])
    w.add_measurement("profile", [[20, 200], [480, 200]])
    w.add_measurement("wand", [[100, 100]])
    w.add_step("line_level")
    w.add_step("contrast")
    w.advanced_act.setChecked(False)  # the short form under each one-click button (ui/shared/prep_panel.py)
    for name in w.quick_prep.buttons:
        if not w.quick_prep.buttons[name].isChecked():
            w.quick_prep.buttons[name].click()
        w.quick_prep.select(name)
        w.wait_processing()
        seen += texts(w) + [w.quick_prep.detail_title.text()]
    w.set_saturation(enabled=True)
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        app.processEvents()
        seen += texts(w)
    w.set_seg_page("train")  # 标注与训练
    app.processEvents()
    seen += texts(w)
    w.add_training_roi([20, 20, 200, 160])
    app.processEvents()
    seen += texts(w)
    w.set_seg_page("segment")
    w.auto_plan(accept=True, wait=True)
    seen += texts(w)
    for name in ("lines", "holes", "particles", "layers", "profile", "tip"):
        w.recipe.setCurrentIndex(w.recipe.findData(name))
        w.run_analysis()
        app.processEvents()
        seen += texts(w)
        if name == "particles":  # 候选 (S1)
            w.compare_methods(wait=True)
            seen += texts(w) + [b.toolTip() for b in w.cons_row.shown()] + [w.consensus_act.text(), w.consensus_act.toolTip(), w.cons_row.info.info_text()]
        w.show_page("charts")  # 图表 in the image area (UI8)
        seen += texts(w) + [w.page_bar.buttons["charts"].toolTip()]
        w.show_page("image")
    # tilt 3D
    z = S.height_map("steps", 300, 360, seed=1)
    tex = S.surface_texture(*z.shape, seed=2)
    views = []
    for i, t in enumerate((-5, 5)):
        q = d / f"v{i}.tif"
        tifffile.imwrite(q, (np.clip(S.tilt_view(z, tex, t, seed=i), 0, 1) * 65535).astype(np.uint16))
        C.save(C.manual(q, pixel_size=2e-9).confirm())
        views.append(q)
    w2 = SemWindow()
    w2.show()
    w2.open_path(views[0], wait=True)
    w2.add_tilt_views([views[1]], tilts=[5.0])
    w2.run_tilt3d(wait=True)
    w2.add_step_height([5, 20, 50, 280], [280, 20, 355, 280])
    w2.add_height_profile([10, 150], [350, 150])
    w2.tilt_table.cellWidget(1, 1).setValue(6.0)
    app.processEvents()
    seen += texts(w2) + [w2.statusBar().currentMessage(), w.statusBar().currentMessage()]
    # ✦ 用文字描述: the suggestions (a sure image, then one the probe cannot place: its question)
    for img in (S.hole_array(seed=1)[0], S.line_space(seed=1)):
        q = d / "suggest.tif"
        tifffile.imwrite(q, (np.clip(img, 0, 1) * 65535).astype(np.uint16))
        C.save(C.manual(q, pixel_size=2e-9).confirm())
        w3 = SemWindow()
        w3.show()
        w3.open_path(q, wait=True)
        w3.ai_tile.click()
        app.processEvents()
        seen += texts(w3) + [b.toolTip() for b in w3.suggest_card.buttons.values()] + [w3.ai_tile.toolTip()]
        next(iter(w3.suggest_card.buttons.values())).click()
        seen += texts(w3)
        w3.generate_workflow("measure the line width" if "holes" in w3.suggest_card.buttons else "film thickness", wait=True)
        seen += texts(w3)
        w3.close()
    switch = {w.lang_act.text(), w.lang_act.toolTip()}  # the way back to Chinese is meant to read in Chinese
    bad = sorted({t for t in seen if t and CJK.search(t) and t not in switch})
    for t in bad:
        print(repr(t))
    for t in sorted(missing()):
        print("MISSING", repr(t))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
