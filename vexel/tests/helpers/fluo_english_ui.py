"""Open the fluorescence window in English, run every workflow, open 标注与训练, and print every visible text that
still contains Chinese (one per line), then every text that had no translation. Run in its own
process: the language is chosen at import."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["VEXEL_LANG"] = "en"
os.environ["VEXEL_OFFLINE"] = "1"

import tifffile  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from english_texts import texts  # noqa: E402

from vexel.i18n import CJK, missing  # noqa: E402


def main(folder: str) -> int:
    from vexel.synthetic.fluo import NAMES, cells_image
    from vexel.ui.fluo_window import CellSamDialog, FluoWindow

    app = QApplication.instance() or QApplication([])
    img, _ = cells_image(256, 14, seed=2)
    path = Path(folder) / "cells.ome.tif"
    tifffile.imwrite(path, img, ome=True, metadata={"axes": "CYX", "Channel": {"Name": NAMES}, "PhysicalSizeX": 0.325, "PhysicalSizeXUnit": "µm"})
    w = FluoWindow()
    w.advanced_act.setChecked(True)
    w.show()
    seen = texts(w) + [w.statusBar().currentMessage()]
    w.open_path(path)
    seen += texts(w) + [w.statusBar().currentMessage()] + [w.page_bar.buttons["charts"].toolTip()]
    w.open_step("prep")  # ② 预处理: every step's button, its short form and the preview line
    flat = Path(folder) / "flat.tif"
    tifffile.imwrite(flat, img[:1].astype("float32") * 0 + 1)
    w.choose_flat(str(flat))
    for name, btn in w.prep_strip.buttons.items():
        if not btn.isChecked():
            btn.click()  # on, and its settings
        w.prep_strip.select(name)
        w.wait_prep_preview()
        seen += texts(w) + [w.preview_note.text(), w.prep_strip.detail_title.text()]
    w.toggle_compare_split(True)
    seen += texts(w) + [w.statusBar().currentMessage()]
    w._prep_on.clear()
    w._prep_sync()
    seen += [w.steps.button("prep").toolTip()] + texts(w)
    w.toggle_compare_split(False)
    w._ask = lambda title, text: seen.extend([title, text]) or True  # type: ignore[method-assign]
    w.workflow_tiles.describe.click()  # suggestions from the channels, before any sentence
    seen += texts(w) + [w.describe_box.status.text()] + [b.toolTip() for b in w.suggest_card.buttons.values()]
    next(iter(w.suggest_card.buttons.values())).click()
    seen += texts(w) + [w.describe_box.status.text()]
    w.workflow_tiles.describe.click()
    for key in ("nuclei", "cells", "positivity", "translocation", "spots", "coloc"):
        w.choose_workflow(key)
        w.random_spin.setValue(0)
        w.run(wait=True)
        app.processEvents()
        seen += texts(w) + [w.statusBar().currentMessage(), w.workflow_info.info_text(), w.task_bar.current_text()]
        w.show_page("charts")  # 图表 in the image area (UI8)
        seen += texts(w) + [w.page_bar.buttons["charts"].toolTip()]
        w.show_page("image")
    w.choose_workflow("cells")
    w.compare_methods(wait=True)  # 比较方法 (S1)
    seen += texts(w) + [b.toolTip() for b in w.compare_row.shown()] + [w.compare_btn.toolTip(), w.compare_row.info.info_text(), w.statusBar().currentMessage()]
    w.compare_row.picked.emit(0)
    seen += [w.statusBar().currentMessage()]
    w.run(wait=True)
    w.edit_link.click()  # 标注与训练
    app.processEvents()
    seen += texts(w)
    for tool in ("delete", "merge", "split", "add"):
        w.set_edit_tool(tool)
        seen += [w.edit_hint.text(), w.edit_status.text()]
    w.page_switch.buttons["analyze"].click()
    seen += texts(w)
    from vexel.packs.fluo.io import from_array
    from vexel.ui.preferences import PreferencesDialog, load_prefs

    from vexel.synthetic.fluo import dividing_series

    series, _ = dividing_series(frames=5, n_cells=4, divide={0: 2})  # 所有时间点: tracks, counts, lineages
    ts_path = Path(folder) / "series.ome.tif"
    tifffile.imwrite(ts_path, series, ome=True, metadata={"axes": "TCYX", "Channel": {"Name": ["DAPI", "Actin"]}})
    w.open_path(ts_path, offer=False)
    w.choose_workflow("cells")
    w.open_step("analyze")
    seen += texts(w)
    w.track_box.setChecked(True)
    w.run(wait=True)
    seen += texts(w) + [w.statusBar().currentMessage(), w.task_bar.toolTip()]
    w.t_slider.setValue(3)
    seen += texts(w) + [w.statusBar().currentMessage()]
    seen += [w.lineage_tree.headerItem().text(c) for c in range(3)] + [w.track_note.text(), w.counts_table.toolTip()]
    w.show_page("charts")  # intensity over time
    seen += texts(w) + [w.track_plot.ylabel, w.track_plot.xlabel, w.chart_page.info.text(), w.chart_page.heading.text()]
    w.select_track(None)
    seen += [w.track_pick_note.text()]
    for key, b in w.link_buttons.items():  # 修改连接: each tool's hint, a refusal, a change
        b.click()
        seen += [w.link_hint.text(), b.toolTip()]
    tl = w.timelapse
    kid = int(tl.tracks().query("parent_id >= 0")["track_id"].iloc[0])
    w._correct_links("join", first=kid, second=kid)
    seen += [w.link_hint.text()]
    w._correct_links("break", track=kid, frame=int(tl.tracks().set_index("track_id").loc[kid, "first_frame"]))
    seen += [w.link_hint.text(), w.statusBar().currentMessage()]
    w.set_link_tool(None)
    seen += [w.link_hint.text()]
    w.show_page("image")
    w.set_image(from_array(img[:2], ["C1", "C2"], pixel_size=0.325))  # generic names: one question
    w.workflow_tiles.describe.click()
    seen += texts(w) + [w.describe_box.status.text()]
    w.describe_workflow("共定位")  # the sentence asks for what the channels cannot do
    seen += texts(w) + [w.describe_box.status.text()]
    seen += texts(PreferencesDialog(load_prefs()))
    d = CellSamDialog(w)
    seen += texts(d) + [d.windowTitle()]
    bad = sorted({t for t in seen if t and CJK.search(t) and t != "中文"})  # 帮助 → 中文: the language's own name
    for t in bad:
        print(repr(t))
    for t in sorted(missing()):
        print("MISSING", repr(t))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
