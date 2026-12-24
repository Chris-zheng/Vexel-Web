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
