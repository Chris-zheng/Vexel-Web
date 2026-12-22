"""Open the fluorescence window in English, run every workflow, and print every visible text that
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
from qtpy.QtWidgets import QAbstractButton, QApplication, QComboBox, QGroupBox, QLabel, QLineEdit, QTableWidget, QWidget  # noqa: E402

from vexel.i18n import CJK, missing  # noqa: E402


def texts(root: QWidget) -> list[str]:
    out = [root.windowTitle()]
    for w in root.findChildren(QWidget):
        out.append(w.toolTip())
        if isinstance(w, QLabel):
            out.append(w.text())
        elif isinstance(w, QAbstractButton):
            out.append(w.text())
        elif isinstance(w, QGroupBox):
            out.append(w.title())
        elif isinstance(w, QComboBox):
            out += [w.itemText(i) for i in range(w.count())]
        elif isinstance(w, QLineEdit):
            out += [w.placeholderText(), w.text()]
        elif isinstance(w, QTableWidget):
            out += [w.horizontalHeaderItem(c).text() for c in range(w.columnCount()) if w.horizontalHeaderItem(c)]
            out += [w.item(r, c).text() for r in range(w.rowCount()) for c in range(w.columnCount()) if w.item(r, c)]
    for m in root.menuBar().actions() if hasattr(root, "menuBar") else []:
        out.append(m.text())
        if m.menu():
            out += [a.text() for a in m.menu().actions()] + [a.toolTip() for a in m.menu().actions()]
    return out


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
    seen += texts(w) + [w.statusBar().currentMessage()]
    w._ask = lambda title, text: seen.extend([title, text]) or True  # type: ignore[method-assign]
    for key in ("nuclei", "cells", "positivity", "translocation", "spots", "coloc"):
        w.choose_workflow(key)
        w.random_spin.setValue(0)
        w.run(wait=True)
        app.processEvents()
        seen += texts(w) + [w.statusBar().currentMessage(), w.workflow_info.info_text(), w.task_bar.current_text()]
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
