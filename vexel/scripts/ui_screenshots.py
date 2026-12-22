"""Screenshots of the three module windows in the same states, for checking that they look the same.

    uv run python scripts/ui_screenshots.py OUT [--lang zh|en] [--light]

Each window (SEM, 荧光细胞, 微流控液滴) is shot at 1440×900 off screen, with the built-in sample
data, in five states:

    1_empty     the window just opened (empty state)
    2_open      the sample opened
    3_analyzed  an analysis run (SEM 颗粒, 荧光 细胞, 液滴 尺寸 on every frame), ④ 结果 open
    4_annotate  ③ 分析 → 标注与训练
    5_report    ⑤ 报告

into OUT/<module>_<state>.png, and OUT/compare_<state>.png puts the three side by side (half size)
so differences other than each module's own analyses stand out (plan_ui_unification.md, UI0 and
UI6). The language is chosen before Vexel is imported, so each language runs in its own process.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

STATES = ("1_empty", "2_open", "3_analyzed", "4_annotate", "5_report")
MODULES = ("sem", "fluo", "droplet")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--lang", choices=("zh", "en"), default="zh")
    ap.add_argument("--light", action="store_true", help="light appearance (default: dark)")
    ap.add_argument("--size", default="1440x900")
    args = ap.parse_args()
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["VEXEL_LANG"] = args.lang
    os.environ["VEXEL_OFFLINE"] = "1"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("VEXEL_HOME", str(out / "home"))  # recent files, settings: not the person's own
    width, height = (int(v) for v in args.size.split("x"))

    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from vexel.ui.shell import window as shell
    from vexel.ui.theme import apply

    apply(app, dark=not args.light)
    shell.ShellMixin._ask_load_earlier = lambda self, text: False  # always "从零开始"

    def settle(n: int = 20) -> None:
        for _ in range(n):
            app.processEvents()
            time.sleep(0.02)

    def shot(w, module: str, state: str) -> None:
        settle()
        w.grab().save(str(out / f"{module}_{state}.png"))

    def new(cls):
        w = cls()
        w.resize(width, height)
        w.show()
        settle()
        return w

    # SEM
    from vexel.ui.sem_window import SemWindow
    from vexel.ui.workflow import TAB_REPORT, TAB_RESULTS

    w = new(SemWindow)
    shot(w, "sem", "1_empty")
    w.open_sample()
    settle(60)
    shot(w, "sem", "2_open")
    w.run_analysis("particles")
    settle(20)
    w.tabs.setCurrentIndex(TAB_RESULTS)
    shot(w, "sem", "3_analyzed")
    w.set_seg_page("train")
    shot(w, "sem", "4_annotate")
    w.set_seg_page("segment")
    w.tabs.setCurrentIndex(TAB_REPORT)
    shot(w, "sem", "5_report")
    w.close()

    # 荧光细胞
    from vexel.ui.fluo_window import FluoWindow

    w = new(FluoWindow)
    shot(w, "fluo", "1_empty")
    w.open_sample()
    shot(w, "fluo", "2_open")
    w.choose_workflow("cells")
    w.run(wait=True)
    w.open_step("results")
    shot(w, "fluo", "3_analyzed")
    w.edit_link.click()
    shot(w, "fluo", "4_annotate")
    w.show_analysis_page("analyze")
    w.open_step("report")
    shot(w, "fluo", "5_report")
    w.close()

    # 微流控液滴
    from vexel.ui.droplet.window import DropletWindow

    w = new(DropletWindow)
    shot(w, "droplet", "1_empty")
    w.open_sample()
    shot(w, "droplet", "2_open")
    w.choose_workflow("size")
    w.open_step("analysis")
    w.start()
    while w.is_running():
        settle(5)
    w.open_step("results")
    shot(w, "droplet", "3_analyzed")
    w.open_brush()
    w.frame_bar.slider.setValue(5)
    v = w.frame_view
    w.paint_brush("background", [(5.0, 5.0), (5.0, v.volume.sizes["X"] - 5.0)], 4)
    shot(w, "droplet", "4_annotate")
    w.show_analysis_page("analyze")
    w.open_step("report")
    shot(w, "droplet", "5_report")
    w.close()

    _compare(out)
    print(out)
    return 0


def _compare(out: Path) -> None:
    """compare_<state>.png: the three modules side by side at half size, names on top."""
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QColor, QFont, QImage, QPainter

    names = {"sem": "SEM", "fluo": "荧光细胞", "droplet": "微流控液滴"}
    for state in STATES:
        images = [QImage(str(out / f"{m}_{state}.png")) for m in MODULES]
        images = [i.scaledToWidth(i.width() // 2, Qt.TransformationMode.SmoothTransformation) for i in images if not i.isNull()]
        if not images:
            continue
        gap, top = 12, 34
        sheet = QImage(sum(i.width() for i in images) + gap * (len(images) + 1), max(i.height() for i in images) + top + gap,
                       QImage.Format.Format_RGB32)
        sheet.fill(QColor("#101215"))
        p = QPainter(sheet)
        font = QFont()
        font.setPixelSize(18)
        p.setFont(font)
        p.setPen(QColor("#e6e6e6"))
        x = gap
        for m, img in zip(MODULES, images):
            p.drawText(x, 24, f"{names[m]} · {state}")
            p.drawImage(x, top, img)
            x += img.width() + gap
        p.end()
        sheet.save(str(out / f"compare_{state}.png"))


if __name__ == "__main__":
    sys.exit(main())
