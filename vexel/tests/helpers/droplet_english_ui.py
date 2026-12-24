"""Open the droplet window in English, preview and run a sample recording with each analysis, plan one in
words, open the charts, the review page and the windows opened from here (在线监控, 批量分析, 标注与训练, 模块, 规划模型设置), and
print every visible text that still contains Chinese (one per line), then every text that had no
translation. Run in its own process: the language is chosen at import."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["VEXEL_LANG"] = "en"
os.environ["VEXEL_OFFLINE"] = "1"

from qtpy.QtCore import QEventLoop, QTimer  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from english_texts import texts  # noqa: E402

from vexel.i18n import CJK, missing  # noqa: E402


def _wait(app, w) -> None:
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: None if w.is_running() else loop.quit())
    timer.start(50)
    loop.exec()
    app.processEvents()


def main(folder: str) -> int:
    from vexel.packs.droplet.record import sample
    from vexel.ui.droplet.window import DropletWindow

    app = QApplication.instance() or QApplication([])
    path = sample(Path(folder))
    w = DropletWindow()
    w.show()
    seen = texts(w) + [w.statusBar().currentMessage()]
    w._ask_load_earlier = lambda text: seen.append(text) or False  # type: ignore[method-assign]
    w.open_path(path)
    w.adv_toggle.setChecked(True)
    seen += texts(w)
    for key in ("size", "cells"):
        w.choose_workflow(key)
        w.open_step("analysis")
        seen += texts(w)
        w.start(preview=True)
        _wait(app, w)
        seen += texts(w) + [w.status.text()]
        w.show_page("image")
        seen += texts(w)
    w.goal_edit.setText("count the cells in each droplet")  # 用文字描述: the offline planner and its dialog
    w.confirm_plan = lambda dialog: seen.extend(texts(dialog)) or True  # type: ignore[method-assign]
    w.auto_plan()
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: None if w.planning() else loop.quit())
    timer.start(50)
    loop.exec()
    app.processEvents()
    seen += texts(w) + [w.status.text()]
    # ✦ 用文字描述 without a sentence: the suggestions, a click, a sentence the data cannot do, a question
    import copy

    from vexel.packs.droplet import suggest as sg

    w.workflow_tiles.describe.click()
    w.suggest_workflows(wait=True)
    seen += texts(w) + [b.toolTip() for b in w.suggest_card.buttons.values()] + [w.describe_box.status.text()]
    next(iter(w.suggest_card.buttons.values())).click()
    seen += texts(w) + [w.status.text()]
    w.suggest_workflows("判读阴阳性", wait=True)
    seen += texts(w)
    fp = copy.deepcopy(w._fingerprint())
    fp.channels[0].spots_per_object, fp.channels[0].objects_per_frame = 0.12, 0.0  # borderline spots, no droplets
    w.suggest_card.show_suggestions(sg.suggest(fp))
    seen += texts(w)
    w.workflow_tiles.describe.click()
    w.go_step(1)  # on ④ 结果: nothing pending
    w.open_step("analysis")
    w.go_step(1)  # 运行 › : every frame
    _wait(app, w)
    seen += texts(w) + [w.status.text(), w.statusBar().currentMessage()]
    w.open_step("report")
    seen += texts(w)
    w.open_review()
    app.processEvents()
    seen += texts(w)
    w.open_live()
    seen += texts(w.live_window)
    w.open_batch()
    seen += texts(w.batch_window)
    w.seg_combo.setCurrentIndex(w.seg_combo.findData("brush"))  # 标注与训练 (brush training)
    app.processEvents()
    seen += texts(w) + [w.brush_status.text(), w.brush_frames_label.text()]
    w.paint_brush("object", [(40.0, 40.0), (44.0, 44.0)])
    seen += [w.brush_status.text(), w.brush_frames_label.text()]
    from vexel.ui.launcher import add_module_menu
    from vexel.ui.model_settings import ModelSettingsDialog

    add_module_menu(w)  # 模块
    seen += texts(w)
    d = ModelSettingsDialog(w)  # 规划模型设置, every model source
    for i in range(d.provider.count()):
        d.provider.setCurrentIndex(i)
        seen += texts(d)
    w.close()
    bad = sorted({t for t in seen if t and CJK.search(t) and t != "中文"})  # 帮助 → 中文: the language's own name
    for t in bad:
        print(repr(t))
    for t in sorted(missing()):
        print("MISSING", repr(t))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
