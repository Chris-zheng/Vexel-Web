"""Steps that wait for another cannot be clicked before it is done (12-21: 下一步 could be clicked
while a model was training): 标注与训练 holds 下一步 until training is done, a running training or
segmentation locks the other steps, the segmentation page waits for a method, and the
fluorescence window opens ③ 结果 only after a run."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import QCoreApplication
    from qtpy.QtWidgets import QApplication

    from vexel.ui.theme import apply

    QCoreApplication.setOrganizationName("VexelTests")
    application = QApplication.instance() or QApplication([])
    apply(application, dark=False)
    return application


def _sem(tmp_path):
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    rng = np.random.default_rng(0)
    img = np.full((300, 400), 60, np.float32)
    yy, xx = np.mgrid[:300, :400]
    for x, y in [(60, 60), (160, 90), (300, 200)]:
        img[(xx - x) ** 2 + (yy - y) ** 2 <= 144] = 200
    p = tmp_path / "discs.tif"
    tifffile.imwrite(p, (img + rng.normal(0, 4, img.shape)).clip(0, 255).astype(np.uint8))
    w = SemWindow()
    w.show()
    assert w.open_path(p, wait=True)
    w._sync = True
    w.tabs.setCurrentIndex(TAB_AUTO)
    return w


def test_segmentation_waits_for_a_method_and_training_for_its_end(app, tmp_path):
    from vexel.ui.workflow import TAB_AUTO

    w = _sem(tmp_path)
    assert not w.next_btn.isEnabled() and w.skip_btn.isEnabled()  # no method chosen: only 跳过此步
    assert "分割方法" in w.next_btn.toolTip()
    w.recipe_tile["particles"].click()
    assert not w.next_btn.isEnabled() and "运行" in w.next_btn.toolTip() and w.next_btn.text() == "下一步 ›"
    w.run_analysis()
    assert w.next_btn.isEnabled() and w.run_row.state == "ok"
    w.improve_btn.click()  # 标注与训练
    assert not w.next_btn.isEnabled() and not w.skip_btn.isEnabled()
    assert "训练" in w.next_btn.toolTip()
    w.go_step(+1)
    w.skip_step()
    assert w.tabs.currentIndex() == TAB_AUTO and w.seg_page_name == "train"
    w.set_seg_page("segment")
    assert w.next_btn.isEnabled() and w.skip_btn.isEnabled()
    w.close()


def test_a_running_training_locks_the_other_steps(app, tmp_path):
    from vexel.ui.workflow import TAB_AUTO, WorkflowStep

    w = _sem(tmp_path)
    w.recipe_tile["particles"].click()
    w.task_bar.begin("train", "正在训练模型")
    assert w.busy() == "训练"
    assert not w.prev_btn.isEnabled() and not w.next_btn.isEnabled() and not w.skip_btn.isEnabled()
    assert w.workflow_bar.buttons[WorkflowStep.SEGMENT].isEnabled()  # the step it runs in
    assert not any(b.isEnabled() for s, b in w.workflow_bar.buttons.items() if s != WorkflowStep.SEGMENT)
    assert not w.seg_page_btn.isEnabled() and not w.train_page_btn.isEnabled()
    w.jump_workflow(WorkflowStep.REPORT)
    w.go_step(-1)
    w._choose()  # 打开: refused before any dialog
    assert w.tabs.currentIndex() == TAB_AUTO and "训练还在进行" in w.statusBar().currentMessage()
    w.task_bar.end("train")
    assert not w.busy() and w.prev_btn.isEnabled() and w.skip_btn.isEnabled()
    assert not w.next_btn.isEnabled() and "运行" in w.next_btn.toolTip()  # nothing run yet: 运行 first
    assert all(b.isEnabled() for b in w.workflow_bar.buttons.values()) and w.train_page_btn.isEnabled()
    w.jump_workflow(WorkflowStep.REPORT)
    assert w.tabs.currentIndex() != TAB_AUTO
    w.close()


def test_fluo_results_open_after_a_run(app, tmp_path):
    from vexel.ui.fluo_window import FluoWindow

    rng = np.random.default_rng(1)
    img = np.zeros((2, 128, 128), np.uint16)
    yy, xx = np.mgrid[:128, :128]
    for x, y in [(30, 30), (90, 40), (60, 95)]:
        img[0][(xx - x) ** 2 + (yy - y) ** 2 <= 100] = 3000
        img[1][(xx - x) ** 2 + (yy - y) ** 2 <= 220] = 1500
    img = (img + rng.normal(200, 20, img.shape)).clip(0, 65535).astype(np.uint16)
    p = tmp_path / "cells.tif"
    tifffile.imwrite(p, img, imagej=True, metadata={"axes": "CYX"})
    w = FluoWindow()
    w.show()
    heads = {k: w.steps.button(k) for k in ("import", "prep", "analysis", "results", "report")}
    assert not heads["analysis"].isEnabled() and not heads["results"].isEnabled()  # no image yet
    assert not w.nav_bar.isVisible()
    w.open_path(p)
    assert heads["analysis"].isEnabled() and not heads["results"].isEnabled()
    assert "运行" in heads["results"].toolTip()
    w.open_step("analysis")
    assert not w.next_btn.isEnabled() and "工作流程" in w.next_btn.toolTip()  # greyed out: what to do first
    w.task_bar.begin("analyze", "分析")
    cur = w.steps.current()
    assert heads[cur].isEnabled()  # the open step stays open
    assert not any(h.isEnabled() for k, h in heads.items() if k != cur)
    assert "分析还在进行" in heads["prep"].toolTip()
    assert not w.prev_btn.isEnabled() and not w.next_btn.isEnabled()
    w.task_bar.end("analyze")
    assert w.choose_workflow("cells") and w.run(wait=True)
    assert heads["results"].isEnabled() and w.steps.current() == "results"
    w.close()
