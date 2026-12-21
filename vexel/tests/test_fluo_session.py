"""M3: the fluorescence window's state (FluoSession) and outline editing (OutlineEditor) work
without a window."""

from __future__ import annotations

import numpy as np

from vexel.packs.fluo.edit import OutlineEditor
from vexel.ui.fluo.session import WINDOW_FIELDS, FluoSession, session_properties


def _labels() -> np.ndarray:
    cells = np.zeros((40, 60), np.int32)
    cells[5:15, 5:15] = 1
    cells[5:15, 20:30] = 2
    cells[20:35, 5:40] = 3
    return cells


def test_outline_editor_delete_merge_cut_draw_undo_redo():
    ed = OutlineEditor(_labels(), None)
    assert not ed.click("delete", 0, 0) and ed.n_changes == 0  # background
    assert ed.click("delete", 10, 10) and 1 not in ed.cells and ed.n_changes == 1
    assert not ed.click("merge", 10, 25) and ed.first == 2 and "已选细胞 2" in ed.message
    assert ed.click("merge", 25, 20) and ed.first == 0 and 3 not in ed.cells and (ed.cells[25, 20] == 2)
    assert not ed.cut(0, 50, 3, 59) and ed.message == "这条线没有经过细胞"
    assert ed.draw([(2, 45), (2, 58), (12, 58), (12, 45)]) and ed.cells[7, 50] > 0 and ed.n_changes == 3
    assert ed.undo() and ed.cells[7, 50] == 0 and ed.n_changes == 2
    assert ed.redo() and ed.cells[7, 50] > 0
    assert ed.undo() and ed.undo() and ed.undo() and not ed.undo()
    assert np.array_equal(ed.cells, _labels())  # back to the start; the original was copied


def test_session_new_image_and_result_and_window_names():
    s = FluoSession()
    s.result, s.stale = "r", True
    s.undo.push({"a": 1})
    s.editor, s.planes_cache, s.labels_in_3d = object(), {"max": 1}, 3
    s.new_image("img", "/x.tif")
    assert s.result is None and not s.stale and not s.undo.can_undo and s.path == "/x.tif"
    assert s.editor is None and s.planes_cache == {} and s.labels_in_3d == 0  # nothing of the old image is shown
    s.new_result("r2")
    assert s.result == "r2" and s.result_serial == 1

    @session_properties
    class W:
        def __init__(self) -> None:
            self.session = FluoSession()

    w = W()
    w._stale = True
    w.result = "res"
    w._result_serial += 1
    assert w.session.stale and w.session.result == "res" and w.session.result_serial == 1
    assert set(WINDOW_FIELDS.values()) <= set(FluoSession.__dataclass_fields__)


def test_sem_session_fields_and_window_names():
    from vexel.ui.sem.state import SEM_FIELDS, SemSession

    a, b = SemSession(), SemSession()
    assert set(SEM_FIELDS.values()) <= set(SemSession.__dataclass_fields__)
    a.examples["yes"].append([1.0, 2.0])
    a.selected_objects.add(3)
    assert b.examples == {"yes": [], "no": []} and not b.selected_objects  # nothing shared between windows
    assert a.undo is not b.undo and a.pmodel is False and a.train_mode == "scratch"
