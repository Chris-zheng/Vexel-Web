"""One 运行 per module with a line under it saying how the last run went; option names without
their explanation in brackets (the whole text on hover)."""

from __future__ import annotations

import pytest

pytest.importorskip("qtpy")


def test_short_choice_keeps_units_and_abbreviations():
    from vexel.ui.widgets import short_choice

    assert short_choice("快速（几分钟）") == ("快速", "快速（几分钟）")
    assert short_choice("Quick (minutes)") == ("Quick", "Quick (minutes)")
    assert short_choice("二次电子像（SE）") == ("二次电子像（SE）", "")
    assert short_choice("相对首帧 F/F₀") == ("相对首帧 F/F₀", "")
    assert short_choice("自动") == ("自动", "")


def test_add_choice_puts_the_explanation_on_hover(qtbot=None):
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication, QComboBox

    from vexel.ui.widgets import add_choice

    _app = QApplication.instance() or QApplication([])
    box = QComboBox()
    add_choice(box, "水平（左右流动）", "x")
    add_choice(box, "竖直", "y")
    assert [box.itemText(i) for i in range(2)] == ["水平", "竖直"] and box.itemData(0) == "x"
    assert box.itemData(0, Qt.ItemDataRole.ToolTipRole) == "水平（左右流动）" and not box.itemData(1, Qt.ItemDataRole.ToolTipRole)


def test_run_row_says_how_the_last_run_went():
    from qtpy.QtWidgets import QApplication

    from vexel.ui.shell.pages import RunRow

    _app = QApplication.instance() or QApplication([])
    row = RunRow()
    assert row.status.isHidden() and row.state == ""
    row.set_status("running", "运行中…")
    assert not row.status.isHidden() and row.status.text().startswith("⏳") and row.status.property("tone") == "muted"
    row.set_status("ok", "完成 · 4 个细胞")
    text = row.status.text()
    assert text.startswith("✓ 完成 · 4 个细胞 · ") and text.count(":") == 2 and row.status.property("tone") == "good"  # with the time
    row.set_status("failed", "失败：内存不足", "MemoryError: …\ntraceback")
    assert row.status.text() == "✗ 失败：内存不足" and row.status.toolTip().startswith("MemoryError") and row.status.property("tone") == "bad"
    row.set_status("")
    assert row.status.isHidden()
