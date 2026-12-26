"""Imported models: import one (checked, then tried on its acceptance images), see what is
installed and what it was trained on, remove one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from vexel.i18n import tr
from vexel.ui.theme import set_tone
from vexel.ui.widgets import heading, muted

HEADS = {"particles": "颗粒", "droplets": "液滴", "cells": "细胞"}


def describe(card: Any) -> tuple[str, str, str]:
    heads = "、".join(HEADS.get(h, h) for h in card.output.get("heads") or []) or ("点选轮廓（Segment Anything）" if card.task == "segment.prompt" else "")
    data = "；".join(f"{d.name}（{d.license}）" for d in card.training_data)
    use = {True: "可以商用", False: "不可商用", None: "许可证未知"}[card.commercial_use]
    return heads, data, use


class ModelsDialog(QDialog):
    changed = Signal()  # a model was imported or removed: refresh the model choices

    def __init__(self, parent: Any = None) -> None:
        from vexel.runtime.model_store import supported

        super().__init__(parent)
        self.setWindowTitle(tr("模型"))
        self.resize(780, 380)
        v = QVBoxLayout(self)
        v.addWidget(heading(tr("导入的模型")))
        v.addWidget(muted(tr("模型只负责找出颗粒、液滴或细胞；尺寸、形状和统计仍由同样的确定性方法计算。导入前会核对模型卡和校验和，"
                             "并在随模型附带的验收图片上试跑，结果和导出时一致才会注册。模型只在本机运行，不上传任何数据。")))  # fmt: skip
        self.why = supported()
        if self.why:
            warn = QLabel(tr(self.why))
            warn.setWordWrap(True)
            set_tone(warn, "warn")
            v.addWidget(warn)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([tr("模型"), tr("找什么"), tr("训练数据许可证"), tr("商用"), tr("状态")])
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(2, self.table.horizontalHeader().ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(lambda: self._update_buttons())
        v.addWidget(self.table)
        row = QHBoxLayout()
        self.import_btn = QPushButton(tr("导入模型…"))
        self.import_btn.clicked.connect(lambda: self.import_from())
        self.import_btn.setEnabled(self.why is None)
        self.remove_btn = QPushButton(tr("删除"))
        self.remove_btn.clicked.connect(self.remove_selected)
        self.lineage_btn = QPushButton(tr("履历…"))
        self.lineage_btn.setToolTip(tr("这个模型从哪个模型继续训练、用了哪一版训练集、在测试图上和经典方法比的结果"))
        self.lineage_btn.clicked.connect(lambda: self.show_lineage())
        self.disable_btn = QPushButton(tr("停用"))
        self.disable_btn.setToolTip(tr("不再把这个在本机训练的模型当作我的模型：回到上一版或标准模型。模型仍保留，可以再启用"))
        self.disable_btn.clicked.connect(lambda: self.disable_selected())
        self.enable_btn = QPushButton(tr("设为我的模型"))
        self.enable_btn.clicked.connect(lambda: self.enable_selected())
        row.addWidget(self.import_btn)
        row.addWidget(self.remove_btn)
        row.addWidget(self.lineage_btn)
        row.addWidget(self.disable_btn)
        row.addWidget(self.enable_btn)
        row.addStretch(1)
        v.addLayout(row)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        v.addWidget(box)
        self.refresh()

    def refresh(self) -> None:
        from vexel.runtime.model_store import installed, prompt_models

        from vexel.ui.train_panel import status

        items = installed() + prompt_models()
        self.table.setRowCount(len(items))
        for i, (card, _folder) in enumerate(items):
            heads, data, use = describe(card)
            for j, text in enumerate((card.ref, heads, data, use, status(card.ref))):
                cell = QTableWidgetItem(tr(text) if j else text)
                cell.setData(Qt.ItemDataRole.UserRole, card.ref)
                if j == 0 and card.description:
                    cell.setToolTip(card.description)
                self.table.setItem(i, j, cell)
        self.table.resizeColumnsToContents()
        self._update_buttons()

    def _update_buttons(self) -> None:
        """A standard model can be neither removed nor switched (``vexel.runtime.defaults``)."""
        from vexel.runtime.defaults import is_standard

        ref = self.selected_ref()
        std = is_standard(ref)
        self.lineage_btn.setEnabled(ref is not None)
        for b in (self.remove_btn, self.disable_btn, self.enable_btn):
            b.setEnabled(ref is not None and not std)
        self.remove_btn.setToolTip(tr("标准模型不能删除") if std else "")

    def selected_ref(self) -> str | None:
        rows = {i.row() for i in self.table.selectedItems()}
        return self.table.item(min(rows), 0).data(Qt.ItemDataRole.UserRole) if rows else None

    def show_lineage(self, ref: str | None = None, show: bool = True) -> str:
        from vexel.ui.train_panel import lineage_text

        ref = ref or self.selected_ref()
        if not ref:
            return ""
        text = lineage_text(ref)
        if show:
            QMessageBox.information(self, tr("模型履历"), tr(text))
        return text

    def disable_selected(self, ref: str | None = None) -> str | None:
        """停用 a model trained here (``train_panel.disable``): the one before it is used again."""
        from vexel.ui.train_panel import disable, status

        ref = ref or self.selected_ref()
        if not ref:
            return None
        if status(ref) != "我的模型":
            QMessageBox.information(self, tr("停用"), tr("只有我的模型可以停用"))
            return None
        now = disable(ref)
        self.refresh()
        self.changed.emit()
        return now

    def enable_selected(self, ref: str | None = None) -> bool:
        from vexel.ui.train_panel import enable, status

        ref = ref or self.selected_ref()
        if not ref:
            return False
        ok = enable(ref)
        if not ok:
            why = "标准模型不用设置：停用我的模型就回到它" if status(ref) == "标准模型" else "只有找颗粒的模型可以设为我的模型"
            QMessageBox.information(self, tr("设为我的模型"), tr(why))
            return False
        self.refresh()
        self.changed.emit()
        return ok

    def import_from(self, path: str | Path | None = None) -> bool:
        """Import a model folder or zip; without ``path`` the person picks one. Returns success."""
        from vexel.runtime.model_store import ImportError_, import_model

        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("导入模型：.zip 或模型文件夹里的 card.json"), "",
                                                  tr("Vexel 模型 (*.zip card.json)"))  # fmt: skip
            if not path:
                return False
            if Path(path).name == "card.json":
                path = Path(path).parent
        try:
            result = import_model(path)
        except ImportError_ as e:
            QMessageBox.warning(self, tr("无法导入"), tr(str(e)))
            return False
        except Exception as e:  # noqa: BLE001 - shown to the person
            QMessageBox.warning(self, tr("无法导入"), f"{type(e).__name__}: {e}")
            return False
        self.refresh()
        self.changed.emit()
        heads, data, use = describe(result.card)
        heads = heads if result.card.task == "segment.prompt" else f"找{heads}"
        QMessageBox.information(self, tr("已导入"), tr(f"{result.card.ref}：{heads}。验收图片上的结果与导出时一致"
                                                     f"（最大差 {result.max_difference:.3f}）。训练数据：{data}；{use}。"))  # fmt: skip
        return True

    def remove_selected(self) -> None:
        from vexel.runtime.model_store import ImportError_, remove

        rows = {i.row() for i in self.table.selectedItems()}
        if not rows:
            return
        ref = self.table.item(min(rows), 0).data(Qt.ItemDataRole.UserRole)
        ok = QMessageBox.question(self, tr("删除模型"), tr(f"从这台电脑删除 {ref}？用它做过的结果仍记录着它的模型卡，但不能再用它重新计算。"))
        if ok != QMessageBox.StandardButton.Yes:
            return
        try:
            remove(ref)
        except ImportError_ as e:
            QMessageBox.warning(self, tr("删除模型"), tr(str(e)))
            return
        self.refresh()
        self.changed.emit()


__all__ = ["ModelsDialog", "describe"]
