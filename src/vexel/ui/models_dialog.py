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
            warn.setStyleSheet("color:#b45309")
            v.addWidget(warn)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([tr("模型"), tr("找什么"), tr("训练数据（许可证）"), tr("商用")])
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(2, self.table.horizontalHeader().ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        v.addWidget(self.table)
        row = QHBoxLayout()
        self.import_btn = QPushButton(tr("导入模型…"))
        self.import_btn.clicked.connect(lambda: self.import_from())
        self.import_btn.setEnabled(self.why is None)
        self.remove_btn = QPushButton(tr("删除"))
        self.remove_btn.clicked.connect(self.remove_selected)
        row.addWidget(self.import_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        v.addLayout(row)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        v.addWidget(box)
        self.refresh()

    def refresh(self) -> None:
        from vexel.runtime.model_store import installed, prompt_models

        items = installed() + prompt_models()
        self.table.setRowCount(len(items))
        for i, (card, _folder) in enumerate(items):
            heads, data, use = describe(card)
            for j, text in enumerate((card.ref, heads, data, use)):
                cell = QTableWidgetItem(tr(text) if j else text)
                cell.setData(Qt.ItemDataRole.UserRole, card.ref)
                if j == 0 and card.description:
                    cell.setToolTip(card.description)
                self.table.setItem(i, j, cell)
        self.table.resizeColumnsToContents()
        self.remove_btn.setEnabled(bool(items))

    def import_from(self, path: str | Path | None = None) -> bool:
        """Import a model folder or zip; without ``path`` the person picks one. Returns success."""
        from vexel.runtime.model_store import ImportError_, import_model

        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("导入模型（.zip，或模型文件夹里的 card.json）"), "",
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
        from vexel.runtime.model_store import remove

        rows = {i.row() for i in self.table.selectedItems()}
        if not rows:
            return
        ref = self.table.item(min(rows), 0).data(Qt.ItemDataRole.UserRole)
        ok = QMessageBox.question(self, tr("删除模型"), tr(f"从这台电脑删除 {ref}？用它做过的结果仍记录着它的模型卡，但不能再用它重新计算。"))
        if ok != QMessageBox.StandardButton.Yes:
            return
        remove(ref)
        self.refresh()
        self.changed.emit()


__all__ = ["ModelsDialog", "describe"]
