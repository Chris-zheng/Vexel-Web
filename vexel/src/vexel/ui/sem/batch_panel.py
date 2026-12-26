"""SEM saved methods & non-blocking asynchronous batch measurement controller (M1.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtGui import QGuiApplication
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from vexel.i18n import tr
from vexel.ui.shared.job_queue import AsyncJobQueue, BatchJobResult
from vexel.ui.workflow import TAB_AUTO


class SemBatchMixin:
    """Saved-method management and cancellable asynchronous batch execution for SemWindow."""

    def _fill_methods(self: Any, select: str | None = None) -> None:
        from vexel.packs.sem import methods

        auto = methods.auto()
        keep = select or self.method_box.currentData()
        self.method_box.blockSignals(True)
        self.method_box.clear()
        self.method_box.addItem(tr("方案"), None)
        for m in methods.list_methods():
            self.method_box.addItem(m.name + (" · " + tr("自动套用") if auto and auto.name == m.name else ""), m.name)
        i = self.method_box.findData(keep)
        self.method_box.setCurrentIndex(max(i, 0))
        self.method_box.blockSignals(False)
        self._method_selected()

    def _method_selected(self: Any) -> None:
        from vexel.packs.sem import methods

        name = self.method_box.currentData()
        auto = methods.auto()
        self.method_auto.blockSignals(True)
        self.method_auto.setChecked(bool(name and auto and auto.name == name))
        self.method_auto.blockSignals(False)
        if hasattr(self, "tilt_cutoff"):  # the window is built (the 3D tab comes last)
            self._set_buttons()

    def _method_auto_toggled(self: Any, on: bool) -> None:
        from vexel.packs.sem import methods

        name = self.method_box.currentData()
        if name is None:
            return
        methods.set_auto(name if on else None)
        self._fill_methods(name)

    def save_method(self: Any, name: str, row: int | None = None) -> Any:
        from vexel.packs.sem import methods

        row = self.auto_list.currentRow() if row is None else row
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return None
        m = methods.save(methods.from_record(self.ms, self.ms.analyses[row], name))
        self._fill_methods(m.name)
        self.say(tr(f"已存为方案“{m.name}”"))
        return m

    def _save_method_dialog(self: Any) -> None:
        from vexel.packs.sem import methods
        from vexel.packs.sem.analysis import RECIPES

        row = self.auto_list.currentRow()
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return
        spec = self.ms.analyses[row]
        default = spec.name if spec.name and spec.name != "自动规划" else tr(RECIPES[spec.recipe].label)
        used = {m.name for m in methods.list_methods()}
        default = next(n for n in (default, *(f"{default} {i}" for i in range(2, len(used) + 3))) if n not in used)
        name, ok = QInputDialog.getText(self, tr("存为方案"), tr("方案名称（例如“M1 线宽”）："), text=default)
        name = name.strip()
        if not ok or not name:
            return
        if name in used and QMessageBox.question(self, tr("存为方案"), tr(f"已有方案“{name}”。用现在的设置替换它吗？"),
                                                 QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                                 QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:  # fmt: skip
            return  # somebody else's, perhaps: never replaced silently
        self.save_method(name)

    def apply_method(self: Any, name: str | None = None, record: bool = True) -> Any:
        from vexel.packs.sem import methods

        name = name or self.method_box.currentData()
        m = methods.get(name) if name else None
        if self.ms is None or m is None:
            return None
        if record:
            self._push_undo()
        spec = methods.apply(m, self.ms)
        self.tabs.setCurrentIndex(TAB_AUTO)
        self._auto_select = spec.id
        self._changed()
        return spec

    def batch_files(self: Any, paths: list[str | Path], name: str | None = None) -> list[Any]:
        """Synchronous programmatic batch runner (kept for scripts and unit tests)."""
        from vexel.packs.sem import methods

        name = name or self.method_box.currentData()
        m = methods.get(name) if name else None
        if m is None:
            raise ValueError("choose a saved method first")
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return methods.run_files(m, paths)
        finally:
            QGuiApplication.restoreOverrideCursor()

    def start_batch_async(
        self: Any,
        paths: list[str | Path],
        name: str | None = None,
    ) -> AsyncJobQueue:
        """Run saved-method batch analysis off the Qt main thread with per-file progress & cancel."""
        from vexel.packs.sem import methods

        name = name or self.method_box.currentData()
        m = methods.get(name) if name else None
        if m is None:
            raise ValueError("choose a saved method first")
        queue = AsyncJobQueue(self)

        def _run_one(path_item: str | Path, _tok: Any) -> Any:
            return methods.run_files(m, [path_item])[0]

        queue.submit_batch(paths, _run_one, label_fn=lambda p: Path(p).name)
        return queue

    def open_batch(self: Any) -> bool:
        """文件 → 批量分析: the shared batch window (``vexel.ui.batch``, as 液滴 and 荧光) with
        the selected saved method or automatic measurement, per-image vendor calibration, and
        replicate-level group statistics."""
        from vexel.packs.sem import methods
        from vexel.packs.sem.analysis import RECIPES
        from vexel.packs.sem.record import batch_recipe
        from vexel.ui.batch import BatchWindow

        win = getattr(self, "_batch_window", None)
        if win is not None and win.is_running():
            win.show()
            win.raise_()
            return True

        name = self.method_box.currentData() if hasattr(self, "method_box") else None
        m = methods.get(name) if name else None
        if m is not None:
            steps = list(m.steps) + list(m.prep)
            recipe = batch_recipe(m.recipe, m.params, steps=steps, name=m.name)
            label = tr(f"方案“{m.name}”（来自主窗口当前的选择）")
        elif self.ms is not None and self.ms.analyses:
            row = self.auto_list.currentRow() if hasattr(self, "auto_list") else -1
            spec = self.ms.analyses[row] if 0 <= row < len(self.ms.analyses) else self.ms.analyses[-1]
            steps = [s.model_dump() for s in self.ms.processing.steps] + [s.model_dump() for s in spec.prep]
            recipe = batch_recipe(spec.recipe, spec.params, steps=steps, name=f"sem_{spec.recipe}")
            shown = spec.name if spec.name and spec.name != "自动规划" else tr(RECIPES[spec.recipe].label)
            label = tr(f"测量“{shown}”（来自主窗口当前的选择）")
        else:
            QMessageBox.information(self, tr("批量分析"), tr("请先运行一项自动测量，或选择一个已保存方案。"))
            return False

        # pixel_um=None: each SEM micrograph uses its own vendor metadata / confirmed calibration unless overridden in the table.
        self._batch_window = BatchWindow(recipe, label, None, None, kind="image")
        self._batch_window.show()
        return True

    def _batch_dialog(self: Any) -> None:
        from vexel.packs.sem import measure_io, methods

        name = self.method_box.currentData()
        m = methods.get(name) if name else None
        if m is None:
            QMessageBox.warning(self, tr("无法批量测量"), tr("请先选择一个已保存方案。"))
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr("选择要批量测量的图片"),
            str(self.path.parent if self.path else ""),
            tr("图像 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"),
        )
        if not files:
            return

        unit, f = measure_io.display_unit(self.ms) if self.ms is not None else ("px", 1.0)
        dlg = QDialog(self)
        dlg.setWindowTitle(tr(f"批量测量：{name}"))
        lay = QVBoxLayout(dlg)
        status_lbl = QLabel(tr(f"准备批量处理 {len(files)} 张图像…"))
        lay.addWidget(status_lbl)

        pbar = QProgressBar()
        pbar.setRange(0, len(files))
        pbar.setValue(0)
        lay.addWidget(pbar)

        only = QCheckBox(tr("只显示需要看的"))
        only.setChecked(False)
        lay.addWidget(only)

        tbl = QTableWidget(0, 4)
        tbl.setHorizontalHeaderLabels([tr("状态"), tr("文件"), tr("结果"), tr("原因")])
        tbl.verticalHeader().setVisible(False)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        names_map = {"ok": tr("正常"), "check": tr("需要看"), "error": tr("出错")}
        results: list[Any] = []

        def fill() -> None:
            shown = [r for r in results if r.status != "ok" or not only.isChecked()]
            tbl.setRowCount(len(shown))
            for i, r in enumerate(shown):
                label, v, kind = r.main
                val = f"{tr(label)} {self._fmt(v, kind, unit, f)}" if v is not None else "–"
                for j, text in enumerate([names_map.get(r.status, r.status), r.path.name, val, "；".join(tr(x) for x in r.reasons)]):
                    cell = QTableWidgetItem(text)
                    cell.setData(Qt.ItemDataRole.UserRole, str(r.path))
                    tbl.setItem(i, j, cell)
            tbl.resizeColumnsToContents()

        only.toggled.connect(lambda _on: fill())
        tbl.cellDoubleClicked.connect(lambda row, _col: (self.open_path(tbl.item(row, 0).data(Qt.ItemDataRole.UserRole)), dlg.accept()))
        lay.addWidget(tbl)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        cancel_btn = buttons.addButton(tr("取消任务"), QDialogButtonBox.ButtonRole.RejectRole)
        save_btn = buttons.addButton(tr("导出 Excel…"), QDialogButtonBox.ButtonRole.ActionRole)
        save_btn.setEnabled(False)
        buttons.rejected.connect(dlg.reject)

        queue = self.start_batch_async(files, name=name)

        def _on_progress(done: int, total: int, cur_name: str) -> None:
            pbar.setValue(done)
            if cur_name:
                status_lbl.setText(tr(f"正在处理 ({done + 1}/{total})：{cur_name}"))

        def _on_item(_idx: int, item_res: Any) -> None:
            results.append(item_res)
            fill()

        def _on_finished(batch_res: BatchJobResult) -> None:
            cancel_btn.setEnabled(False)
            save_btn.setEnabled(bool(results))
            n_check = sum(r.status != "ok" for r in results)
            n_err = sum(r.status == "error" for r in results) + len(batch_res.errors)
            prefix = tr("已取消：") if batch_res.cancelled else ""
            status_lbl.setText(
                prefix
                + tr(f"共完成 {len(results)}/{batch_res.total} 张：需要看 {n_check} 张（出错 {n_err}），正常 {len(results) - n_check} 张。双击一行打开那张图。")
            )
            only.setChecked(n_check > 0)
            fill()

        def _save() -> None:
            path, _ = QFileDialog.getSaveFileName(dlg, tr("导出批量结果"), str(Path(files[0]).with_name("batch.xlsx")), "Excel (*.xlsx)")
            if path:
                methods.table(results, unit, f).to_excel(path, index=False)
                self.say(tr(f"已导出：{Path(path).name}"))

        cancel_btn.clicked.connect(queue.cancel)
        save_btn.clicked.connect(_save)
        queue.progress.connect(_on_progress)
        queue.item_done.connect(_on_item)
        queue.finished.connect(_on_finished)
        dlg.finished.connect(lambda _code: queue.stop())

        lay.addWidget(buttons)
        dlg.resize(840, 560)
        self._batch = dlg
        self._batch_queue = queue
        dlg.exec()
