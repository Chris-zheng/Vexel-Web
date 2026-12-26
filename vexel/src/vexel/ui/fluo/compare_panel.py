"""比较方法 under 分割模型 (docs/plan_segmentation_quality.md S1).

On request, every usable segmentation method (the classical route and each installed model that
can work on the chosen channels, ``packs.fluo.consensus``) segments the image with the
workflow's settings, away from the window; they are ranked by how much the others agree with
them and shown as thumbnails, the first tagged 推荐. A click sets 分割模型 to that method;
运行 measures. Only on request: the models take 5-10 s each on this machine.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import QObject, Qt, QThread, Signal
from qtpy.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from vexel.ui.shared import threads
from vexel.i18n import tr
from vexel.ui.shared.candidates import CandidateRow, distinct, outline_thumbnail, to_grey8


class _CompareJob(QObject):
    done = Signal(object)  # (token, ranked candidates, or the exception)

    def __init__(self, token: int, kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.ticket, self.kwargs, self.stop = token, kwargs, False

    def run(self) -> None:
        from vexel.packs.fluo.consensus import choose

        try:
            out: Any = choose(**self.kwargs, cancelled=lambda: self.stop)
        except Exception as e:  # noqa: BLE001 - shown on the row, never lost
            out = e
        self.done.emit((self.ticket, out))


class FluoCompareMixin:
    compared: list[Any] | None = None  # ranked candidates (packs.fluo.consensus.Candidate) of the last comparison
    _cmp_token = 0
    _cmp_jobs: list[tuple[Any, Any]] = []
    _cmp_grey: Any = None  # the channel the thumbnails show
    _cmp_cells = False  # cells (a cytoplasm channel) were compared, else nuclei
    _cmp_shown: list[Any] = []

    def _build_compare_row(self) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        h = QHBoxLayout()
        self.compare_btn = QPushButton(tr("比较方法"))
        self.compare_btn.setToolTip(tr("用经典方法和已安装、适用于所选通道的每个模型各分割一次，按彼此结果的一致性排序；点一个候选把分割模型换成它"))
        self.compare_btn.clicked.connect(lambda: self.compare_methods())
        h.addWidget(self.compare_btn)
        h.addStretch(1)
        v.addLayout(h)
        self.compare_row = CandidateRow(tr("候选"), tr("多数方法都找到的细胞更可信：与其他方法最一致的排第一。StarDist 和 InstanSeg 需要细胞核通道，没有时只比较能用的方法。"
                                                     "只换分割模型，点“运行”才测量。"))  # fmt: skip
        self.compare_row.picked.connect(self.use_compared)
        self.compare_row.hide()
        v.addWidget(self.compare_row)
        return box

    def _compare_forget(self) -> None:
        self._cmp_token += 1
        self.compared, self._cmp_shown = None, []
        for _t, j in self._cmp_jobs:
            j.stop = True
        if hasattr(self, "compare_row"):
            self.compare_row.hide()

    def compare_methods(self, wait: bool = False) -> list[Any] | None:
        """Segment with every usable method and rank them (``wait``: here, returning them)."""
        from vexel.packs.fluo import analysis as an

        if self.img is None or not self._method_chosen or self.workflow is None:
            self._tell(tr("先选择一个工作流程") if self.img is not None else tr("先打开一张图像"))
            return None
        if self._analyse_3d():
            self._tell(tr("比较方法只用于二维图像：分析用选投影或单层"))
            return None
        try:
            s = self.current_settings()
        except (KeyError, IndexError, ValueError) as e:
            self._tell(tr("参数") + f": {e}")
            return None
        img = self._analysis_image()
        seg_c = an.prepared(img, s, an.make_prep(s, img))[0]
        self._cmp_cells = s.cytoplasm is not None
        show = s.cytoplasm if self._cmp_cells else s.nuclear
        self._cmp_grey = to_grey8(seg_c[show if show is not None else 0])
        kwargs = {"channels": seg_c, "nuclear": s.nuclear, "cytoplasm": s.cytoplasm, "pixel_size": img.pixel_size, "diameter": s.diameter,
                  "expand": s.expand}  # fmt: skip
        self._cmp_token += 1
        for _t, j in self._cmp_jobs:
            j.stop = True
        self.compare_row.show()
        if wait:
            from vexel.packs.fluo.consensus import choose

            try:
                ranked: Any = choose(**kwargs)
            except Exception as e:  # noqa: BLE001
                ranked = e
            self._compared((self._cmp_token, ranked))
            return self.compared
        self.compare_row.set_text(tr("比较各方法…"))
        self.compare_btn.setEnabled(False)
        self._cmp_jobs = [(t, j) for t, j in self._cmp_jobs if t.isRunning()]
        thread = QThread()
        job = _CompareJob(self._cmp_token, kwargs)
        job.moveToThread(thread)
        thread.started.connect(job.run)
        job.done.connect(self._compared, Qt.ConnectionType.QueuedConnection)
        job.done.connect(thread.quit)
        self._cmp_jobs.append((thread, job))
        threads.start(thread, job)
        return None

    def _compared(self, result: Any) -> None:
        token, ranked = result
        self._cmp_jobs = [(t, j) for t, j in self._cmp_jobs if j.ticket != token or t.isRunning()]
        if token != self._cmp_token:
            return
        self.compare_btn.setEnabled(True)
        if isinstance(ranked, Exception) or not ranked:
            self.compared = []
            self.compare_row.set_text(tr("比较失败：") + str(ranked)[:160] if isinstance(ranked, Exception) else tr("没有方法找到细胞"))
            return
        self.compared = ranked
        self._show_compared()

    def _show_compared(self) -> None:
        self._cmp_shown = distinct(self.compared or [], key="method")
        names = {c.method: tr(c.label) for c in self.compared or []}
        now = self.method_combo.currentData()
        items = []
        for c in self._cmp_shown:
            lab = c.labels(self._cmp_cells)
            n = 0 if lab is None or not lab.max() else int(len(set(lab[lab > 0].ravel().tolist())))
            tip = [tr(f"与其他方法的一致性 {c.score:.2f}") if len(self.compared) > 1 else tr("只有这一种方法可用"), tr(f"{c.seconds:.1f} 秒")]
            if c.same_as:
                tip.append(tr("结果几乎相同：") + tr("、").join(names[k] for k in c.same_as if k in names))
            items.append((outline_thumbnail(self._cmp_grey, lab), names[c.method] + "\n" + tr(f"{n} 个"), "\n".join(tip), now == c.method))
        failed = [f"{names[c.method]}：{c.error[:80]}" for c in self.compared or [] if c.error]
        self.compare_row.set_candidates(items, "；".join(failed) if failed else tr(f"{len(self.compared)} 种方法"))

    def use_compared(self, i: int) -> bool:
        """Set 分割模型 to the ``i``-th candidate shown (nothing is run)."""
        if not 0 <= i < len(self._cmp_shown):
            return False
        c = self._cmp_shown[i]
        k = self.method_combo.findData(c.method)
        if k < 0:
            return False
        self.method_combo.setCurrentIndex(k)
        self._tell(tr(f"分割模型换成 {tr(c.label)}：点“运行”测量"))
        self._show_compared()
        return True


__all__ = ["FluoCompareMixin"]
