"""候选 on ③ 分析 → 分割: consensus selection among the particle methods (docs/plan_segmentation_quality.md S1).

When the 颗粒 tile is chosen, every particle method (each adjusted to the image, both polarities,
and the particle model) segments the image away from the window (``packs.sem.consensus``). The
methods are ranked by how much the others agree with them; the first is used unless the person
changed the method or its settings meanwhile, and a row of thumbnails under 方法 switches to
another with one click. Results that are (nearly) the same are shown once. Nothing is measured:
picking a candidate fills in the method and its settings, as a tile does, and 运行 measures.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import QObject, Qt, QThread, Signal

from vexel.ui.shared import threads
from vexel.i18n import tr
from vexel.ui.sem.common import _config, _set_config
from vexel.ui.shared.candidates import CandidateRow, distinct, outline_thumbnail, to_grey8


class _ConsensusJob(QObject):
    """Runs every candidate away from the window (a few seconds; ~12 s on a large crowded image)."""

    done = Signal(object)  # (token, ranked candidates, or the exception)

    def __init__(self, token: int, kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.token, self.kwargs, self.stop = token, kwargs, False

    def run(self) -> None:
        from vexel.packs.sem.consensus import choose

        try:
            out: Any = choose(**self.kwargs, cancelled=lambda: self.stop)
        except Exception as e:  # noqa: BLE001 - shown on the row, never lost
            out = e
        self.done.emit((self.token, out))


class SemConsensusMixin:
    consensus: list[Any] | None = None  # the ranked candidates (packs.sem.consensus.Candidate) for ``_cons_key``
    _cons_key: Any = None  # (processed-image key, model) they were made for
    _cons_token = 0
    _cons_jobs: list[tuple[Any, Any]] = []
    _cons_state: Any = None  # (method, settings) when comparing began: the first is used only if they are unchanged
    _cons_auto = False  # comparing began from a click on the 颗粒 tile: its result may choose the method
    _cons_tile = False  # the 颗粒 tile was just clicked (no particular method asked for)
    _cons_shown: list[Any] = []  # the candidates on the row's buttons

    @staticmethod
    def _consensus_on() -> bool:
        return bool(_config().get("sem_consensus", True))

    def _add_consensus_action(self, menu: Any) -> None:
        self.consensus_act = menu.addAction(tr("比较全部颗粒方法"))
        self.consensus_act.setCheckable(True)
        self.consensus_act.setChecked(self._consensus_on())
        self.consensus_act.setToolTip(tr("选择“颗粒”时在后台用每种颗粒方法各分割一次，默认用与其他方法最一致的那个，并在“方法”下列出候选"))
        self.consensus_act.toggled.connect(self._consensus_toggled)

    def _consensus_toggled(self, on: bool) -> None:
        _set_config("sem_consensus", bool(on))
        if not on:
            self._consensus_forget()
        elif self._method_chosen:
            self._consensus_after_choose(self.recipe.currentData() or "")

    def _build_consensus_row(self, v: Any) -> None:
        self.cons_row = CandidateRow(tr("候选"), tr("每种颗粒方法（按这张图调整，亮暗两种）和颗粒模型各分割一次，按彼此结果的一致性排序：多数方法都找到的颗粒更可信。"
                                                  "第一个默认使用；点另一个换用。结果几乎相同的只显示一个。只填方法和设置，点“运行”才测量。"))  # fmt: skip
        self.cons_buttons = self.cons_row.buttons
        self.cons_row.picked.connect(self.use_candidate)
        self.cons_row.hide()
        v.addWidget(self.cons_row)

    # -- comparing ----------------------------------------------------------------------------------

    def _cons_now(self) -> tuple[Any, Any]:
        return (self.recipe.currentData(), self._recipe_params() if getattr(self, "_auto_widgets", None) else {})

    def _cons_input(self) -> tuple[Any, dict[str, Any]] | None:
        res = self.result
        if res is None or self.ms is None:
            return None
        crop = self.ms.image.get("crop_rows")
        seg = res.seg[:crop] if crop else res.seg
        m = res.mask[:crop] if (crop and res.mask is not None) else res.mask
        model = self._particle_model()
        return (self._result_key, model), {"a": seg, "mask": m, "model": model, "pixel_size": getattr(self.ms.scale, "pixel_size", None),
                                           "prof": self._image_profile(), "app": self._image_appearance() or False}  # fmt: skip

    def compare_methods(self, wait: bool | None = None, *, auto: bool = False) -> list[Any] | None:
        """Rank the particle methods on the shown image (once per processed image and model). In
        the window on a worker thread; ``wait`` (or a synchronous window): here, returning them.
        ``auto``: when done, use the first if the method and settings are still those of now."""
        got = self._cons_input()
        if got is None:
            return None
        key, kwargs = got
        if key == self._cons_key and self.consensus is not None:
            self._show_consensus()
            return self.consensus
        self._cons_token += 1
        self._cons_key, self.consensus = key, None
        self._cons_state, self._cons_auto = self._cons_now(), auto
        for _t, j in self._cons_jobs:
            j.stop = True
        if wait if wait is not None else self._sync:
            from vexel.packs.sem.consensus import choose

            try:
                ranked: Any = choose(**kwargs)
            except Exception as e:  # noqa: BLE001
                ranked = e
            self._consensus_ready((self._cons_token, ranked))
            return self.consensus
        self._show_consensus(busy=True)
        self._cons_jobs = [(t, j) for t, j in self._cons_jobs if t.isRunning()]
        thread = QThread()
        job = _ConsensusJob(self._cons_token, kwargs)
        job.moveToThread(thread)
        thread.started.connect(job.run)
        job.done.connect(self._consensus_ready, Qt.ConnectionType.QueuedConnection)
        job.done.connect(thread.quit)
        self._cons_jobs.append((thread, job))
        threads.start(thread, job)
        return None

    def _consensus_ready(self, result: Any) -> None:
        token, ranked = result
        self._cons_jobs = [(t, j) for t, j in self._cons_jobs if j.token != token or t.isRunning()]
        if token != self._cons_token:
            return  # another image or model since
        if isinstance(ranked, Exception) or not ranked:
            self.consensus = []
            self._show_consensus(error=str(ranked) if isinstance(ranked, Exception) else "")
            return
        self.consensus = ranked
        from vexel.packs.sem.analysis import tile_of

        on_particles = self._method_chosen and tile_of(self.recipe.currentData() or "") == "particles"
        if self._cons_auto and on_particles and self._cons_now() == self._cons_state and ranked[0].score >= 0:
            self._apply_candidate(ranked[0], auto=True)  # nothing changed meanwhile: the first is the default
        self._show_consensus()

    def _cons_ready(self) -> bool:
        got = self._cons_input()
        return bool(self.consensus) and got is not None and got[0] == self._cons_key

    # -- hooks from the method panel (sem/auto_measure_panel) ---------------------------------------

    def _consensus_tile_pick(self) -> str | None:
        """The 颗粒 tile was clicked: the workflow it picks when the ranking is ready (its first
        candidate), else None (and the ranking, once done, may choose the method)."""
        if not self._consensus_on():
            return None
        self._cons_tile = True
        if not self._cons_ready() or self.consensus[0].score < 0:
            return None
        return self.consensus[0].preset

    def _consensus_after_choose(self, key: str) -> None:
        """A workflow was chosen: for a particle method show the candidates (comparing first if
        needed); after a 颗粒 tile click with the ranking ready, its first candidate's settings."""
        from vexel.packs.sem.analysis import tile_of

        tile_click, self._cons_tile = self._cons_tile, False
        if not hasattr(self, "cons_row"):
            return
        if tile_of(key) != "particles" or not self._consensus_on():
            self.cons_row.hide()
            return
        if self._cons_ready():
            if tile_click and key == self.consensus[0].preset:
                self._apply_candidate(self.consensus[0], auto=True)
            self._show_consensus()
        else:
            self.compare_methods(auto=tile_click)

    def _consensus_forget(self) -> None:
        """A newly opened image: no candidates until the 颗粒 tile is chosen."""
        self._cons_token += 1
        self.consensus, self._cons_key, self._cons_shown = None, None, []
        for _t, j in self._cons_jobs:
            j.stop = True
        if hasattr(self, "cons_row"):
            self.cons_row.hide()

    # -- choosing ------------------------------------------------------------------------------------

    def use_candidate(self, i: int) -> bool:
        """Switch to the ``i``-th candidate on the row (method and settings; nothing is run)."""
        if not 0 <= i < len(self._cons_shown):
            return False
        ok = self._apply_candidate(self._cons_shown[i])
        self._show_consensus()
        return ok

    def _apply_candidate(self, c: Any, auto: bool = False) -> bool:
        if c.preset != self.recipe.currentData():
            if self._results_of(self.recipe.currentData() or ""):
                if auto:
                    return False  # measurements made with the method shown: never replaced without asking
            else:
                self.clear_live_preview()  # only a preview to lose: no question
        if not self.choose_method(c.preset):
            return False
        from vexel.packs.sem.analysis import Preset

        self._load_params(c.params, recipe="particles", prep=Preset(c.preset, "", "particles", prep=c.prep).steps(), preset=c.preset)
        self._cons_state = self._cons_now()
        self._want_preview()
        self.say(tr(f"已选用与其他方法最一致的候选：{tr(c.label)}") if auto else tr(f"候选：{tr(c.label)}"))
        return True

    def _chosen_candidate(self) -> Any:
        """The candidate the panel shows (its method, polarity and model), or None."""
        from vexel.packs.sem.analysis import RECIPES

        key, mine = self._cons_now()
        rec = RECIPES["particles"]
        if key is None or self._preset(key).recipe != "particles":
            return None
        now = rec.resolve(mine)
        for c in self.consensus or []:
            want = rec.resolve(c.params)
            if c.preset == key and all(now[k] == want[k] for k in ("feature", "rim_polarity", "model")):
                return c
        return None

    # -- the row -------------------------------------------------------------------------------------

    def _show_consensus(self, busy: bool = False, error: str = "") -> None:
        if not hasattr(self, "cons_row"):
            return
        self.cons_row.show()
        if busy:
            self.cons_row.set_text(tr("比较各方法…"))
            return
        if error or not self.consensus:
            self.cons_row.set_text(tr("比较失败：") + error[:160] if error else tr("没有方法找到颗粒"))
            return
        self._cons_shown = distinct(self.consensus)
        chosen = self._chosen_candidate()
        names = {c.key: tr(c.label) for c in self.consensus}
        crop = self.ms.image.get("crop_rows") if self.ms is not None else None
        grey = to_grey8(self.result.display[:crop] if crop else self.result.display)
        items = []
        for c in self._cons_shown:
            tip = [tr(f"与其他方法的一致性 {c.score:.2f}")]
            if c.same_as:
                tip.append(tr("结果几乎相同：") + tr("、").join(names[k] for k in c.same_as if k in names))
            items.append((outline_thumbnail(grey, c.labels), tr(c.label) + "\n" + tr(f"{c.count} 个"), "\n".join(tip),
                          chosen is not None and (chosen.key == c.key or chosen.key in c.same_as)))  # fmt: skip
        self.cons_row.set_candidates(items, tr(f"{len(self.consensus)} 种方法 · {sum(c.seconds for c in self.consensus):.1f} 秒"))


__all__ = ["SemConsensusMixin"]
