"""Recipe suggestions on ③ 分析 → ✦ 用文字描述 (with or without a sentence).

Opening the 用文字描述 tile looks at the recording once (the planner's probe, on a worker
thread, about a second) and shows the shared suggestion card (``ui/suggest_card.py``) under the
sentence box: what the file and the probe settle, up to three of the four droplet recipes with
the probe's numbers as reasons, the recipes the data cannot run, and one question when the cell
spots are borderline. A click fills in the planner's draft for that recipe (``packs.droplet.suggest
.draft_for``: channels, flow direction, segmentation hints) and runs nothing. 生成 with a sentence
still drafts and tries a plan on the first frames, and its fingerprint is reused here. Each
suggestion is logged with the recipe finally chosen (``core.suggestion_log``; no pixels, no paths).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtCore import QCoreApplication, QObject, QThread, Signal

from vexel.core import suggestion_log
from vexel.i18n import tr
from vexel.packs.droplet import suggest as sg
from vexel.ui.droplet.common import parse_positive
from vexel.ui.suggest_card import SuggestionCard

EMPTY = "这段录像没有可用的配方：请检查所选数据"


class _ProbeWorker(QObject):
    """The planner's probe, away from the window."""

    finished = Signal(object, object)  # (path, Fingerprint or None)

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def run(self) -> None:
        fp = _probe(self.path)
        app = QCoreApplication.instance()
        if app is not None:
            self.moveToThread(app.thread())
        self.finished.emit(self.path, fp)


def _probe(path: Path) -> Any:
    from vexel.agent.probe import probe
    from vexel.readers import open_volume

    try:
        return probe(open_volume(path))
    except Exception:  # noqa: BLE001 - suggestions are optional
        return None


class DropletSuggestMixin:
    """Mixed into ``DropletWindow``: the suggestions for the open recording, and their log."""

    suggestion: Any = None
    _suggest_fp: tuple[Path, Any] | None = None  # (recording, its fingerprint)
    _suggest_log: suggestion_log.Tracker | None = None
    _suggest_waiting: str | None = None  # the sentence to suggest for once the probe is done
    _probe_thread: QThread | None = None
    _probe_worker: _ProbeWorker | None = None

    def _suggest_tracker(self) -> suggestion_log.Tracker:
        if self._suggest_log is None:
            self._suggest_log = suggestion_log.Tracker("droplet")
        return self._suggest_log

    def _add_suggest_card(self, layout: Any) -> SuggestionCard:
        self.suggest_card = SuggestionCard(empty=EMPTY)
        self.suggest_card.picked.connect(self.pick_suggestion)
        self.suggest_card.other.connect(self.goal_edit.setFocus)
        layout.addWidget(self.suggest_card)
        return self.suggest_card

    def _calibration(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            out["pixel"] = parse_positive(self.pixel_edit.text())
            interval = parse_positive(self.interval_edit.text())
            out["interval"] = interval / 1000.0 if interval else None
        except ValueError:
            pass
        return out

    def _fingerprint(self) -> Any:
        fp = self._suggest_fp
        return fp[1] if fp is not None and fp[0] == self.path else None

    def probing(self) -> bool:
        return self._probe_thread is not None

    def suggest_workflows(self, text: str = "", *, wait: bool = False) -> Any:
        """Suggest recipes for the open recording (and sentence) and show them; nothing is chosen.
        The first call per recording probes it: on a worker thread (the card says so and fills in
        when it is done), or here with ``wait`` (scripts, tests)."""
        if self.path is None:
            return None
        fp = self._fingerprint()
        if fp is None:
            if wait:
                self._suggest_fp = (self.path, _probe(self.path))
                fp = self._suggest_fp[1]
            else:
                self._suggest_waiting = text
                self.suggest_card.busy(tr("正在看一遍数据…"))
                self._start_probe()
                return None
        self._suggest_waiting = None
        if fp is None:
            self.suggest_card.hide()
            return None
        s = sg.suggest(fp, text, calibration=self._calibration())
        self.suggestion = s
        self.suggest_card.show_suggestions(s, self.workflow() if self._workflow_chosen else None)
        self._suggest_tracker().offered(str(self.path), sg.log_record(s, fp))
        return s

    def _start_probe(self) -> None:
        if self._probe_thread is not None:
            return
        self._probe_worker = _ProbeWorker(self.path)
        self._probe_thread = QThread()
        self._probe_worker.moveToThread(self._probe_thread)
        self._probe_thread.started.connect(self._probe_worker.run)
        self._probe_worker.finished.connect(self._on_probed)
        self._probe_thread.start()

    def _on_probed(self, path: Path, fp: Any) -> None:
        thread, worker = self._probe_thread, self._probe_worker
        self._probe_thread = self._probe_worker = None
        if thread is not None:
            thread.quit()
            thread.wait()
        for obj in (worker, thread):
            if obj is not None and obj.thread() is self.thread():
                obj.setParent(self)
                obj.deleteLater()
        if path != self.path:  # another recording was opened meanwhile
            if self._suggest_waiting is not None and not self.describe_box.isHidden():
                self._start_probe()
            return
        self._suggest_fp = (path, fp)
        if self._suggest_waiting is not None and not self.describe_box.isHidden():
            s = self.suggest_workflows(self._suggest_waiting)
            if s is not None and not self._suggest_waiting:
                self._say_suggested(s)

    def _planned(self, plan: Any) -> None:
        """A plan from 生成: its fingerprint serves the suggestions too (no second probe), shown for
        its sentence and logged with the choice that follows."""
        fp = getattr(plan, "_fp", None)
        if fp is not None and self._fingerprint() is None:
            self._suggest_fp = (self.path, fp)
        if self._fingerprint() is not None:
            self.suggest_workflows(plan.goal.text)

    def _say_suggested(self, s: Any) -> None:
        self.describe_box.say(tr(s.question.text) if s.question else tr("按这段录像给出的建议：点一个填入设置，不会运行；或写一句话再点“生成”"))

    def _describe_toggled(self, on: bool) -> None:
        """The 用文字描述 tile: the sentence box and, for an open recording, its suggestions at once."""
        self.describe_box.setVisible(on)
        if on:
            self.goal_edit.setFocus()
            if self.path is not None:
                s = self.suggest_workflows(self.goal_edit.text().strip())
                if s is not None:
                    self._say_suggested(s)
        else:
            self.suggest_card.hide()

    def _suggest_new_recording(self) -> None:
        """Another recording: earlier suggestions no longer apply (shown again when the box is open)."""
        self._suggest_tracker().reset()
        self.suggestion = None
        self.suggest_card.hide()
        if not self.describe_box.isHidden():
            self.suggest_workflows(self.goal_edit.text().strip())

    def pick_suggestion(self, key: str) -> bool:
        """A suggestion clicked: the planner's draft for that recipe filled in (not run)."""
        fp = self._fingerprint()
        if fp is None or self.is_running() or self.planning():
            return False
        plan = sg.draft_for(fp, key)
        name = tr(sg.WORKFLOWS[key][0])
        self.apply_plan(plan, tr(f"已填入：{name}，还没有运行"))
        self._suggestion_followed(self.workflow(), via="suggestion")
        return True

    def _suggestion_followed(self, key: str, via: str = "tile") -> None:
        """Whenever a recipe is chosen: logged against the suggestion shown for this recording, or
        as a change of the last logged choice (after a run when there are results)."""
        if getattr(self, "suggest_card", None) is not None:
            self.suggest_card.mark(key)
        if self.path is not None:
            self._suggest_tracker().chosen(str(self.path), key, via, bool(getattr(self, "_has_results", False)))

    def _stop_probe(self) -> None:
        if self._probe_thread is not None:
            self._probe_thread.quit()
            self._probe_thread.wait(30000)


__all__ = ["DropletSuggestMixin"]
