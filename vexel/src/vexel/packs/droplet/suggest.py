"""Recipe suggestions for a droplet recording: the planner's probe and rules, no cloud model.

Design: ``docs/eval_ai_workflow_suggestion.md`` section 4, as for fluorescence and SEM. The
four built-in droplet recipes are almost settled by the data: is there a fluorescence channel
(a dark field with bright objects), and do the droplets carry cells (small dark spots that stay
at a strict threshold)? The planner already reads both from the probe (``agent.probe``) and
drafts one recipe (``agent.planner.draft``); here the same fingerprint gives up to three of the
four, ranked, each with the probe's numbers as the reasons, and the recipes the data cannot run
(no fluorescence channel: no 阴阳性判读) with what they lack. When the cell spots are borderline
and no sentence says whether to count cells, one question is asked instead of a guess.

A sentence decides through the planner's own goal reading (``planner.Goal.parse``); no second
set of keywords. Picking a suggestion fills in the planner's draft for that recipe (channels,
flow direction, segmentation hints) without running it; 生成 with a sentence still drafts and
tries the plan on the first frames (``planner.make_plan``).

Pure Python (no Qt); text is Chinese, the window translates.
"""

from __future__ import annotations

from typing import Any

from vexel.agent.planner import Goal, Plan, draft
from vexel.agent.probe import ChannelStats, Fingerprint
from vexel.core.suggestions import MAX_SUGGESTIONS, Excluded, Question, Suggestion, Suggestions

# the window's tiles (ui/droplet/common.WORKFLOWS): key -> (name, built-in recipe, (cells, fluorescence))
WORKFLOWS: dict[str, tuple[str, str, tuple[bool, bool]]] = {
    "size": ("液滴尺寸", "droplet_basic", (False, False)),
    "cells": ("包裹计数", "droplet_encapsulation", (True, False)),
    "fluo": ("阴阳性判读", "droplet_fluorescence", (False, True)),
    "fluo_cells": ("包裹 + 荧光", "droplet_fluorescence_encapsulation", (True, True)),
}
SPOTS = 0.15  # spots per droplet from which the planner counts cells (planner.draft)
UNSURE = (0.06, 0.35)  # spots per droplet in this range: cells or shading, ask (an estimate; replace with the log's counts)
FLUO_PRIOR = 0.8  # a fluorescence channel was found: most recordings with one are read positive / negative (an estimate)
CLOSE = 0.15  # top two closer than this (no sentence): ask one question

QUESTION_TEXT = "这段录像你想测什么？"
_OPTION_TEXT = {
    "size": "只测液滴的尺寸和生成频率", "cells": "数每个液滴里的细胞（包裹率）",
    "fluo": "判读每个液滴的荧光阴阳性", "fluo_cells": "既数细胞，也判读荧光",
}  # fmt: skip


def _channel(fp: Fingerprint, i: int | None) -> str:
    """A channel as the window shows it (from 1, with its name)."""
    if i is None:
        return ""
    name = fp.channels[i].name if 0 <= i < len(fp.channels) else None
    return f"通道 {i + 1}" + (f"（{name}）" if name else "")


def _droplet(fp: Fingerprint) -> ChannelStats | None:
    return fp.channels[fp.droplet_channel or 0] if fp.channels else None


def facts(fp: Fingerprint, calibration: dict[str, Any] | None = None) -> list[str]:
    """What the metadata and the probe settle, one short piece each.
    ``calibration``: the window's {"pixel": µm or None, "interval": s or None}, when it has them."""
    sh = fp.shape
    out = [f"{sh.get('T', 0)} 帧", f"{sh.get('X', 0)}×{sh.get('Y', 0)} 像素"]
    if sh.get("C", 1) > 1:
        out.append(f"{sh['C']} 通道")
    cal = calibration or {}
    px = cal.get("pixel") if "pixel" in cal else (fp.pixel_size if fp.calibrated else None)
    dt = cal.get("interval") if "interval" in cal else fp.frame_interval_s
    out.append(f"{px:.3g} µm/px" if px else "像素尺寸未知（粒径以像素为单位）")
    out.append(f"帧间隔 {dt * 1000:.3g} ms" if dt else "帧间隔未知")
    d = _droplet(fp)
    if d is not None and d.objects_per_frame >= 0.5:
        if sh.get("C", 1) > 1:
            out.append(f"液滴在{_channel(fp, fp.droplet_channel or 0)}")
        if d.object_diameter_px:
            out.append(f"液滴直径约 {d.object_diameter_px:.0f} 像素")
    if fp.flow_axis:
        out.append("水平流动" if fp.flow_axis == "x" else "竖直流动")
    if fp.fluorescence_channel is not None:
        out.append(f"荧光：{_channel(fp, fp.fluorescence_channel)}")
    return out


def _p_cells(d: ChannelStats | None) -> float:
    """How likely the person wants cells counted, from the spots the probe found (0..1)."""
    s = (d.spots_per_object or 0.0) if d is not None else 0.0
    if s >= UNSURE[1]:
        return 0.9
    if s >= SPOTS:
        return 0.6
    if s >= UNSURE[0]:
        return 0.4
    return 0.1


def suggest(fp: Fingerprint, words: str = "", *, calibration: dict[str, Any] | None = None) -> Suggestions:
    """Up to three of the four droplet recipes for this recording, ranked, with reasons; see the module doc."""
    d = _droplet(fp)
    spots = (d.spots_per_object or 0.0) if d is not None else 0.0
    goal = Goal.parse(words) if (words or "").strip() else Goal()
    excluded: list[Excluded] = []
    runnable: dict[str, list[str]] = {}
    for key, (name, _recipe, (cells, fluo)) in WORKFLOWS.items():
        if fluo and fp.fluorescence_channel is None:
            n = fp.shape.get("C", 1)
            excluded.append(Excluded(key, name, "只有 1 个通道，没有荧光通道" if n <= 1 else "没有找到荧光通道（暗背景上的亮目标）"))
            continue
        why: list[str] = []
        if cells:
            why.append(f"液滴里有稳定的小深色斑点（每滴约 {spots:.2f} 个），像细胞或珠子" if spots >= SPOTS
                       else f"液滴里的小深色斑点很少（每滴约 {spots:.2f} 个），计数可能多为 0")  # fmt: skip
        elif d is not None:
            why.append(f"液滴里几乎没有细胞斑点（每滴约 {spots:.2f} 个）" if spots < SPOTS else f"不数液滴里的斑点（每滴约 {spots:.2f} 个）")
        if fluo:
            why.append(f"{_channel(fp, fp.fluorescence_channel)}是暗背景上的亮目标（荧光）")
        elif fp.fluorescence_channel is not None:
            why.append(f"不判读{_channel(fp, fp.fluorescence_channel)}的荧光")
        runnable[key] = why
    pc = _p_cells(d)
    pf = FLUO_PRIOR if fp.fluorescence_channel is not None else 0.0
    if goal.cells is not None:
        pc = 1.0 if goal.cells else 0.0
    if goal.fluorescence is not None and fp.fluorescence_channel is not None:
        pf = 1.0 if goal.fluorescence else 0.0
    has_fluo = fp.fluorescence_channel is not None
    scores = {}
    for key in runnable:
        cells, fluo = WORKFLOWS[key][2]
        sf = (pf if fluo else 1 - pf) if has_fluo else 1.0
        scores[key] = round((pc if cells else 1 - pc) * sf, 3)
    wanted = None
    if goal.cells is not None or goal.fluorescence is not None:
        want_cells = goal.cells if goal.cells is not None else pc >= 0.5
        want_fluo = (bool(goal.fluorescence) if goal.fluorescence is not None else pf >= 0.5) and has_fluo
        wanted = next(k for k, v in WORKFLOWS.items() if v[2] == (want_cells, want_fluo))
        said = ([("数细胞" if goal.cells else "不数细胞")] if goal.cells is not None else []) + (
            [("判读荧光" if goal.fluorescence else "不看荧光")] if goal.fluorescence is not None else [])
        runnable[wanted][:0] = [f"描述：{t}" for t in said]
    conflict = ""
    if goal.fluorescence and fp.fluorescence_channel is None:
        conflict = "描述要判读荧光，但没有找到荧光通道（暗背景上的亮目标）：先按不判读荧光建议"
    order = list(WORKFLOWS)
    ranked = sorted(scores, key=lambda k: (k != wanted, -scores[k], order.index(k)))[:MAX_SUGGESTIONS]
    items = [Suggestion(k, WORKFLOWS[k][0], scores[k], runnable[k]) for k in ranked]
    question = None
    if goal.cells is None and len(items) >= 2 and (UNSURE[0] <= spots < UNSURE[1] or items[0].score - items[1].score < CLOSE):
        question = Question(QUESTION_TEXT, [(s.workflow, _OPTION_TEXT[s.workflow]) for s in items])
    warning = ""
    if d is None or d.objects_per_frame < 0.5:
        warning = "没有找到圆形液滴：选好配方后，请用“画笔训练”标出液滴和背景，或检查所选数据"
    return Suggestions(facts(fp, calibration), items, excluded, question, (words or "").strip(), wanted, conflict, warning)


def draft_for(fp: Fingerprint, key: str) -> Plan:
    """The planner's draft for recipe ``key`` (its channels, flow direction and segmentation
    hints), without a trial run: what picking a suggestion fills in."""
    cells, fluo = WORKFLOWS[key][2]
    plan = draft(fp, Goal("", cells, fluo))
    plan.reasons.insert(0, f"按建议选择：{WORKFLOWS[key][0]}")
    return plan


def log_record(s: Suggestions, fp: Fingerprint) -> dict[str, Any]:
    """What the suggestion log keeps for one droplet suggestion: no pixels, no paths."""
    d = _droplet(fp)
    rec: dict[str, Any] = {
        "reader": fp.reader, "frames": fp.shape.get("T"), "channels": fp.shape.get("C"), "names": [c.name for c in fp.channels],
        "calibrated": fp.calibrated, "droplet_channel": fp.droplet_channel, "fluorescence_channel": fp.fluorescence_channel,
        "flow_axis": fp.flow_axis, "with_words": bool(s.words),
    }  # fmt: skip
    if d is not None:
        rec["probe"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in (
            ("objects_per_frame", d.objects_per_frame), ("diameter_px", d.object_diameter_px), ("circularity", d.object_circularity),
            ("spots_per_object", d.spots_per_object), ("spot_stability", d.spot_stability), ("snr", d.snr), ("seg_hint", bool(d.seg_hint)))}  # fmt: skip
    return rec | s.to_log()


__all__ = ["QUESTION_TEXT", "WORKFLOWS", "draft_for", "facts", "log_record", "suggest"]
