"""Workflow suggestions for a fluorescence image: metadata and rules, no cloud model.

Design: ``docs/eval_ai_workflow_suggestion.md`` section 4. What the file's metadata settles is
stated as facts (channels, their roles, z-stack, pixel size, optics); each workflow's channel
needs filter out the ones this image cannot run (no live/dead dyes: no live/dead staining);
the rest are ranked and at most three are suggested, each with reasons the user can check.
A sentence, when given, decides the intent through the same keyword rules as "✦ 用文字描述"
(``goal.workflow_from_words``). When the top two are close and there is no sentence, one
multiple-choice question is returned instead of a guess.

Pure Python (no Qt); text is Chinese, the window translates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from vexel.packs.fluo import analysis as an
from vexel.packs.fluo.goal import workflow_from_words
from vexel.packs.fluo.io import _GENERIC, FluoImage

MAX_SUGGESTIONS = 3
CLOSE = 0.12  # top two scores closer than this (without a sentence): ask one question

# prior from how often each workflow is the right one with only the channels to go on (an estimate;
# replace with the counts from the suggestion log)
_PRIOR = {"cells": 0.50, "nuclei": 0.45, "positivity": 0.42, "translocation": 0.30, "spots": 0.30,
          "coloc": 0.30, "viability": 0.30}  # fmt: skip

# modality names as ``io.read_optics`` and the readers keep them
MODALITY = {"confocal": "共聚焦", "widefield": "宽场", "multiphoton": "双光子", "spinning_disk": "转盘共聚焦", "lightsheet": "光片"}
NOT_IN_3D = {"spots", "coloc", "viability"}  # analysis.run_3d refuses these (NOT_IN_3D, VIABILITY_NOT_IN_3D)
NOT_IN_3D_TEXT = "三维分析暂不支持（请在“分析用”里选投影或单层）"

# the question's options, in the user's words
QUESTION_TEXT = "这张图你想测什么？"
_OPTION_TEXT = {
    "nuclei": "数细胞核", "cells": "每个细胞的强度或形态", "positivity": "每个细胞是否阳性",
    "translocation": "标记是否入核（核/质比）", "spots": "斑点数量", "viability": "活细胞和死细胞比例",
    "coloc": "两种蛋白是否在一起（共定位）",
}  # fmt: skip


@dataclass
class Roles:
    nuclear: int | None = None
    cytoplasm: int | None = None
    markers: list[int] = field(default_factory=list)
    live: int | None = None
    dead: int | None = None
    named: bool = True  # False: generic names (C1/C2), roles are guesses from colour or order
    notes: list[str] = field(default_factory=list)


@dataclass
class Suggestion:
    workflow: str
    name: str
    score: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class Excluded:
    workflow: str
    name: str
    missing: str  # what the image lacks, in words


@dataclass
class Question:
    text: str
    options: list[tuple[str, str]]  # (workflow, option text); the window adds "其他（写一句）"


@dataclass
class Suggestions:
    facts: list[str]
    items: list[Suggestion]
    excluded: list[Excluded]
    question: Question | None = None
    words: str = ""  # the sentence used ("" for none)
    words_workflow: str | None = None  # the workflow the sentence asks for, when understood
    conflict: str = ""  # the sentence asks for a workflow this image cannot run

    def to_log(self) -> dict[str, Any]:
        """What the suggestion log keeps (no pixels, no paths)."""
        return {
            "suggested": [asdict(s) for s in self.items],
            "excluded": [e.workflow for e in self.excluded],
            "asked": self.question is not None,
            "words_workflow": self.words_workflow,
        }


def _named(name: str) -> bool:
    return bool(name.strip()) and not _GENERIC.match(name)


def channel_roles(img: FluoImage) -> Roles:
    """Channel roles from the dye names (``analysis`` patterns), else colour, else order."""
    n = img.n_channels
    names = list(img.names)
    r = Roles(named=all(_named(x) for x in names))
    nuc, cyto, markers = an.guess_roles(img)
    live = next((i for i in range(n) if an._LIVE.search(names[i])), None)
    dead = next((i for i in range(n) if an._DEAD.search(names[i]) and i != live), None)
    if nuc is not None and not an._NUCLEAR.search(names[nuc]) and (nuc in (live, dead)):
        nuc = None  # Calcein + PI kit: the "first channel is nuclear" guess was a dye
    if nuc is not None and n > 1 and not an._NUCLEAR.search(names[nuc]):
        r.notes.append(f"核通道按颜色或顺序猜为 {names[nuc]}（通道名没有核染料）")
    if cyto in (live, dead):
        cyto = None
    r.nuclear, r.cytoplasm, r.live, r.dead = nuc, cyto, live, dead
    r.markers = [i for i in (markers if nuc is not None or cyto is not None else range(n))
                 if i not in (nuc, cyto, live, dead)]  # fmt: skip
    return r


def facts(img: FluoImage, roles: Roles | None = None) -> list[str]:
    """What the metadata settles, one short piece each (the window joins them with " · ")."""
    roles = roles or channel_roles(img)
    role_of = {roles.nuclear: "核", roles.cytoplasm: "胞质/膜", roles.live: "活染料", roles.dead: "死染料"}
    out = [f"{img.n_channels} 通道"] + [f"{nm}：{role_of.get(i, '标记')}" for i, nm in enumerate(img.names)]
    if not roles.named:
        out.append("通道名没有染料名（如 C1/C2），角色是猜的，请核对")
    out.append(f"z-stack {img.z_planes} 层" if img.z_planes > 1 else "单层")
    out.append(f"{img.pixel_size:.3g} µm/px" if img.pixel_size else "像素大小未知")
    o = img.optics or {}
    if o.get("modality"):
        out.append(MODALITY.get(str(o["modality"]), str(o["modality"])))
    if o.get("na"):
        out.append(f"NA {float(o['na']):.2f}")
    return out


def _check(key: str, img: FluoImage, r: Roles) -> tuple[str, list[str]]:
    """("" or what is missing, reasons from the channels) for one workflow."""
    names = img.names
    nm = lambda i: names[i]  # noqa: E731
    non_nuclear = [i for i in range(img.n_channels) if i != r.nuclear]
    if key in ("nuclei", "cells"):
        if r.nuclear is None:
            return "没有核染色通道", []
        why = [f"{nm(r.nuclear)} 是核染色"]
        if key == "cells" and r.cytoplasm is not None:
            why.append(f"有胞质/膜通道 {nm(r.cytoplasm)}")
        return "", why
    if key in ("positivity", "translocation", "spots"):
        if r.nuclear is None:
            return "没有核染色通道", []
        mk = r.markers or [i for i in non_nuclear if i not in (r.live, r.dead)]
        if not mk:
            return "除核染色外没有标记通道", []
        return "", [f"{nm(r.nuclear)} 是核染色", "标记通道：" + "、".join(nm(i) for i in mk)]
    if key == "viability":
        if r.live is None or r.dead is None:
            have = "、".join(nm(i) for i in (r.live, r.dead) if i is not None)
            return "没有活/死染料（如 Calcein + PI）" + (f"，只认出 {have}" if have else ""), []
        return "", [f"有 {nm(r.live)} 和 {nm(r.dead)} 两个通道（活/死染料）"]
    if key == "coloc":
        mk = [i for i in non_nuclear if i not in (r.live, r.dead, r.cytoplasm)]  # two markers (the doc's table)
        if len(mk) < 2:
            return "除核染色外不到两个标记通道", []
        return "", ["两个标记通道：" + "、".join(nm(i) for i in mk[:2])]
    return "未知工作流", []


def suggest(img: FluoImage, words: str = "", *, three_d: bool = False) -> Suggestions:
    """At most three workflows this image can run, ranked, with reasons; see the module doc.
    ``three_d``: the z-stack is analysed in 3D (分析用 → 三维), where spots, colocalisation and
    live/dead cannot run; the window's default is the maximum projection."""
    r = channel_roles(img)
    runnable: dict[str, list[str]] = {}
    excluded: list[Excluded] = []
    for key, wf in an.WORKFLOWS.items():
        missing, why = _check(key, img, r)
        if not missing and three_d and key in NOT_IN_3D:
            missing = NOT_IN_3D_TEXT
        if missing:
            excluded.append(Excluded(key, wf.name, missing))
        else:
            runnable[key] = why
    scores = dict.fromkeys(runnable, 0.0)
    for key in scores:
        scores[key] = _PRIOR.get(key, 0.3)
    if r.live is not None and r.dead is not None and "viability" in scores:
        scores["viability"] = 0.9 if r.named else 0.5  # dye names settle it
    n_marker = len(r.markers)
    if "coloc" in scores and n_marker >= 2:
        scores["coloc"] += 0.1
    if r.cytoplasm is not None and "cells" in scores:
        scores["cells"] += 0.1
    if img.n_channels == 1 and "nuclei" in scores:
        scores["nuclei"] = 0.9  # one channel: counting is what it can do
    choice = workflow_from_words(words, img.names) if (words or "").strip() else None
    conflict = ""
    if choice is not None and choice.workflow:
        if choice.workflow in scores:
            scores[choice.workflow] = 1.0
            runnable[choice.workflow] = [f"描述：{choice.reasons[0]}"] + runnable[choice.workflow]
        else:
            miss = next(e.missing for e in excluded if e.workflow == choice.workflow)
            conflict = f"描述要的是“{an.WORKFLOWS[choice.workflow].name}”，但这张图{miss}"
    ranked = sorted(scores, key=lambda k: (-scores[k], list(an.WORKFLOWS).index(k)))[:MAX_SUGGESTIONS]
    items = [Suggestion(k, an.WORKFLOWS[k].name, round(scores[k], 2), runnable[k]) for k in ranked]
    question = None
    understood = choice is not None and choice.workflow in scores
    if not understood and len(items) >= 2 and items[0].score - items[1].score < CLOSE:
        question = Question(QUESTION_TEXT, [(s.workflow, _OPTION_TEXT[s.workflow]) for s in items])
    return Suggestions(facts(img, r), items, excluded, question, (words or "").strip(),
                       choice.workflow if choice else None, conflict)  # fmt: skip


__all__ = ["Excluded", "Question", "Roles", "Suggestion", "Suggestions", "channel_roles", "facts", "suggest"]
