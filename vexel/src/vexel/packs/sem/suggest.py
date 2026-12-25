"""Workflow suggestions for an SEM image: the probe, the metadata and rules, no cloud model.

Design: ``docs/eval_ai_workflow_suggestion.md`` section 4, as for fluorescence
(``packs/fluo/suggest.py``). What the file's metadata settles (size, calibration, instrument,
detector, i.e. secondary or backscattered electrons) is stated as facts. The offline probe
(``recognize.probe``) scores each image type with the evidence behind the score; the types it
scored are the candidates, at most three, ranked by that score, each with its evidence as the
reasons. For particles, how the particles look (``appearance.recommendation``, the source of
the tiles' 推荐 tag) picks the particle workflow. Types the evidence speaks against are listed
as not recommended with that evidence (they can still be picked).

A sentence decides the intent through the same matching as "✦ 用文字描述" (``plan.GOALS`` /
``plan.goal_recipe``); no second set of keywords. When the sentence asks for one type and the
probe is sure of another, that is said (the sentence still wins, as in the planner).

When the probe says it cannot tell (``unknown``: no type scores ``MIN_SCORE`` and ``MIN_MARGIN``
over the next) or the top two are close, and there is no sentence, one multiple-choice question
is returned instead of a guess.

Pure Python (no Qt); text is Chinese, the window translates.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from vexel.core.suggestions import MAX_SUGGESTIONS, Excluded, Question, Suggestion, Suggestions
from vexel.packs.sem.analysis import PRESETS
from vexel.packs.sem.plan import GOALS, goal_recipe
from vexel.packs.sem.recognize import KIND_NAMES, MIN_MARGIN, MIN_SCORE, RECIPE_OF, SemFingerprint

MIN_SHOW = 0.2  # a type the probe scored lower than this is not suggested
SURE = 0.7  # the probe this sure of another type: a sentence asking for something else is pointed out

QUESTION_TEXT = "这张图你想测什么？"
# the question's options, in the person's words (by recipe; a particle workflow shares "particles")
_OPTION_TEXT = {
    "lines": "线宽、间距或线边缘粗糙度", "holes": "孔的直径、圆度和间距", "particles": "颗粒的粒径和数量",
    "layers": "各层的厚度", "profile": "截面的高度、宽度和侧壁角", "tip": "尖端的曲率半径和锥角",
    "pores": "孔隙率和孔的大小", "fibres": "纤维直径和取向", "traces": "导线或走线的宽度", "nested": "细胞和细胞核 · 核/质比",
}  # fmt: skip

# detector names in instrument metadata, to the image type they give
_BSE = re.compile(r"BSE|BSD|CBS|vCD|\bABS\b|AsB|EsB|backscatter|背散射", re.I)
_SE = re.compile(r"\bSE\d?\b|ETD|TLD|In-?lens|InLens|Everhart|二次电子|\bSE\(", re.I)


def image_type(detector: str | None) -> str | None:
    """Secondary or backscattered electrons, from the detector's name; None when unknown."""
    d = (detector or "").strip()
    if not d:
        return None
    if _BSE.search(d):
        return "背散射电子像（BSE）"
    if _SE.search(d):
        return "二次电子像（SE）"
    return None


def facts(fp: SemFingerprint | None, cal: Any = None, meta: dict[str, Any] | None = None) -> list[str]:
    """What the metadata settles, one short piece each (the window joins them with " · ")."""
    from vexel.packs.sem.calibrate import format_length
    from vexel.packs.sem.metadata import VENDOR_NAMES

    out: list[str] = []
    if fp is not None:
        rows, cols = fp.shape
        out.append(f"{cols}×{rows} 像素")
    px = getattr(cal, "pixel_size", None)
    if px:
        state = "已确认" if getattr(cal, "confirmed", False) else "待确认"
        src = {"metadata": "仪器元数据", "databar": "信息栏比例尺", "manual": "手动"}.get(getattr(cal, "source", ""), "")
        out.append(f"{format_length(px)}/像素 · {src} · {state}" if src else f"{format_length(px)}/像素 · {state}")
    else:
        out.append("未标定：结果以像素为单位")
    meta = meta or (getattr(cal, "metadata", None) or {})
    vendor = meta.get("vendor") or getattr(cal, "vendor", None)
    if vendor:
        out.append(VENDOR_NAMES.get(vendor, vendor))
    kind = image_type(meta.get("detector"))
    if kind:
        out.append(kind)
    elif meta.get("detector"):
        out.append(f"探测器 {meta['detector']}")
    if meta.get("voltage"):
        out.append(f"{float(meta['voltage']) / 1000:g} kV")
    if meta.get("tilt"):
        out.append(f"样品台倾转 {float(meta['tilt']):g}°")
    if fp is not None:
        if fp.kind == "unknown":
            out.append("图像类型无法确定")
        elif fp.kind == "other":
            out.append("图像不属于已有的测量类型")
        else:
            out.append(f"图像识别为“{KIND_NAMES[fp.kind]}”（把握 {fp.confidence:.2f}）")
    return out


def words_match(words: str) -> tuple[str, str] | None:
    """(recipe, the words that named it) through the planner's goal matching (``plan.GOALS``)."""
    recipe = goal_recipe(words)
    if recipe is None:
        return None
    m = next(rx.search(words) for name, rx in GOALS if name == recipe)
    return recipe, (m.group(0) if m else recipe)


def _preset_for(recipe: str, preset: str | None, available: set[str]) -> str | None:
    """The workflow (a preset key) for a recipe: the appearance's particle workflow for particles."""
    if recipe == "particles" and preset in available and PRESETS[preset].recipe == "particles":
        return preset
    return recipe if recipe in available else next((k for k in PRESETS if k in available and PRESETS[k].recipe == recipe), None)


def suggest(fp: SemFingerprint | None, words: str = "", *, available: Iterable[str] | None = None, preset: str | None = None,
            preset_why: str = "", cal: Any = None, meta: dict[str, Any] | None = None) -> Suggestions:  # fmt: skip
    """At most three workflows (preset keys) for this image, ranked, with reasons; see the module doc.

    ``fp``: the probe's fingerprint (None: not recognised, e.g. too small); ``available``: the
    workflows the window offers (its tiles; default every preset); ``preset``/``preset_why``:
    the particle workflow the appearance points to and why (``SemPlan.preset`` and its reason);
    ``cal``/``meta``: the calibration and the instrument metadata (for the facts)."""
    avail = set(PRESETS if available is None else available)
    scores: dict[str, float] = {}
    reasons: dict[str, list[str]] = {}
    excluded: list[Excluded] = []
    kind_scores = dict(fp.scores) if fp is not None else {}
    for kind, sc in sorted(kind_scores.items(), key=lambda kv: -kv[1]):
        recipe = RECIPE_OF.get(kind)
        key = _preset_for(recipe, preset, avail) if recipe else None
        if key is None:
            continue
        ev = (fp.evidence.get(kind) if fp is not None else None) or []
        if sc >= MIN_SHOW:
            scores[key] = sc
            reasons[key] = ev[:2] + [f"识别把握 {sc:.2f}"]
        elif ev:
            excluded.append(Excluded(key, PRESETS[key].label, ev[0]))
    if preset in avail and PRESETS[preset].recipe == "particles":
        # the appearance is clear (plan.by_appearance): particles even when the probe could not place the image
        if preset not in scores:
            scores[preset] = max(kind_scores.get("particles", 0.0), MIN_SCORE)
            reasons[preset] = []
            excluded = [e for e in excluded if e.workflow != preset]
        if preset_why:
            reasons[preset].insert(0, preset_why)
    match = words_match(words) if (words or "").strip() else None
    wanted = _preset_for(match[0], preset, avail) if match else None
    conflict = ""
    if match and wanted is not None:
        scores[wanted] = 1.0
        reasons[wanted] = [f"描述：提到“{match[1]}”"] + reasons.get(wanted, [])
        excluded = [e for e in excluded if e.workflow != wanted]
        if fp is not None and fp.recipe not in (None, match[0]) and fp.confidence >= SURE:
            conflict = f"描述要测“{PRESETS[wanted].label}”，但图像识别为“{KIND_NAMES[fp.kind]}”（把握 {fp.confidence:.2f}）：按描述填入，请核对"
    order = list(PRESETS)
    ranked = sorted(scores, key=lambda k: (k != wanted, -scores[k], order.index(k)))[:MAX_SUGGESTIONS]  # the sentence's first
    items = [Suggestion(k, PRESETS[k].label, round(scores[k], 2), reasons[k]) for k in ranked]
    question = None
    unsure = fp is None or fp.kind == "unknown" or (len(items) >= 2 and items[0].score - items[1].score < MIN_MARGIN)
    if wanted is None and items and unsure:
        question = Question(QUESTION_TEXT, [(s.workflow, _OPTION_TEXT.get(PRESETS[s.workflow].recipe, PRESETS[s.workflow].label)) for s in items])
    warning = ""
    if fp is not None and fp.kind == "unknown" and fp.notes:
        warning = fp.notes[0]  # 无法确定图像类型：… (the candidates and their scores)
    excluded = [e for e in excluded if e.workflow not in scores]
    return Suggestions(facts(fp, cal, meta), items, excluded, question, (words or "").strip(), wanted, conflict, warning)


def from_plan(plan: Any, words: str = "", **kwargs: Any) -> Suggestions:
    """``suggest`` from a plan made without trial or models (``make_plan(trial_run=False, models=False)``,
    what the 推荐 tag runs): its fingerprint and the appearance's workflow."""
    fp = getattr(plan, "fingerprint", None) if plan is not None else None
    preset = getattr(plan, "preset", None) if plan is not None else None
    why = plan.reasons[-1] if preset and plan.reasons else ""  # by_appearance adds its reason last (as the 推荐 tag reads it)
    return suggest(fp, words, preset=preset, preset_why=why, **kwargs)


def log_record(s: Suggestions, fp: SemFingerprint | None, cal: Any = None, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the suggestion log keeps for one SEM suggestion: no pixels, no paths."""
    meta = meta or (getattr(cal, "metadata", None) or {})
    rec: dict[str, Any] = {"calibrated": bool(getattr(cal, "pixel_size", None)), "vendor": meta.get("vendor") or getattr(cal, "vendor", None),
                           "image_type": image_type(meta.get("detector")), "with_words": bool(s.words)}  # fmt: skip
    if fp is not None:
        rec.update(shape=list(fp.shape), kind=fp.kind, confidence=round(fp.confidence, 3), scores=fp.scores,
                   probe={"coherence": round(fp.coherence, 3), "period_px": fp.period_px and round(fp.period_px, 1), "polarity": fp.polarity,
                          "snr": round(fp.snr, 1), "noise": round(fp.noise, 4), "stripes": round(fp.stripes, 2), "gradient": round(fp.gradient, 3),
                          "objects": fp.objects.get("count"), "diameter_px": fp.objects.get("diameter") and round(fp.objects["diameter"], 1)})  # fmt: skip
    return rec | s.to_log()


__all__ = ["QUESTION_TEXT", "facts", "from_plan", "image_type", "log_record", "suggest", "words_match"]
