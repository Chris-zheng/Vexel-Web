"""SEM workflow suggestions from the probe and the metadata (rule layer, no Qt, no cloud model)."""

import json

import numpy as np
import pytest

from vexel.packs.sem.recognize import KINDS, SemFingerprint
from vexel.packs.sem.suggest import from_plan, image_type, log_record, suggest, words_match


def _fp(kind, scores, evidence=None, confidence=None, notes=None):
    full = dict.fromkeys(KINDS, 0.0) | scores
    return SemFingerprint(kind=kind, confidence=confidence if confidence is not None else max(full.values()), scores=full,
                          evidence=evidence or {k: [f"{k} 的依据"] for k, v in scores.items() if v > 0}, shape=(400, 500),
                          notes=notes or [])  # fmt: skip


def _keys(s):
    return [i.workflow for i in s.items]


class _Cal:
    pixel_size, confirmed, source, vendor = 2e-9, True, "metadata", "thermo_fisher"
    metadata = {"vendor": "thermo_fisher", "detector": "ETD", "voltage": 5000.0, "tilt": 0.0}


def test_sure_probe_suggests_its_type_first_with_evidence():
    s = suggest(_fp("holes", {"holes": 1.0, "particles": 0.6}))
    assert _keys(s) == ["holes", "particles"] and s.question is None
    assert s.items[0].reasons[0] == "holes 的依据" and "识别把握 1.00" in s.items[0].reasons


def test_at_most_three():
    s = suggest(_fp("unknown", {"lines": 0.5, "layers": 0.45, "holes": 0.4, "particles": 0.3}))
    assert len(s.items) == 3 and _keys(s) == ["lines", "layers", "holes"]


def test_unknown_asks_one_question_in_the_persons_words():
    fp = _fp("unknown", {"lines": 0.5, "layers": 0.45}, notes=["无法确定图像类型：线条与间隔 0.50、截面层叠 0.45。请选择测量方法"])
    s = suggest(fp)
    assert s.question is not None and [w for w, _ in s.question.options] == ["lines", "layers"]
    assert dict(s.question.options)["layers"] == "各层的厚度"
    assert s.warning.startswith("无法确定图像类型")


def test_close_scores_ask_even_when_a_kind_was_named():
    s = suggest(_fp("lines", {"lines": 0.8, "layers": 0.7}))
    assert s.question is not None


def test_evidence_against_a_type_is_listed_not_recommended():
    fp = _fp("layers", {"layers": 1.0}, evidence={"layers": ["水平条带"], "lines": ["有一个方向的周期成分，但剖面重复得不规则"]})
    s = suggest(fp)
    assert _keys(s) == ["layers"]
    assert [(e.workflow, e.missing) for e in s.excluded] == [("lines", "有一个方向的周期成分，但剖面重复得不规则")]


def test_low_scores_are_not_suggested():
    s = suggest(_fp("other", {"other": 0.6, "particles": 0.1}))
    assert _keys(s) == [] and s.question is None


def test_appearance_picks_the_particle_workflow():
    s = suggest(_fp("particles", {"particles": 0.9}), preset="particles_rim", preset_why="颗粒亮边暗心")
    assert _keys(s) == ["particles_rim"] and s.items[0].reasons[0] == "颗粒亮边暗心"


def test_appearance_alone_makes_particles_a_candidate():
    s = suggest(_fp("unknown", {"lines": 0.3}), preset="particles_edge", preset_why="颗粒整颗亮")
    assert "particles_edge" in _keys(s)


@pytest.mark.parametrize("words,key", [("测线宽和 LER", "lines"), ("接触孔孔径", "holes"), ("统计颗粒粒径", "particles"),
                                       ("膜厚", "layers"), ("侧壁角", "profile"), ("针尖曲率半径", "tip"), ("孔隙率", "pores"),
                                       ("纤维直径", "fibres")])  # fmt: skip
def test_sentence_uses_the_planners_goal_matching(words, key):
    s = suggest(_fp("unknown", {"lines": 0.5, "layers": 0.45}), words)
    assert _keys(s)[0] == key and s.question is None and s.words_workflow == key
    assert s.items[0].reasons[0].startswith("描述：提到")
    assert words_match(words)[0] == key


def test_sentence_against_a_sure_probe_is_pointed_out():
    s = suggest(_fp("holes", {"holes": 1.0}), "测线宽")
    assert _keys(s)[0] == "lines" and "接触孔阵列" in s.conflict


def test_sentence_not_understood_keeps_the_question():
    s = suggest(_fp("unknown", {"lines": 0.5, "layers": 0.45}), "随便看看")
    assert s.words_workflow is None and s.question is not None


def test_only_offered_workflows_are_suggested():
    s = suggest(_fp("unknown", {"lines": 0.5, "layers": 0.45}), available=["holes", "layers"])
    assert _keys(s) == ["layers"]


def test_facts_from_the_metadata():
    s = suggest(_fp("holes", {"holes": 1.0}), cal=_Cal())
    text = " · ".join(s.facts)
    assert "500×400 像素" in text and "2 nm/像素 · 仪器元数据 · 已确认" in text and "二次电子像（SE）" in text and "5 kV" in text
    assert "Thermo Fisher" in text and "倾转" not in text
    assert "未标定" in " ".join(suggest(_fp("holes", {"holes": 1.0})).facts)


@pytest.mark.parametrize("det,kind", [("ETD", "SE"), ("TLD", "SE"), ("InLens", "SE"), ("SE2", "SE"), ("CBS", "BSE"), ("vCD", "BSE"),
                                      ("BSD", "BSE"), ("", None), ("Camera", None)])  # fmt: skip
def test_image_type_from_the_detector(det, kind):
    t = image_type(det)
    assert (t is None) if kind is None else (f"（{kind}）" in t)


def test_log_record_has_no_paths_or_pixels():
    s = suggest(_fp("holes", {"holes": 1.0}), cal=_Cal())
    rec = log_record(s, _fp("holes", {"holes": 1.0}), _Cal())
    text = json.dumps(rec, ensure_ascii=False)
    assert rec["kind"] == "holes" and rec["suggested"][0]["workflow"] == "holes" and rec["image_type"] == "二次电子像（SE）"
    assert "/" not in text.replace("/像素", "") and "pixels" not in rec


def test_from_a_real_probe():
    from vexel.packs.sem.plan import make_plan
    from vexel.synthetic.sem import hole_array

    img, _ = hole_array(seed=1)
    s = from_plan(make_plan(np.clip(img, 0, 1), trial_run=False, models=False))
    assert _keys(s)[0] == "holes" and s.question is None
    assert from_plan(None).items == []
