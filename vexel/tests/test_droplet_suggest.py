"""Droplet recipe suggestions from the planner's probe (rule layer, no Qt, no cloud model)."""

import json

import pytest

from vexel.agent.probe import ChannelStats, Fingerprint
from vexel.packs.droplet.suggest import draft_for, log_record, suggest


def _ch(i, name=None, spots=0.0, objects=7.0, diameter=30.0):
    return ChannelStats(index=i, name=name, p1=0, p50=100, p99=200, skewness=0, bimodality=2, noise=2, snr=50, static_fraction=0.6,
                        moving_fraction=0.3, flow_px=(0.0, 8.0), jitter_px=0, objects_per_frame=objects, object_diameter_px=diameter,
                        object_circularity=0.95, spots_per_object=spots, spot_stability=1.0)  # fmt: skip


def _fp(spots=0.0, fluo=False, objects=7.0):
    chans = [_ch(0, "brightfield", spots, objects)] + ([_ch(1, "FAM", objects=0.0)] if fluo else [])
    return Fingerprint(source="/data/run.tif", reader="tiff", shape={"T": 200, "C": len(chans), "Z": 1, "Y": 256, "X": 768}, dtype="uint16",
                       calibrated=True, pixel_size=2.0, space_unit="µm", frame_interval_s=0.001, channels=chans, droplet_channel=0,
                       fluorescence_channel=1 if fluo else None, flow_axis="x")  # fmt: skip


def _keys(s):
    return [i.workflow for i in s.items]


def _out(s):
    return {e.workflow for e in s.excluded}


def test_plain_droplets_suggest_size_and_exclude_fluorescence():
    s = suggest(_fp())
    assert _keys(s) == ["size", "cells"] and s.question is None
    assert _out(s) == {"fluo", "fluo_cells"} and "没有荧光通道" in s.excluded[0].missing
    assert "0.00" in s.items[0].reasons[0]


def test_cells_seen_suggest_counting_first():
    s = suggest(_fp(spots=1.2))
    assert _keys(s)[0] == "cells" and "1.20" in s.items[0].reasons[0]


def test_fluorescence_channel_suggests_the_fluorescence_recipes():
    s = suggest(_fp(fluo=True))
    assert _keys(s)[0] == "fluo" and len(s.items) == 3 and not s.excluded
    assert any("通道 2（FAM）" in r for r in s.items[0].reasons)
    assert any("荧光：通道 2（FAM）" == f for f in s.facts)


def test_borderline_spots_ask_one_question():
    s = suggest(_fp(spots=0.12))
    assert s.question is not None and {w for w, _ in s.question.options} == {"size", "cells"}
    assert suggest(_fp(spots=0.12), "数每个液滴里的细胞").question is None


@pytest.mark.parametrize("words,key", [("数每个液滴里的细胞", "cells"), ("不数细胞，只看尺寸", "size"), ("包裹率", "cells")])
def test_sentence_through_the_planners_goal(words, key):
    s = suggest(_fp(spots=0.12), words)
    assert _keys(s)[0] == key and s.words_workflow == key and s.items[0].reasons[0].startswith("描述：")


def test_sentence_with_fluorescence_and_cells():
    s = suggest(_fp(spots=1.0, fluo=True), "数细胞并判读阳性")
    assert _keys(s)[0] == "fluo_cells"
    s = suggest(_fp(spots=1.0, fluo=True), "不看荧光")
    assert _keys(s)[0] == "cells"


def test_fluorescence_asked_without_a_channel_is_a_conflict():
    s = suggest(_fp(), "判读阴阳性")
    assert s.conflict and _keys(s)[0] == "size"


def test_no_droplets_warns():
    s = suggest(_fp(objects=0.0))
    assert "画笔训练" in s.warning


def test_draft_for_fills_the_planners_settings():
    fp = _fp(spots=0.0, fluo=True)
    fp.flow_axis = "y"
    plan = draft_for(fp, "fluo_cells")
    assert plan.base == "droplet_fluorescence_encapsulation" and plan.overrides == {"droplets.flow_axis": "y"}
    assert plan.status == "draft" and not plan.attempts and plan.reasons[0] == "按建议选择：包裹 + 荧光"


def test_log_record_has_no_paths():
    s = suggest(_fp(spots=1.2))
    rec = log_record(s, _fp(spots=1.2))
    assert rec["probe"]["spots_per_object"] == 1.2 and rec["suggested"][0]["workflow"] == "cells"
    assert "/data" not in json.dumps(rec)


def test_tracker_logs_the_choice_and_a_later_change(tmp_path, monkeypatch):
    from vexel.core import suggestion_log

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path))
    t = suggestion_log.Tracker("droplet")
    t.offered("a", {"suggested": [{"workflow": "cells"}, {"workflow": "size"}]})
    t.chosen("b", "size")  # other data: not this suggestion's
    assert suggestion_log.read() == []
    t.chosen("a", "size", "suggestion")
    t.chosen("a", "size")  # the same again: nothing new
    t.chosen("a", "cells", after_run=True)
    first, change = suggestion_log.read("droplet")
    assert (first["chosen"], first["via"], first["rank"]) == ("size", "suggestion", 2)
    assert change["event"] == "changed" and (change["from"], change["to"], change["after_run"]) == ("size", "cells", True)
    t.reset()
    t.chosen("a", "size")
    assert len(suggestion_log.read()) == 2
