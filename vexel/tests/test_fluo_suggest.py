"""Workflow suggestions from channel metadata (rule layer, no cloud model)."""

import numpy as np
import pytest

from vexel.packs.fluo.io import from_array
from vexel.packs.fluo.suggest import suggest


def _img(names):
    return from_array(np.random.default_rng(0).random((len(names), 32, 32)).astype(np.float32), names)


def _keys(s):
    return [i.workflow for i in s.items]


def _out(s):
    return {e.workflow for e in s.excluded}


def test_calcein_pi_suggests_viability_first():
    s = suggest(_img(["Calcein", "PI"]))
    assert _keys(s)[0] == "viability"
    assert any("Calcein" in r and "PI" in r for r in s.items[0].reasons)
    assert len(s.items) <= 3


def test_no_live_dead_dyes_excludes_viability():
    s = suggest(_img(["DAPI", "AF488"]))
    assert "viability" in _out(s) and "coloc" in _out(s)
    assert set(_keys(s)) <= {"nuclei", "cells", "positivity", "translocation", "spots"}


def test_two_markers_allow_coloc():
    s = suggest(_img(["DAPI", "AF488", "AF594"]), "共定位")
    assert _keys(s)[0] == "coloc" and s.question is None


def test_single_channel_only_nuclei_like():
    s = suggest(_img(["DAPI"]))
    assert _keys(s)[0] == "nuclei"
    assert {"positivity", "translocation", "spots", "viability", "coloc"} <= _out(s)


@pytest.mark.parametrize("words,key", [("数细胞核", "nuclei"), ("每个细胞的强度", "cells"), ("阳性比例", "positivity"),
                                       ("NF-kB 入核", "translocation"), ("γH2AX foci", "spots")])
def test_sentence_decides_among_runnable(words, key):
    s = suggest(_img(["DAPI", "AF488"]), words)
    assert _keys(s)[0] == key and s.question is None


def test_sentence_conflict_is_reported():
    s = suggest(_img(["DAPI", "AF488"]), "共定位")
    assert s.conflict and "coloc" not in _keys(s)


def test_generic_names_flagged_and_question_asked():
    s = suggest(_img(["C1", "C2"]))
    assert any("C1/C2" in f for f in s.facts)
    assert "viability" in _out(s)
    assert s.question is not None and len(s.question.options) == len(s.items)


def test_facts_from_metadata():
    img = _img(["DAPI", "AF488"])
    img.pixel_size, img.z_planes, img.optics = 0.1, 12, {"modality": "confocal", "na": 1.4}
    f = suggest(img).facts
    assert any("z-stack 12" in x for x in f) and "共聚焦" in f and any("0.1 µm/px" in x for x in f)


ALL = {"nuclei", "cells", "positivity", "translocation", "spots", "viability", "coloc"}


@pytest.mark.parametrize("names,runnable", [
    (["DAPI"], {"nuclei", "cells"}),
    (["DAPI", "GFP"], {"nuclei", "cells", "positivity", "translocation", "spots"}),
    (["DAPI", "Actin", "GFP"], {"nuclei", "cells", "positivity", "translocation", "spots"}),  # one marker: no coloc
    (["DAPI", "AF488", "AF594"], ALL - {"viability"}),
    (["Calcein", "PI"], {"viability"}),  # a two-colour kit: no nuclear stain
    (["Hoechst", "Calcein", "PI"], {"nuclei", "cells", "viability"}),  # the dyes are not markers
    (["Hoechst", "Calcein-AM", "EthD-1", "Cy5"], {"nuclei", "cells", "positivity", "translocation", "spots", "viability"}),
    (["GFP", "mCherry"], {"nuclei", "cells", "positivity", "translocation", "spots"}),  # nucleus guessed from order
    (["C1", "C2"], {"nuclei", "cells", "positivity", "translocation", "spots"}),  # C1 blue by order: guessed nucleus
    (["C1", "C2", "C3"], ALL - {"viability"}),
    (["Ch1"], {"nuclei", "cells"}),
])  # fmt: skip
def test_filter_by_channel_needs(names, runnable):
    s = suggest(_img(names))
    assert {e.workflow for e in s.excluded} == ALL - runnable
    assert set(_keys(s)) <= runnable and len(s.items) == min(3, len(runnable))
    assert all(e.missing for e in s.excluded) and all(i.reasons for i in s.items)


def test_generic_names_are_marked_as_guesses():
    s = suggest(_img(["C1", "C2"]))
    assert not any("猜" in f for f in suggest(_img(["DAPI", "GFP"])).facts)
    assert any("猜" in f for f in s.facts)


def test_log_keeps_no_paths_and_can_be_off(tmp_path, monkeypatch):
    from vexel.core import suggestion_log
    from vexel.core.config import set_config

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path))
    rec = suggest(_img(["DAPI", "GFP"])).to_log()
    p = suggestion_log.append("fluo", {**rec, "path": "/data/x.tif", "nested": {"source": "/data", "ok": 1}})
    assert p == tmp_path / "suggestions.jsonl"
    (line,) = suggestion_log.read("fluo")
    assert "path" not in line and line["nested"] == {"ok": 1} and line["suggested"][0]["reasons"]
    set_config(suggestion_log.CONFIG_KEY, False)
    assert suggestion_log.append("fluo", rec) is None and len(suggestion_log.read()) == 1


@pytest.mark.parametrize("modality,text", [("multiphoton", "双光子"), ("confocal", "共聚焦"), ("widefield", "宽场"),
                                           ("spinning_disk", "转盘共聚焦"), ("lightsheet", "光片")])
def test_modality_in_words(modality, text):
    img = _img(["DAPI", "GFP"])
    img.optics = {"modality": modality}
    assert text in suggest(img).facts


def test_3d_analysis_excludes_what_run_3d_refuses():
    img = _img(["Hoechst", "Calcein", "PI", "AF488", "AF594"])
    s = suggest(img, three_d=True)
    out = {e.workflow: e.missing for e in s.excluded}
    assert {"spots", "coloc", "viability"} <= set(out) and all("三维" in out[k] for k in ("spots", "coloc", "viability"))
    assert not {"spots", "coloc", "viability"} & set(_keys(s))
    assert "viability" not in {e.workflow for e in suggest(img).excluded}  # projected (the default): it can run
