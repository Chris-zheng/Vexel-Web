"""Every module's result can be run again from its saved record and comes out the same
(docs/review_modularity.md, M1). One shape of record for all: ``engine.provenance.run_record``."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vexel.engine import provenance as prov

pytestmark = pytest.mark.metrology_regression


def _no_models(*_a, **_k):
    raise RuntimeError("no models in this test")


def test_table_digest_ignores_last_bit_noise_but_not_real_changes():
    import pandas as pd

    a = pd.DataFrame({"id": [1, 2], "area": [10.123456789, 3.0], "name": ["x", "y"]})
    b = a.copy()
    b["area"] = b["area"] * (1 + 1e-12)
    c = a.copy()
    c.loc[0, "area"] = 10.13
    assert prov.table_digest(a) == prov.table_digest(b) != prov.table_digest(c)
    assert prov.canonical_digest({"b": 1, "a": [1, 2]}) == prov.canonical_digest({"a": [1, 2], "b": 1})


def test_fluo_result_replays_from_its_record_with_hand_edits(tmp_path, monkeypatch):
    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo import edit, record
    from vexel.packs.fluo.io import from_array, read, write_ome_tiff
    from vexel.synthetic.fluo import NAMES, cells_image

    monkeypatch.setattr("vexel.packs.fluo.models.run", _no_models)
    arr, _ = cells_image(128, 8, seed=4)
    image = write_ome_tiff(tmp_path / "cells.ome.tif", from_array(arr, list(NAMES)))
    img = read(image)
    res = an.run(img, an.workflow_settings("cells", img))
    rec_path = record.save(res, tmp_path / "cells.cells.csv", image_path=image, workflow="cells")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["schema"] == prov.RUN_RECORD_SCHEMA and rec["module"] == "fluo"
    assert rec["inputs"][0]["sha256"] == prov.sha256_file(image) and rec["software"]["vexel"]
    assert rec["settings_sha256"] == prov.canonical_digest(rec["settings"]) and rec["edits"] is None
    rp = record.replay(rec_path)
    assert rp.reproduced and rp.result.summary["cells"] == res.summary["cells"]

    # outlines edited by hand: saved as label images and put back on replay
    ids = sorted(set(np.unique(res.segmentation.cells)) - {0})
    c, n = edit.delete(res.segmentation.cells, res.segmentation.nuclei, [ids[0]])
    edited = an.remeasure(res, c, n, note="one cell deleted")
    rec_path = record.save(edited, tmp_path / "edited.cells.csv", image_path=image, workflow="cells")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert set(rec["edits"]["labels"]) == {"cells", "nuclei"} and (tmp_path / "edited.cells.labels.tif").exists()
    rp = record.replay(rec_path)
    assert rp.reproduced and rp.result.summary["cells"] == res.summary["cells"] - 1

    # a changed record is caught: another setting gives another table
    rec["settings"]["expand"] = rec["settings"]["expand"] + 6
    rec["edits"] = None
    other = tmp_path / "other.cells.summary.json"
    other.write_text(json.dumps(rec), encoding="utf-8")
    assert record.replay(other).differs == ["cells"]

    # the same image moved elsewhere still matches; a changed file does not
    moved = tmp_path / "moved.ome.tif"
    moved.write_bytes(image.read_bytes())
    assert record.replay(rec_path, image=moved).reproduced
    bad = from_array(arr * 1.01, list(NAMES))
    write_ome_tiff(moved, bad)
    assert not record.replay(rec_path, image=moved).image_matches


def test_fluo_command_line_analyze_then_replay(tmp_path, monkeypatch, capsys):
    from vexel.cli import main
    from vexel.packs.fluo.io import from_array, write_ome_tiff
    from vexel.synthetic.fluo import NAMES, cells_image

    monkeypatch.setattr("vexel.packs.fluo.models.run", _no_models)
    arr, _ = cells_image(96, 6, seed=2)
    image = write_ome_tiff(tmp_path / "a.ome.tif", from_array(arr, list(NAMES)))
    assert main(["fluo", "analyze", str(image), "--method", "classical", "--json"]) == 0
    capsys.readouterr()
    summary = tmp_path / "a.ome.cells.summary.json"
    assert main(["fluo", "rerun", str(summary), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["reproduced"] is True
    assert main(["rerun", str(summary), "--json"]) == 0  # the module-independent command
    assert json.loads(capsys.readouterr().out)["module"] == "fluo"


def test_sem_export_replays_from_its_record(tmp_path, capsys):
    from vexel.cli import main
    from vexel.packs.sem import calibrate as semcal
    from vexel.packs.sem import measure_io, record
    from vexel.synthetic.sem import write_sem

    image = tmp_path / "sem.tif"
    write_sem(image, "thermo", seed=3)
    cal = semcal.for_file(image, use_ocr=False)
    ms = measure_io.new_set(image, cal)
    ms.add("line", [(100, 100), (300, 180)])
    ms.add_analysis("particles", None)
    out = measure_io.export_csv(ms, semcal.load_image(image), tmp_path / "m.csv", image_path=image)
    run = tmp_path / "m.run.json"
    assert run in out
    rec = json.loads(run.read_text(encoding="utf-8"))
    assert rec["schema"] == prov.RUN_RECORD_SCHEMA and rec["module"] == "sem"
    assert {"measurements", "auto"} <= set(rec["outputs"]) and rec["inputs"][0]["sha256"] == prov.sha256_file(image)
    assert record.replay(run).reproduced
    assert main(["sem", "rerun", str(run), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["reproduced"] is True
    rec["settings"]["items"][0]["points"][1] = [320.0, 180.0]  # a measurement moved: another table
    run.write_text(json.dumps(rec), encoding="utf-8")
    assert record.replay(run).differs == ["measurements", "summary"]


def test_droplet_run_record_has_the_shared_keys(droplet_dataset, tmp_path):
    from vexel.engine.batch_executor import run_recipe
    from vexel.engine.recipe import Recipe
    from vexel.readers import open_volume

    recipe = Recipe.load("droplet_basic")
    res = run_recipe(recipe, open_volume(droplet_dataset / "droplets.ome.tif"), tmp_path / "run")
    rec = json.loads((res.out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert rec["schema"] == prov.RUN_RECORD_SCHEMA and rec["module"] == "droplet"
    assert rec["settings_sha256"] == recipe.resolve().digest() and rec["software"]["vexel"]
    assert rec["inputs"][0]["sha256"] == prov.sha256_path(droplet_dataset / "droplets.ome.tif")[0]
