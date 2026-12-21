"""The module contract (docs/review_modularity.md, M2): what every ready module provides, checked
the same way for each. A new module (TEM, ...) is connected when this file passes for it."""

from __future__ import annotations

import inspect
import json

import pytest

from vexel import modules
from vexel.engine import provenance as prov

READY = [m for m in modules.MODULES if m.ready]
REQUIRED = ("window", "detect", "reader", "replay", "sample", "settings_schema", "batch_metrics", "image_report")


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    out = {}
    for m in READY:
        folder = tmp_path_factory.mktemp(f"sample_{m.id}")
        out[m.id] = modules.resolve(m.sample)(folder)
    return out


@pytest.mark.parametrize("m", READY, ids=lambda m: m.id)
def test_module_declares_every_part(m):
    missing = [f for f in REQUIRED if not getattr(m, f) and not (f == "image_report" and m.report)]
    assert not missing, f"{m.id} lacks {missing}"
    assert "image" in inspect.signature(modules.resolve(m.replay)).parameters  # the image if it has moved
    schema = modules.resolve(m.settings_schema)()
    assert schema.get("properties"), f"{m.id}: settings schema has no fields"
    assert m.op_prefixes and m.packs


@pytest.mark.parametrize("m", READY, ids=lambda m: m.id)
def test_module_recognises_and_opens_its_own_sample(m, samples):
    path = samples[m.id]
    scores = {o.id: modules.resolve(o.detect)(path) for o in READY if o.detect}
    assert scores[m.id] >= 0.5 and scores[m.id] == max(scores.values()), scores
    assert modules.resolve(m.reader)(path) is not None


@pytest.mark.parametrize("m", READY, ids=lambda m: m.id)
def test_module_recipe_runs_and_replays_in_the_engine(m, samples, tmp_path, monkeypatch):
    """A built-in recipe of the module runs in the engine on its sample (batch, hot folder, API),
    writes the shared run record, and the run replays to the same result."""
    from vexel.engine.batch_executor import run_recipe
    from vexel.engine.recipe import Recipe
    from vexel.engine.rerun import replay_run
    from vexel.packs import builtin_recipes
    from vexel.readers import open_volume

    monkeypatch.setattr("vexel.packs.fluo.models.available", lambda mid: (False, "not in this test"))
    mine = sorted(n for n, text in builtin_recipes().items() if modules.for_recipe(json.loads(text)).id == m.id)
    assert mine, f"{m.id} has no built-in recipe"
    preferred = {"droplet": "droplet_basic", "sem": "sem_particles", "fluo": "fluo_cells"}.get(m.id, mine[0])
    res = run_recipe(Recipe.load(preferred), open_volume(samples[m.id]), tmp_path / "run", report=False)
    assert res.status == "completed"
    rec = json.loads((res.out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert rec["schema"] == prov.RUN_RECORD_SCHEMA and rec["module"] == m.id
    assert replay_run(res.out_dir).reproduced
    from vexel.cli import main

    assert main(["rerun", str(res.out_dir), "--json"]) == 0  # one command for any module's record
