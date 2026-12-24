"""The shared preprocessing catalog (``vexel.ops.prep.catalog``) and the form built from it
(``vexel.ui.prep_form``): SEM's steps come from the catalog unchanged, and a form shows and
reads back a step's settings (P4, docs/eval_preprocessing_decon.md)."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_sem_shared_steps_are_the_catalog_entries():
    from vexel.ops.prep import catalog
    from vexel.packs.sem import process as sp

    for name, entry in catalog.CATALOG.items():
        op = sp.OPS[name]
        assert op.params is entry.params and op.label == entry.label and op.role == entry.role
        assert op.func is not None and entry.func is None  # the pack binds its function; the catalog has none
    assert [o.name for o in catalog.ops_for("sem")] == ["background", "denoise", "deconvolve"]
    assert catalog.ops_for("sem", 3) == [] and catalog.ops_for("droplet") == []
    assert isinstance(sp.OPS["line_level"], catalog.Op)  # SEM-only steps use the same description
    assert {p.name: p.unit for p in catalog.CATALOG["background"].params}["size"] == "像素"
    assert sp.Param("model", "模型", "model", "").model_choices()[0][0] == ""  # SEM's extra, not in the catalog
    assert not hasattr(catalog.Param, "model_choices")


def test_catalog_resolve_and_params_model():
    from vexel.ops.prep.catalog import CATALOG, params_model

    op = CATALOG["deconvolve"]
    assert op.resolve({"iterations": "10"})["iterations"] == 10 and op.resolve({})["impl"] == 1
    assert op.fresh() == {"impl": 2}
    with pytest.raises(ValueError):
        op.resolve({"method": "fft"})
    with pytest.raises(ValueError):
        op.resolve({"nope": 1})
    m = params_model("DeconTest", op.params)()
    assert m.impl == 2 and m.method == "rl"


def test_prep_form_shows_and_reads_settings(app):
    from qtpy.QtWidgets import QFormLayout, QWidget

    from vexel.ops.prep.catalog import CATALOG
    from vexel.ui.prep_form import PrepForm

    box = QWidget()
    changes: list[int] = []
    form = PrepForm(QFormLayout(box), on_change=lambda: changes.append(1))
    op = CATALOG["deconvolve"]
    widgets = form.show(op, op.resolve({"method": "wiener", "sigma": 1.5}))
    assert "impl" not in widgets and form.layout.rowCount() == len(op.visible())
    assert widgets["sigma"][1].suffix() == " 像素" and widgets["sigma"][1].decimals() == 2
    assert form.values()["method"] == "wiener" and form.values()["sigma"] == 1.5
    widgets["iterations"][1].setValue(20)
    assert changes and form.values()["iterations"] == 20
    form.clear()
    assert form.layout.rowCount() == 0 and form.widgets == {}
