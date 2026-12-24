"""The shared preprocessing catalog (``vexel.ops.prep.catalog``) and the form built from it
(``vexel.ui.prep_form``): SEM's steps come from the catalog unchanged, fluorescence's
denoising and deconvolution are described there by their analysis-settings keys, and a form
shows and reads back a step's settings (P4 and its follow-up, docs/eval_preprocessing_decon.md)."""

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

    for entry in catalog.ops_for("sem"):
        op = sp.OPS[entry.name]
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


def test_fluo_entries_are_the_analysis_settings():
    """The fluorescence entries name ``Settings`` fields, with its defaults and the choices
    ``fluo.restore`` accepts; the restoration settings outside the catalog are the ones with no
    plain form input (files, channel, objective, measurement switch)."""
    from vexel.ops.prep import catalog
    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo import restore as rs

    ops = catalog.ops_for("fluo")
    assert [o.name for o in ops] == ["fluo_denoise", "fluo_deconvolve"] == [o.name for o in catalog.ops_for("fluo", 3)]
    assert all(o.role == "prep" and o.modules == ("fluo",) and o.func is None for o in ops)
    assert [o.name for o in catalog.ops_for("sem")] == ["background", "denoise", "deconvolve"]  # SEM's list unchanged
    s = an.Settings()
    params = {p.name: p for o in ops for p in o.params}
    assert set(params) == {"denoise", "denoise_strength", "decon", "decon_iterations", "decon_tv", "psf_source"}
    for name, p in params.items():
        assert name in an.Settings.__dataclass_fields__ and p.default == getattr(s, name), name
    choices = {n: tuple(c[0] for c in params[n].choices) for n in ("denoise", "decon", "psf_source")}
    assert choices == {"denoise": rs.DENOISE_METHODS, "decon": rs.DECON_METHODS, "psf_source": rs.PSF_SOURCES}
    assert params["decon_tv"].hidden and not any(p.hidden for n, p in params.items() if n != "decon_tv")
    assert params["decon_iterations"].unit == "次"
    outside = {"flat_path", "register_to", "psf_path", "na", "immersion", "modality", "measure_deconvolved"}
    assert outside <= set(an.Settings.__dataclass_fields__) and not outside & set(params)
    # a recorded settings dict resolves unchanged against the catalog
    rec = an.Settings(denoise="nlm", denoise_strength=2.5, decon="wiener", decon_iterations=12, decon_tv=0.004, psf_source="file").to_dict()
    for o in ops:
        mine = {p.name: rec[p.name] for p in o.params}
        assert o.resolve(mine) == mine
    with pytest.raises(ValueError):
        catalog.CATALOG["fluo_deconvolve"].resolve({"decon": "fft"})
    with pytest.raises(ValueError):
        catalog.CATALOG["fluo_denoise"].resolve({"denoise_strength": 9})


def test_prep_form_inputs_without_a_layout(app):
    """Fluorescence lays the inputs out itself: ``inputs`` makes them as the ② page had them,
    ``set_values`` writes a record back, ``values`` reads them, hidden settings are left out."""
    from vexel.i18n import tr
    from vexel.ops.prep.catalog import CATALOG
    from vexel.ui.prep_form import PrepForm

    den, dec = PrepForm(), PrepForm()
    d = den.inputs(CATALOG["fluo_denoise"])
    spin = d["denoise_strength"][1]
    assert (spin.minimum(), spin.maximum(), spin.singleStep(), spin.decimals(), spin.value()) == (0.2, 5.0, 0.1, 2, 1.0)
    assert spin.suffix() == "" and spin.toolTip() == tr("降噪强度：高斯、中值为像素半径，非局部均值为噪声水平的倍数")
    combo = d["denoise"][1]
    assert [combo.itemData(i) for i in range(combo.count())] == ["none", "gaussian", "median", "nlm"] and combo.currentData() == "none"
    w = dec.inputs(CATALOG["fluo_deconvolve"])
    assert list(w) == ["decon", "decon_iterations", "psf_source"]  # decon_tv: hidden
    it = w["decon_iterations"][1]
    assert (it.minimum(), it.maximum(), it.value(), it.suffix()) == (1, 200, 30, tr(" 次"))
    assert w["psf_source"][1].toolTip() == ""
    dec.set_values({"decon": "rl", "decon_iterations": 55, "psf_source": "file", "decon_tv": 0.01, "na": 1.4})
    assert dec.values() == {"decon": "rl", "decon_iterations": 55, "psf_source": "file"}
    den.set_values({"denoise": "unknown", "denoise_strength": 3})
    assert den.values() == {"denoise": "none", "denoise_strength": 3.0}
    assert den.layout is None and den.clear() == {}
