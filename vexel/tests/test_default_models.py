"""The standard models: never overwritten, removed or replaced as the default by what a person trains
(``vexel.runtime.defaults``)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from vexel.runtime import defaults as D
from vexel.runtime import model_store as store


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Models folder with a stand-in for the standard particle model and a newer one trained by somebody."""
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path))
    monkeypatch.setattr(store, "supported", lambda: None)
    for ref, sha in ((D.STANDARD[0].ref, D.STANDARD[0].sha256), ("vexel-sem-particles@zz-newest", "00"), ("user-sem-particles@sem-particles-ui-20270101-000000", "11"),
                     ("vexel-sem-particles@sem-particles-ui-20261207-223933", "22")):  # fmt: skip
        mid, ver = ref.split("@")
        folder = store.models_dir() / mid / ver
        folder.mkdir(parents=True)
        (folder / "model.onnx").write_bytes(b"weights of " + ref.encode())
        (folder / "best.pt").write_bytes(b"checkpoint of " + ref.encode())
        card = {"id": mid, "version": ver, "task": "segment.instances", "framework": "onnx", "license": "x", "file": "model.onnx", "sha256": sha,
                "output": {"heads": ["particles"]}}  # fmt: skip
        (folder / "card.json").write_text(json.dumps(card), encoding="utf-8")
    return tmp_path


def test_default_is_the_named_model_not_the_newest(home):
    from vexel.ui import train_panel as tp

    std = D.STANDARD[0].ref
    assert store.with_head("particles")[-1].ref != std  # by name, others come last
    assert D.default_model("particles") == std == tp.model_in_use() and tp.my_model() is None
    assert tp.base_for("particles")[0] == std  # training starts from it, not from somebody's model
    mine = "user-sem-particles@sem-particles-ui-20270101-000000"
    assert tp.base_for("particles", hint=f"model: {mine}")[0] == mine  # unless the person used that one
    assert tp.enable(mine) and tp.model_in_use() == mine and D.default_model("particles") == std
    assert tp.disable(mine) is None and tp.model_in_use() == std
    assert not tp.enable(std) and tp.status(std) == "标准模型"
    assert tp.enable("vexel-sem-particles@zz-newest") and tp.model_in_use() == "vexel-sem-particles@zz-newest"  # an imported one, chosen


def test_models_older_versions_switched_in_by_themselves_do_not_count(home):
    from vexel.ui import train_panel as tp

    old = "vexel-sem-particles@sem-particles-ui-20261207-223933"
    tp.history_path().parent.mkdir(parents=True, exist_ok=True)
    tp.history_path().write_text(json.dumps([{"ref": old, "enabled": True, "test": None}]), encoding="utf-8")
    assert tp.model_in_use() == D.STANDARD[0].ref and tp.status(old) == "自己训练的"
    assert D.is_user_model(old) and D.is_user_model("user-x@1") and not D.is_user_model(D.STANDARD[0].ref)


def test_standard_model_cannot_be_overwritten_or_removed(home, tmp_path, monkeypatch):
    from vexel.train.roi_finetune import RoiTrainConfig, finetune_from_rois

    s = D.STANDARD[0]
    mid, ver = s.ref.split("@")
    weights = store.models_dir() / mid / ver / "model.onnx"
    before = weights.read_bytes()
    with pytest.raises(store.ImportError_, match="标准模型"):
        store.remove(s.ref)
    other = tmp_path / "other"
    other.mkdir()
    raw = json.loads((weights.parent / "card.json").read_text(encoding="utf-8")) | {"sha256": "ab"}
    (other / "card.json").write_text(json.dumps(raw), encoding="utf-8")
    card = replace(store.card_from_json(raw))
    monkeypatch.setattr(store, "check", lambda _f: store.Check(card, 0.0, [], 0.0))
    with pytest.raises(store.ImportError_, match="标准模型"):
        store.import_model(other, replace=True)
    with pytest.raises(D.ProtectedModel):
        finetune_from_rois([], RoiTrainConfig(model_id=mid, version=ver, register_model=True), tmp_path / "out")
    assert weights.read_bytes() == before
    D.guard(s.ref, s.sha256)  # the same weights again: allowed
    store.remove("vexel-sem-particles@zz-newest")  # any other model can go


def test_trained_models_get_their_own_id():
    assert D.user_model_id("vexel-sem-particles") == "user-sem-particles" == D.user_model_id("user-sem-particles")
    assert len(D.user_model_id("vexel-" + "x" * 80)) <= 64


def test_a_saved_method_is_never_replaced_silently(monkeypatch, tmp_path):
    """存为方案: two people with the same default name must not overwrite each other's settings."""
    from types import SimpleNamespace

    from vexel.packs.sem import methods
    from vexel.ui.sem import batch_panel as bp

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path))
    methods.save(methods.Method(name="颗粒", recipe="particles", params={"min_diameter": 9.0}))
    saved, asked, offered = [], [], []
    me = SimpleNamespace(auto_list=SimpleNamespace(currentRow=lambda: 0), save_method=saved.append,
                         ms=SimpleNamespace(analyses=[SimpleNamespace(name="颗粒", recipe="particles")]))  # fmt: skip
    mixin = next(c for c in vars(bp).values() if isinstance(c, type) and "_save_method_dialog" in vars(c))
    answer = {"text": None}

    def text(*_a, text="", **_k):
        offered.append(text)
        return answer["text"] or text, True

    yes, no = bp.QMessageBox.StandardButton.Yes, bp.QMessageBox.StandardButton.No
    reply = {"b": no}
    monkeypatch.setattr(bp.QInputDialog, "getText", text)
    monkeypatch.setattr(bp.QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or reply["b"])
    mixin._save_method_dialog(me)
    assert offered == ["颗粒 2"] and saved == ["颗粒 2"] and not asked  # an unused name is offered
    answer["text"] = "颗粒"
    mixin._save_method_dialog(me)
    assert len(asked) == 1 and saved == ["颗粒 2"]  # No: nothing is replaced
    reply["b"] = yes
    mixin._save_method_dialog(me)
    assert saved == ["颗粒 2", "颗粒"]
