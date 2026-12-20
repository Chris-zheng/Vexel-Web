"""P2 M2.4 acceptance gates (G2.4): Plugin SDK scaffold, signed model packs, ORT fallback, soak test & doctor."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.metrology_regression


def test_g24_plugin_sdk_scaffold_and_3d_custom_contracts(tmp_path: Path) -> None:
    from vexel.cli import main as cli_main
    from vexel.ops import registry
    from vexel.plugins import TASKS, get_card

    assert "segment.instances_3d" in TASKS
    assert "measure.custom" in TASKS

    rc = cli_main(["plugin", "init", "demo_vol", "--out", str(tmp_path), "--task", "segment.instances_3d"])
    assert rc == 0
    root = tmp_path / "vexel_plugin_demo_vol"
    assert (root / "pyproject.toml").is_file()
    init_py = root / "src" / "vexel_plugin_demo_vol" / "__init__.py"
    assert init_py.is_file()

    # Load generated plugin dynamically and execute register()
    spec = importlib.util.spec_from_file_location("vexel_plugin_demo_vol", init_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.register()

    card = get_card("demo_vol_model@0.1.0")
    assert card.task == "segment.instances_3d"
    assert card.commercial_use is True
    assert "demo_vol.run" in registry._REGISTRY


def test_g24_signed_model_pack_tamper_and_nc_license_rejection(tmp_path: Path) -> None:
    from vexel.runtime.model_pack import FORMAT, MANIFEST, PackError, sign_pack, verify_pack_signature

    def _make_pack(path: Path, *, licence: str = "MIT") -> Path:
        card_bytes = json.dumps({"id": "demo", "version": "1.0", "license": licence}).encode("utf-8")
        weights_bytes = b"fake-onnx-weights-payload-123456"
        manifest = {
            "format": FORMAT,
            "created": "2026-12-20T00:00:00+00:00",
            "models": [
                {
                    "ref": "demo@1.0",
                    "reason": f"license {licence}",
                    "files": {
                        "model.json": hashlib.sha256(card_bytes).hexdigest(),
                        "model.onnx": hashlib.sha256(weights_bytes).hexdigest(),
                    },
                }
            ],
            "left_out": [],
        }
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("models/demo/1.0/model.json", card_bytes)
            zf.writestr("models/demo/1.0/model.onnx", weights_bytes)
            zf.writestr(MANIFEST, json.dumps(manifest).encode("utf-8"))
        return path

    key = "enterprise-trust-key-2026"
    pack = _make_pack(tmp_path / "ok.zip", licence="MIT")

    # Unsigned pack rejected when signature is required
    with pytest.raises(PackError, match="unsigned"):
        verify_pack_signature(pack, key, require_signature=True)

    # Signed pack passes verification
    sign_pack(pack, key, algorithm="hmac-sha256")
    res = verify_pack_signature(pack, key, require_signature=True)
    assert res["ok"] is True and res["signed"] is True and res["checked_files"] == 2

    # Tampering 1 byte of the weight payload fails SHA-256 verification 100%
    tampered_zip = tmp_path / "tampered.zip"
    with zipfile.ZipFile(pack, "r") as zin, zipfile.ZipFile(tampered_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        for name in zin.namelist():
            data = zin.read(name)
            if name.endswith("model.onnx"):
                data = data[:-1] + b"X"
            zout.writestr(name, data)
    with pytest.raises(PackError, match="SHA-256 mismatch"):
        verify_pack_signature(tampered_zip, key, require_signature=True)

    # Wrong signature key fails 100%
    with pytest.raises(PackError, match="signature mismatch"):
        verify_pack_signature(pack, "wrong-key", require_signature=True)

    # Non-commercial weights rejected even when cryptographically signed
    nc_pack = _make_pack(tmp_path / "nc.zip", licence="Non-Commercial Academic Only")
    sign_pack(nc_pack, key, algorithm="hmac-sha256")
    with pytest.raises(PackError, match="non-commercial"):
        verify_pack_signature(nc_pack, key, require_signature=True, reject_non_commercial=True)


def test_g24_ort_provider_fallback_on_error_and_nan() -> None:
    from vexel.core.device import ort_available_providers, run_with_ort_fallback

    avail = ort_available_providers()
    assert "CPUExecutionProvider" in avail

    ref = np.linspace(0.0, 1.0, 64, dtype=np.float32)

    # 1. Accelerator raises RuntimeError -> seamless fallback to CPU
    def fail_gpu(prov: str) -> np.ndarray:
        if prov != "CPUExecutionProvider":
            raise RuntimeError("mock DirectML device lost")
        return ref

    out1, meta1 = run_with_ort_fallback(fail_gpu, preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    assert np.allclose(out1, ref, atol=1e-6)
    assert meta1["provider_used"] == "CPUExecutionProvider"
    assert meta1["fallback"] is True
    assert "DmlExecutionProvider" in (meta1["fallback_reason"] or "")

    # 2. Accelerator emits NaN -> detected and transparently falls back to CPU
    def nan_gpu(prov: str) -> np.ndarray:
        if prov != "CPUExecutionProvider":
            bad = ref.copy()
            bad[5] = np.nan
            return bad
        return ref

    out2, meta2 = run_with_ort_fallback(nan_gpu, preferred_providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
    assert np.allclose(out2, ref, atol=1e-6)
    assert meta2["provider_used"] == "CPUExecutionProvider"
    assert "non-finite" in (meta2["fallback_reason"] or "")


def test_g24_soak_1000_frames_and_offline_doctor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from vexel.cli import main as cli_main

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    rc = cli_main(["doctor", "--offline", "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True and doc["offline"] is True
    assert "CPUExecutionProvider" in doc["ort_providers"]

    # 1,000-frame continuous soak test (memory stability)
    soak_path = Path(__file__).resolve().parent / "benchmarks" / "soak_test.py"
    spec = importlib.util.spec_from_file_location("soak_test", soak_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rep = mod.run_soak_test(n_frames=1000)
    assert rep["ok"] is True, rep
