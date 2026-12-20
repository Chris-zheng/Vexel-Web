"""Camera bit depth and saturation (counted on the data as read), and signed model packs at install."""

from __future__ import annotations

import base64
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import io
from vexel.synthetic.fluo import cells_image


def _saturated_scene() -> tuple[np.ndarray, int]:
    """A 12-bit camera image stored as uint16 with offset 100; one cell's GFP clipped at 4095."""
    img, truth = cells_image(192, 8, seed=3)
    img = img.astype(np.uint16)
    lab = truth.cells
    cell = int(np.bincount(lab.ravel())[1:].argmax()) + 1
    img[2][lab == cell] = 4095
    return img, cell


def test_bit_depth_unknown_is_reported_with_a_likely_depth():
    img, _ = _saturated_scene()
    f = io.from_array(img, ["DAPI", "Actin", "GFP", "Cy5"])
    assert f.saturation == 65535.0 and io.bit_depth_unknown(f) and io.likely_bit_depth(f) == 12
    g = io.from_array(img, ["DAPI", "Actin", "GFP", "Cy5"], bit_depth=12)
    assert g.saturation == 4095.0 and not io.bit_depth_unknown(g)
    assert not io.bit_depth_unknown(io.from_array(img.astype(np.uint8)))  # 8 bit: nothing to ask
    assert not io.bit_depth_unknown(io.from_array(img.astype(np.float32)))  # floating point: no ceiling


@pytest.mark.parametrize("how", ["file", "override"])
def test_saturated_cell_is_flagged_after_offset_is_taken_off(how):
    img, _ = _saturated_scene()
    f = io.from_array(img, ["DAPI", "Actin", "GFP", "Cy5"], bit_depth=12 if how == "file" else None, pixel_size=0.325)
    s = an.workflow_settings("cells", f)
    s.offset_auto = True
    if how == "override":
        s.bit_depth_override = 12
    res = an.run(f, s)
    assert res.cells["GFP_saturated_px"].max() > 0  # counted on the raw data, which reaches 4095
    assert res.cells["saturated"].sum() >= 1 and res.summary.get("saturated_cells", 0) >= 1


def test_without_bit_depth_a_12_bit_camera_is_not_flagged():
    img, _ = _saturated_scene()
    f = io.from_array(img, ["DAPI", "Actin", "GFP", "Cy5"], pixel_size=0.325)
    res = an.run(f, an.workflow_settings("cells", f))
    assert not res.cells["saturated"].any()  # why the window asks for the bit depth


def test_3d_saturation_counted_on_the_stack_as_read():
    from vexel.packs.fluo import seg3d

    lab = np.zeros((6, 32, 32), np.int32)
    lab[1:5, 4:14, 4:14] = 1
    lab[1:5, 18:28, 18:28] = 2
    raw = np.full((1, 6, 32, 32), 300.0, np.float32)
    raw[0][lab == 1] = 4095.0
    corrected = raw - 200.0  # offset taken off: nothing reaches 4095 any more
    df = seg3d.measure_3d(corrected, lab, ["GFP"], saturation=4095.0, raw=raw)
    assert list(df["saturated"]) == [True, False]
    df = seg3d.measure_3d(corrected, lab, ["GFP"], saturation=4095.0)
    assert not df["saturated"].any()


# -- signed model packs ------------------------------------------------------------------------------


def _pack(path: Path) -> Path:
    from vexel.runtime.model_pack import FORMAT, MANIFEST

    card = json.dumps({"id": "demo", "version": "1.0", "license": "MIT"}).encode()
    weights = b"weights"
    manifest = {"format": FORMAT, "models": [{"ref": "demo@1.0", "reason": "MIT",
                                              "files": {"model.json": hashlib.sha256(card).hexdigest(),
                                                        "model.onnx": hashlib.sha256(weights).hexdigest()}}]}  # fmt: skip
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("models/demo/1.0/model.json", card)
        zf.writestr("models/demo/1.0/model.onnx", weights)
        zf.writestr(MANIFEST, json.dumps(manifest))
    return path


@pytest.fixture
def no_import(monkeypatch):
    from vexel.runtime import model_pack, model_store

    seen: list[Path] = []
    monkeypatch.setattr(model_store, "import_model", lambda folder, replace=False: seen.append(Path(folder)))
    monkeypatch.setattr(model_pack, "_installed", lambda: set())
    return seen


def test_install_checks_ed25519_signature_against_trusted_keys(tmp_path, monkeypatch, no_import):
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from vexel.runtime import model_pack as P

    priv = Ed25519PrivateKey.generate()
    raw_priv = priv.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    pub = priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    other = Ed25519PrivateKey.generate().public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    home = tmp_path / "home"
    (home / "trusted_keys").mkdir(parents=True)
    (home / "trusted_keys" / "lab.pub").write_text(base64.b64encode(pub).decode())
    monkeypatch.setenv("VEXEL_HOME", str(home))
    assert P.trusted_keys() == [pub]

    signed = P.sign_pack(_pack(tmp_path / "signed.zip"), raw_priv, algorithm="ed25519")
    res = P.install_pack(signed, require_signed=True)
    assert [r.status for r in res] == ["installed"] and res[0].verified and len(no_import) == 1

    with pytest.raises(P.PackError, match="可信公钥"):  # signed by someone not trusted
        P.install_pack(signed, keys=[other])

    unsigned = _pack(tmp_path / "unsigned.zip")  # a pack the user exported: installs, marked unverified
    res = P.install_pack(unsigned)
    assert res[0].status == "installed" and not res[0].verified and "签名未验证" in res[0].detail
    with pytest.raises(P.PackError, match="签名"):
        P.install_pack(unsigned, require_signed=True)

    # the manifest changed after signing: refused before anything is imported
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(signed) as src, zipfile.ZipFile(tampered, "w") as dst:
        for n in src.namelist():
            data = src.read(n)
            if n == P.MANIFEST:
                data = data.replace(b'"MIT"', b'"MIT "')
            dst.writestr(n, data)
    n_before = len(no_import)
    with pytest.raises(P.PackError, match="可信公钥"):
        P.install_pack(tampered)
    assert len(no_import) == n_before


def test_hmac_signed_pack_counts_as_unverified_at_install(tmp_path, monkeypatch, no_import):
    from vexel.runtime import model_pack as P

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    pack = P.sign_pack(_pack(tmp_path / "h.zip"), "shared-secret", algorithm="hmac-sha256")
    assert not P.install_pack(pack)[0].verified
    with pytest.raises(P.PackError):
        P.install_pack(pack, require_signed=True)
    with pytest.raises(P.PackError, match="no verification key"):  # a signature that cannot be checked is not "verified"
        P.verify_pack_signature(pack, None, require_signature=True)
