# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Vexel desktop executables (macOS .app and Windows onedir).

Build from ``vexel/``:

    uv run --locked --extra agent --extra sem --extra fluo-formats --extra cloud \
        --with "pyinstaller>=6.10" pyinstaller packaging/vexel.spec --noconfirm

(the build scripts ``build_macos_dmg.sh`` / ``build_windows.ps1`` do this and then run the
self-check ``Vexel -m vexel.ui.selfcheck --smoke`` with the packaged executable).

Uses ``--onedir`` (never ``--onefile``) so startup stays fast (2-4 s) and Windows Defender
false positives are avoided. Heavy optional deep-learning libraries (torch, tensorflow,
stardist, instanseg) are intentionally excluded: they run in isolated virtual environments
under ``$VEXEL_HOME/fluo/envs/<model>`` (``vexel-cli fluo models --install instanseg``).
Included extras: agent, sem (text recognition), fluo-formats (CZI / ND2 / LIF readers, found
through their ``bioio.readers`` entry points, hence the metadata copies) and cloud (Modal client
for online training).
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

SPEC_DIR = Path(SPECPATH).resolve()  # noqa: F821 - provided by PyInstaller
ROOT = SPEC_DIR.parent
SRC = ROOT / "src"
PKG = SRC / "vexel"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"
# macOS wants CFBundleShortVersionString as up to three integers: 0.8.0b5 -> 0.8.0; the full version
# stays in CFBundleVersion (shown in brackets in Finder's Get Info).
SHORT_VERSION = ".".join(re.match(r"(\d+(?:\.\d+){0,2})", VERSION).group(1).split(".")[:3])

# -- bundled data files ---------------------------------------------------------------------------
datas: list[tuple[str, str]] = [
    (str(PKG / "ui" / "assets"), "vexel/ui/assets"),
    (str(PKG / "locale"), "vexel/locale"),
    # Raw worker script so isolated model venvs (InstanSeg / StarDist / CellSAM) can invoke it directly
    (str(PKG / "packs" / "fluo" / "models.py"), "vexel/packs/fluo"),
]
for recipes_dir in sorted(PKG.glob("packs/*/recipes")):
    rel_dest = recipes_dir.relative_to(SRC).as_posix()
    datas.append((str(recipes_dir), rel_dest))

# Package metadata & runtime data needed by importlib.metadata / plugins / OCR
METADATA = ("vexel", "imagecodecs", "tifffile", "pydantic", "dask", "zarr", "scikit-image", "rapidocr",
            "bioio", "bioio-base", "bioio-czi", "bioio-lif", "bioio-nd2", "ome-types", "xsdata", "modal")
for dist_name in METADATA:
    datas += copy_metadata(dist_name)  # a missing package is a build error, not a silently broken app
for data_pkg in ("rapidocr", "onnxruntime"):
    try:
        datas += collect_data_files(data_pkg)
    except Exception:
        pass

# -- hidden imports (dynamically resolved via vexel.modules registry & readers) -------------------
hiddenimports: list[str] = [
    *collect_submodules("vexel.packs"),
    *collect_submodules("vexel.ui"),
    *collect_submodules("vexel.readers"),
    *collect_submodules("vexel.ops"),
    *collect_submodules("vexel.batch"),
    *collect_submodules("vexel.report"),
    "vexel.frozen",
    "vexel.ui.selfcheck",  # run only through `Vexel -m vexel.ui.selfcheck`
    # CZI / ND2 / LIF readers: loaded by name from their entry points
    *collect_submodules("bioio"),
    *collect_submodules("bioio_czi"),
    *collect_submodules("bioio_lif"),
    *collect_submodules("bioio_nd2"),
    # OME metadata of those readers: ome_types registers xsdata plugins through entry points
    *collect_submodules("ome_types"),
    *collect_submodules("xsdata"),
    *collect_submodules("xsdata_pydantic_basemodel"),
    # Modal client: `Vexel -m modal token new` and remote training
    *collect_submodules("modal"),
    *collect_submodules("modal_proto"),
    "imagecodecs._imcd",
    "scipy._lib.array_api_compat.numpy.fft",
]

# -- explicit exclusions (keep bundle lean and free of heavy training/dev frameworks) -------------
excludes: list[str] = [
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "keras",
    "stardist",
    "instanseg",
    "cellSAM",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "tkinter",
    "PyQt5",
    "PyQt6",
]

block_cipher = None

a_gui = Analysis(
    [str(SPEC_DIR / "entry.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

a_cli = Analysis(
    [str(SPEC_DIR / "entry_cli.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# Share one _internal/ directory between Vexel (GUI) and vexel-cli (CLI)
MERGE((a_gui, "Vexel", "Vexel"), (a_cli, "vexel-cli", "vexel-cli"))

pyz_gui = PYZ(a_gui.pure, a_gui.zipped_data, cipher=block_cipher)
pyz_cli = PYZ(a_cli.pure, a_cli.zipped_data, cipher=block_cipher)

icon_path = str(PKG / "ui" / "assets" / ("vexel.icns" if IS_MAC else "vexel.ico"))

exe_gui = EXE(
    pyz_gui,
    a_gui.scripts,
    [],
    exclude_binaries=True,
    name="Vexel",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=icon_path,
)

exe_cli = EXE(
    pyz_cli,
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name="vexel-cli",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    icon=icon_path,
)

coll = COLLECT(
    exe_gui,
    a_gui.binaries,
    a_gui.datas,
    exe_cli,
    a_cli.binaries,
    a_cli.datas,
    strip=False,
    upx=False,
    name="Vexel",
)

if IS_MAC:
    app = BUNDLE(
        coll,
        name="Vexel.app",
        icon=str(PKG / "ui" / "assets" / "vexel.icns"),
        # Not changed lightly: macOS keys permissions and settings to it. Revisit when the signing
        # organisation is settled.
        bundle_identifier="ai.vexel.desktop",
        version=SHORT_VERSION,
        info_plist={
            "CFBundleDisplayName": "Vexel",
            "CFBundleName": "Vexel",
            "CFBundleShortVersionString": SHORT_VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "14.0",
            # Disable macOS large-block malloc cache natively without os.execv restart
            "LSEnvironment": {"MallocLargeCache": "0"},
            "CFBundleDocumentTypes": [
                {
                    "CFBundleTypeName": "Scientific Image / Video",
                    "CFBundleTypeRole": "Viewer",
                    "LSHandlerRank": "Alternate",
                    "CFBundleTypeExtensions": ["tif", "tiff", "png", "jpg", "jpeg", "avi", "mp4", "mov", "czi", "nd2", "lif"],
                }
            ],
        },
    )
