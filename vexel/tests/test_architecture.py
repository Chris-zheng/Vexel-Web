"""Layering rules, checked on the source (docs/review_modularity.md, M0).

1. Shared code never imports an interface layer: ``vexel.ui``, ``vexel.cli``, ``vexel.server``.
2. Shared code never imports a module's pack (``vexel.packs.<module>``) directly: it asks the
   module registry (``vexel.modules``). ``vexel.packs`` itself (the aggregator) is fine.
3. A module's pack never imports another module's pack; shared helpers go in shared code.

Interface code (windows, command line, web server, MCP server, bug report) may import anything.
``KNOWN`` lists today's exceptions with the reason; the test fails if a new one appears, and also
if a listed one has gone (so remove it from the list).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "vexel"
INTERFACE = ("ui", "cli", "server")
INTERFACE_FILES = {"agent/mcp_server.py", "bugreport.py"}  # MCP tools and crash reports face the user
PACKS = {p.name for p in (ROOT / "packs").iterdir() if p.is_dir() and (p / "__init__.py").exists()}

KNOWN: set[tuple[str, str]] = set()  # none left (2026-12-21): train/ and agent/ go through modules.part


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mod = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
    pkg = mod.removesuffix(".__init__") if path.name == "__init__.py" else mod.rsplit(".", 1)[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = pkg.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1] + ([node.module] if node.module else []))
            yield base
            yield from (f"{base}.{a.name}" for a in node.names)


def _target(name: str) -> tuple[str, str | None] | None:
    """(top-level area, pack or None) of an import inside vexel."""
    parts = name.split(".")
    if parts[0] != "vexel" or len(parts) < 2:
        return None
    pack = parts[2] if parts[1] == "packs" and len(parts) > 2 and parts[2] in PACKS else None
    return parts[1], pack


def violations() -> set[tuple[str, str, str]]:
    found: set[tuple[str, str, str]] = set()
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        rel_s = rel.as_posix()
        area = rel.parts[0] if len(rel.parts) > 1 else path.stem
        own_pack = rel.parts[1] if area == "packs" and len(rel.parts) > 2 else None
        if area in INTERFACE or rel_s in INTERFACE_FILES or area == "modules":
            continue
        for name in _imports(path):
            t = _target(name)
            if t is None:
                continue
            tarea, tpack = t
            if tarea in INTERFACE:
                found.add(("upward", rel_s, f"vexel.{tarea}"))
            elif tpack and own_pack is None:
                found.add(("shared->pack", rel_s, f"vexel.packs.{tpack}"))
            elif tpack and own_pack and tpack != own_pack:
                found.add(("pack->pack", rel_s, f"vexel.packs.{tpack}"))
    return found


def test_layering_rules_hold():
    found = violations()
    new = sorted(v for v in found if (v[1], v[2]) not in KNOWN)
    assert not new, "imports that break the layering rules:\n" + "\n".join(f"  {k}: {f} imports {t}" for k, f, t in new)
    gone = sorted(KNOWN - {(f, t) for _k, f, t in found})
    assert not gone, f"fixed, remove from KNOWN: {gone}"


def test_registry_names_real_functions():
    """Every "package.module:attribute" in the module registry resolves."""
    from vexel import modules

    import dataclasses

    fields = [f.name for f in dataclasses.fields(modules.Module) if f.type in ("str | None", "str") and f.name not in ("id", "name", "name_en", "description", "status")]
    assert {"window", "classical_labels", "recipes", "replay"} <= set(fields)
    for m in modules.MODULES:
        for f in fields:
            ref = getattr(m, f, None)
            if ref:
                assert modules.resolve(ref) is not None, f"{m.id}.{f} = {ref}"


def test_fluo_report_without_qt(tmp_path):
    """A fluorescence HTML report on a machine without Qt (a server, a batch worker)."""
    code = f"""
import sys
for name in ("qtpy", "PySide6", "PyQt5", "PyQt6"):
    sys.modules[name] = None  # any Qt import now fails
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo.io import from_array
from vexel.packs.fluo.report import write_report
from vexel.synthetic.fluo import NAMES, cells_image
img, _ = cells_image(96, 6, seed=1)
fi = from_array(img, list(NAMES))
res = an.run(fi, an.workflow_settings("cells", fi), run_model=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no models")))
p = write_report(fi, res, r"{tmp_path / 'r.html'}")
assert "data:image/png;base64" in p.read_text(encoding="utf-8")
from vexel.packs.fluo.report import _composite_preview
rgb = _composite_preview(fi)
assert rgb.shape[-1] == 3 and not (rgb[..., 0] == rgb[..., 1]).all()  # the colour composite, not a grey fallback
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]


def _cross_file_state(files: list[Path], session_names: set[str]) -> set[str]:
    """Window attributes one part (mixin file) sets and another part sets or reads, other than
    the session's (M3: such state belongs in the module's session object)."""
    import re

    set_in: dict[str, set[Path]] = {}
    used_in: dict[str, set[Path]] = {}
    for f in files:
        text = f.read_text(encoding="utf-8")
        for a in re.findall(r"self\.([a-zA-Z_]\w*)\s*(?::[^=\n]+)?=(?!=)", text):
            set_in.setdefault(a, set()).add(f)
        for a in re.findall(r"self\.([a-zA-Z_]\w*)", text):
            used_in.setdefault(a, set()).add(f)
    return {a for a, where in set_in.items() if a not in session_names and (len(where) > 1 or used_in[a] - where)}


# Ratchet: lower these when state moves into FluoSession / SemSession / DropletSession; never raise them.
CROSS_FILE_STATE = {"fluo": 51, "sem": 214, "droplet": 60}  # 2026-12-23: added droplet window package


def test_window_state_shared_across_files_does_not_grow():
    from vexel.ui.fluo.session import WINDOW_FIELDS
    from vexel.ui.sem.state import SEM_FIELDS

    ui = ROOT / "ui"
    got = {
        "fluo": _cross_file_state([ui / "fluo_window.py", *sorted((ui / "fluo").glob("*.py"))], set(WINDOW_FIELDS)),
        "sem": _cross_file_state([ui / "sem_window.py", *sorted((ui / "sem").glob("*.py"))], set(SEM_FIELDS)),
        "droplet": _cross_file_state(sorted((ui / "droplet").glob("*.py")), set()),
    }
    for module, names in got.items():
        assert len(names) <= CROSS_FILE_STATE[module], (module, len(names), "put new shared state in the session object")
