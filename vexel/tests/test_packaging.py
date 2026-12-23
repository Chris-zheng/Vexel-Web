"""The packaged desktop app (``packaging/``): what can be checked without running PyInstaller.

The packaged executables run ``-m <module>`` like Python (helpers are started as
``sys.executable -m ...``), the command line reports its version (the build's first smoke step),
hints name the command that works on this installation, and the release workflow never publishes
on its own."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from vexel import __version__, frozen

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"
WORKFLOW = ROOT.parent / ".github" / "workflows" / "release.yml"


def test_cli_reports_its_version(capsys):
    from vexel.cli import main

    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"vexel {__version__}"


def test_run_module_runs_a_module_with_its_arguments(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    assert frozen.run_module(["-m", "vexel.cli", "--version"]) == 0
    assert capsys.readouterr().out.strip() == f"vexel {__version__}"
    assert frozen.run_module(["-m", "vexel.cli", "no-such-command"]) == 2
    assert frozen.run_module(["--module", "sem"]) is None and frozen.run_module([]) is None


@pytest.mark.parametrize("entry", ["entry.py", "entry_cli.py"])
def test_both_entry_points_run_modules_as_helpers_start_them(entry):
    """The SEM text recognition starts ``sys.executable -m vexel.packs.sem.ocr --serve``: in the
    packaged app that is Vexel itself, which must not open the GUI or reject the arguments."""
    r = subprocess.run([sys.executable, str(PACKAGING / entry), "-m", "vexel.cli", "--version"],
                       capture_output=True, text=True, timeout=120)  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"vexel {__version__}"


def test_cli_command_names_the_bundled_cli_when_packaged(monkeypatch, tmp_path):
    assert frozen.cli_command() == "vexel"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Vexel.app" / "Contents" / "MacOS" / "Vexel"))
    got = frozen.cli_command()
    assert got.endswith(("vexel-cli", "vexel-cli.exe")) and str(tmp_path) in got


def test_model_install_hint_and_uv_lookup(monkeypatch, tmp_path):
    from vexel.packs.fluo import models

    assert models.install_hint("instanseg") == "vexel fluo models --install instanseg"
    uv = tmp_path / ("uv.exe" if sys.platform == "win32" else "uv")
    uv.write_text("")
    monkeypatch.setenv("VEXEL_UV", str(uv))
    assert models.find_uv() == str(uv)


def test_release_workflow_builds_by_hand_and_only_drafts_releases():
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = wf.get("on", wf.get(True))  # YAML 1.1 reads a bare `on` as True
    assert set(triggers) == {"workflow_dispatch"}, "pushing a tag must not build or publish a release"
    assert wf["permissions"] == {}
    jobs = wf["jobs"]
    for name, job in jobs.items():
        assert job["permissions"].get("contents") == ("write" if name == "publish" else "read"), name
    release = [s for s in jobs["publish"]["steps"] if "action-gh-release" in s.get("uses", "")]
    assert len(release) == 1 and release[0]["with"]["draft"] is True
    assert "check" in jobs["build-macos"]["needs"] and "check" in jobs["build-windows"]["needs"]


def test_build_scripts_bundle_the_same_extras_and_run_the_self_check():
    mac = (PACKAGING / "build_macos_dmg.sh").read_text(encoding="utf-8")
    win = (PACKAGING / "build_windows.ps1").read_text(encoding="utf-8")
    for extra in ("agent", "sem", "fluo-formats", "cloud"):
        assert f"--extra {extra}" in mac and f'"--extra", "{extra}"' in win, extra
    assert "-m vexel.ui.selfcheck --smoke" in mac and '"vexel.ui.selfcheck", "--smoke"' in win
    assert "|| true" not in mac
    assert "Invoke-Checked" not in win  # PowerShell turned `--version` into `-` through a wrapper's $args
    assert "runs-on: macos-14" not in WORKFLOW.read_text(encoding="utf-8")  # retired by GitHub


def test_installer_cleans_up_path_and_old_files():
    iss = (PACKAGING / "vexel.iss").read_text(encoding="utf-8")
    assert "[InstallDelete]" in iss and "{app}\\_internal" in iss
    assert "RemoveFromPath" in iss and "usPostUninstall" in iss
    assert "Session Manager\\Environment" in iss  # the system PATH for an all-users install
    assert "Root: HKA" not in iss


def test_selfcheck_runs_every_restoration_path():
    """The packaged self-check runs denoising, background and deconvolution once (they import
    compiled scikit-image / SciPy modules only when used): it must pass from source too."""
    import sys

    from vexel.ui.selfcheck import restoration_check

    restoration_check()
    for mod in ("skimage.restoration._nl_means_denoising", "skimage.restoration._denoise_cy",
                "skimage.restoration._rolling_ball_cy", "scipy.special"):  # fmt: skip
        assert mod in sys.modules, mod
