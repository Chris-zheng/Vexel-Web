# Vexel Desktop Packaging (macOS & Windows)

Produces standalone desktop applications for end users without requiring Python or `uv`:

- **macOS (Apple Silicon `arm64`)**: `Vexel.app` wrapped into `Vexel-<version>-macos-arm64.dmg`
- **Windows (`x64`)**: Inno Setup installer `Vexel-<version>-windows-x64-setup.exe` (no admin rights required) + portable `Vexel-<version>-windows-x64-portable.zip`

Both bundles use **PyInstaller `--onedir`** (fast 2–4 s startup, avoids `--onefile` temp extraction and AV false positives) and include both the GUI executable (`Vexel` / `Vexel.exe`) and the sibling CLI (`vexel-cli` / `vexel-cli.exe`) sharing one `_internal/` runtime.

## Local Builds

Run from `vexel/`:

```bash
# macOS
bash packaging/build_macos_dmg.sh
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
```

## Automated Builds (GitHub Actions)

`.github/workflows/release.yml` builds macOS `.dmg` and Windows `.exe` / `.zip` automatically on:

- Pushing a version tag (`v*`, e.g. `git tag v0.8.0b6 && git push origin v0.8.0b6`) — publishes artifacts to a GitHub Release;
- Manual `workflow_dispatch` from the Actions tab — builds and uploads downloadable artifacts without publishing a release.

## Optional Deep-Learning Models (InstanSeg / StarDist / CellSAM)

Heavy deep-learning frameworks (`torch`, `tensorflow`, `instanseg-torch`, `stardist`, `cellSAM`) are **excluded** from the desktop installer to keep it compact (~180–260 MB) and avoid version conflicts (notably `instanseg-torch` requires `torch < 2.12` for `torch.jit.load`).

End users install optional models into isolated environments under `$VEXEL_HOME/fluo/envs/<model>` with one command:

```bash
vexel-cli fluo models --install instanseg   # installs torch>=2.4,<2.12 + instanseg-torch
vexel-cli fluo models --install stardist
vexel-cli fluo models --set-python instanseg=/path/to/existing/python
```

The desktop app discovers these isolated environments automatically (including when running as a frozen `.app` / `.exe`).

## Code Signing & Notarization

- **macOS**: set `APPLE_SIGN_IDENTITY` and `APPLE_NOTARY_PROFILE` (or repository secrets when enabling signing in `release.yml`). Without a Developer ID certificate, macOS Gatekeeper requires right-click → Open or `xattr -cr /Applications/Vexel.app`.
- **Windows**: set `SIGN_CERT_PFX`, `SIGN_CERT_PASSWORD`, and optionally `SIGN_TIMESTAMP_URL` (or integrate Azure Trusted Signing) to remove SmartScreen warnings.
