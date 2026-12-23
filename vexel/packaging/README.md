# Vexel Desktop Packaging (macOS & Windows)

Produces standalone desktop applications for end users without requiring Python or `uv`:

- **macOS (Apple Silicon `arm64`, macOS 14 or later)**: `Vexel.app` wrapped into `Vexel-<version>-macos-arm64.dmg`
- **Windows (`x64`)**: Inno Setup installer `Vexel-<version>-windows-x64-setup.exe` (no admin rights required) + portable `Vexel-<version>-windows-x64-portable.zip`

Both bundles use **PyInstaller `--onedir`** (fast startup, no `--onefile` temp extraction, fewer antivirus false positives) and include both the GUI executable (`Vexel` / `Vexel.exe`) and the sibling CLI (`vexel-cli` / `vexel-cli.exe`) sharing one `_internal/` runtime.

Included: the three modules, SEM text recognition (`sem` extra), the Zeiss CZI / Nikon ND2 / Leica LIF readers (`fluo-formats`), the Modal client for online training (`cloud`) and the AI assistant (`agent`). Not included: PyTorch / TensorFlow (local training and the optional fluorescence models, see below).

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

Each build ends with a **self-check run by the packaged executable itself** (`Vexel -m vexel.ui.selfcheck --smoke`): it opens every module window offscreen, runs the SEM text-recognition helper (a second process started as `Vexel -m vexel.packs.sem.ocr`), checks that the CZI / ND2 / LIF readers are registered and that the Modal client imports. A failing check stops the build. On macOS it runs again after signing; on Windows after signing when a certificate is set.

The Windows script stops at the first failing command. Without Inno Setup it builds only the portable ZIP (with a warning); set `VEXEL_REQUIRE_INSTALLER=1` to make that an error.

## Automated Builds (GitHub Actions)

`.github/workflows/release.yml` runs **only by hand** (Actions → Desktop Release Build → Run workflow). Pushing a tag builds and publishes nothing.

- Run from a branch: builds the `.dmg`, `.exe` and `.zip` and keeps them as workflow artifacts for 14 days.
- Run from a `v*` tag with **publish** ticked: also creates a **draft** GitHub Release with the files. A person reviews the draft and publishes it; each public release needs the owner's go-ahead.

The first job checks that `pyproject.toml`, `vexel.__version__` and the tag (`v<version>`) agree, so a tag never produces files named after another version.

## Optional Deep-Learning Models (InstanSeg / StarDist / CellSAM)

Heavy deep-learning frameworks (`torch`, `tensorflow`, `instanseg-torch`, `stardist`, `cellSAM`) are **excluded** from the desktop installer to keep it compact and avoid version conflicts (notably `instanseg-torch` requires `torch < 2.12` for `torch.jit.load`). They are installed into isolated environments under `$VEXEL_HOME/fluo/envs/<model>` with the bundled command line. It is not on PATH by default:

```bash
# macOS
/Applications/Vexel.app/Contents/MacOS/vexel-cli fluo models --install instanseg
```

```powershell
# Windows (or just `vexel-cli ...` when "Add to PATH" was ticked during installation)
& "$env:LOCALAPPDATA\Programs\Vexel\vexel-cli.exe" fluo models --install instanseg
```

The app shows the exact command for the installation in use when a model is missing. Installing needs [`uv`](https://docs.astral.sh/uv/) (found on PATH, in `~/.local/bin`, or wherever `VEXEL_UV` points) and internet access; it is refused under an offline policy. In mainland China, point `uv` at a PyPI mirror first, for example `UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple` (and `UV_PYTHON_INSTALL_MIRROR` for the Python download). `--set-python MODEL=PATH` uses an existing environment instead.

## Code Signing & Notarization

The signing organisation is not settled yet; until then builds are ad-hoc signed (macOS) or unsigned (Windows), and the bundle identifier `ai.vexel.desktop` is provisional.

- **macOS**: set `APPLE_SIGN_IDENTITY` and `APPLE_NOTARY_PROFILE` (repository secrets once signing is enabled in `release.yml`). Signing uses the hardened runtime with `packaging/entitlements.plist`. Testers opening an unsigned build: on macOS 15 and later, double-click once, then **System Settings → Privacy & Security → Open Anyway** (right-click → Open no longer bypasses Gatekeeper); or remove the quarantine flag with `xattr -dr com.apple.quarantine /Applications/Vexel.app`.
- **Windows**: set `SIGN_CERT_PFX`, `SIGN_CERT_PASSWORD`, and optionally `SIGN_TIMESTAMP_URL` (or integrate Azure Trusted Signing) to remove SmartScreen warnings. Unsigned: SmartScreen → **More info → Run anyway**.

## Installer behaviour (Windows)

- Default: current user only, `%LOCALAPPDATA%\Programs\Vexel`, no admin rights. The first page offers an all-users install (`C:\Program Files\Vexel`) to administrators.
- "Add to PATH" (off by default) adds the install folder to the user's PATH, or the system PATH for an all-users install; uninstalling removes it again.
- Upgrading deletes the previous `_internal\` folder before copying the new one.
