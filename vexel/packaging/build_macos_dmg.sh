#!/usr/bin/env bash
# Build macOS Vexel.app and Vexel-<version>-macos-<arch>.dmg.
#
# Usage (from vexel/):
#   bash packaging/build_macos_dmg.sh
#
# Optional signing & notarization (set in environment or CI secrets):
#   APPLE_SIGN_IDENTITY="Developer ID Application: <Organisation> (TEAMID)"
#   APPLE_NOTARY_PROFILE="vexel-notary"   # configured via `xcrun notarytool store-credentials`
set -euo pipefail

cd "$(dirname "$0")/.."

VERSION=$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' pyproject.toml | head -1)
[[ -n "${VERSION}" ]] || { echo "could not read the version from pyproject.toml" >&2; exit 1; }
ARCH=$(uname -m)
OUT_DIR="dist/release"
APP_PATH="dist/Vexel.app"
DMG_NAME="Vexel-${VERSION}-macos-${ARCH}.dmg"
DMG_PATH="${OUT_DIR}/${DMG_NAME}"
EXTRAS=(--extra agent --extra sem --extra fluo-formats --extra cloud)

echo "==> Building Vexel ${VERSION} for macOS (${ARCH})..."
uv lock --check
# build/pyinstaller only: build/Vexel.app is the developer launcher (scripts/make_mac_app.py)
rm -rf build/pyinstaller dist/Vexel dist/Vexel.app "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

uv run --locked "${EXTRAS[@]}" --with "pyinstaller>=6.10" \
    pyinstaller packaging/vexel.spec --noconfirm --clean --workpath build/pyinstaller

self_check() {
    echo "==> Self-check of the bundled app ($1)..."
    "${APP_PATH}/Contents/MacOS/vexel-cli" --version
    "${APP_PATH}/Contents/MacOS/vexel-cli" modules >/dev/null
    # The GUI executable itself: windows offscreen, the text-recognition helper (started as
    # `Vexel -m vexel.packs.sem.ocr`), the CZI/ND2/LIF readers, the Modal client.
    "${APP_PATH}/Contents/MacOS/Vexel" -m vexel.ui.selfcheck --smoke
}

self_check "unsigned"

if [[ -n "${APPLE_SIGN_IDENTITY:-}" ]]; then
    echo "==> Code-signing ${APP_PATH} with ${APPLE_SIGN_IDENTITY} (hardened runtime)..."
    codesign --deep --force --options runtime --timestamp \
        --entitlements packaging/entitlements.plist \
        --sign "${APPLE_SIGN_IDENTITY}" "${APP_PATH}"
    codesign --verify --deep --strict --verbose=2 "${APP_PATH}"
else
    echo "==> APPLE_SIGN_IDENTITY not set: ad-hoc signature for local/beta testing."
    codesign --deep --force --sign - "${APP_PATH}"
fi

self_check "signed"

echo "==> Creating DMG: ${DMG_PATH}"
STAGE_DIR=$(mktemp -d)
trap 'rm -rf "${STAGE_DIR}"' EXIT
cp -R "${APP_PATH}" "${STAGE_DIR}/Vexel.app"
ln -s /Applications "${STAGE_DIR}/Applications"
hdiutil create -volname "Vexel ${VERSION}" -srcfolder "${STAGE_DIR}" -ov -format UDZO "${DMG_PATH}"

if [[ -n "${APPLE_SIGN_IDENTITY:-}" && -n "${APPLE_NOTARY_PROFILE:-}" ]]; then
    echo "==> Signing and notarizing DMG..."
    codesign --force --timestamp --sign "${APPLE_SIGN_IDENTITY}" "${DMG_PATH}"
    xcrun notarytool submit "${DMG_PATH}" --keychain-profile "${APPLE_NOTARY_PROFILE}" --wait
    xcrun stapler staple "${DMG_PATH}"
fi

(cd "${OUT_DIR}" && shasum -a 256 "${DMG_NAME}" > SHA256SUMS-macos.txt)
echo "==> Done: ${DMG_PATH}"
ls -lh "${OUT_DIR}"
