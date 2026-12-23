#!/usr/bin/env bash
# Build macOS Vexel.app and Vexel-<version>-macos-<arch>.dmg.
#
# Usage (from vexel/):
#   bash packaging/build_macos_dmg.sh
#
# Optional signing & notarization (set in environment or CI secrets):
#   APPLE_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)"
#   APPLE_NOTARY_PROFILE="vexel-notary"   # configured via `xcrun notarytool store-credentials`
set -euo pipefail

cd "$(dirname "$0")/.."

VERSION=$(uv run --no-sync python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
ARCH=$(uname -m)
OUT_DIR="dist/release"
APP_PATH="dist/Vexel.app"
DMG_NAME="Vexel-${VERSION}-macos-${ARCH}.dmg"
DMG_PATH="${OUT_DIR}/${DMG_NAME}"

echo "==> Building Vexel ${VERSION} for macOS (${ARCH})..."
uv lock --check
rm -rf build dist/Vexel dist/Vexel.app "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

uv run --locked --extra agent --extra sem --with "pyinstaller>=6.10" \
    pyinstaller packaging/vexel.spec --noconfirm --clean

echo "==> Running startup smoke test on bundled CLI..."
"${APP_PATH}/Contents/MacOS/vexel-cli" --version
"${APP_PATH}/Contents/MacOS/vexel-cli" modules >/dev/null

if [[ -n "${APPLE_SIGN_IDENTITY:-}" ]]; then
    echo "==> Code-signing ${APP_PATH} with ${APPLE_SIGN_IDENTITY}..."
    codesign --deep --force --options runtime --timestamp \
        --sign "${APPLE_SIGN_IDENTITY}" "${APP_PATH}"
    codesign --verify --deep --strict --verbose=2 "${APP_PATH}"
else
    echo "==> APPLE_SIGN_IDENTITY not set: applying ad-hoc signature for local/beta testing."
    codesign --deep --force --sign - "${APP_PATH}" || true
fi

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
