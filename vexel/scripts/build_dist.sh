#!/usr/bin/env bash
# Build what testers install: the wheel, the exact dependency versions it was tested with
# (from uv.lock, for every platform), and SHA-256 checksums of both.
#
#   scripts/build_dist.sh            -> dist/vexel-<version>-py3-none-any.whl
#                                       dist/vexel-<version>-constraints.txt
#                                       dist/SHA256SUMS.txt
#
# Testers install with:  uv tool install ./vexel-<version>-py3-none-any.whl -c ./vexel-<version>-constraints.txt
set -euo pipefail
cd "$(dirname "$0")/.."

SKIP_WEB=0
for arg in "$@"; do
  if [[ "$arg" == "--skip-web" ]]; then
    SKIP_WEB=1
  fi
done

# P1 Dual-End Sync: ensure unified React/Vite UI bundle (../dist) is freshly built before packaging
ROOT_DIR="$(cd .. && pwd)"
if [[ "$SKIP_WEB" -eq 0 && -f "${ROOT_DIR}/package.json" ]]; then
  echo "Building unified Web/Desktop UI into ${ROOT_DIR}/dist ..."
  (cd "${ROOT_DIR}" && npm run build)
fi

uv lock --check                       # uv.lock must match pyproject.toml
rm -rf dist
uv build --wheel --out-dir dist
version=$(uv run --no-sync python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
uv export --format requirements-txt --no-hashes --no-emit-project --no-dev --extra agent --extra sem --extra train --output-file "dist/vexel-${version}-constraints.txt" >/dev/null
files=("vexel-${version}-py3-none-any.whl" "vexel-${version}-constraints.txt")
(cd dist && if command -v sha256sum >/dev/null; then sha256sum "${files[@]}"; else shasum -a 256 "${files[@]}"; fi) > dist/SHA256SUMS.txt
echo "built:"; ls -1 dist
