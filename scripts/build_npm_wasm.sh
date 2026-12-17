#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v wasm-pack >/dev/null 2>&1; then
  echo "error: wasm-pack is required. Install via: cargo install wasm-pack" >&2
  exit 1
fi

cd "${REPO_ROOT}"
echo "[mechcore-3d] Building crates/mechcore-wasm (target=nodejs) -> packages/mechcore-3d/pkg"
wasm-pack build crates/mechcore-wasm --target nodejs --out-dir ../../packages/mechcore-3d/pkg
echo "[mechcore-3d] Building crates/mechcore-wasm (target=web, stateless edge) -> packages/mechcore-3d/pkg-edge"
wasm-pack build crates/mechcore-wasm --target web --out-dir ../../packages/mechcore-3d/pkg-edge

echo "[mechcore-3d] Build complete. Generated files:"
ls -lh "${REPO_ROOT}/packages/mechcore-3d/pkg" "${REPO_ROOT}/packages/mechcore-3d/pkg-edge"
