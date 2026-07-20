#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
uv_bin="$(command -v uv || true)"
if [[ -z "$uv_bin" ]]; then
  uv_bin="$repo_dir/.tools/uv"
  if [[ ! -x "$uv_bin" ]]; then
    mkdir -p "$repo_dir/.tools"
    installer="$(mktemp)"
    curl -LsSf https://astral.sh/uv/install.sh -o "$installer"
    UV_INSTALL_DIR="$repo_dir/.tools" sh "$installer"
    rm -f "$installer"
  fi
fi

cd "$repo_dir"
"$uv_bin" python install 3.11
"$uv_bin" sync --all-packages --dev
corepack enable --install-directory "$repo_dir/.tools/node" >/dev/null 2>&1 || true
corepack pnpm install --frozen-lockfile
printf 'TinySecLM dependencies installed.\n'

