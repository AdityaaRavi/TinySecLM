#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
uv_bin="$(command -v uv || printf '%s' "$repo_dir/.tools/uv")"
cd "$repo_dir"

cleanup() {
  kill "${api_pid:-}" "${web_pid:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

printf 'TinySecLM mock API: http://127.0.0.1:8000\n'
printf 'TinySecLM playground: http://127.0.0.1:5173\n'
printf 'Mock responses are deterministic heuristics, not model predictions. Press Ctrl-C to stop.\n'
TINYSEC_BACKEND=mock "$uv_bin" run tinysec-api &
api_pid=$!
corepack pnpm --filter @tinyseclm/playground dev &
web_pid=$!
wait "$api_pid" "$web_pid"

