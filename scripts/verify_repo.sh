#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

required=(
  AGENTS.md CLAUDE.md .github/copilot-instructions.md .agent/README.md
  .agent/skills/add-dataset.md .agent/skills/add-model-backend.md
  .agent/skills/run-model-experiment.md .agent/skills/add-evaluation-metric.md
  .agent/skills/add-ui-client.md .agent/skills/release-experiment-results.md
  .agent/workflows/feature.md .agent/workflows/bugfix.md
  .agent/workflows/experiment.md .agent/workflows/dataset-integration.md
)
for path in "${required[@]}"; do
  [[ -f "$path" ]] || { printf 'missing required guidance: %s\n' "$path" >&2; exit 1; }
done
grep -q 'AGENTS.md' CLAUDE.md
grep -q 'AGENTS.md' .github/copilot-instructions.md
for command in bootstrap lint format typecheck test test-e2e validate demo ci; do
  grep -q "^${command}:" Makefile || { printf 'missing Make target: %s\n' "$command" >&2; exit 1; }
done
printf 'Repository structure and agent guidance are consistent.\n'

