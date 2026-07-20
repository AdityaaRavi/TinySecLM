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
  packages/datasets/AGENTS.md packages/evaluation/AGENTS.md
  packages/training/AGENTS.md packages/inference/AGENTS.md packages/api/AGENTS.md
  apps/playground/AGENTS.md
  .agent/subagents/dataset-reviewer.md .agent/subagents/evaluation-reviewer.md
  .agent/subagents/privacy-reviewer.md .agent/subagents/model-experiment-reviewer.md
  .agent/subagents/repo-maintainer.md
)
for path in "${required[@]}"; do
  [[ -f "$path" ]] || { printf 'missing required guidance: %s\n' "$path" >&2; exit 1; }
done
grep -q 'AGENTS.md' CLAUDE.md
grep -q 'AGENTS.md' .github/copilot-instructions.md
for path in packages/*/AGENTS.md apps/*/AGENTS.md; do
  grep -q 'Inherits `/AGENTS.md`' "$path" || {
    printf 'package guidance must inherit root AGENTS.md: %s\n' "$path" >&2
    exit 1
  }
done
for command in bootstrap lint format typecheck test test-e2e validate demo ci; do
  grep -q "^${command}:" Makefile || { printf 'missing Make target: %s\n' "$command" >&2; exit 1; }
done
printf 'Repository structure and agent guidance are consistent.\n'
