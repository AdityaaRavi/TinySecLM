# Agent context index

Start here:

1. Read `/AGENTS.md`.
2. Read the nearest package-level `AGENTS.md`.
3. Read the relevant playbook in `/.agent/skills`.
4. Inspect existing tests and interfaces.
5. Implement and validate the smallest coherent change.

Important paths:

- Canonical schemas: `packages/core/src/tinyseclm_core/schemas.py`
- Prompt/parser contracts: `packages/core/src/tinyseclm_core/prompts.py`, `parsing.py`
- Dataset registry: `packages/datasets/src/tinyseclm_datasets/registry.py`
- Evaluation task/scorer: `packages/evaluation/src/tinyseclm_eval/task.py`, `scorers.py`
- Inference protocol: `packages/inference/src/tinyseclm_inference/protocol.py`
- Concrete inference models: `packages/inference/src/tinyseclm_inference/inference_model/`
- API routes: `packages/api/src/tinyseclm_api/routes/`
- Root commands: `Makefile`
- Dataset integration guide: `README.md#adding-a-new-dataset`
- Optional review personas: `.agent/subagents/`
