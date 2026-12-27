# Running TinySecLM

This guide contains local setup and research workflow commands. Raw datasets,
model weights, generated artifacts, and message content are not committed to
the repository.

For the standalone [iPhone client](../apps/ios/README.md), follow its separate build guide. The mock demo below needs no model artifacts. The iPhone client needs local weights and Xcode. See the [research results](../README.md#research-results) for the evaluation sequence.

## Local research artifacts

Run commands from the repository root. Model weights, adapters, frozen processed
splits, and saved results live in the Git-ignored `artifacts/` directory:

- `artifacts/models/`: original Hugging Face checkpoint, with pinned revision.
- `artifacts/models-mlx/`: converted 4-bit MLX checkpoint.
- `artifacts/adapters/`: local MLX training checkpoints.
- `artifacts/modal-lora-results/`: five PEFT adapters and validation results.
- `artifacts/processed/`: frozen canonical data and train/validation inputs.
- `artifacts/evaluations/`: saved local evaluation runs.
- `artifacts/datasets/` and `artifacts/raw/`: source metadata and raw datasets.

Use these local files directly; no external ML drive is required. Historical
manifests and run metadata retain their original paths for provenance; do not
rewrite them or regenerate frozen splits just to change storage locations.
Install runtime dependencies in `.venv/` with `uv sync` and the appropriate
extra; old external virtual environments and package caches are not portable.
Never commit artifacts, model weights, or private dataset contents.

## Install

Prerequisites are Git, `curl`, Node.js with Corepack, and a POSIX shell on macOS
or Linux. The bootstrap command installs a project-local `uv` when needed,
installs Python 3.11, syncs the locked Python workspace, and installs the locked
pnpm workspace.

```bash
cp .env.example .env
make bootstrap
make ci
```

## Mock backend and playground

The default backend is a deterministic mock for offline workflow tests. It is
not a phishing detector and is not evidence of model quality.

```bash
uv run tinysec-infer analyze \
  --backend mock \
  --text "Your bank account has been locked. Send the verification code now."

make demo
```

The playground is available at <http://127.0.0.1:5173>; the API and its OpenAPI
document are at <http://127.0.0.1:8000> and <http://127.0.0.1:8000/docs>.

```bash
curl -X POST http://localhost:8000/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{
      "role": "sender",
      "text": "Your bank account has been locked. Send the verification code now."
    }]
  }'
```

## Local Transformers inference

The `local-transformers` backend loads a complete local Hugging Face
[`Qwen2.5-1.5B-Instruct`](../README.md#qwen-15b) checkpoint in-process. It does not start a separate
model server, download weights, or send message content over the network.

> Qwen et al. (2025). _Qwen2.5 Technical Report_. arXiv:2412.15115.
> https://doi.org/10.48550/arXiv.2412.15115

Install the optional runtime, set the checkpoint directory, and start the API:

```bash
uv sync --extra local-transformers

TINYSEC_BACKEND=local-transformers \
TINYSEC_MODEL_NAME=Qwen2.5-1.5B-Instruct \
TINYSEC_LOCAL_MODEL_PATH=artifacts/models/Qwen2.5-1.5B-Instruct/989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
TINYSEC_LOCAL_DEVICE=auto \
TINYSEC_LOCAL_TORCH_DTYPE=auto \
uv run tinysec-api
```

The checkpoint directory must contain `config.json`, tokenizer files, and every
weight shard. `auto` prefers Apple Silicon MPS, then CUDA, then CPU. Set
`TINYSEC_LOCAL_DEVICE=cpu` for accelerator diagnosis. For the playground, place
the same values in `.env` and run `make demo`; the launcher honors the selected
backend.

To call the backend directly:

```bash
uv run tinysec-infer analyze \
  --backend local-transformers \
  --model-name Qwen2.5-1.5B-Instruct \
  --local-model-path artifacts/models/Qwen2.5-1.5B-Instruct/989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --text "Your account is locked. Verify your password now."
```

## Apple Silicon MLX + LoRA inference

This example uses the [MeAJOR](../README.md#meajor) adapter from the [early MLX experiments](research/qwen_baselines.md).

The MLX backend loads the 4-bit converted model and an optional LoRA adapter in
the same process. Keep model weights, adapters, and evaluation artifacts in
the Git-ignored `artifacts/` directory and the runtime in the local `.venv/`. The adapter value is the
directory containing `adapter_config.json` and `adapters.safetensors`, not the
weight file itself.

From the repository root, install the MLX runtime in the local environment:

```bash
uv sync --extra local-mlx
```

Start the API with the fine-tuned adapter:

```bash
TINYSEC_BACKEND=local-mlx \
TINYSEC_MODEL_NAME=Qwen2.5-1.5B-Instruct-MeAJOR-LoRA-600 \
TINYSEC_LOCAL_MODEL_PATH=artifacts/models-mlx/Qwen2.5-1.5B-Instruct/989aa7980e4cf806f80c7fef2b1adb7bc71aa306-4bit \
TINYSEC_MLX_ADAPTER_PATH=artifacts/adapters/qwen2_5_1_5b_meajor_mlx_qlora_v1_retry \
TINYSEC_EXPERIMENTS_DIR=artifacts/evaluations \
uv run tinysec-api
```

Omit `TINYSEC_MLX_ADAPTER_PATH` and use a distinct `TINYSEC_MODEL_NAME` to run
the base 4-bit MLX model. The playground uses this API automatically; it does
not need a separate model configuration.

### Evaluate a configured model

Run the base model and each selected adapter separately on the frozen
validation split. The evaluator calls the active local API, so every runtime
uses the same prompt and parser. It refuses the protected test split unless
you supply its explicit override.

```bash
uv run tinysec-eval run-api \
  --dataset artifacts/processed/meajor-v2-content-hash-lora-v2/canonical.jsonl \
  --split validation \
  --run-id qwen2_5_1_5b_meajor_lora_600_validation_v1 \
  --adapter-label "MeAJOR LoRA, 600 steps" \
  --output-dir artifacts/evaluations/qwen2_5_1_5b_meajor_lora_600_validation_v1
```

Each output directory contains `predictions.jsonl`, `errors.jsonl`,
`errors.csv`, `run-metadata.json`, and `summary.json`. These are the durable,
local record of a run. The API exposes only non-sensitive values from
`summary.json` and `run-metadata.json` at `GET /v1/experiments`; the playground
uses that endpoint for the comparison table.

## OpenAI-compatible inference

An externally hosted or local OpenAI-compatible server may also be configured:

```bash
TINYSEC_BACKEND=openai-compatible \
TINYSEC_MODEL_NAME=your-model \
TINYSEC_OPENAI_BASE_URL=http://localhost:11434/v1 \
uv run tinysec-api
```

Set `TINYSEC_OPENAI_API_KEY` only when the selected server requires it. Content
logging remains off unless `TINYSEC_LOG_MESSAGE_CONTENT=true` is deliberately
set for development.

## Dataset conversion and SFT preparation

List the available adapters, then convert a local [MeAJOR v2.0](../README.md#meajor) Parquet release.
The adapter rejects unknown labels and validates IDs and cross-split duplicate
content before writing canonical JSONL.

```bash
mkdir -p artifacts/processed
uv run tinysec-data list

TINYSEC_MEAJOR_SOURCE_PATH=/path/to/meajor_cleaned_preprocessed.parquet.gzip \
uv run tinysec-data convert \
  --dataset meajor-v2 \
  --output artifacts/processed/meajor-v2.jsonl

uv run tinysec-data validate artifacts/processed/meajor-v2.jsonl
uv run tinysec-data stats artifacts/processed/meajor-v2.jsonl
```

Prepare only train and validation records for supervised fine-tuning:

```bash
uv run tinysec-train prepare \
  --input artifacts/processed/meajor-v2.jsonl \
  --output artifacts/processed/meajor-v2-sft.jsonl \
  --format chat \
  --prompt configs/prompts/phishing_binary_v1.txt \
  --splits train,validation
```

The training CLI refuses test data unless its conspicuous override is supplied;
artifacts created with that override must not train a model.

## Evaluation

Use Inspect AI for a model run and the TinySecLM aggregator for canonical
prediction records. `mockllm` is only a runner-wiring check, not a benchmark.

```bash
uv run inspect eval packages/evaluation/src/tinyseclm_eval/task.py \
  --model mockllm/model \
  --limit 1 \
  --display plain \
  --log-dir runs/inspect-fixture

uv run tinysec-eval aggregate \
  --predictions data/examples/sample_predictions.jsonl \
  --output runs/example-summary.json
```

The aggregator reports accuracy, precision, recall, F1, false-positive and
false-negative rates, structured-output validity, confusion matrix, latency,
and model/dataset metadata. Keep generated outputs under ignored `runs/` and
record the model/tokenizer revision, data version/split, prompt hash, decoding,
seed, hardware/runtime, package versions, and git commit.

## Development commands

```bash
make format      # format and safe auto-fixes
make lint        # Ruff, Prettier check, ESLint
make typecheck   # strict mypy and TypeScript
make test        # Python, API client, playground tests
make test-e2e    # offline fixture pipeline
make validate    # repository/agent-guidance consistency
make demo        # mock API + playground
make ci          # all required non-demo checks
```

When adding a dataset, preserve source/version/license/provenance, explicit
label mapping, deterministic IDs, commit-safe fixtures, and duplicate/leakage
tests. Native dataset shapes stop at adapters; runtime-specific details stop at
inference backends.
