# Modal LoRA variation pilot

This runs a small, controlled QLoRA sweep for the README's first next step.
It uses the pinned `Qwen/Qwen2.5-1.5B-Instruct` checkpoint and the existing
MeAJOR v2.0 content-hash train/validation split. The protected test partition
is never read, uploaded, or scored. Choose a winner on validation before any
final test run.

## What changes across runs

Every run uses the same 2,400 training rows (1,200 per label), 200 validation
rows (100 per label), seed 42, 240 optimizer steps, effective batch size 8,
NF4 4-bit base, 1024-token cap, and deterministic JSON generation. Rows whose
complete chat template exceeds 1024 tokens are excluded in the container and
the exact counts are saved with every run. The five adapter variants are:

| Run                | Attention projections     | Layers                                   |
| ------------------ | ------------------------- | ---------------------------------------- |
| `qv_last8`         | query, value              | final 8                                  |
| `qv_last16`        | query, value              | final 16; closest to the local MLX pilot |
| `qv_all28`         | query, value              | all 28                                   |
| `attention_last16` | query, key, value, output | final 16                                 |
| `attention_all28`  | query, key, value, output | all 28                                   |

The local MLX adapter and these PEFT adapters use different training runtimes;
their validation results are the comparison basis, not the previously viewed
100-example test sample. A quantized base validation run is saved with the
first selected variant. Reported accuracy and F1 use parsed outputs, and
`accuracy_all_rows` counts malformed outputs as wrong. Inspect validity and
false-positive rate alongside F1. A 200-row validation set is a pilot signal,
not a production estimate.

## Cost controls and account setup

As of September 2026, [Modal lists](https://modal.com/pricing) the L4 at
$0.000222/second, CPU at $0.0000131/core/second, and memory at
$0.00000222/GiB/second. With two CPU cores, 12 GiB RAM, and a 90-minute hard
function timeout, all five runs have a listed compute ceiling near **$7.42**.
Actual billing can differ with platform changes, retries, other account usage,
or charges outside these three resources. The launcher runs jobs sequentially,
uses one container per function, has no retries, and refuses a configured
listed-price ceiling over $20. It does not enforce an account-wide hard cap.

The Starter plan currently includes [$30/month in compute credit](https://modal.com/pricing),
but GPU use [requires a payment method](https://modal.com/docs/guide/gpu).
Before running, sign in, add a payment method, and set the Workspace **net
spend limit to $0** on Modal's Usage & Billing page. Modal documents that this
limit stops workloads that would incur out-of-pocket charges; a Workspace usage
limit such as $25 adds a second guardrail. Check remaining credit first if
other projects use the account. The script's estimate is not a substitute for
these dashboard limits. Modal's [budget guide](https://modal.com/docs/guide/budgets)
explains the difference between usage and net spend caps.

## Install and authenticate

Use Python 3.11–3.13 and the repository's `uv` installation:

```sh
cd /Volumes/Coding/TinySecLM
uv sync --extra modal
.venv/bin/modal setup
```

`modal setup` opens a browser and saves your Modal token locally. Do not paste
the token into this repository or send it in chat. The Qwen checkpoint is
public, so this pilot does not need a Hugging Face API key.

## Run

Use an output directory outside Git, such as the external data drive:

```sh
cd /Volumes/Coding/TinySecLM
.venv/bin/modal run scripts/modal_lora.py \
  --data-dir /Volumes/ml-datasets/tinyseclm/processed/meajor-v2-content-hash-lora-v2/mlx-lora-data \
  --output-dir /Volumes/ml-datasets/tinyseclm/modal-lora-results
```

The launcher verifies the frozen manifest and source checksums before upload.
It uploads only the sampled `train.jsonl`, `valid.jsonl`, and manifest to a
private Modal Volume, trains one run at a time, and downloads each adapter and
validation result as it finishes. The first launch builds a container image
and downloads the pinned base model; the model cache is retained in a separate
Volume for later runs. Data and checkpoints remain in Modal Volumes until you
remove them. Do not place downloaded artifacts in Git.

To stage data without starting a GPU, add `--stage-only`. To try one variant,
add `--variation qv_last16`. A failed or interrupted batch can be resumed by
running a still-unrun variant individually; a variant with an existing Modal
results directory is intentionally not overwritten. The associated data ID
is deterministic for the two staged files.

The output folder contains the data ID, `comparison.json` sorted by validation
F1 and then false-positive rate, and one directory per variant with:

- `adapter/`: PEFT LoRA weights, tokenizer, and adapter configuration; combine
  with the pinned Qwen base revision for inference.
- `summary.json`: precision, recall, F1, false-positive/negative rates, validity,
  Brier score, latency, and parsed/all-row accuracy on validation.
- `run-metadata.json`: data/prompt hashes, model revision, exact adapter modules,
  runtime versions, GPU, peak CUDA memory, training time, and adapter size.
- `predictions.jsonl`: example IDs, labels, model outputs, and parse status for
  error review. This can contain model-generated text and stays outside Git.

The `base_validation` directory contains the same validation scoring for the
unadapted quantized model. Training loss is recorded for debugging but is not
used to pick a winner. This workflow does not run the protected test split.
PEFT adapter files are the tuned models here; converting them for MLX or phone
deployment is a separate compatibility and quantization step.

## Recover or clean up

If a download is interrupted, [Modal's Volume CLI](https://modal.com/docs/cli/latest/volume)
can retrieve the results directory:

```sh
.venv/bin/modal volume ls tinyseclm-lora-results
.venv/bin/modal volume get tinyseclm-lora-results /DATA_ID \
  /Volumes/ml-datasets/tinyseclm/modal-lora-results/DATA_ID
```

After confirming local copies, remove the sampled data and result Volumes from
Modal using `modal volume rm` or the dashboard, if desired. Keep the model
cache only while additional runs are planned. Volume storage is listed at
$0.09/GiB/month with 1 TiB/month included, but storage can persist and Modal
may bill deleted data for up to four days; see [Volume pricing](https://modal.com/docs/guide/volumes).
