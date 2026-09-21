# TinySecLM

I am working on creating TinySecLM, a privacy-focused SLM that could run on-device on a smartphone and detect phishing and social engineering attacks over multi-turn conversations across email, SMS, etc.

To that end, I started with building the research infrastructure for building and evaluating such small language models. Now, to build an initial model, I am working on fine-tuning the `Qwen2.5-1.5B-Instruct` model.

## Current status

The research foundation is in place:

- Canonical Pydantic schemas define messages, provenance, examples, assessments,
  evidence, and API requests/responses.
- The MeAJOR v2.0 dataset adapter converts the local Parquet release, maps its
  labels explicitly, and assigns deterministic content-hash train/validation/test
  partitions while keeping duplicate content together.
- Training preparation produces chat and prompt-completion SFT records without
  allowing protected test records into training by default.
- Evaluation provides an Inspect AI task, normalized prediction artifacts, and
  accuracy, precision, recall, F1, false-positive/negative, validity, and
  latency metrics.
- The API and reference playground work with deterministic mock,
  OpenAI-compatible, in-process local Transformers, and Apple Silicon MLX
  backends, including a local LoRA adapter.

### First held-out comparison: base model and LoRA adapter

The initial model is `Qwen2.5-1.5B-Instruct`.

> Qwen et al. (2025). _Qwen2.5 Technical Report_. arXiv:2412.15115.
> https://doi.org/10.48550/arXiv.2412.15115

Both runs used the same predeclared, deterministic, balanced 100-example sample
(50 benign and 50 phishing) from the held-out MeAJOR v2.0 test partition. They
used the `phishing_binary_v1` prompt, deterministic decoding (`temperature=0`),
and at most 128 generated tokens. Inference ran locally through MLX with the
same Q4 base checkpoint on Apple Silicon; no message content was sent to a
hosted service.

| Metric | Base Qwen2.5-1.5B | LoRA, 600 iterations |
| --- | ---: | ---: |
| Accuracy | 61.6% (61/99 parsed) | 77.0% (77/100) |
| Phishing precision | 59.3% | 77.6% |
| Phishing recall | 71.4% | 76.0% |
| Phishing F1 | 0.648 | 0.768 |
| False positives / false negatives | 24 / 14 | 11 / 12 |
| Benign-mail false-positive rate | 48.0% | 22.0% |
| Valid structured-output rate | 99.0% | 100.0% |
| Mean latency | 3.57 seconds per email | 3.32 seconds per email |

The adapter is an initial QLoRA-style MLX run: rank 8, scale 16, dropout 0.05,
trained for 600 iterations. Adapters were added to the query (`q_proj`) and
value (`v_proj`) projections in the self-attention blocks of the final 16
transformer layers. This is a deliberately small, focused adaptation: it lets
the model adjust what information it attends to and what it carries forward,
without retraining the full 1.5B-parameter model.

On this small fixed sample, the adapter reduced false positives from 24 to 11
while also reducing false negatives from 14 to 12. It is an encouraging first
result, not a generalization or deployment claim. Future choices must be made
on validation data; the held-out test sample should be reserved for final
confirmation. Generated run artifacts remain outside version control and record
the exact data, prompt, runtime, and decoding configuration.

The baseline dataset is MeAJOR v2.0.

> Cardoso, Francisco; Vitorino, João; Mendes, Paulo; Maia, Eva; Praça, Isabel
> (2026). _MeAJOR: Merged email Assets from Joint Open-source Repositories_
> (Version 2.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.18471483

### Interactive inference playground

The reference playground calls the same versioned API used in experiments and
shows the selected backend, model, latency, risk score, and parser warnings.
These examples illustrate current model output, not a safety guarantee.

Completed local evaluation runs are also shown in a comparison table. It reads
only saved run metadata and aggregate metrics through the API, never message or
prediction content. See the [running guide](docs/running.md#apple-silicon-mlx--lora-inference)
for the MLX setup and external-drive artifact layout.

<p align="center">
  <img src="docs/pics/begnin-sample.png" alt="Research client showing a likely benign Qwen assessment" width="45%">
  <img src="docs/pics/phishing-sample.png" alt="Research client showing a likely phishing Qwen assessment" width="45%">
</p>

## Architecture

Canonical contracts are the center; native dataset and runtime details terminate
at thin adapters.

```mermaid
flowchart LR
    Source["Public dataset"] --> Adapter["Dataset adapter"]
    Adapter --> Canonical["Canonical examples\ncore schemas"]
    Canonical --> SFT["SFT preparation"]
    Canonical --> Inspect["Inspect AI task"]
    Inspect --> Artifacts["Inspect logs + JSON/JSONL metrics"]
    Request["API request\ncore schema"] --> Backend["SecurityModelInferenceInterface"]
    Backend --> Assessment["Security assessment\ncore schema"]
    Assessment --> API["FastAPI /v1"]
    API --> Client["TypeScript API wrapper"]
    Client --> Web["Reference playground"]
    Client -.-> Future["Extension / iOS / CLI"]
```

The dependency rule is `core ← datasets/inference/training/evaluation ← api ←
UI`. Dataset-native shapes stop at adapters, runtime-specific shapes stop at
backends, and UIs contain no prompts, label mapping, or scoring logic.

## Canonical schemas

The source of truth is
`packages/core/src/tinyseclm_core/schemas.py`:

- `Message` — role and non-empty text for single-message and multi-turn input.
- `DatasetProvenance` — source, version, record ID, license, transformations,
  attribution, and redistribution status.
- `CanonicalSecurityExample` — stable ID, messages, task, labels, protected
  split, provenance, tactics, evidence, and metadata.
- `EvidenceSpan` — message index, exact quote, tactic, and optional offsets.
- `SecurityAssessment` and `InferenceModelMetadata` — prediction, risk,
  evidence, model identity, latency, tokens, raw output, and parser warnings.
- `SecurityAnalysisRequest` / `SecurityAnalysisResponse` — the stable inference
  and HTTP boundary.

The initial taxonomy supports `binary_phishing_detection` with `benign` and
`phishing` labels. Pydantic rejects malformed records, including empty messages,
unknown enum values, invalid risk scores, and invalid evidence.

## Repository layout

```text
configs/                 versioned prompts and evaluation/serving configuration
data/examples/           small commit-safe fixtures
data/raw/                ignored local source datasets
data/processed/          ignored canonical and SFT artifacts
packages/core/           canonical contracts, prompt, and parser utilities
packages/datasets/       adapters, validation, JSONL I/O, and CLI
packages/training/       canonical-to-SFT conversion
packages/evaluation/     Inspect task/scorer and aggregate metrics CLI
packages/inference/      inference contract, factory, and backends
packages/api/            FastAPI service
packages/api-wrapper/    typed TypeScript API wrapper
apps/playground/         React/Vite reference UI
tests/                   offline end-to-end fixture flow
```

## Running and research documentation

Operational setup, mock and local-model inference, dataset conversion,
evaluation, and development commands are in the [running guide](docs/running.md).
The current model/dataset selection rationale and planned experiment design are
in [model and dataset selection](docs/research/model_dataset_selection.md).

## What's next

1. Vary the LoRA configuration: compare adapted attention projections (query and
   value only versus all attention projections) and layer ranges (last 4, 8, 16,
   or all layers). Use validation data to identify the best model.
2. Quantize that best model aggressively and measure how small it can become
   while retaining useful phishing-detection performance.
3. Move from model tuning to model compression: investigate what can be removed
   to make the model smaller and faster without giving up too much performance.
4. Try model distillation, using the best model as a teacher for a much smaller
   student that can run comfortably on a phone.
5. Explore on-device-only adapters: personalize a model for a specific user
   without their data ever leaving their phone.

Current constraints are intentional research limitations: no TinySecLM
phishing-specific fine-tuned weights or calibrated threshold are included in the
repository; the first comparison is limited to a 100-example test sample; only
binary JSON assessments are implemented; and local generation is single-process,
serialized, and not yet optimized for batching or mobile deployment.
