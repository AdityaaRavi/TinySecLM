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

### Initial model baseline

The initial model is `Qwen2.5-1.5B-Instruct`.

> Qwen et al. (2025). _Qwen2.5 Technical Report_. arXiv:2412.15115.
> https://doi.org/10.48550/arXiv.2412.15115

An initial zero-shot run used this checkpoint through the local Transformers
backend on Apple Silicon MPS. No model weights were changed and no message
content was sent to a hosted service.

The evaluation used a predeclared, deterministic, balanced 100-example sample
(50 benign and 50 phishing) from the held-out partition of MeAJOR v2.0. It used
the `phishing_binary_v1` prompt, deterministic decoding (`temperature=0`), and
at most 128 generated tokens.

| Metric                            |                 Result |
| --------------------------------- | ---------------------: |
| Accuracy                          |         57.0% (57/100) |
| Phishing precision / recall / F1  |  53.8% / 100.0% / 0.70 |
| False positives / false negatives |                 43 / 0 |
| Valid structured-output rate      |                 100.0% |
| Mean latency                      | 6.35 seconds per email |

The model caught all phishing examples in this small sample but produced an
86% benign-mail false-positive rate; 91 responses required Markdown-fence
recovery. This is a zero-shot reference point for SFT and error analysis, not a
generalization claim or a deployment-quality result. Generated run artifacts
remain outside version control and record the exact data, prompt, runtime, and
decoding configuration.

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

## Research plan

1. Validate the dataset conversion and run a full held-out evaluation with a
   frozen protocol; add an independently sourced external test set before making
   comparative claims.
2. Establish non-generative and zero-shot reference baselines, then define
   operating-point and calibration targets that reflect the cost of false
   positives and false negatives.
3. Fine-tune the selected compact model using train/validation data only, select
   the approach before evaluating the protected test set, and perform tactic- and
   source-level error analysis.
4. Compare quantization, memory, latency, structured-output validity, and
   quality before pursuing an optimized on-device runtime.

Current constraints are intentional research limitations: no TinySecLM
phishing-specific fine-tuned weights or calibrated threshold are included; the
baseline is a small zero-shot sample; only binary JSON assessments are
implemented; and local generation is single-process, serialized, and not yet
optimized for batching or mobile deployment.
