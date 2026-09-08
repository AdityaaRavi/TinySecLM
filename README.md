# TinySecLM

TinySecLM is an open-source research monorepo for training, evaluating, serving, and interactively testing small language models specialized in phishing and social-engineering detection. The long-term target is a calibrated sub-billion to low-billion parameter model that can run privately on-device.

This repository currently **provides reusable scaffolding, not a trained detector**: canonical data contracts, strict dataset conversion and leakage checks, SFT-format preparation, an Inspect AI task, structured-output parsing, metrics/error artifacts, swappable inference backends, a stable local API, and a deliberately modest React playground. The default backend is a deterministic mock so every required workflow runs offline without model weights.

<!-- > Model assessments are advisory. They do not guarantee that a message or URL is safe.-->

## Architecture

Canonical contracts are the center; native dataset and runtime details terminate at thin adapters.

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

The dependency rule is `core ← datasets/inference/training/evaluation ← api ← UI`. Dataset-native shapes never escape adapters; runtime-specific shapes never escape backends; UIs contain no prompt, label mapping, or scoring logic.

## Repository layout

```text
configs/                 versioned prompts and eval/serving examples
data/examples/           small CC0 synthetic examples that are safe to commit
data/raw/                ignored local source datasets
data/processed/          ignored generated canonical/SFT artifacts
packages/core/           canonical Pydantic contracts, prompt and parser utilities
packages/datasets/       adapters, JSONL I/O, validation, CLI
packages/training/       canonical-to-SFT conversion only
packages/evaluation/     Inspect task/scorer and aggregate metrics CLI
packages/inference/      protocol, factory, and inference_model implementations
packages/api/            stable FastAPI service
packages/api-wrapper/    typed TypeScript API wrapper
apps/playground/         disposable React/Vite reference UI
tests/                   complete offline fixture flow
.agent/                  agent playbooks, workflows, optional review personas
```

## Quick start: mock backend

Prerequisites are Git, `curl`, Node.js with Corepack, and a POSIX shell on macOS or Linux. `make bootstrap` installs a project-local `uv` when needed, installs Python 3.11, syncs the locked Python workspace, and installs the locked pnpm workspace. It downloads dependencies but no datasets or model weights.

```bash
cp .env.example .env
make bootstrap
make ci
```

Run one offline inference:

```bash
uv run tinysec-infer analyze \
  --backend mock \
  --text "Your bank account has been locked. Send the verification code now."
```

The mock uses obvious fixture-oriented keywords. It is visibly marked as a mock and is not evidence of model quality.

## API and playground

Start both development processes:

```bash
make demo
```

Open <http://127.0.0.1:5173>. The API is at <http://127.0.0.1:8000> and its OpenAPI document is at <http://127.0.0.1:8000/docs>. Stop both with Ctrl-C.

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

To use a separately configured OpenAI-compatible server:

```bash
TINYSEC_BACKEND=openai-compatible \
TINYSEC_MODEL_NAME=your-model \
TINYSEC_OPENAI_BASE_URL=http://localhost:11434/v1 \
uv run tinysec-api
```

The optional key comes only from `TINYSEC_OPENAI_API_KEY`. No commercial provider is hardcoded. The backend uses `POST {base_url}/chat/completions`, `max_tokens`, and the standard `choices[0].message.content` response. Confirm those fields against the chosen server. Content logging is off unless `TINYSEC_LOG_MESSAGE_CONTENT=true` is deliberately set for development.

### Run a local Qwen checkpoint

The `local-transformers` backend loads a complete local Hugging Face Qwen
checkpoint in-process; it does not start a model server, download files, or send
message content over the network. Install the optional runtime once in the
repository checkout:

```bash
uv sync --extra local-transformers
```

Set `TINYSEC_LOCAL_MODEL_PATH` to the checkpoint directory (the directory that
contains `config.json`, tokenizer files, and every model-weight shard), then
start the API normally:

```bash
TINYSEC_BACKEND=local-transformers \
TINYSEC_MODEL_NAME=Qwen2.5-1.5B-Instruct \
TINYSEC_LOCAL_MODEL_PATH=/path/to/Qwen2.5-1.5B-Instruct \
TINYSEC_LOCAL_DEVICE=auto \
TINYSEC_LOCAL_TORCH_DTYPE=auto \
uv run tinysec-api
```

For the playground, put those same values in `.env` and run `make demo`; the
demo launcher now respects the configured backend instead of forcing the mock.

`auto` prefers Apple Silicon MPS, then CUDA, then CPU. Set
`TINYSEC_LOCAL_DEVICE=cpu` to diagnose accelerator problems, or set
`TINYSEC_LOCAL_TORCH_DTYPE=float16` if the checkpoint/runtime requires it. The
loader uses Hugging Face's local-only mode and rejects a missing checkpoint
directory. It uses Qwen's chat template with the same system/user structure as
the repository's chat SFT records. The model must be trained or prompted to
return the canonical JSON assessment; malformed output is reported as an API
error rather than silently converted to a label.

The equivalent one-message shell command is:

```bash
uv run tinysec-infer analyze \
  --backend local-transformers \
  --model-name Qwen2.5-1.5B-Instruct \
  --local-model-path /path/to/Qwen2.5-1.5B-Instruct \
  --text "Your account is locked. Verify your password now."
```

### Initial local Qwen baseline

An initial **zero-shot** baseline was run with `Qwen2.5-1.5B-Instruct` through
the `local-transformers` backend on Apple Silicon MPS. The checkpoint was
loaded from the configured local path; no weights were changed and no message
content was sent to a hosted service.

The current baseline uses [MeAJOR v2.0](https://doi.org/10.5281/zenodo.18471483),
an anonymized CC-BY-4.0 corpus of 108,685 emails with documented labels
(`0 = benign`, `1 = phishing`). Because the release has no native partitions,
the local adapter assigns deterministic 80/10/10 train/validation/test splits
from each normalized email-content hash, keeping exact duplicates together.

A predeclared, balanced 100-example sample (50 benign, 50
phishing) selected deterministically from that held-out test assignment. The
run used `phishing_binary_v1` with deterministic decoding (`temperature=0`,
`max_output_tokens=128`); no weights, prompt, threshold, or model setting was
changed based on these results.

| Metric                            |                 Result |
| --------------------------------- | ---------------------: |
| Accuracy                          |         57.0% (57/100) |
| Phishing precision / recall / F1  |  53.8% / 100.0% / 0.70 |
| False positives / false negatives |                 43 / 0 |
| Valid structured-output rate      |                 100.0% |
| Mean latency                      | 6.35 seconds per email |

The fresh model caught every phishing email in this sample but over-classified
benign mail (86% false-positive rate); 91 responses also needed Markdown-fence
recovery. This is a reproducible zero-shot baseline for SFT and error analysis,
not a generalization claim. Prediction JSONL, summary, and error artifacts are
kept in ignored `runs/` output with the dataset hash, split/selection method,
prompt, model, device, and decoding metadata.

#### Dataset attribution and reuse

The MeAJOR v2.0 release is used under its
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). Cite it as:

> Cardoso, Francisco; Vitorino, João; Mendes, Paulo; Maia, Eva; Praça, Isabel
> (2026). _MeAJOR: Merged email Assets from Joint Open-source Repositories_
> (Version 2.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.18471483

Redistributions and derived datasets must retain this attribution, link the
license, and state any changes. MeAJOR contains anonymized material aggregated
from public email corpora; consult the
[dataset record](https://zenodo.org/records/18471483) and the source-corpus
terms before any use beyond this local research workflow. Raw dataset files are
not included in this repository.

### Research client examples

The local research client calls the same versioned API used for experiments and
shows the selected backend, model, latency, risk score, and parser warnings.
These screenshots illustrate its current benign and phishing assessments; they
are examples of model output, not a safety guarantee.

<p align="center">
  <img src="docs/pics/begnin-sample.png" alt="Research client showing a likely benign Qwen assessment" width="45%">
  <img src="docs/pics/phishing-sample.png" alt="Research client showing a likely phishing Qwen assessment" width="45%">
</p>

## Canonical schemas

The source of truth is `packages/core/src/tinyseclm_core/schemas.py`:

- `Message`: role plus non-empty text; supports single-message and multi-turn input.
- `DatasetProvenance`: source/version/record ID, license/URL, synthetic flag, transformations, attribution, and redistribution status.
- `CanonicalSecurityExample`: stable ID, messages, task, canonical/native labels, protected split, provenance, tactics, evidence, and open metadata.
- `EvidenceSpan`: message index, exact quote, tactic, and optional validated offsets.
- `SecurityAssessment`: label/risk plus optional tactics, evidence, action, and runtime metadata.
- `InferenceModelMetadata`: backend, model/revision, quantization, latency, token counts, raw output, and parse warnings.
- `SecurityAnalysisRequest` / `SecurityAnalysisResponse`: the stable inference and HTTP boundary.

The initial taxonomy supports `binary_phishing_detection`, labels `benign`/`phishing`, and splits `train`/`validation`/`test`. Pydantic rejects extra fields, empty messages, unsupported enum values, out-of-range risk scores, and malformed evidence.

## Data categories and split discipline

- **Training data** may update model weights.
- **Validation data** may select prompts, thresholds, checkpoints, and hyperparameters.
- **Public benchmark test data** estimates final generalization after choices are frozen.
- **Synthetic augmentation data** is generated data whose method and provenance must be recorded; it may belong to train or validation but is not inherently a benchmark.
- **Demo fixtures** are tiny, license-safe synthetic records for code tests, never a quality benchmark.

Test examples must never produce training records: doing so contaminates the held-out estimate and makes results incomparable. `tinysec-train` refuses test splits unless the conspicuous `--dangerously-allow-test-split-for-training` override is passed; output made with that override must not train a model.

## Dataset workflow

```bash
uv run tinysec-data list
uv run tinysec-data convert \
  --dataset fixture \
  --output data/processed/fixture.jsonl
uv run tinysec-data validate data/processed/fixture.jsonl
uv run tinysec-data stats data/processed/fixture.jsonl
```

Validation parses every external record and detects duplicate IDs plus normalized-content reuse across splits using SHA-256. Schema validation covers labels, non-empty messages, provenance, task types, and evidence spans. Conversion reports every skipped record and exits non-zero rather than silently dropping it.

## Training-data preparation

This repository prepares data but does not train a model.

```bash
uv run tinysec-train prepare \
  --input data/processed/fixture.jsonl \
  --output data/processed/fixture-sft.jsonl \
  --format chat \
  --prompt configs/prompts/phishing_binary_v1.txt \
  --splits train,validation

uv run tinysec-train prepare \
  --input data/processed/fixture.jsonl \
  --output data/processed/fixture-prompt-completion.jsonl \
  --format prompt-completion \
  --prompt configs/prompts/phishing_binary_v1.txt \
  --splits train,validation
```

Chat output has system/user/assistant messages; prompt-completion output has `prompt` and JSON `completion`. Prompt loading is explicit, substitutes `{conversation}` with plain replacement so message braces are inert, and records a SHA-256 hash for evaluation.

## Evaluation

The installed and locked integration targets Inspect AI `0.3.248` (allowed range `>=0.3.159,<0.4`). The task consumes canonical JSONL, filters a split, renders the versioned prompt, runs Inspect generation, parses JSON, preserves raw output, and scores label correctness. Inspect logs retain the task metadata, model configuration, sample inputs/outputs, scores, timestamp, prompt hash, dataset version/split, git commit, device description, package versions, and decoding parameters.

Verified offline Inspect smoke run:

```bash
uv run inspect eval packages/evaluation/src/tinyseclm_eval/task.py \
  --model mockllm/model \
  --limit 1 \
  --display plain \
  --log-dir runs/inspect-fixture
```

Inspect's `mockllm` validates runner wiring; it is not the TinySecLM heuristic backend and may emit malformed JSON. View logs with:

```bash
uv run inspect view --log-dir runs/inspect-fixture
```

For a real Inspect-compatible model, replace `mockllm/model` and optionally pass task arguments:

```bash
uv run inspect eval packages/evaluation/src/tinyseclm_eval/task.py@phishing_binary \
  --model openai/your-model \
  -T dataset_path=data/processed/fixture.jsonl \
  -T split=test
```

After exporting/normalizing per-sample records to the documented JSONL fields (`example_id`, `label`, `prediction`, `parse_valid`, `raw_output`, optional `latency_ms`, and `run_metadata`), aggregate them:

```bash
uv run tinysec-eval aggregate \
  --predictions data/examples/sample_predictions.jsonl \
  --output runs/example-summary.json
```

This writes accuracy, precision, recall, F1, FP/FN counts and rates, structured-output validity, confusion matrix, average latency, model/dataset metadata, and environment versions. It also writes `runs/example-summary-errors.jsonl` and `.csv` with false positives, false negatives, and malformed outputs for manual review. Use Inspect's viewer for full conversations and model responses; no custom HTML report is maintained.

The fully offline application-path equivalent is `make test-e2e`: native fixtures → adapter → canonical JSONL → prompt → mock prediction → canonical parser → aggregate metrics → API response.

## Adding a new dataset

### Step 1: inspect the source dataset

Before coding, write down the authoritative source location, version/revision, license, redistribution terms, available splits, native labels, text/conversation fields, record IDs, known duplicate families, synthetic status, and whether records may be redistributed. Check whether train/test variants share templates or messages. If licensing is unclear, do not download into this repository or commit samples; obtain clarification or create independently authored fixtures.

### Step 2: add an adapter module

Add `packages/datasets/src/tinyseclm_datasets/adapters/example_corpus.py`. This complete pattern uses explicit labels, deterministic UUIDv5 IDs, provenance, and actionable invalid-record failures:

```python
import uuid
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

from tinyseclm_core.schemas import CanonicalSecurityExample, DatasetProvenance, Message
from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, SecurityTaskType
from tinyseclm_datasets.base import DatasetAdapterMetadata, DatasetConversionReport

NAMESPACE = uuid.UUID("f434684c-f209-4bff-b7e5-481084cbc943")


class ExampleCorpusAdapter:
    metadata = DatasetAdapterMetadata(
        name="example-corpus",
        version="2026-01",
        license_id="CC-BY-4.0",
        source_url="https://example.org/dataset-card",
        supported_tasks=(SecurityTaskType.BINARY_PHISHING_DETECTION,),
        redistribution_permitted=True,
    )
    label_map: ClassVar[dict[str, SecurityLabel]] = {
        "legitimate": SecurityLabel.BENIGN,
        "fraud": SecurityLabel.PHISHING,
    }

    def load_native(self) -> Iterable[Mapping[str, Any]]:
        # Use datasets.load_dataset here, or yield local fixture records in tests.
        raise NotImplementedError("configure an explicit source/version")

    def convert_record(self, record: Mapping[str, Any]) -> CanonicalSecurityExample:
        native_id = str(record["id"])
        native_label = str(record["label"])
        if native_label not in self.label_map:
            raise ValueError(f"unknown example-corpus label: {native_label!r}")
        text = str(record["message"]).strip()
        if not text:
            raise ValueError("message is empty")
        split = DatasetSplit(str(record["split"]))
        return CanonicalSecurityExample(
            example_id=f"example-corpus-{uuid.uuid5(NAMESPACE, native_id)}",
            messages=[Message(role="sender", text=text)],
            task=SecurityTaskType.BINARY_PHISHING_DETECTION,
            label=self.label_map[native_label],
            native_label=native_label,
            split=split,
            provenance=DatasetProvenance(
                source_dataset=self.metadata.name,
                source_version=self.metadata.version,
                source_record_id=native_id,
                license_id=self.metadata.license_id,
                source_url=self.metadata.source_url,
                synthetic=bool(record.get("synthetic", False)),
                transformations=["trimmed surrounding whitespace", "mapped native label"],
                attribution="Example Corpus authors (2026).",
                redistribution_permitted=self.metadata.redistribution_permitted,
            ),
        )

    def convert(self) -> DatasetConversionReport:
        report = DatasetConversionReport()
        for index, record in enumerate(self.load_native(), start=1):
            try:
                report.records.append(self.convert_record(record))
            except (KeyError, TypeError, ValueError) as exc:
                report.skipped.append({
                    "source_record_id": str(record.get("id", index)),
                    "reason": str(exc),
                })
        return report
```

Never catch an unknown label and guess. A converter may collect skips for reporting, but the CLI exits non-zero when any record was skipped.

### Step 3: register the adapter

Export it from `adapters/__init__.py`, then make this exact edit in `registry.py`:

```python
from tinyseclm_datasets.adapters import ExampleCorpusAdapter, FixtureDatasetAdapter

DATASET_ADAPTERS = {
    "example-corpus": ExampleCorpusAdapter,
    "fixture": FixtureDatasetAdapter,
}
```

No dynamic imports or arbitrary module loading are used.

### Step 4: add fixture records

Add 2–8 tiny records under `data/examples/`. They must be independently authored, explicitly redistributable, or transformed enough only when the source license permits it. Cover every label and relevant split without copying sensitive real messages. Inject the example path/source into the adapter test; unit tests must not fetch the full dataset.

### Step 5: add tests

Required tests cover successful conversion, exact label mapping, actionable invalid-record/unknown-label handling, complete provenance, deterministic IDs across runs, duplicate ID detection, and normalized-content split leakage. Add evidence-offset and multi-turn cases if the source uses them.

### Step 6: convert the dataset

```bash
uv run tinysec-data convert \
  --dataset example-corpus \
  --output data/processed/example-corpus.jsonl
```

### Step 7: validate output

```bash
uv run tinysec-data validate data/processed/example-corpus.jsonl
uv run tinysec-data stats data/processed/example-corpus.jsonl
```

Review counts against the source card and investigate every skip, duplicate, or leakage result.

### Step 8: prepare training data

```bash
uv run tinysec-train prepare --input data/processed/example-corpus.jsonl \
  --output data/processed/example-corpus-chat.jsonl --format chat \
  --prompt configs/prompts/phishing_binary_v1.txt --splits train,validation

uv run tinysec-train prepare --input data/processed/example-corpus.jsonl \
  --output data/processed/example-corpus-pc.jsonl --format prompt-completion \
  --prompt configs/prompts/phishing_binary_v1.txt --splits train,validation
```

### Step 9: run evaluation

```bash
uv run inspect eval packages/evaluation/src/tinyseclm_eval/task.py@phishing_binary \
  --model mockllm/model -T dataset_path=data/processed/example-corpus.jsonl -T split=test

uv run tinysec-eval aggregate \
  --predictions runs/example-corpus-predictions.jsonl \
  --output runs/example-corpus-summary.json
```

Use the Inspect mock only for wiring; use an actual selected model for research metrics.

### Step 10: document licensing

Add source/version/URL, license identifier, attribution, redistribution restrictions, and fixture origin here and in adapter metadata. Raw datasets belong in ignored `data/raw/` or external storage unless their license explicitly permits repository redistribution. A public download does not imply redistribution permission.

Adapter pull-request checklist:

- [ ] Source/version/URL and license verified
- [ ] Redistribution and synthetic status documented
- [ ] Native labels mapped explicitly; unknowns rejected
- [ ] Stable IDs and complete provenance
- [ ] Commit-safe fixture covers labels/splits
- [ ] Conversion, invalid record, provenance, ID, duplicate, and leakage tests
- [ ] Conversion/validation/stats counts reviewed
- [ ] No test record included in SFT output
- [ ] README commands and licensing updated

## Adding an inference backend

Implement `SecurityModelInferenceInterface` under `packages/inference/src/tinyseclm_inference/inference_model/`, return only `SecurityAnalysisResponse`, isolate optional runtime dependencies in that package, expose explicit configuration/timeouts, preserve raw output and metadata, and add it to the small mapping in `factory.py`. Mock the runtime transport in tests and add API integration coverage. Do not import the concrete model into routes or the playground; clients should require no change.

## Adding a UI

Create a client under `apps/` and consume `@tinyseclm/api-wrapper`:

```typescript
const result = await client.analyze({
  messages: [{ role: "sender", text }],
});
```

Keep prompts, runtime settings, model calls, labels, and scoring on the server side. Add loading/errors, basic accessibility, a smoke test, and local startup docs. Browser extensions, iOS apps, and CLIs should all use the same `/v1/analyze` boundary.

## Reproducibility conventions

Keep generated artifacts under ignored `runs/` and use JSON/JSONL/CSV rather than a custom tracker. Record model and tokenizer identifiers/revisions, backend, quantization, prompt path/hash, dataset/version/split, decoding/training config, seed, timestamp, git commit, hardware/runtime, package versions, raw output, parsed prediction, latency, token counts, parse failures, metrics, and artifact paths. Commit versioned configs and small result summaries when publishing an experiment; do not commit weights.

## Privacy and security

Messages may contain private content, credentials, malicious URLs, or prompt injection. Logging records request ID, message count/length, latency, backend, and error category—not content—by default. Never execute or fetch URLs found in analyzed content. Select a hosted backend only through explicit configuration and understand where it sends data. Do not commit private conversations or secrets. See `SECURITY.md`.

## Current limitations

- No trained model, tokenizer, trainer, weights, calibration, or on-device runtime is included.
- The mock is deterministic test behavior, not a detector.
- Only binary phishing labels and JSON output are implemented.
- OpenAI-compatible servers vary; streaming and provider-specific fields are intentionally absent.
- Inspect execution logs are primary; normalized aggregation JSONL is a small interchange contract, not an automatic experiment database.
- The hand-maintained TypeScript contract is protected by FastAPI OpenAPI shape tests but is not generated.
- Playwright is omitted to avoid browser installation brittleness; Vitest exercises the full playground request/verdict flow.

## Suggested next model-research steps

1. Integrate one clearly licensed public phishing corpus with strict deduplication and a frozen public test split.
2. Establish a non-generative baseline (for example TF-IDF/logistic regression) and a small instruct-model zero-shot baseline.
3. Define operational precision/recall and calibration targets, especially costly false positives.
4. Fine-tune a small model using only train/validation, then run the frozen test once selected.
5. Perform error analysis by tactic and message source; add adversarial/prompt-injection tests.
6. Compare quantization levels on model size, memory, latency, structured-output validity, and quality before attempting Core ML or another on-device path.

## Development commands

```bash
make bootstrap   # install locked Python/TypeScript workspaces
make format      # format and safe auto-fixes
make lint        # Ruff, Prettier check, ESLint
make typecheck   # strict mypy and TypeScript
make test        # Python, API client, playground tests
make test-e2e    # offline fixture pipeline
make validate    # repository/agent-guidance consistency
make demo        # mock API + playground
make ci          # all required non-demo checks
```

Dependency assumptions are locked in `uv.lock` and `pnpm-lock.yaml`. Important resolved versions at scaffold validation were Python 3.11-compatible packages: Inspect AI 0.3.248, Pydantic 2.13.4, datasets 4.8.5, FastAPI 0.139.2, httpx 0.28.1, scikit-learn 1.9.0, React 19.1, Vite 7.3, and TypeScript 5.9.
