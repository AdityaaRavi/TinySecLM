# Frozen validation benchmark and progress report

This workflow compares the pinned [Qwen2.5-1.5B](../README.md#qwen-15b) base and all five saved Modal
LoRA adapters on the same 5,000 examples. It performs inference only. Checkpoints,
inputs, selection, prompt and decoding are frozen before model evaluation.
The protected test partition is not read, uploaded or scored.

## Data and interpretation

The frozen processed [MeAJOR v2.0](../README.md#meajor) data contains 108,684 examples: 87,012 training,
10,770 validation and 10,902 designated test records. Source checksums are
verified before selection. Of the validation records, 9,451 fit the existing
policy: the complete original chat, including the training target, must fit
1,024 tokens. Selection excludes the 176 records scored in the Modal pilot,
then deterministically chooses 2,500 benign and 2,500 phishing records by hash.
Normalized validation inputs are unique and have zero overlap with the full
training input file. Near-duplicate/template leakage is not ruled out.

The benchmark is `15d25c77f4e10a4dcd1e`. Its manifest, IDs, labels, source
checksums, checkpoint file hashes and preparation runtime are stored under
`artifacts/processed/meajor-validation5000-v1/`. Existing frozen output is
never overwritten by preparation. Inference inputs contain only system and
user turns; labels are separate and joined after generation.

Each Modal adapter received the same 2,109 eligible training records from a
2,400-record sample. The budget was 240 optimizer steps with effective batch
size eight (1,920 example presentations); exact consumed IDs were not logged.
The adapter runs used one seed. The older local MLX workflow enabled validation
during training, so this benchmark is not claimed to have never been evaluated
anywhere. No validation examples contributed weight updates in the Modal runs.

This is model-selection validation, not an independent final test. Historical
evaluation artifacts contain predictions for 168 distinct designated test IDs,
including 68 additional IDs from an incomplete base run. Exclude those from
fresh final testing; 10,734 test records have no saved evaluation, before any
final eligibility policy. This workflow does not alter historical manifests.

## Completed validation results

All six frozen checkpoints completed the same 5,000 examples in parallel on
Modal L4 GPUs. Every run produced 100% parser-valid outputs. The base required
Markdown-fence removal on 4,999 responses; all five adapters required no parser
recovery. Recovery counts and the unrecovered-output rate are reported separately
and do not change the existing parser-valid metric or selection gate.

| Candidate                  | Accuracy   | Phishing F1 | Recall     | False-positive rate |
| -------------------------- | ---------- | ----------- | ---------- | ------------------- |
| Base                       | 65.30%     | 0.7232      | 90.64%     | 60.04%              |
| Q/V, last 8 layers         | 76.32%     | 0.7662      | 77.60%     | 24.96%              |
| Q/V, last 16 layers        | 90.20%     | 0.9036      | 91.88%     | 11.48%              |
| Q/V, all 28 layers         | 94.32%     | 0.9435      | 94.88%     | 6.24%               |
| Q/K/V/O, last 16 layers    | 92.92%     | 0.9299      | 93.88%     | 8.04%               |
| **Q/K/V/O, all 28 layers** | **96.08%** | **0.9608**  | **96.12%** | **3.96%**           |

The selected `attention_all28` checkpoint has 99 false positives and 97 false
negatives. Its accuracy 95% Wilson interval is 95.51%–96.58%.

For these fixed checkpoints, the Q/V accuracy gain falls from 13.88 percentage
points for 8→16 layers to 4.12 points for 16→28 layers. Those spans add eight and
twelve layers respectively, so average gain per added layer also declines.
However, the later gain remains substantial. For all attention projections,
16→28 layers adds 3.16 points, with a paired bootstrap 95% interval of
2.62–3.72 points. The apparent tie on the 176-example pilot does not persist on
the larger cohort. All three adjacent-depth accuracy comparisons survive Holm
correction across the 15 model pairs. These are conditional sampling comparisons
for one saved training seed, not proof of a universal layer-depth relationship.

Full scores, predictions, immutable execution specifications and paired
comparisons are under
`artifacts/evaluations/modal-validation5000/15d25c77f4e10a4dcd1e/`.
The six inference loops took 11.63–17.31 minutes each; timing includes prediction
checkpointing after model loading and is not phone latency.

## Prepare and run

From the repository root, with Modal already authenticated:

```sh
uv sync --extra modal --extra local-transformers --group notebooks
.venv/bin/python scripts/prepare_validation.py
.venv/bin/modal run --detach scripts/modal_validation.py
```

Preparation uses only the local pinned tokenizer. It records tokenizer files
and versions; remote inference uses the same revision with the original pinned
Transformers 4.57.6 runtime and checks that input token counts fit the policy.
It validates the current prompt against the frozen training prompt.

The launcher stages only the new benchmark, warms the existing pinned model
cache once, then maps six model calls to independent L4 containers. GPU consumers
mount base weights, adapters and inputs read-only. There is no trainer, optimizer
or weight update. The base uses bitsandbytes NF4 double quantization and BF16
compute; adapters are loaded without merging or retraining. Decoding is greedy,
with at most 128 generated tokens and seed 42. Batches contain up to 16 examples,
use left padding, and sort by prompt length then input ID. This differs from the
pilot's single-example execution; all new candidates share the batched protocol.

Results are checkpointed as separate batch files in the private
`tinyseclm-validation-results` Volume. Progress logs contain counts, never
message text. No automatic retries are configured. A resumed invocation checks
the frozen specification and skips persisted predictions. Completed runs are
returned without re-inference. An interruption before a batch is durably committed
can require regenerating that batch; exactly-once execution across machine
failures is not guaranteed. Do not launch duplicate simultaneous invocations.

At the October 2026 listed prices (L4 $0.000222/s, two CPU cores
$0.0000262/s, 12 GiB RAM $0.00002664/s), six 90-minute GPU function timeouts have
a combined listed compute ceiling of $8.90. This excludes cache preparation,
image builds, storage, idle-container time, resumed invocations and unrelated
account activity. It is not an account spend cap. See [Modal pricing](https://modal.com/pricing).

The new benchmark and prediction Volumes persist until explicitly removed.
Do not commit these artifacts or weights. Leave existing account budget limits
in place.

## Collect and present

The launcher downloads completed runs and writes aggregate metrics and paired
comparisons under `artifacts/evaluations/modal-validation5000/BENCHMARK_ID/`.
Collect without launching inference again:

```sh
.venv/bin/modal run scripts/modal_validation.py --collect-only
.venv/bin/python scripts/render_progress_notebook.py
```

Open `notebooks/lora_and_quantization_progress.ipynb` in a Python notebook
environment using `.venv/`, or view the executed notebook and self-contained
HTML under `artifacts/reports/validation5000/`. PNG and SVG figures are exported
there too. The report reads aggregate results only; it contains no messages,
raw outputs, credentials or per-example prediction records.

The report shows:

- All-row accuracy (invalid outputs count as wrong), with 95% Wilson intervals.
- Separate depth curves for Q/V at 8/16/28 layers and Q/K/V/O at 16/28 layers.
- Paired, class-stratified bootstrap accuracy/F1 differences (10,000 resamples,
  seed 42), exact McNemar tests, and Holm correction across all 15 pairs.
- Precision, recall, F1, false-positive/negative rates, output validity and counts.
- Adapter trainable parameters and weights, clearly separated from full model size.
- Historical test-100 and pilot-validation-176 results, in separate cohorts.

Parsed precision/recall/F1 and error rates retain the pilot definitions. Always
inspect invalid outputs alongside those metrics; all-row accuracy includes them.
Selection admits adapters with 100% valid output, then ranks by F1, false-positive
rate and run ID. A final selection is emitted only when all six runs complete.
Sampling intervals condition on fixed checkpoints and do not quantify training
seed variability or dataset dependence. Non-significance does not establish
equivalence. Risk-score Brier scores do not establish probability calibration.

Per-example latency is batch generation time divided by batch size: a throughput
measure, not interactive latency. Do not compare it directly with the pilot's
single-request timing or infer phone performance from L4 measurements.

## Quantization reporting

See the [completed twelve-format comparison](quantization.md#completed-quantization-results).

Put each completed quantization run under `artifacts/evaluations/quantization/`
with `summary.json` and `run-metadata.json`. Metadata must contain this exact
`benchmark_id`, `source_checkpoint_run_id`, `quantization`, and
`deployment_artifact_bytes` (full deployable weight bytes, not LoRA adapter bytes).
The summary must contain all 5,000 rows and the existing metrics, including
`accuracy_all_rows`. The notebook ignores incompatible/incomplete runs, plots
measured F1 against model size, and checks proposed quality tolerances. No
quantization values are invented when results are absent. Future runs should
also retain full artifact hashes, runtime/backend, context and decoding metadata,
latency, memory and model/tokenizer identities, following the root agent guide.

Validate the selected adapter on its higher-precision base, merged weights and
converted runtime before interpreting low-bit degradation. Keep model selection
on validation and reserve fresh test records for the predeclared final assessment.
