# Standalone merge and quantization

This path starts from the winning `attention_all28` adapter and the original
[Qwen/Qwen2.5-1.5B-Instruct](../README.md#qwen-15b) BF16 weights at revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. It checks standalone merge validation
performance, converts the passing export to BF16 GGUF and verifies runtime parity, then evaluates
nine initial GGUF formats and three follow-up candidates on Modal L4 GPUs.
No training or protected-test inference occurs in this workflow.

## Frozen comparisons

All configurations use benchmark `15d25c77f4e10a4dcd1e`: the same 2,500 benign
and 2,500 phishing examples, prompt, canonical parser, greedy decoding and
128-token output limit as the [LoRA comparison](modal_validation.md). The initial standalone export from the original BF16 base plus the adapter
failed validation: 94.26% accuracy and 9.60% false-positive rate, versus 96.08%
and 3.96% for the original NF4+LoRA model. It is retained as a rejected
diagnostic, not used as the source of the quantization sweep.

The corrective export loads the same NF4/double-quantized base used in training,
dequantizes its effective weights to dense BF16, then merges the adapter without
rounding its update back into NF4 bins. This preserves the original NF4
approximation; it does not recover the original full-precision weights.
It passed the same quality gate against the original NF4+LoRA result.

| Configuration           | Accuracy | Phishing F1 | Recall | False-positive rate | Gate      |
| ----------------------- | -------- | ----------- | ------ | ------------------- | --------- |
| Original NF4 + LoRA     | 96.08%   | 0.9608      | 96.12% | 3.96%               | Reference |
| Original BF16 + LoRA    | 94.28%   | 0.9449      | 98.00% | 9.44%               | Fail      |
| Original BF16 merged    | 94.26%   | 0.9447      | 98.12% | 9.60%               | Fail      |
| NF4-derived BF16 merged | 96.14%   | 0.9613      | 95.92% | 3.64%               | Pass      |
| Native BF16 GGUF        | 96.24%   | 0.9623      | 95.88% | 3.40%               | Pass      |

All five configurations produced 100% parser-valid output. The corrective
export has 91 false positives and 102 false negatives. The 0.06-point accuracy
gain is not treated as an improvement claim; the purpose is preserving useful
performance. The unmerged original-BF16 result also degrades, locating most of
the drift in the base substitution rather than the merge operation.
Native BF16 has 85 false positives and 103 false negatives, and passes both
native-runtime checks. These small variations remain within the declared
preservation budget; they are not evidence of a general quality improvement.

Four comparisons separate changes along the path:

1. BF16 base + unmerged adapter versus the original NF4 + adapter.
2. Standalone merged BF16 versus both adapter configurations.
3. NF4-derived standalone BF16 merge versus the original NF4 + adapter.
4. BF16 GGUF in llama.cpp versus the passing merged export and original NF4 + adapter.

Each baseline check allows at most 0.005 absolute loss in accuracy, phishing F1
and recall, and at most 0.005 increase in false-positive rate. Every output
must be parser-valid. Failure blocks the next stage; thresholds are not
relaxed after looking at results. These are practical point-metric gates,
not statistical equivalence tests.

For quantization, each candidate must remain within 0.02 on those same metrics
relative to **each** of the original NF4 adapter, passing NF4-derived merged BF16 and native BF16
references, with 100% parser-valid output. This prevents accumulating a separate
loss allowance at every conversion step. The smallest actual GGUF byte count
that passes wins; F1 breaks size ties. The candidates are `Q8_0`, `Q6_K`,
`Q5_K_M`, `Q4_K_M`, `IQ4_XS`, `IQ3_S`, `IQ2_M`, `IQ2_XS` and `IQ1_M`.
These are mixed tensor formats; their names are not exact whole-file bit widths.

The initial results motivated three additional boundary checks: `Q5_0`, `Q5_1`
and `IQ4_NL`. Q5_K_M retained 94.74% accuracy but reached 6.04% false-positive
rate; Q6_K passed. The follow-up checks smaller tensor blocks, a biased 5-bit
variant and nonlinear 4-bit packing. The same source, calibration and quality
budgets remain fixed. This is a validation-guided extension of the candidate
search, with the initial nine-format results preserved separately. Formats
that do not consume importance statistics may ignore the supplied matrix.

The policy and scripts are hashed before inference. The policy is one explicit
definition of acceptable loss, rather than a claim that a two-point loss suits
every deployment. The final test remains reserved for an approach selected
using validation. Repeated comparisons make these results model selection,
not independent final test performance.

## Completed quantization results

All twelve candidates completed the same 5,000 validation IDs (60,000 quantized
predictions). **Q6_K is the smallest passing artifact:** 1,213.8 MiB, 2.43 times
smaller than the 2,950.4 MiB BF16 GGUF. It reaches 95.12% all-row accuracy,
0.9512 phishing F1, 95.20% recall and 4.96% false-positive rate, with no malformed
outputs or parser recoveries. It has 124 false positives and 120 false negatives.

| Format | MiB     | Accuracy | Phishing F1 | Recall | FPR    | Parser valid | Gate |
| ------ | ------- | -------- | ----------- | ------ | ------ | ------------ | ---- |
| Q8_0   | 1,570.3 | 96.06%   | 0.9605      | 95.76% | 3.64%  | 100.00%      | Pass |
| Q6_K   | 1,213.8 | 95.12%   | 0.9512      | 95.20% | 4.96%  | 100.00%      | Pass |
| Q5_K_M | 1,072.9 | 94.74%   | 0.9478      | 95.52% | 6.04%  | 100.00%      | Fail |
| Q4_K_M | 940.4   | 91.18%   | 0.9174      | 98.00% | 15.64% | 100.00%      | Fail |
| IQ4_XS | 854.2   | 93.24%   | 0.9345      | 96.48% | 10.00% | 100.00%      | Fail |
| IQ3_S  | 727.1   | 45.42%   | 0.8865      | 98.17% | 6.82%  | 48.16%       | Fail |
| IQ2_M  | 573.2   | 65.40%   | 0.7507      | 99.80% | 66.24% | 97.88%       | Fail |
| IQ2_XS | 524.8   | 22.22%   | 0.0171      | 0.86%  | 0.00%  | 47.56%       | Fail |
| IQ1_M  | 442.9   | 0.06%    | 0.0000      | 0.00%  | 0.00%  | 0.14%        | Fail |
| Q5_0   | 1,050.3 | 95.14%   | 0.9508      | 93.96% | 3.68%  | 100.00%      | Fail |
| Q5_1   | 1,125.9 | 94.30%   | 0.9428      | 94.00% | 5.40%  | 100.00%      | Fail |
| IQ4_NL | 893.0   | 93.60%   | 0.9370      | 95.20% | 8.00%  | 100.00%      | Fail |

Precision, recall, F1 and FPR use parsed outputs, retaining the previous metric
definitions. **All-row accuracy penalizes every malformed response.** For
example, IQ3_S has only 48.16% parser-valid output, so its conditional F1 does
not indicate useful full-cohort performance. The report plots validity separately.

Q5_0 is a close compact alternative: 1,050.3 MiB, 95.14% accuracy and 3.68% FPR,
but 93.96% recall. Its 2.16-point recall loss against the original NF4 adapter
exceeds the declared two-point budget by 0.16 point. Q5_1 also narrowly misses
the recall budget. These tradeoffs are reported; the policy was not relaxed
after seeing scores. Q8_0 retains more quality at a larger size.

The selected artifact's accuracy 95% Wilson interval is 94.49%–95.68%. Paired sampling
intervals are in the report and comparison JSON. The gate uses point estimates;
it does not assert with 95% confidence that every true loss is below two points.
These remain validation-selection results for one source and training seed.
No protected-test inference or phone benchmark was performed here.

## Calibration and reproducibility

The importance matrix uses 256 deterministic, unique training prompts, balanced
128/128, from the existing 87,012-row training split. Full source checksums are
verified, complete chat length must fit 1,024 tokens, and normalized calibration
inputs must not overlap validation. Assistant targets and labels are omitted
from calibration inputs. This is post-training activation calibration, not an
optimizer update. No validation examples contribute to the importance matrix.

The source is [MeAJOR v2.0](../README.md#meajor), recorded as CC-BY-4.0 in the original data manifest.
Calibration records reference that manifest by SHA256; historical source paths
are preserved as provenance, while execution resolves files from `artifacts/`.
Keep attribution and original dataset license notes with any redistributed
derivative. No corpus content or weights are committed to Git.

The native toolchain pins llama.cpp commit
`31288c9c66e59377f7788d920678a565bb89dd37` and CUDA 12.8.1. Every quantized
artifact is produced directly from the same BF16 GGUF and importance matrix.
Source, tokenizer, adapter, calibration, prompt, model and prediction hashes,
commands, package versions, hardware, context, decoding and Git commit are
recorded in ignored artifacts. Hashes identify the scripts even with uncommitted
workspace changes.

The native baseline and sweep retain separate immutable launch specifications.
After the native baseline was launched, its source was archived under
`artifacts/quantization/frozen-sources/` and checkpoint commits were changed to
Modal's async API for the sweep. Inference settings and the evaluation helper
must still match the frozen baseline. Reported throughput includes checkpoint
I/O and is not an isolated quantization-kernel benchmark.

The native baseline encountered an HTTP disconnect after 1,552 saved
predictions. It resumed with the same frozen run specification, async
checkpoint commits, HTTP keep-alive disabled and fatal server stderr capture.
The original launch and runtime-resume audit are retained separately; this is
an execution/transport correction, with no weight, prompt or decoding change.
Use `--resume-runtime-only` only for such reviewed runtime corrections; the
launcher still rejects changed toolchain, evaluation helper or inference settings.

Native inference uses 16 concurrent requests, an 18,432-token total context
allocation (1,152 per slot), FP16 KV cache and CUDA flash attention. Input token
IDs and output decoding use the pinned Hugging Face tokenizer. A synthetic
fixture verifies that native vocabulary numbering agrees before validation.
No benchmark message content is logged to the console. Raw predictions remain
in private evaluation artifacts, so invalid outputs are retained for analysis.

## Run and resume

From the repository root with Modal authenticated:

```sh
uv sync --extra modal --extra local-transformers --group notebooks
.venv/bin/modal run --detach scripts/modal_merge_baseline.py
.venv/bin/modal run --detach scripts/modal_merge_nf4_baseline.py
.venv/bin/python scripts/prepare_quantization_calibration.py
.venv/bin/modal run --detach scripts/modal_quantization_image.py
.venv/bin/modal run --detach scripts/modal_gguf_quantization.py --phase baseline
.venv/bin/modal run --detach scripts/modal_gguf_quantization.py --phase sweep
.venv/bin/modal run --detach scripts/modal_quantization_boundary.py::boundary
```

Run stages sequentially except that toolchain construction and local calibration
preparation may overlap the merge baselines. The sweep internally fans out all
nine formats. Do not launch duplicate invocations for the same stage. Functions
have no automatic retries. Batch checkpoints allow resumption under the exact
same execution specification; a batch interrupted before durable commit may
need regeneration. Frozen specifications reject changed scripts or settings.
Completed runs return without generating predictions again.

The launcher records a listed function-timeout compute estimate below $23 for
both merge attempts, calibration and thirteen evaluations combined. This excludes image
builds, the toolchain probe, storage, idle time, resumed calls and unrelated
account use; it is not an account spending cap. See the recorded launch
specification and [Modal pricing](https://modal.com/pricing).
The three boundary calls add a listed function-timeout ceiling of $4.60, with
the same exclusions. Actual billed compute depends on runtime.

The private `tinyseclm-quantization-models` Volume holds the standalone HF
checkpoint, BF16 GGUF, importance matrix and quantized GGUFs. The separate
`tinyseclm-quantization-results` Volume holds per-batch predictions and metadata.
Calibration is uploaded separately from validation. Existing base, adapter and
validation Volumes are mounted read-only.

Collect completed native runs without new inference:

```sh
.venv/bin/modal run scripts/modal_gguf_quantization.py --phase baseline --collect-only
.venv/bin/modal run scripts/modal_gguf_quantization.py --phase sweep --collect-only
.venv/bin/modal run scripts/modal_quantization_boundary.py::boundary --collect-only
.venv/bin/modal run scripts/modal_quantization_boundary.py::boundary --compare-complete
```

Run `--compare-complete` only after both sweeps finish. It archives the initial
nine-format comparisons, then selects across all twelve measured candidates.
While workers run, `.venv/bin/python scripts/collect_quantization_progress.py`
collects only finished full-cohort runs, writes provisional gates and makes no
final selection. It launches no GPU inference. Re-render the notebook afterward
to show those completed measurements alongside pending candidates.

After a passing sweep, download the selected standalone model and its evaluated
prompt, base-model license, selection checks and complete runtime provenance:

```sh
.venv/bin/python scripts/download_selected_quantization.py
```

The downloader streams the GGUF into `artifacts/models/`, verifies its exact
byte count and SHA256, and requires a complete passing selection. The GGUF
contains the merged weights; no separate LoRA adapter is needed.

Results are under `artifacts/evaluations/quantization/`. Baseline gates live in
`baseline-comparison.json` (initial original-base attempt),
`nf4-merge-baseline-comparison.json` (corrective export) and
`native-baseline-gate.json`. The final selection
and each candidate's checks are in `quantization-comparison.json`. Paired,
class-stratified bootstrap intervals (10,000 resamples, seed 42), exact McNemar
tests and Holm corrections are saved separately. Sampling intervals condition
on the fixed models and this source; they do not measure training-seed variation
or prove equivalence when a test is non-significant.

## Progress notebook

Open [quantization_progress.ipynb](../notebooks/quantization_progress.ipynb), or
render an executed notebook, self-contained HTML and exported PNG/SVG figures:

```sh
.venv/bin/python scripts/render_progress_notebook.py \
  --notebook notebooks/quantization_progress.ipynb \
  --output-dir artifacts/reports/quantization
```

The report reads aggregate metrics only. Pending measurements remain pending.
It shows baseline parity, quality versus file size, compression ratios,
throughput, observed GPU memory, paired uncertainty and the selection policy.
Native timings are measured at concurrency 16 on L4; they are not phone or
single-request latency. Native memory is sampled whole-device usage, whereas
the HF baseline records Torch peak allocation; these definitions are separated.
HF size covers safetensors weights, while GGUF size includes its metadata and
tokenizer. Native-to-native size ratios compare matching packaging.

This remains one email dataset, one training seed, a balanced class mixture and
a context-length-filtered cohort. Precision and F1 can change under deployment
prevalence. Phone performance, long inputs, messaging channels and independent
final-test performance need separate measurement before broader claims.
