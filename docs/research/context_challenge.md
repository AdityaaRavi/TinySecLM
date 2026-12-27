# Paired message diagnostic

The [context challenge](../../README.md#context-challenge) uses [72 synthetic examples](../../data/examples/context_challenge_v1.jsonl) forming 36 contrast pairs, six each for payments, impersonation, secrets, negation, security notices and multi-turn context. Each category contains three SMS and three email pairs. GPT-6 Luna drafted the examples. The parent agent edited ambiguous requests and made the final turn identical within each multi-turn pair before any predictions. Includes a word-order contrast with identical word sets. No real identifiers or outside corpus. Original project fixtures, no separate third-party corpus license or external source URL. The prior gift-card rent example was excluded.

This is a deliberately hard **validation diagnostic**, not a sample of deployment traffic. Score benign and phishing literally. One point per correct message and a separate point per pair only if both are correct. A malformed response earns neither. Labels describe intended behavior in the constructed scenario. No independent human annotation. The diagnostic is public and should stay out of training, including teacher targets. Never infer field prevalence from this balance.

Each native line holds pair ID, channel, label and turns (sender, optionally recipient and sender). The runner constructs canonical IDs from version, pair and label. It rejects duplicate or incomplete pairs and compares normalized content to the full [MeAJOR](../../README.md#meajor) training messages and extracted bodies. This does not rule out semantic overlap. Models receive no label, pair ID or channel. [Quick](../../README.md#quick) and [BERT-Mini](../../README.md#bert-mini) receive newline-joined turns. [Qwen](../../README.md#qwen-15b) receives indexed roles per the existing prompt. No system access, fetching or tools.

## Reproduction

Run on Apple Silicon from the repository root with the Quick weights, llama.cpp framework and Qwen Q6_K from [iOS build inputs](../../apps/ios/README.md#local-build-inputs) (the joint [BERT-Small](../../README.md#bert-small) checkpoint comes later), verified NF4-derived BF16 export and frozen MeAJOR v2 data. This research run uses the local Transformers extra (Torch 2.14.0, Transformers 5.17.0), Python 3.11, Apple M2 and llama.cpp b9000. [Google BERT-Mini](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4/tree/387825ce42dbb39b87911cdf8e383ee3b25184f8) is Apache-2.0. MeAJOR is recorded as CC BY 4.0 in the repository. Keep weights, email records and derivatives private under artifacts. Use a fresh output directory for a rerun. Retain the initial manifest.

```sh
mkdir -p artifacts/context-v1
curl -fLsS --create-dirs 'https://huggingface.co/google/bert_uncased_L-4_H-256_A-4/resolve/387825ce42dbb39b87911cdf8e383ee3b25184f8/{config.json,vocab.txt,pytorch_model.bin}' -o 'artifacts/models/bert-mini-387825c/#1'
framework=artifacts/ios/build-apple/llama.xcframework/macos-arm64_x86_64
xcrun swiftc -parse-as-library -O -framework llama -F "$framework" -Xlinker -rpath -Xlinker "$PWD/$framework" scripts/context_qwen.swift -o artifacts/context-v1/qwen
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for phase in baseline supervised teacher distilled body validate-supervised validate-distilled validate-body validate-quick report
do
  .venv/bin/python scripts/context_trial.py "$phase" || break
done
.venv/bin/python scripts/context_review.py
```

The baseline reproduces the app's Quick word hash and Q6_K greedy generation (128 new tokens, phone template, canonical parser). Quick trained on 87,012 rows and the Qwen pilot used 1,920 presentations. Student comparisons use 512 examples per label by smallest normalized content hash among distinct train rows of at most 350 characters and 65 whitespace words. The saved zero-based indices define membership. Teacher and students read members in original file order.

All BERT runs start from the same pretrained encoder and fresh head with seed 42. Full FP32 fine-tuning, AdamW 5e-5, weight decay 0.01, gradient clipping 1, batches of 32 for three epochs, 128 WordPieces with truncation on train, no challenge truncation. Fixed 0.5 threshold. The exploratory body-only run removes structured fields after observing the supervised failure. It uses the same training IDs. The two main students use full email fields.

The frozen 1.5B NF4-derived BF16 teacher sees the training prompt with the JSON label prefix. Use its raw logits for the first differing tokens of benign and phishing, conditionally normalized over these two options. These are proxy scores, not full sequence probabilities or generated risk scores. Temperature 2, half cross-entropy on labels plus half temperature-squared scaled KL divergence. No teacher training or protected test access.

Prediction arrays follow challenge file order. The manifest binds IDs and hashes. Timings in results.json are host diagnostics only. Models ran with different backends, overlapping workloads and no controlled warm-up. No comparable phone latency or peak memory measurement was made.

## Pilot results

All 72 outputs per model were valid. Pair credit requires two correct predictions. Precision is undefined when there are no predicted positives.

| Model           | Accuracy | Pairs | Precision | Recall |    F1 |    FPR |    FNR |
| --------------- | -------: | ----: | --------: | -----: | ----: | -----: | -----: |
| Qwen Q6_K       |   88.89% | 28/36 |    88.89% | 88.89% | 0.889 | 11.11% | 11.11% |
| Quick           |   56.94% |  6/36 |    61.90% | 36.11% | 0.456 | 22.22% | 63.89% |
| BERT supervised |      50% |  0/36 |         — |     0% |     0 |     0% |   100% |
| BERT distilled  |      50% |  0/36 |         — |     0% |     0 |     0% |   100% |
| BERT body only  |      50% |  0/36 |         — |     0% |     0 |     0% |   100% |

Qwen got all six multi-turn pairs and three negation pairs right. Requiring Quick to flag first would send 21 messages to Qwen and yield just 10 true positives. Supervised, distilled and body-only BERT ranked the malicious example higher in 19, 21 and 26 pairs. Their respective pooled AUROCs were 0.527, 0.552 and 0.556. Lowering the threshold alone looks unlikely to fix this.

On the same 5,000 MeAJOR validation IDs, full-email / body-only accuracy was 98.66% / 92.30% for Quick, 80.20% / 64.96% for supervised BERT, 80.22% / 65.98% for distilled BERT and 78.12% / 78.06% for body-trained BERT. The teacher's two-token decision agreed with 971 of 1,024 training labels. Its student got one additional full email right overall. One seed and 36 synthetic pairs cannot establish an improvement. Test next on independent conversations after adding separately authored training contrasts. Do not promote these students to phone screening.

See artifacts/context-v1/review.html, results.json, manifest.json and validate-*.json for predictions, metrics and provenance.
