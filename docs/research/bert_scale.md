# Full-training-split encoder study

## Sources and scope

Use the pinned [BERT-Mini](../../README.md#bert-mini) checkpoint and [pilot inputs](context_challenge.md) with the existing fixed [MeAJOR v2.0](../../README.md#meajor) split (CC BY 4.0 per local manifest). No new synthetic training messages, teacher scores or protected test data. The existing [synthetic challenge](../../README.md#context-challenge) is a validation diagnostic only. The MeAJOR release itself is not restricted to a verified pre-2023 collection window.

The additional source is [Sandhya Mishra and Devpriya Soni, SMS Phishing Dataset for Machine Learning and Pattern Recognition, Mendeley Data v1, 20 June 2022](../../README.md#mishra-soni), CC BY 4.0 per publisher. They describe web collection including OCR and source-based labeling. This predates widespread generative AI use but cannot establish human authorship of every message. Keep the source private under ignored artifacts given possible personal data and unclear upstream rights. Do not run bundled code. The adapter reads only the TEXT column as model input from Dataset_5971.csv in the verified inner ZIP, preserving original label and row number. Normalize label case, ham → benign, smishing → phishing. Exclude generic spam. Of 5,971 rows, 68 with conflicting labels were quarantined first, 455 remaining spam rows and 86 duplicate rows were excluded. Check normalized content against MeAJOR training, frozen validation (both views) and the challenge. Use normalized content SHA-256 IDs and assign 20% of template hash buckets to validation after replacing numbers and common URL forms and collapsing punctuation. Exact token sequences do not cross SMS splits. Related campaigns may still overlap.

## Protocol

Three independent trials with the same pretrained Google BERT-Mini encoder, fresh binary head, seed 42, full precision weights, BF16 autocast on Modal L4, 256 WordPieces, 3 epochs of 680 updates, batch 128 including a final partial batch. AdamW 4e-5, linear decay, 10% warmup, weight decay 0.01, gradient clipping 1. All 87,012 MeAJOR training rows per epoch (38,457 phishing, 86,995 normalized unique inputs, 82,600 unique body values including an empty one). The body view falls back to full input once for an empty training body. Mixed chooses the body or full view independently with equal probability per row per epoch. Long inputs are truncated. No prompt, adapters, generation or quantization. Use the same fixed 0.5 threshold everywhere.

Select the epoch and email checkpoint by mean full and body phishing F1 on 4,657 validation IDs after normalized overlap filtering. A subsequent audit found 83 additional IDs with token collisions after tokenization and truncation. Report on the stricter 4,574 IDs as well as the historical 5,000. The stricter results remain model-selection validation. No independent final evaluation. One seed and one learning-rate schedule cannot establish a performance ceiling.

Adapt the selected mixed model locally on 4,262 SMS training examples (403 positive) for two epochs, 128 tokens, AdamW 2e-5, batch 32, positive weight square root of negative/positive count, seed 42. The separate 1,100 SMS validation examples contain 125 positives. Local FP32 evaluation on Apple M2 uses the same SMS split before and after adaptation. Hardware measurements are training or batch totals only.

## Reproduction

Use a fresh output location (archive existing results first), the pilot environment with Modal and local Transformers extras and the pre-existing frozen inputs and pilot manifest. Check the current workspace credits before repeating paid runs.

```sh
curl -fsSL --create-dirs https://data.mendeley.com/public-api/zip/f45bkkt8pr/download/1 -o artifacts/raw/mendeley-f45bkkt8pr-v1.zip
.venv/bin/python scripts/prepare_bert_scale.py
.venv/bin/python scripts/bert_transfer.py prepare
.venv/bin/modal run scripts/modal_bert_scale.py
HF_HUB_OFFLINE=1 .venv/bin/python scripts/bert_transfer.py evaluate
```

Only the MeAJOR token arrays and public model files are mounted as research inputs on Modal. Treat tokens as sensitive. Other than code, keep all inputs, predictions and weights in ignored artifacts. See artifacts/bert-scale-v1 for data.json, sms.json, split indices, run.json, predictions.npz and metrics.json in each model directory. Class 1 means phishing. The model config uses generic classifier names. The primary selection criteria and normalized leakage checks differ from those in the pilot.

## Results

Accuracy by validation input. The first two columns use the stricter token-disjoint subset. The final column counts pairs where both labels were correct.

| Training       | Full email |   Body |    SMS | Context | Pairs |
| -------------- | ---------: | -----: | -----: | ------: | ----: |
| Full epoch 2   |     99.10% | 93.48% | 22.27% |  61.11% |  9/36 |
| Body epoch 2   |     93.86% | 98.05% | 77.45% |  51.39% |  3/36 |
| Mixed epoch 3  |     98.95% | 97.62% | 74.73% |  50.00% |  2/36 |
| Mixed then SMS |     93.64% | 89.51% | 99.55% |  51.39% |  1/36 |

On the historical full 5,000 validation rows, full reached 99.18% accuracy and 0.9918 F1. Mixed reached 98.96% and 0.9896. Body training scored 98.10% and 0.9809 on body-only inputs. Checkpoints are about 42.6 MiB each in FP32. Each L4 run took about 141 active seconds and peaked at 2.05 GB of allocated Torch GPU memory. The training run used $0.22 in credits with zero billed at check time.

SMS adaptation reduced false positives from 270 to 3 and misses from 8 to 2. On SMS, adapted precision was 97.62%, recall 98.40%, F1 0.9801, FPR 0.31%, FNR 1.60% and Brier score 0.00368. All predictions were finite. Run `.venv/bin/python scripts/audit_sms_transfer.py` after evaluation for a post-hoc check excluding 113 validation examples with maximum training cosine similarity ≥0.75 using character 3–5-gram TF-IDF. The remaining 987 included 75 positives, with 73 detected and 2 false alarms. This does not address common collection artifacts or unseen sources. The adapted model missed 33 of 36 synthetic phishing scenarios and full email performance deteriorated. Keep separate checkpoints for further study and evaluate on independently sourced conversations before deployment.
