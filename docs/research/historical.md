# Historical transfer and encoder behavior

This study compares [BERT-Small](../../README.md#bert-small), [BERT-Mini](../../README.md#bert-mini), [MiniLM](../../README.md#minilm), [Quick](../../README.md#quick) and [Qwen](../../README.md#qwen-15b).

## Sources and scope

The [2021 Nazario inbox](../../README.md#nazario) is hand-classified phishing from one recipient, [CC BY 4.0 according to José Nazario](https://monkey.org/~jose/phishing/README.txt). [Apache SpamAssassin hard ham](../../README.md#spamassassin) is legitimate mail deliberately selected for spam-like features, February 2003. Treat original message rights as unresolved. [Almeida and Hidalgo's UCI SMS collection](../../README.md#uci-sms) was donated in 2012, CC BY 4.0. Keep all archives private. Do not open embedded links or attachments.

Use only visible plain text or HTML text from a single inline MIME body. Drop headers, styles, scripts and attachments. This also discards hidden link destinations. Use the native phishing mailbox as positives and hard_ham and SMS ham as negatives. Exclude generic spam. These sources are one-sided, deliberately challenging and confounded with class and era. Read recall and false alarms separately. No representative prevalence, real SMS phishing recall, BEC or conversational accuracy can be inferred.

The [adapter](../../packages/datasets/src/tinyseclm_datasets/adapters/historical_mail.py) pins archives by SHA-256 and assigns deterministic content IDs. Exclude normalized repeats, including matches to [MeAJOR](../../README.md#meajor) train and validation, prior [SMS](../../README.md#mishra-soni) and [context](../../README.md#context-challenge), then normalized URL/number/punctuation template and exact padded token matches. Include the first eligible ID in hash order per template. 101 Nazario messages yielded 86, 250 Apache yielded 232 and 5,574 UCI yielded 132. In UCI, 4,530 matched existing records, 747 were generic spam and 165 were other repeats. This subset is especially selective. Near-duplicates, common upstream corpora and pretraining exposure remain possible. No test data or new training.

Use the existing [joint checkpoints](../decisions.md), Quick, Qwen Q6_K, greedy 128-token generation and the [pilot prompt and runner](context_challenge.md). Evaluate on Apple M2. Word features cover the full body, encoders take the first 256 tokens for email and 128 for SMS, Qwen removes 10% of trailing characters repeatedly until its rendered prompt fits 1,000 tokens. These are pipeline comparisons. Do not attribute differences solely to architecture.

## Behavioral audit

Apply fixed changes to 1,024 strict email validation examples selected without replacement (NumPy seed 42) and all 1,100 SMS validation examples. Check baseline decisions against saved INT8 predictions first.

| Email input               | Accuracy | False positives | Misses |
| ------------------------- | -------: | --------------: | -----: |
| Full                      |   99.02% |               1 |      9 |
| Domains, date and subject |   93.16% |               9 |     61 |
| Domains and date          |   84.67% |              29 |    128 |
| Without domains and date  |   98.34% |               0 |     17 |
| Body                      |   97.75% |               3 |     20 |
| Body with shuffled words  |   88.96% |             101 |     12 |
| Body without digits       |   97.75% |               4 |     19 |

Metadata is predictive on its own yet removing domains and date changes only 13 full decisions. Strong performance with bodies alone indicates redundant cues. Removing URL patterns from bodies is uninformative because only two of 87,012 training bodies contain literal HTTP(S) or www patterns. MeAJOR has a separate URLs field. Shuffling changes order and can change which tokens survive truncation.

| SMS input     | Accuracy | False positives | Misses |
| ------------- | -------: | --------------: | -----: |
| Original      |   99.55% |               5 |      0 |
| Remove links  |   99.00% |               5 |      6 |
| Remove digits |   96.91% |               4 |     30 |
| Shuffle words |   98.55% |              16 |      0 |

Digits occurred in 391/403 phishing texts and 615/3,859 legitimate training texts. The terms verify, password, click, account or urgent appeared in 108/403 and 34/3,859 respectively. Literal links occurred in 57/403 and 2/3,859. Shuffled SMS retained every detection. Removing digits reduced recall to 76%. These are sensitivity tests. Deleting numbers can also remove meaningful information or damage URLs. Next evaluate independent real legitimate transactional messages with numbers and real number-free scams, grouped by source and campaign.

## Reproduction

Use the joint study environment and frozen data. Download to ignored artifacts with the following commands.

```sh
curl -fsSL https://monkey.org/~jose/phishing/phishing-2021 -o artifacts/raw/phishing-2021
curl -fsSL https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2 -o artifacts/raw/hard_ham.tar.bz2
curl -fsSL https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip -o artifacts/raw/uci-sms.zip
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/historical_eval.py
.venv/bin/python scripts/historical_eval.py qwen
.venv/bin/python scripts/bert_behavior.py
.venv/bin/python scripts/historical_report.py
```

Outputs under `artifacts/historical-v1/` contain ID-keyed scores, exclusions and behavioral summaries.

## Results

The following email metrics combine the two sources for comparison only. Precision and F1 depend on this artificial class ratio. Qwen clipped 2 phishing emails and 139 legitimate emails. Check report.json for per-source validity, exact IDs in the score files, hashes and encoder calibration statistics.

| Model      | Precision | Recall |     F1 |    FPR |    FNR |
| ---------- | --------: | -----: | -----: | -----: | -----: |
| Quick      |    45.00% | 41.86% | 43.37% | 18.97% | 58.14% |
| Mini       |    28.19% | 61.63% | 38.69% | 58.19% | 38.37% |
| MiniLM     |    26.14% | 46.51% | 33.47% | 48.71% | 53.49% |
| Small      |    32.05% | 58.14% | 41.32% | 45.69% | 41.86% |
| Small INT8 |    30.72% | 59.30% | 40.48% | 49.57% | 40.70% |
| Qwen Q6_K  |    56.12% | 63.95% | 59.78% | 18.53% | 36.05% |

Small INT8 made 65 errors among 145 emails assigned at least 99% confidence. The separate FP32 result also has a high false-alarm rate. Quantization introduced nine net additional false positives on this cohort, so evaluate compressed candidates against hard negatives as well as in-domain validation.

All six pipelines returned valid results for all 450 matching IDs. On the 132 remaining legitimate UCI texts Quick flagged 81, Mini 1, MiniLM 0, Small 2, Small INT8 2 and Qwen 65. That result argues against applying the email-tuned Qwen model indiscriminately to incoming texts. Evaluate Qwen on independent malicious SMS alongside transactional negatives before using it as a second opinion.
