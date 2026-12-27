# Frozen scam transfer study

## Question and protocol

Can [joint BERT-Small INT8](../../README.md#bert-small) or [Qwen2.5 1.5B Q6_K](../../README.md#qwen-15b) flag real fraud while avoiding warnings on genuine notifications? Both models use existing weights without training or threshold changes. This is research validation on Apple M2, PyTorch 2.14.0 MPS and Transformers 5.17.0 for BERT, llama.cpp b9000 Metal for Qwen. BERT uses its research INT8 weights and 0.5 threshold with 128 WordPiece tokens, 256 for chat excerpts. Qwen uses the binary v1 prompt, greedy decoding, up to 128 output tokens, and the [historical study](historical.md) input limits. Each model receives the same source IDs with its own tokenizer. Never execute content, visit message URLs, or send records to a hosted model.

## Sources and selection

- [NCSU](../../README.md#ncsu) collected SMS from public gateways and identified phishing through URL intelligence. The [repository](https://github.com/wspr-ncsu/sms-phishing) lists MIT. The pinned file contains 68,029 rows, slightly different from the paper count. Its six-field header covers seven data columns. Use the fourth column for the message, the sixth for the timestamp, and seventh for uncertainty. Require timestamp plus uncertainty before 2023 UTC. Of 16,407 rows, 2,184 survived filtering. Use the first 128 by normalized content SHA-256 to bound inference time. This emphasizes distinct templates over campaign volume. No legitimate class.
- [SmishX, SOUPS 2025](../../README.md#smishx) and [authors' MIT repository](https://github.com/yizhu-joy/SmishX). Use manually relabeled legitimate and smishing messages, exclude generic spam. Of 1,200 records, 560 overlapped earlier material, 319 were generic spam and 82 more were duplicates or template repeats. The remaining 239 are a difficult subset of a study that deliberately selected active URLs where present.
- [Ahmed and Islam, Financial scams detection dataset v1](../../README.md#finance), 2025, CC BY 4.0. The university contributors describe consented real submissions across SMS, email and chats labeled scam or ham. This source is exploratory. Peer review and message dates were not independently verified. Exclude Bengali-script records for this uncased English encoder. Romanized non-English material can remain. Keep 412 of 523.
- [Faber, LoveFraud02 v1](../../README.md#lovefraud), CC BY 4.0, real exchanges with a researcher posing as a victim in 2021–24. See [related publication](https://www.sciencedirect.com/science/article/abs/pii/S2666799125000024). Decode UTF-8 with Windows-1252 fallback. Replace standalone PFB and the most frequent other short name-like line with speaker aliases. Extract a single text block up to 650 characters starting up to 260 characters before the first payment-related match. 24/83 chats lack a marker and one excerpt repeats. Report flag rates on 58 excerpts. The conversation label does not establish fraud in each excerpt. Speaker identification is heuristic, and keyword selection favors overt requests.
- [University of Puget Sound security archive](../../README.md#puget-sound), [2020](https://blogs.pugetsound.edu/infosec/the-phish-tank/152), [2021](https://blogs.pugetsound.edu/infosec/the-phish-tank/351), [2022](https://blogs.pugetsound.edu/infosec/the-phish-tank/774). Three purposefully selected BEC-style phishing openings. Hash-verified body paragraphs only, excluding security commentary, headers and signatures. A fourth entry provided only header text and an image. No redistribution license confirmed. A qualitative check only, with no claim of confirmed account compromise.

The [adapter](../../packages/datasets/src/tinyseclm_datasets/adapters/scam_transfer.py) pins CSV or concatenated ZIP member bytes and selected article bodies. Store content privately under ignored artifacts even where repository licenses permit reuse. Source licenses may not resolve underlying message rights. Map scam, smishing and phishing to positive, ham and legitimate to negative. Identify excerpts separately. Record deterministic IDs, native labels, source row, attribution and exclusions. Exclude conflicting labels, normalized duplicates and matches against [MeAJOR](../../README.md#meajor) training and validation, the [existing SMS source](../../README.md#mishra-soni), [challenge](../../README.md#context-challenge), prior historical cohorts and earlier accepted records. Collapse number, URL and punctuation variants and exclude identical padded token inputs from the frozen training and validation arrays. No protected test access. Related campaigns, other near-duplicates and pretraining overlap remain possible.

The transaction slice is a keyword screen on legitimate labels. It covers verification, payments, orders, delivery and banking terms, and does not verify the sender. Finer slices can overlap. The no-digit slice tests the earlier observation about digit sensitivity. No URL prefix means no literal HTTP(S) or www marker, which can miss bare domains.

## Reproduce

Use the [historical study](historical.md) environment and prior inputs. Run from the repository root.

```sh
curl -fsSL https://raw.githubusercontent.com/wspr-ncsu/sms-phishing/a4f18cedc9909cbf8234eea3c2028080a1e95cd4/phishing_messages.csv -o artifacts/raw/ncsu.csv
curl -fsSL https://raw.githubusercontent.com/yizhu-joy/SmishX/116a8c827741e0572563f678d25ed04306b1e3ff/data/dataset.csv -o artifacts/raw/smishx.csv
curl -fsSL https://data.mendeley.com/public-api/zip/znsk27yk3h/download/1 -o artifacts/raw/finance.zip
curl -fsSL https://data.mendeley.com/public-api/zip/kmhvb4x5d8/download/1 -o artifacts/raw/lovefraud.zip
curl -fsSL --create-dirs 'https://blogs.pugetsound.edu/infosec/the-phish-tank/{152,351,774}' -o 'artifacts/raw/puget/#1.html'
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/scam_transfer.py small
.venv/bin/python scripts/scam_transfer.py qwen
.venv/bin/python scripts/scam_report.py
```

See `artifacts/transfer-v2/` for selection counts, runtime input hashes, ID-keyed predictions and report.json. The three university examples were added after the other cohorts using the puget-only option. No protected test examples or model updates were involved.

## Results

Both pipelines produced valid outputs on the same 840 IDs. No Qwen prompt needed clipping. Two cohorts support both positive and negative rates. Percentages below use valid decisions. Do not pool sources to estimate deployment performance.

| Source  | Model      |  Caught | False alarms | Precision | Recall |    F1 |   FPR |   FNR |
| ------- | ---------- | ------: | -----------: | --------: | -----: | ----: | ----: | ----: |
| Finance | Small INT8 | 146/247 |       25/165 |     85.4% |  59.1% | 69.9% | 15.2% | 40.9% |
| Finance | Qwen Q6    | 238/247 |       45/165 |     84.1% |  96.4% | 89.8% | 27.3% |  3.6% |
| SmishX  | Small INT8 | 164/170 |        50/69 |     76.6% |  96.5% | 85.4% | 72.5% |  3.5% |
| SmishX  | Qwen Q6    | 160/170 |        40/69 |     80.0% |  94.1% | 86.5% | 58.0% |  5.9% |

BERT Brier scores were 0.246 for Finance and 0.225 for SmishX. Qwen corrected 110 BERT mistakes but overturned 38 correct decisions in Finance. In SmishX those counts were 26 and 20. On 149 digit-free Finance positives BERT caught 73 and Qwen 143, compared with 33 and 34 of 36 digit-free SmishX positives. Digits alone cannot explain the difference. All but one SmishX positive had a literal URL prefix compared with one Finance positive.

| Positive-only diagnostic | Small flags | Qwen flags |
| ------------------------ | ----------: | ---------: |
| NCSU 2022                |     118/128 |    121/128 |
| LoveFraud excerpts       |        2/58 |      40/58 |
| Puget Sound openings     |         0/3 |        0/3 |

Both models missed every Puget example. The lack of sender identity and conversation history limits the information available in the opening text.

| Legitimate messages by keyword          | Small false alarms | Qwen false alarms |
| --------------------------------------- | -----------------: | ----------------: |
| Broad Finance slice                     |              16/80 |             32/80 |
| Broad SmishX slice                      |              28/38 |             26/38 |
| Payment and balance terms across both   |              11/47 |             17/47 |
| Order and delivery terms across both    |              18/36 |             15/36 |
| Verification and code terms across both |               9/19 |             13/19 |

These slices use words in the text rather than independently confirmed transaction types. The remaining examples after overlap removal are unusually challenging. Keep these records held out of training and gather a separate set of labeled notifications with verified provenance.
