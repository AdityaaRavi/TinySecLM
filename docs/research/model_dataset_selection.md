# TinySecLM model and dataset selection

**Verified:** 2026-08-02. Desk research only: no weights or corpora were downloaded. Open weights are not necessarily open source; Apache-2.0 is an OSI-approved license and custom model terms are not.

This is the original selection memo. See the [research results](../../README.md#research-results) for subsequent experiments and device measurements.

## Executive recommendation

Primary: **[Qwen/Qwen2.5-1.5B-Instruct](../../README.md#qwen-15b)** at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, fine-tuned first with QLoRA. The owner card documents a 1.54B instruction model, 32K context, JSON-output improvements and 29+ language support; the pinned repository uses Apache-2.0 ([card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [license](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE)).

Smaller deployment option: [`Qwen/Qwen2.5-0.5B-Instruct`](../../README.md#qwen-05b) revision `7ae557604adf67be50417f59c2c2f167def9a775`. Higher-quality comparison: `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, **only after legal approval** because Hub metadata identifies a custom non-Apache license. This is research, not a claim that any model is safe or production-ready.

Usable public data is insufficient for a credible email/social-engineering SFT. [UCI SMS Spam](../../README.md#uci-sms) is licensed and helpful but old and SMS-only. Use it as a protected external SMS evaluation set, keep raw records out of Git, and create controlled synthetic train/validation data using the companion pack.

## Assumptions and repository fit

No hardware answers were supplied. Working assumptions: English-first email/SMS, commercial use, local inference, a 2 GB development download cap, and no cloud upload of messages. Confirm OS/CPU/RAM/GPU/VRAM, Apple Silicon requirement, deployed size, p95 latency, cloud/budget, languages and first channels before execution.

| Profile       | Practical first run                                                                          |
| ------------- | -------------------------------------------------------------------------------------------- |
| CPU / <=16 GB | 0.5B Q4 GGUF baseline; short prompts and slow generation.                                    |
| Apple Silicon | 1.5B Q4 MLX or GGUF; measure Metal memory and p95 latency.                                   |
| 12–24 GB GPU  | 1.5B QLoRA with batch 1–4 plus accumulation.                                                 |
| Modest cloud  | 24 GB L4/A10G-class GPU; approximately US$10–40 for a short pilot, excluding storage/egress. |

Inspected root/package guidance, README, schemas, validation, SFT formats, evaluation task/aggregate, inference protocol/factory, tests and configs at commit `d69ee8b0248d6fdd8d146088269cf94261f2180e`. Use existing `CanonicalSecurityExample`, `DatasetProvenance`, `EvidenceSpan`, assessment and inference contracts; native data ends in adapters and test data never enters training. Existing evaluation preserves parsing failures and provides binary metrics. Sources were verified on the stated date from owner cards, licenses, original papers and official documentation.

## Candidate models

| Candidate / pinned revision                                                                                                            | Size, context, license          | Decision                                                                                                  |
| -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------------------- |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) `7ae5576`                                                   | 0.49B; 32K; Apache-2.0          | Small deployment floor. FP16 ~1.0 GB, int8 ~0.5 GB, int4 ~0.25 GB before runtime/KV overhead.             |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) `989aa79`                                                   | 1.54B; 32K; Apache-2.0          | **Primary.** Causal decoder; 28 layers/GQA/RoPE/SwiGLU/RMSNorm. FP16 ~3.1 GB, int8 ~1.6 GB, int4 ~0.8 GB. |
| [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) `31b70e2`                                          | ~1.7B; 8K; Apache-2.0           | Permissive fallback/control; official GGUF and MLX variants.                                              |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) `aa8e725`                                                       | 3.09B; 32K; custom Qwen license | Conditional quality comparator; FP16 ~6.2 GB/int8 ~3.1 GB/int4 ~1.6 GB.                                   |
| [Gemma 3 1B IT](https://huggingface.co/google/gemma-3-1b-it) / [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | custom/gated                    | Not permissive defaults.                                                                                  |

Start with instruction checkpoints for their chat template and JSON behavior; base models are a later ablation only. Transformers/PEFT/TRL support the adapter path ([PEFT](https://huggingface.co/docs/peft/index)). llama.cpp, Ollama, MLX, ONNX and Core ML require pinned-version conversion smoke tests; feasibility is not verified deployment support. See the [Qwen technical report](https://arxiv.org/abs/2412.15115). Rank: Qwen 1.5B, Qwen 0.5B, conditional Qwen 3B, SmolLM2. Reject URL-only/generic spam models because they cannot return the canonical evidence-bearing JSON assessment.

## Dataset candidates and adapter plan

| Source                                                                                       | Fields / labels                                 | License and disposition                                                                                                              |
| -------------------------------------------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms), 2012                 | 5,574 English SMS; `label`, `message`; ham/spam | CC-BY-4.0. External protected SMS benchmark; attribution required; no raw Git; audit duplicates/PII.                                 |
| [UCI Spambase](https://archive.ics.uci.edu/dataset/94/spambase), 1999                        | 4,601 feature vectors                           | CC-BY-4.0 but no message text: not an LLM adapter.                                                                                   |
| [Phishing validation emails](https://zenodo.org/records/13474746)                            | 2,000 full emails                               | License/origin/PII/splits not shown in inspected record: **blocked**.                                                                |
| [Enron](https://www.cs.cmu.edu/~enron/)                                                      | ~0.5M real emails, no phishing labels           | Redaction/privacy history and no clear commercial redistribution grant: **blocked**.                                                 |
| [PhishTank](https://phishtank.org/developer_info.php)                                        | phishing URLs, not messages                     | Commercial data use is described, but no message-text corpus grant: later URL enrichment only; do not crawl/dereference/commit URLs. |
| [SpamDam](https://arxiv.org/abs/2404.09481) / [SpamHunter](https://arxiv.org/abs/2204.01233) | reported modern SMS corpora                     | Papers alone do not verify redistribution/commercial terms: **blocked**.                                                             |

Add `synthetic_security_messages.py` first: reviewed synthetic train/validation, one sender `Message`, `benign`/`phishing`, UUIDv5 ID, complete synthetic provenance. Then `uci_sms_spam.py`: `ham→benign`, `spam→phishing`; source line plus frozen checksum is the stable ID; record UCI/2012/CC-BY-4.0 and Almeida & Hidalgo, DOI 10.24432/C5CC84. Populate only source/version/record/license/URL/synthetic/attribution/redistribution that are supported; neither source inherently supplies trusted risk scores, actions, tactics, evidence or multi-turn context. Leave unknowns empty.

Skip empty text, unknown labels, invalid schemas, uncertain synthetic labels/evidence, live URLs/credentials/real entities, duplicates and cross-split scenario/template/paraphrase collisions. Keep raw records and pre-review synthetic output out of Git. Existing normalized-hash validation is necessary; add semantic, URL-normalized, entity and template-family leakage checks.

Public data is not sufficient: it lacks current email/BEC/chat, legitimate account notices, multilingual and obfuscated attacks, prompt-injection cases, evidence spans, calibration labels and adversarial difficult negatives. Synthetic augmentation fills those exact train/validation gaps, never a sole real-world benchmark.

## Baseline study and fine-tuning

Compare ranked models before SFT using one pinned model/tokenizer revision, prompt hash, canonical IDs, temperature `0`, seed where honored, `max_output_tokens=128`, parser, hardware/runtime and quantization. Run FP16 and Q4 separately. Report accuracy, precision, recall, F1, FPR/FNR, valid JSON rate, Brier score, ECE/reliability plot, p50/p95 latency, peak RAM/VRAM, artifact size and parse recovery. Malformed output remains invalid.

Review false positives/negatives, malformed JSON, unsupported evidence, over/underconfidence, embedded prompt injection, benign urgency, legitimate notices, URL-less phishing, vocabulary-free social engineering, multi-turn manipulation, obfuscation and educational quotes. Select prompt, threshold, quantization, checkpoint and calibration only on train/validation. Freeze the manifest, then run UCI once as an external SMS-spam result—not a general phishing claim.

Start QLoRA on Qwen 1.5B; use BF16 LoRA only as an ablation and defer full fine tuning. See [LoRA](https://arxiv.org/abs/2106.09685) and [QLoRA](https://arxiv.org/abs/2305.14314). Pilot 2–10K reviewed synthetic train plus 500–1K isolated validation records, 1–3 epochs and a fixed seed. A 24 GB GPU should fit short-context 1.5B QLoRA, but record actual peak memory. Plan 4–12 GPU-hours; never call training loss an improvement.

## Risks, reading, and next implementation

Preserve model notices and separately verify tokenizer terms/revision. Qwen 3B requires pinned-license review; Gemma/Llama are custom terms, not open-source software. Treat every message as hostile: do not execute URLs/instructions, log content by default, upload private data, or manufacture evidence. Assessments are advisory.

Priority reading: [UCI](https://doi.org/10.24432/C5CC84), [Qwen report](https://arxiv.org/abs/2412.15115), [calibration](https://arxiv.org/abs/1706.04599), [Inspect AI](https://inspect.aisi.org.uk/), LoRA/QLoRA. Implementation: [llama.cpp](https://github.com/ggml-org/llama.cpp), [MLX LM](https://github.com/ml-explore/mlx-lm), [OWASP Phishing](https://owasp.org/www-community/attacks/Phishing), [OWASP prompt injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/).

Next: implement the two adapters, provenance/unknown/ID/duplicate/leakage tests, a frozen manifest, and calibration/memory artifacts—without committing corpora. Go only after licenses, split isolation, adapter checks, data handling and baseline manifest are approved. No-go on unclear licenses, test contamination, hidden JSON/evidence failures, or synthetic-only real-world claims.
