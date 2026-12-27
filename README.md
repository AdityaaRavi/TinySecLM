# TinySecLM

How small can a phishing detector get before it loses the context that makes a message suspicious? TinySecLM studies that question across email, SMS and short conversations, then measures the trade-offs on an iPhone.

[Project website](https://adityaaravi.com/TinySecLM/) · [Model results](https://adityaaravi.com/TinySecLM/#training) · [iPhone demo](https://adityaaravi.com/TinySecLM/#phone) · [Research roadmap](https://adityaaravi.com/TinySecLM/#next)

## Summary

### Model results

Fine-tuning [Qwen2.5-1.5B-Instruct](#qwen-15b) increased accuracy from **65.30% to 96.08%** and reduced the false-positive rate from **60.04% to 3.96%** on the same 5,000 balanced [MeAJOR v2.0](#meajor) validation emails. The model selected for the phone scored **95.12% accuracy** and occupies 1,213.8 MiB.

| Checkpoint                          |   Accuracy | Phishing F1 |     Recall | False-positive rate |
| ----------------------------------- | ---------: | ----------: | ---------: | ------------------: |
| Pretrained instruction model        |     65.30% |      0.7232 |     90.64% |              60.04% |
| LoRA · Q/V, last 8 layers           |     76.32% |      0.7662 |     77.60% |              24.96% |
| LoRA · Q/V, last 16                 |     90.20% |      0.9036 |     91.88% |              11.48% |
| LoRA · Q/V, all 28                  |     94.32% |      0.9435 |     94.88% |               6.24% |
| LoRA · Q/K/V/O, last 16             |     92.92% |      0.9299 |     93.88% |               8.04% |
| **Selected LoRA · Q/K/V/O, all 28** | **96.08%** |  **0.9608** | **96.12%** |           **3.96%** |
| Merged BF16 from NF4                |     96.14% |      0.9613 |     95.92% |               3.64% |
| BF16 GGUF                           |     96.24% |      0.9623 |     95.88% |               3.40% |
| Q8_0 GGUF                           |     96.06% |      0.9605 |     95.76% |               3.64% |
| **iPhone · Q6_K GGUF**              | **95.12%** |  **0.9512** | **95.20%** |           **4.96%** |

Q, K, V and O are the query, key, value and output projections in attention. The table uses the same validation IDs across runtimes. All outputs parsed, including 4,999 base responses that needed Markdown cleanup. The smallest model passing the [12-format compression study](https://adityaaravi.com/TinySecLM/docs-quantization.html#completed-quantization-results) was Q6_K. These are model-selection results. The [early MLX test](https://adityaaravi.com/TinySecLM/docs-research-qwen_baselines.html) used a separate 100-email sample. See the [frozen validation protocol](https://adityaaravi.com/TinySecLM/docs-modal_validation.html) for adapter settings and parser recovery.

**Smaller models were fast but struggled with intent.** On the [context challenge](#context-challenge), Qwen got both sides of 28 out of 36 pairs right. [Quick](#quick) solved six, and the jointly trained [BERT-Small](#bert-small) in FP32 solved two. [Compare every student and training approach](#research-results).

### Models on Hugging Face

| Model                                                                                   | When to use it                                                              |
| --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| [Qwen 1.5B · Q6_K GGUF](https://huggingface.co/adityaaravi/TinySecLM-Qwen-1.5B-Q6_K)    | Run the standalone model used for shared text on iPhone with llama.cpp.     |
| [Qwen 1.5B · LoRA adapter](https://huggingface.co/adityaaravi/TinySecLM-Qwen-1.5B-LoRA) | Reproduce the fine-tuning results with the pinned Qwen base loaded in NF4.  |
| [BERT-Small · FP32](https://huggingface.co/adityaaravi/TinySecLM-BERT-Small)            | Evaluate or fine-tune the joint email and SMS classifier with Transformers. |
| [BERT-Small · Core ML](https://huggingface.co/adityaaravi/TinySecLM-BERT-Small-CoreML)  | Run the compact classifier used by the iOS SMS filter and share preview.    |

Each model card includes a local inference example, validation results and limitations. Use the `v1.0.0` tag to reproduce this release.

### Mobile client

The iOS beta runs locally and can give a second opinion on text shared from compatible apps. It can miss scams and flag legitimate messages.

**[iPhone demo](https://adityaaravi.com/TinySecLM/#phone)** · [Build and walkthrough](https://adityaaravi.com/TinySecLM/apps-ios-README.html) · [Timing study](https://adityaaravi.com/TinySecLM/docs-decisions.html#share-sheet-timing)

<!-- Add the unlisted YouTube walkthrough link to the iPhone demo line above. -->

<p align="center">
  <img src="docs/pics/ios-share.png" width="30%" alt="Safari sharing a synthetic email through Check with TinySecLM">
  <img src="docs/pics/ios-check.png" width="30%" alt="Qwen flags a synthetic request to verify a password and offers Phishing and Benign labels">
  <img src="docs/pics/ios-sms.png" width="30%" alt="Simulator sample warning with only the final four digits of a fictional sender">
</p>

_Simulator captures with synthetic text. The first screen shows a sample email on a local webpage in Safari. The SMS panel shows an in-app replay of the filter decision and a local warning. The timing shown on screen is from the simulator._

**Share for a second opinion.** Select text in an app that supports sharing and choose **Share → Check with TinySecLM**. This shortcut opens the main app and runs Qwen2.5-1.5B locally. Look in the actions beneath the app icons. The TinySecLM icon opens a separate BERT-Small preview. Sharing a link checks the URL string without fetching the page.

**Screen incoming texts.** The experimental [IdentityLookup extension](apps/ios/Filter/FilterController.swift) runs the jointly fine-tuned BERT-Small on CPU for eligible messages from unknown senders. Quick remains a manual baseline. It always returns `.none`, leaves delivery unchanged and attempts a local warning without saving the body. iOS may suppress the alert. The extension cannot monitor iMessage, email or which messages you open. In an [isolated iPhone test](https://adityaaravi.com/TinySecLM/docs-decisions.html#sms-filter-timing), the first check took 126–231 ms. Live SMS timing and warning delivery remain unverified.

**How long does it take?** On an iPhone 16, the median time from tapping the shortcut to seeing a Qwen result was **2.57 seconds** across six process cold starts with one short synthetic message. The app was closed before each run. The OS could still cache files. [Timing protocol and limitations](https://adityaaravi.com/TinySecLM/docs-decisions.html#share-sheet-timing)

### Learning from real messages

<p align="center">
  <img src="docs/pics/ios-review.png" width="30%" alt="A saved message with the original Qwen prediction, human label and controls to remove the text or rating">
  <img src="docs/pics/ios-export.png" width="30%" alt="Research feedback settings with optional retention and a manual USB export">
</p>

A reviewer can mark a message **Phishing** or **Benign**, regardless of what the model predicted. The client keeps the prediction and human judgment separately so we can study both missed scams and false alarms. Saving the message itself is optional and off by default.

For this beta, I plan to **manually transfer** selected, rated examples from my phone by USB or AirDrop for the research study. The iOS client stores reviews locally and has no automatic upload or training job. A prepared export contains plaintext. I’ll review permissions, remove identifying details, check labels and eliminate duplicates and evaluation overlap before using examples for fine-tuning. Messages people choose to check are a biased sample, so they cannot establish the everyday rate of scams. [Feedback and transfer instructions](https://adityaaravi.com/TinySecLM/apps-ios-README.html#collecting-real-examples-offline)

## Research results

### Smaller models and distillation

Each pair changes context while keeping similar wording. Credit requires both classifications to be correct. The first group uses the original 5,000 validation emails. The second uses a stricter 4,574-email subset and 1,100 [Mishra–Soni SMS](#mishra-soni) examples. Percentages are accuracy. A dash means the result is unavailable for this comparison.

| Training approach                          | Full email | Body only | SMS | Context pairs |
| ------------------------------------------ | ---------: | --------: | --: | ------------: |
| Quick · hashed words                       |     98.66% |    92.30% |   — |          6/36 |
| [BERT-Mini](#bert-mini) · supervised pilot |     80.20% |    64.96% |   — |          0/36 |
| BERT-Mini · distilled pilot                |     80.22% |    65.98% |   — |          0/36 |
| BERT-Mini · body-only pilot                |     78.12% |    78.06% |   — |          0/36 |

| Larger training runs       | Full email | Body only |    SMS | Context pairs |
| -------------------------- | ---------: | --------: | -----: | ------------: |
| BERT-Mini · full email     |     99.10% |    93.48% | 22.27% |          9/36 |
| BERT-Mini · body only      |     93.86% |    98.05% | 77.45% |          3/36 |
| BERT-Mini · mixed          |     98.95% |    97.62% | 74.73% |          2/36 |
| BERT-Mini · mixed then SMS |     93.64% |    89.51% | 99.55% |          1/36 |
| BERT-Mini · joint          |     99.13% |    97.90% | 99.27% |          2/36 |
| [MiniLM](#minilm) · joint  |     99.28% |    98.12% | 99.45% |          1/36 |
| BERT-Small · joint         |     99.39% |    98.27% | 99.55% |          2/36 |
| BERT-Small · joint INT8    |     99.43% |    98.29% | 99.55% |          3/36 |

Joint training recovered email performance after sequential SMS adaptation. The models still missed changes in intent, so the phone offers a manual choice of models. The INT8 row uses the research quantizer. The iPhone uses a separate Core ML conversion.

### Experiment guide

The external studies include [Nazario phishing](#nazario), [SpamAssassin hard ham](#spamassassin), [UCI SMS](#uci-sms), [NCSU](#ncsu), [SmishX](#smishx) and [LoveFraud02](#lovefraud). Some sources have only one class, so their flag rates cannot establish overall accuracy.

| Question                              | What we observed                                                                                                                                                                                                                 | Study                                                                                                                                                                                                                                           |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Does fine-tuning help?                | On 100 held-out emails, the initial MLX adapter reduced false alarms from 24 to 11 and misses from 14 to 12.                                                                                                                     | [Early baselines](https://adityaaravi.com/TinySecLM/docs-research-qwen_baselines.html)                                                                                                                                                          |
| Which adapter should we compress?     | Attention LoRA across all 28 layers reached 96.08% accuracy and 0.9608 phishing F1 on 5,000 balanced MeAJOR validation emails.                                                                                                   | [Pilot](docs/modal_lora.md) · [Frozen comparison](https://adityaaravi.com/TinySecLM/docs-modal_validation.html)                                                                                                                                 |
| How small can Qwen go?                | Q6_K was the smallest of 12 formats meeting the quality budgets. At 1,213.8 MiB it reached 95.12% accuracy, 95.20% recall and 4.96% false positives on that validation set.                                                      | [Quantization](https://adityaaravi.com/TinySecLM/docs-quantization.html)                                                                                                                                                                        |
| Can a smaller student follow context? | A BERT-Mini distillation pilot solved zero complete pairs. Joint training on email and SMS favored BERT-Small over BERT-Mini and MiniLM on the selected F1 measure.                                                              | [Context challenge](https://adityaaravi.com/TinySecLM/docs-research-context_challenge.html) · [Scaling](https://adityaaravi.com/TinySecLM/docs-research-bert_scale.html) · [Joint study](https://adityaaravi.com/TinySecLM/docs-decisions.html) |
| What happens on unfamiliar messages?  | On the [financial scam cohort](#finance) Qwen caught 238 of 247 scams and flagged 45 of 165 legitimate messages. BERT-Small INT8 caught 146 and flagged 25. Both missed three [university impersonation attempts](#puget-sound). | [Historical transfer](https://adityaaravi.com/TinySecLM/docs-research-historical.html) · [Scam transfer](https://adityaaravi.com/TinySecLM/docs-research-scam_transfer.html)                                                                    |

These experiments use different splits and tasks. The frozen email comparison uses one training seed. Accuracy on a balanced benchmark does not predict how often a warning will be correct in a personal inbox. See the [initial model and data selection memo](docs/research/model_dataset_selection.md) and [research decisions](https://adityaaravi.com/TinySecLM/docs-decisions.html) for dataset provenance, split rules, calibration and routing trade-offs.

## Quick start

Explore the [interactive results](https://adityaaravi.com/TinySecLM/#training) and [iPhone walkthrough](https://adityaaravi.com/TinySecLM/#phone) on the published site. No installation is required.

The mock playground runs without model weights or a private dataset. With Git, curl, a POSIX shell and Node.js with Corepack installed, run from the repository root on macOS or Linux.

```sh
make bootstrap
make demo
```

Open the playground at the address printed by `make demo`. The [local setup guide](docs/running.md#mock-backend-and-playground) lists the playground and API addresses. The default mock checks the workflow only. The examples below used local Transformers. Follow the [running guide](docs/running.md) for local inference, MLX adapters, hosted backends and evaluation. A hosted backend can send submitted content off the machine.

<p align="center">
  <img src="docs/pics/benign-sample.png" alt="Playground assessing an ordinary meeting update" width="45%">
  <img src="docs/pics/phishing-sample.png" alt="Playground assessing a request for gift card codes" width="45%">
</p>

The [native iOS client](https://adityaaravi.com/TinySecLM/apps-ios-README.html) requires Xcode and separate local model artifacts. Download the [GGUF and Core ML packages](#models-on-hugging-face) from Hugging Face. This repository contains source, prompts, fixtures and experiment procedures. Private feedback and raw research corpora stay out of Git.

## Repository map

| Path                                                                                                                             | Responsibility                                                                                |
| -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [Core](packages/core/src/tinyseclm_core/schemas.py)                                                                              | Canonical messages, provenance, examples, assessments and versioned API contracts             |
| [Datasets](packages/datasets) · [Training](packages/training)                                                                    | Adapt and validate native records, keep duplicates together and prepare supervised examples   |
| [Inference](packages/inference) · [Evaluation](packages/evaluation)                                                              | Backend interface, model runtimes, Inspect tasks, metrics and comparisons                     |
| [API](packages/api) → [TypeScript wrapper](packages/api-wrapper) → [Playground](apps/playground)                                 | FastAPI and the React research client                                                         |
| [iOS](apps/ios)                                                                                                                  | Independent SwiftUI app, App Intent, Share and Message Filter extensions with local inference |
| [Scripts](scripts) · [Configs](configs) · [Examples](data/examples)                                                              | Reproduction commands, versioned prompts and synthetic fixtures                               |
| [LoRA notebook](notebooks/lora_and_quantization_progress.ipynb) · [Quantization notebook](notebooks/quantization_progress.ipynb) | Reports computed from local research artifacts                                                |

Keep local models, raw data, processed splits and run outputs under Git-ignored `artifacts/`. Use `make ci` for the offline monorepo checks. Xcode tests run separately. See [Contributing](CONTRIBUTING.md) and [Security](SECURITY.md).

## Research roadmap

- **Multi-turn conversations.** A scam can unfold over several emails or texts. I want to compare the latest message alone with the conversation so far, measuring how early a model detects the risk and how often it flags an ordinary exchange. See the [first six synthetic conversation pairs](https://adityaaravi.com/TinySecLM/docs-research-context_challenge.html).
- **Generalization.** Test on independent campaigns and ordinary transactions. Measure false alarms and calibration before considering automatic escalation.
- **Compression and personalization.** Compare new distillation targets, smaller encoders, quantization and per-user adapters. Measure peak memory, energy and latency on real devices.
- **Federated learning.** I plan to test training across phones with at least a tiny classifier and [Qwen2.5-0.5B](#qwen-05b). The goal is to combine local model updates while keeping the underlying messages on each phone. This is a proposed study. The beta does not train on-device or send updates. [Study design and privacy risks](https://adityaaravi.com/TinySecLM/docs-research-federated_learning.html)

## License

Copyright © 2026 TinySecLM contributors. The project's own code and documentation are source available under the [Sustainable Use License v1.0](LICENSE). It permits personal, non-commercial and internal business use, and restricts redistribution to free, non-commercial distribution. See the full license for conditions and notices. The [published model weights](#models-on-hugging-face) use Apache 2.0. The bundled Qwen prompt retains the Sustainable Use License. Third-party models, data and dependencies retain their own terms. See the [model release notes](docs/model_release.md).

## Citations

### Model checkpoints

#### Qwen 1.5B

Qwen Team. [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306), revision `989aa79`, Apache-2.0. Base for MLX, LoRA, teacher scoring and GGUF. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).

#### BERT-Mini

Google. [Uncased BERT, L-4 H-256 A-4](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4/tree/387825ce42dbb39b87911cdf8e383ee3b25184f8), revision `387825c`, Apache-2.0. [Turc et al., 2019](https://arxiv.org/abs/1908.08962).

#### BERT-Small

Google. [Uncased BERT, L-4 H-512 A-8](https://huggingface.co/google/bert_uncased_L-4_H-512_A-8/tree/606e4d55252882ac25ba1f1d1a182075830f5a90), revision `606e4d5`, Apache-2.0. [Turc et al., 2019](https://arxiv.org/abs/1908.08962).

#### MiniLM

Wang et al. [MiniLM](https://arxiv.org/abs/2002.10957), 2020. We used the [nreimers uncased L6 H384 checkpoint](https://huggingface.co/nreimers/MiniLM-L6-H384-uncased/tree/3276f0fac9d818781d7a1327b3ff818fc4e643c0), revision `3276f0f`, MIT.

#### Quick

TinySecLM contributors. [Hashed word logistic regression](apps/ios/train_fast.py), trained from scratch on [MeAJOR](#meajor). No pretrained weights.

#### Qwen 0.5B

Qwen Team. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), Apache-2.0. The [stock Q4_0 baseline](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) failed the [SMS feasibility checks](https://adityaaravi.com/TinySecLM/docs-decisions.html#010--keep-quick-in-the-sms-filter-pending-a-trained-replacement). Fine-tuning and federated learning are still planned.

### Training and validation datasets

#### MeAJOR

Cardoso, F., Vitorino, J., Mendes, P., Maia, E. and Praça, I. [MeAJOR: Merged email Assets from Joint Open-source Repositories](https://doi.org/10.5281/zenodo.18471483). Zenodo, v2.0, 2026, CC BY 4.0. [Processing and splits](https://adityaaravi.com/TinySecLM/docs-modal_validation.html#data-and-interpretation).

#### Mishra-Soni

Mishra, S. and Soni, D. [SMS Phishing Dataset for Machine Learning and Pattern Recognition](https://doi.org/10.17632/f45bkkt8pr.1). Mendeley Data, v1, 2022, CC BY 4.0. [Label mapping and exclusions](https://adityaaravi.com/TinySecLM/docs-research-bert_scale.html).

### Evaluation sources

#### Context challenge

TinySecLM contributors. [Context challenge v1](https://adityaaravi.com/TinySecLM/docs-research-context_challenge.html), 36 synthetic pairs drafted with GPT-6 Luna and edited for this project. Validation only.

#### Nazario

José Nazario. [Phishing corpus](https://monkey.org/~jose/phishing/), 2021 mailbox. [Corpus notes](https://monkey.org/~jose/phishing/README.txt).

#### SpamAssassin

Apache SpamAssassin. [Public corpus](https://spamassassin.apache.org/old/publiccorpus/readme.html), February 2003 hard ham subset.

#### UCI SMS

Almeida, T. and Hidalgo, J. [SMS Spam Collection](https://doi.org/10.24432/C5CC84), UCI Machine Learning Repository, 2011. Legitimate messages only.

#### NCSU

Nahapetyan et al. [On SMS Phishing Tactics and Infrastructure](https://robocall.science/publication/sp24/), IEEE S&P 2024. [Dataset](https://github.com/wspr-ncsu/sms-phishing), pre-2023 subset.

#### SmishX

Wang et al. [Can You Walk Me Through It? Explainable SMS Phishing Detection using LLM-based Agents](https://www.usenix.org/conference/soups2025/presentation/wang), SOUPS 2025. [SmishX repository](https://github.com/yizhu-joy/SmishX).

#### Finance

Ahmed, A. R. and Islam, G. F. [Financial scams detection dataset](https://doi.org/10.17632/znsk27yk3h.1), Mendeley Data, v1, 2025.

#### LoveFraud

Faber, P. [LoveFraud02](https://doi.org/10.17632/kmhvb4x5d8.1), Mendeley Data, v1. Selected excerpts only.

#### Puget Sound

University of Puget Sound, The Phish Tank. Archived examples from [2020](https://blogs.pugetsound.edu/infosec/the-phish-tank/152), [2021](https://blogs.pugetsound.edu/infosec/the-phish-tank/351) and [2022](https://blogs.pugetsound.edu/infosec/the-phish-tank/774).
