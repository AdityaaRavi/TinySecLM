# Federated learning proposal

**Status: planned.** The [iOS beta](../../apps/ios/README.md#collecting-real-examples-offline) performs inference and records optional feedback. I currently plan to transfer reviewed examples manually. That workflow is separate from the experiment below.

## Research question

Can phones improve a shared phishing detector without transmitting their raw messages? Start with [Quick](../../README.md#quick) as the tiny classifier and [Qwen2.5-0.5B-Instruct](../../README.md#qwen-05b) as the small language model. The 0.5B checkpoint is a proposed student. Today's phone uses [Qwen2.5-1.5B-Instruct](../../README.md#qwen-15b) for deep review.

1. **Simulate first.** Partition permitted training data by source and campaign to mimic uneven client populations. Compare a fixed global baseline, local-only updates and [federated averaging](https://proceedings.mlr.press/v54/mcmahan17a.html). Keep validation and protected tests separate.
2. **Measure device costs.** Compare small classifier updates with trainable adapters for the 0.5B model. Measure upload size, peak memory, time, battery use, thermals and the effects of interrupted rounds. The current inference runtimes do not implement local training.
3. **Evaluate quality.** Track phishing precision, recall, F1, false positives, misses and calibration by cohort. Check whether common campaigns dominate aggregation and whether a global improvement hides regressions for individual senders or languages.

## Privacy boundary

The proposed protocol would train on consenting devices and aggregate updates across a cohort. Raw texts, tokens, per-example labels and sender identifiers would stay on the phone. Updates themselves can reveal information about examples, as demonstrated in [Deep Leakage from Gradients](https://papers.nips.cc/paper/9617-deep-leakage-from-gradients). Before any participant study, define the threat model and withdrawal policy, evaluate secure aggregation, minimum cohort sizes, clipping and user-level differential privacy, and test for leakage and poisoning with synthetic data. Report the privacy budget and utility trade-off. No privacy guarantee or production deployment is claimed.
