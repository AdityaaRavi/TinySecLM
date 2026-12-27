# Early language model experiments

The initial model was [`Qwen2.5-1.5B-Instruct`](../../README.md#qwen-15b).

> Qwen et al. (2025). _Qwen2.5 Technical Report_. arXiv:2412.15115.
> https://doi.org/10.48550/arXiv.2412.15115

Both runs used the same predeclared, deterministic, balanced 100-example sample
(50 benign and 50 phishing) from the held-out [MeAJOR v2.0](../../README.md#meajor) test partition. They
used the `phishing_binary_v1` prompt, deterministic decoding (`temperature=0`),
and at most 128 generated tokens. Inference ran locally through MLX with the
same Q4 base checkpoint on Apple Silicon; no message content was sent to a
hosted service.

The first two columns below use that same held-out test sample. The best
Modal-trained adapter was selected and measured on a separate validation sample;
its scores are **not directly comparable** with the test columns. Latency also
uses different hardware.

| Metric                            | Base Qwen2.5-1.5B    | LoRA, 600 iterations | Best Modal LoRA: attention, all 28 layers |
| --------------------------------- | -------------------- | -------------------- | ----------------------------------------- |
| Evaluation split / sample         | Held-out test / 100  | Held-out test / 100  | Validation / 176 eligible                 |
| Accuracy                          | 61.6% (61/99 parsed) | 77.0% (77/100)       | 96.0% (169/176)                           |
| Phishing precision                | 59.3%                | 77.6%                | 95.3%                                     |
| Phishing recall                   | 71.4%                | 76.0%                | 96.5%                                     |
| Phishing F1                       | 0.648                | 0.768                | 0.959                                     |
| False positives / false negatives | 24 / 14              | 11 / 12              | 4 / 3                                     |
| Benign-mail false-positive rate   | 48.0%                | 22.0%                | 4.4%                                      |
| Valid structured-output rate      | 99.0%                | 100.0%               | 100.0%                                    |
| Mean latency                      | 3.57 s/email         | 3.32 s/email         | 1.05 s/email on Modal L4                  |

The adapter is an initial QLoRA-style MLX run: rank 8, scale 16, dropout 0.05,
trained for 600 iterations. Adapters were added to the query (`q_proj`) and
value (`v_proj`) projections in the self-attention blocks of the final 16
transformer layers. This is a deliberately small, focused adaptation: it lets
the model adjust what information it attends to and what it carries forward,
without retraining the full 1.5B-parameter model.

On the initial small fixed test sample, the local adapter reduced false
positives from 24 to 11 while also reducing false negatives from 14 to 12.
That result was an early signal, not a generalization or deployment claim.

The [Modal LoRA pilot](../modal_lora.md) then trained five QLoRA variants on a
deterministic MeAJOR training sample. The best by validation F1 used rank 8,
alpha 16, dropout 0.05, and query, key, value, and output projections in all
28 attention layers for 240 optimizer steps. A 1,024-token cap retained 2,109
training emails and 176 validation emails; the protected test partition was
not used. The final-16-layer attention variant also scored 96.0% accuracy on
those same 176 emails, with one fewer false positive and one more false negative.
This small validation sample does not establish generalization. The five PEFT
adapters and full results are saved outside Git; run metadata records the exact
data, prompt, base-model revision, runtime, and decoding configuration.

A subsequent [frozen 5,000-example validation comparison](../modal_validation.md)
excluded the pilot's 176 examples and evaluated the base and all five adapters
in parallel on Modal. The all-layer attention adapter remained the winner:
**96.08% accuracy, 0.9608 phishing F1, 96.12% recall, and 3.96% false-positive
rate**, with 100% parser-valid output. The final-16-layer attention adapter scored
92.92% accuracy, resolving the pilot's apparent tie. These are model-selection
validation results from one training seed; the protected test split was not used
for this comparison.

The baseline dataset is MeAJOR v2.0.

> Cardoso, Francisco; Vitorino, João; Mendes, Paulo; Maia, Eva; Praça, Isabel
> (2026). _MeAJOR: Merged email Assets from Joint Open-source Repositories_
> (Version 2.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.18471483
