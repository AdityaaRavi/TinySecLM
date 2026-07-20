# Run a model experiment

## When and prerequisites

Use for training, fine-tuning, prompting, compression, or decoding comparisons after data licensing and baseline evaluation are settled. Likely changes are a versioned config plus immutable `runs/` artifacts and a result note.

## Procedure

1. State a falsifiable hypothesis and freeze dataset versions/splits.
2. Record a baseline and create a versioned config with seed, model/tokenizer revisions, prompt hash, hardware, and git commit.
3. Train only on training data; tune checkpoints/hyperparameters on validation.
4. Select the approach before running final test evaluation.
5. Record complete metrics/artifacts and write FP/FN/malformed-output analysis.
6. Compare seeds/checkpoints honestly; do not cherry-pick.

Run dataset validation, the training command, Inspect evaluation, aggregation, and relevant tests. Done means configuration and artifacts reproduce the run, baseline comparison is fair, and conclusions include limitations—not just training loss.
