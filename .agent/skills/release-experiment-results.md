# Release experiment results

## When and prerequisites

Use before publishing a benchmark table, checkpoint note, or research claim. Require frozen artifacts and a clean distinction between validation and final test results.

## Procedure

1. Confirm the intended split and record model/tokenizer/dataset revisions.
2. Preserve config, prompt hash, seed, git commit, hardware/runtime, quantization, and artifact locations.
3. Publish complete metrics and structured-output validity, not only the best score.
4. Include false-positive, false-negative, and malformed-output analysis.
5. State limitations and avoid guarantees or unsupported security claims.
6. Verify another contributor can reproduce the run from documented commands.

Run dataset validation and the documented evaluation/aggregation commands. Common mistakes are test tuning, omitted seeds, cherry-picked checkpoints, hidden malformed outputs, and absent license notes. Done means the release is traceable and claims match evidence.
