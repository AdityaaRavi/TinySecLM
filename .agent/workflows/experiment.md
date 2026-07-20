# Experiment workflow

- **Goal:** Hypothesis and decision the result will inform.
- **Relevant package boundaries:** Dataset, training config, inference, evaluation; no app logic.
- **Expected files:** Versioned config, immutable artifacts, result/error analysis.
- **Risks:** Leakage, test tuning, seed/cherry-pick bias, irreproducible dependencies.
- **Implementation steps:** Freeze data → baseline → train/tune on train/validation → select → final test → analyze.
- **Tests:** Config/data validation and metric known-answer tests.
- **Commands run:** Record training, Inspect, aggregation, commit, and environment.
- **Documentation changes:** Publish full metrics and limitations.
- **Open issues:** Follow-ups without rewriting the completed result.
