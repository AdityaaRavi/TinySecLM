# Add an evaluation metric

## When and prerequisites

Use when an operational or research question is not captured by current metrics. Define the construct, why it matters, edge cases, units, and required prediction fields before coding.

## Likely files and procedure

Change `tinyseclm_eval/scorers.py` for per-sample capture, `aggregate.py` for aggregates, tests, result schemas, and docs.

1. Define the metric and operational interpretation.
2. Add only the needed per-sample fields while preserving raw output.
3. Compute the aggregate with explicit malformed/missing behavior.
4. Add small known-answer tests including zero denominators.
5. Document units and compatibility; version rather than silently changing historical meaning.

Run evaluation tests, `make typecheck`, and `make lint`; exercise aggregation on a fixture. Done means expected values are verified and old artifacts remain interpretable.
