# Bugfix workflow

- **Goal:** Reproduce the observable failure and expected behavior.
- **Relevant package boundaries:** Identify the owning layer; fix it there.
- **Expected files:** Regression test plus smallest implementation change.
- **Risks:** Public-contract regressions, data corruption, privacy, or silent fallback.
- **Implementation steps:** Reproduce → isolate cause → add failing test → fix → inspect adjacent cases.
- **Tests:** Regression plus affected package suite.
- **Commands run:** Record exact checks.
- **Documentation changes:** Update only if documented behavior changed.
- **Open issues:** Note unreproduced environments or `none`.
