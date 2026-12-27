# Add a UI client

## When and prerequisites

Use for a browser extension, CLI, or another API-backed reference surface. For the existing on-device Swift client see [iOS guidance](../../apps/ios/README.md). The `/v1/analyze` contract and privacy expectations must be understood first.

## Procedure

1. Consume the stable HTTP API and reuse shared/generated client types.
2. Keep prompts, labels, scoring, and runtime choices out of the UI.
3. Support the mock backend and expose model metadata only in a developer view.
4. Add loading, error, basic accessibility, and a smoke test.
5. Document local startup; do not add persistence, analytics, or hosted dependencies unless requested.

Likely files are a new `apps/` client and perhaps `packages/api-wrapper`. Run its type check/test/build plus `make demo`. Done means swapping the server backend requires no UI change.
