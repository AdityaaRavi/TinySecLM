# Contributing to TinySecLM

## Setup and standards

```bash
make bootstrap
make ci
```

Use Python 3.11+, strict types, Pydantic v2, public API docstrings, small explicit functions, deterministic transformations, actionable errors, and offline tests. TypeScript uses strict mode, ESLint, Prettier, Vitest, React, and Vite. Avoid hidden mutable state, speculative frameworks, unrelated refactors, or heavyweight dependencies without a demonstrated research need.

Respect package direction: `core ← datasets/inference/training/evaluation ← api ← UI`. Shared contracts belong in core. Dataset-native types stay in adapters, backend types stay in inference, route handlers contain no model logic, and web clients call only the TypeScript API wrapper. The [iOS research client](apps/ios/README.md) runs local models through its Swift classifier interface. Keep its extensions independent of the web service.

## Tests and verification

Add meaningful tests with behavior. For a focused change, run its package tests plus `make lint` and `make typecheck`. For broad changes run `make format && make ci`. For API or playground changes also run `make demo` and verify `/health`, `/v1/analyze`, and the browser view. State exactly which checks were not run and why.

## Datasets and privacy

New adapters must follow the [dataset integration guide](.agent/skills/add-dataset.md) and include source/version/URL, license/redistribution notes, explicit native labels, deterministic IDs, provenance, safe fixtures, skip reporting, duplicate checks, and split-leakage tests. Raw datasets remain ignored unless redistribution is explicitly allowed. Never commit private messages, emails, screenshots, credentials, access tokens, cookies, secrets, unlicensed corpora, or model weights. Synthetic records must be labeled synthetic.

## Backends

Implement `SecurityModelInferenceInterface`, isolate runtime dependencies, use async I/O and timeouts, parse canonical output, preserve raw output/metadata, log no content by default, register explicitly in the factory, and add mocked backend plus API tests. Document hosted data flow and limitations.

## Pull request checklist

- [ ] Change is focused and respects package boundaries
- [ ] Behavior has tests; fixtures are small and readable
- [ ] Dataset licensing/provenance and split discipline are preserved
- [ ] No credentials, private content, weights, or prohibited corpora
- [ ] Public contracts and docs/examples updated
- [ ] `make format`, `make lint`, `make typecheck`, and `make test` passed
- [ ] `make demo` checked when the API or playground changed, simulator tests run when iOS changed
- [ ] Assumptions, skipped checks, compatibility risks, and limitations stated

Repository guidance for coding tools is in `AGENTS.md`; package-specific additions live beside each package.

## Licensing

The project's original source and documentation use the [Sustainable Use License v1.0](LICENSE). Submit only material you have the right to contribute under those terms. Keep third-party terms and notices intact. See [model release guidance](docs/model_release.md) before packaging artifacts.
