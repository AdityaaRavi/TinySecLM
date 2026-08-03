# Add a model backend

## When and prerequisites

Use when integrating a runtime behind the stable API. Know its official client API, timeout behavior, model/revision naming, token usage, raw-output shape, and dependency footprint.

## Likely files

`packages/inference/src/tinyseclm_inference/inference_model/`, factory/config, inference/API tests, `.env.example`, and README.

## Procedure

1. Implement `SecurityModelInferenceInterface`; keep runtime packages isolated.
2. Add explicit settings, credentials-from-environment, decoding, and timeouts.
3. Parse through canonical parsing; preserve raw output, latency, revision, quantization, tokens, and warnings.
4. Log no message content by default.
5. Add mocked transport/unit tests and API integration coverage.
6. Add the backend to the explicit factory and document setup/limitations.

Run `make lint`, `make typecheck`, `make test`, and `make demo` in mock mode. Never hide hosted calls, retry forever, leak provider shapes into routes/UI, or swallow parse failures. Done means clients need no changes and failures are sanitized but diagnosable.
