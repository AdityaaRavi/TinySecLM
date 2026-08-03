# Inference package guidance

Inherits `/AGENTS.md`; root rules are authoritative. Implement the async `SecurityModel` protocol, and place concrete model implementations in `src/tinyseclm_inference/inference_model/`. Keep the protocol and factory outside that subpackage. Isolate runtime dependencies, require explicit timeouts/configuration, preserve raw output and runtime metadata, and never log message content by default. Inference models must not depend on UI code.
