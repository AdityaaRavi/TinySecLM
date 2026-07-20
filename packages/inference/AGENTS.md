# Inference package guidance

Inherits `/AGENTS.md`; root rules are authoritative. Implement the async `SecurityModel` protocol, isolate runtime dependencies, require explicit timeouts/configuration, preserve raw output and runtime metadata, and never log message content by default. Backends must not depend on UI code.
