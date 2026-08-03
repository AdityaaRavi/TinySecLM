# API package guidance

Inherits `/AGENTS.md`; root rules are authoritative. Preserve the versioned contract, validate external input, keep route handlers free of model logic, sanitize errors, and keep content logging opt-in. Inject backends for tests. Contract changes require API-wrapper types and OpenAPI tests to change together.
