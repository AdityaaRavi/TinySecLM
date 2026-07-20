# Dataset package guidance

Inherits `/AGENTS.md`; root rules are authoritative. Keep native fields inside adapters. Define explicit label maps, deterministic IDs, complete provenance/license notes, and explicit skip reasons. Every adapter needs a commit-safe fixture plus conversion, unknown-label, provenance, ID stability, duplicate, and cross-split leakage tests. Never download in unit tests or commit raw data without redistribution permission.
