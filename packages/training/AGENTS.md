# Training package guidance

Inherits `/AGENTS.md`; root rules are authoritative. Data preparation and training remain separate. Refuse test records by default. Future experiments need versioned configs, fixed seeds, immutable artifacts, and complete metadata. Prefer maintained trainer/adaptor libraries; do not implement custom LoRA unless the research requires it. Never claim progress from training loss alone.
