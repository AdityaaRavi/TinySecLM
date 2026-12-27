# iOS research client

Inherits `/AGENTS.md`.

- The standalone client uses local Swift classifiers and the same versioned prompt as the language-model experiments. Keep model execution out of views. The filter extension must not depend on review storage or the large runtimes.
- Keep real message text out of logs and tests. Sharing alone must never persist the body. Use only synthetic inputs for simulator captures. Never commit a signed shortcut, phone export or developer credentials.
- Keep Xcode target membership and `project.rb` in sync. Run the [simulator tests](README.md#build-and-test) separately from root CI. Identify any skipped checks and distinguish real device tests from simulation.
