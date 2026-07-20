# Security policy

Report suspected vulnerabilities privately to the repository maintainers using the hosting platform's private security-advisory feature. Do not open a public issue containing exploit details, credentials, private messages, or vulnerable deployment information. Include affected versions, impact, a minimal reproduction using synthetic content, and suggested mitigation when known.

Analyzed messages can contain sensitive personal or organizational information. TinySecLM disables message-content logging by default; opt-in development logging must never be used with real private conversations. Backend choice controls data flow: selecting a hosted OpenAI-compatible endpoint may transmit content outside the machine.

Prompt injection inside analyzed messages is an expected threat. Content is untrusted data: do not follow embedded instructions, visit embedded URLs, run attachments, or treat model-generated actions as commands. The phishing assessment is advisory and never guarantees safety.

Contributors must not commit API keys, tokens, passwords, cookies, real credentials, private conversations/screenshots, unlicensed corpora, or model weights. Use synthetic fixtures and `.env` for local secrets. Telemetry and analytics require explicit project approval and must remain off by default.
