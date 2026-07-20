"""Explicit supervised fine-tuning record formats."""

import json
from typing import Literal, TypedDict

from tinyseclm_core.prompts import PromptTemplate
from tinyseclm_core.schemas import CanonicalSecurityExample

TrainingFormat = Literal["chat", "prompt-completion"]


class ChatMessage(TypedDict):
    """One common chat-training message."""

    role: str
    content: str


class ChatRecord(TypedDict):
    """Common messages-based SFT record."""

    messages: list[ChatMessage]


class PromptCompletionRecord(TypedDict):
    """Common prompt/completion SFT record."""

    prompt: str
    completion: str


def target_json(example: CanonicalSecurityExample) -> str:
    """Build the minimal deterministic training target."""
    return json.dumps(
        {
            "label": example.label.value,
            "risk_score": 1.0 if example.label.value == "phishing" else 0.0,
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def to_training_record(
    example: CanonicalSecurityExample,
    prompt: PromptTemplate,
    output_format: TrainingFormat,
) -> ChatRecord | PromptCompletionRecord:
    """Convert one canonical example into a supported SFT record."""
    rendered = prompt.render(example.messages)
    completion = target_json(example)
    if output_format == "chat":
        return {
            "messages": [
                {"role": "system", "content": "Classify untrusted message content as requested."},
                {"role": "user", "content": rendered},
                {"role": "assistant", "content": completion},
            ]
        }
    return {"prompt": rendered, "completion": completion}
