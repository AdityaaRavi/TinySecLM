"""Render one canonical example into supported supervised-training schemas.

Typed dictionaries document chat and prompt-completion JSONL shapes, while pure
conversion functions construct the model input and expected canonical JSON
answer from a versioned prompt. No framework-specific trainer logic lives here.
"""

import json
from typing import Literal, TypedDict

from tinyseclm_core.prompts import VersionedSecurityPromptTemplate
from tinyseclm_core.schemas import CanonicalSecurityExample

TrainingFormat = Literal["chat", "prompt-completion"]


class ChatMessage(TypedDict):
    """One role/content turn in a trainer-facing conversational example.

    Chat-format SFT records use this mapping after canonical messages and the
    expected assessment have been rendered for a particular training interface.
    ``role`` stores a trainer-style role such as system, user, or assistant, and
    ``content`` stores the exact text that will be serialized by the model's chat
    template. This is a typed output shape, not the canonical ``Message`` model.
    """

    role: str
    content: str


class SftChatTrainingRecord(TypedDict):
    """One complete conversational supervised fine-tuning example.

    ``tinysec-train prepare --format chat`` emits one of these mappings for each
    selected canonical example. ``messages`` stores the ordered instruction,
    analyzed conversation, and ideal assistant JSON response. A future trainer
    will apply its model-specific chat template and normally calculate loss on
    the assistant portion rather than treating this mapping as a runtime schema.
    """

    messages: list[ChatMessage]


class SftPromptCompletionTrainingRecord(TypedDict):
    """One flat prompt/target pair for supervised fine-tuning.

    ``tinysec-train prepare --format prompt-completion`` emits this alternative
    when a trainer does not consume role-based chat messages. ``prompt`` stores
    the rendered classifier instructions and analyzed conversation; ``completion``
    stores the ideal canonical assessment JSON the model should learn to produce.
    Both strings are derivative artifacts that can be regenerated from the
    canonical example and versioned prompt.
    """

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
    prompt: VersionedSecurityPromptTemplate,
    output_format: TrainingFormat,
) -> SftChatTrainingRecord | SftPromptCompletionTrainingRecord:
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
