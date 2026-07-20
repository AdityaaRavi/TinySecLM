"""Explicit, versioned prompt loading and safe substitution."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from tinyseclm_core.schemas import Message


@dataclass(frozen=True)
class PromptTemplate:
    """A prompt template plus reproducibility metadata."""

    path: Path
    content: str
    sha256: str

    def render(self, messages: list[Message]) -> str:
        """Substitute conversation text without interpreting braces in input."""
        conversation = "\n".join(
            f"[{index}] {message.role}: {message.text}" for index, message in enumerate(messages)
        )
        if "{conversation}" not in self.content:
            raise ValueError(f"prompt {self.path} lacks {{conversation}} placeholder")
        return self.content.replace("{conversation}", conversation)


def load_prompt(path: Path) -> PromptTemplate:
    """Load a prompt by path and compute its stable content hash."""
    content = path.read_text(encoding="utf-8")
    return PromptTemplate(
        path=path,
        content=content,
        sha256=hashlib.sha256(content.encode()).hexdigest(),
    )
