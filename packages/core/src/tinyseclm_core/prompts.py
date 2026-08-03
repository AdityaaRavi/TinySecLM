"""Load, identify, and render versioned prompt files without global state.

Prompt templates carry their source path and SHA-256 content hash for run
reproducibility. Rendering serializes canonical messages into a single explicit
placeholder, leaving braces and instructions inside analyzed content inert.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from tinyseclm_core.schemas import Message


@dataclass(frozen=True)
class VersionedSecurityPromptTemplate:
    """An explicitly loaded prompt and the metadata needed to reproduce it.

    Training preparation, evaluation, and compatible inference backends use the
    same immutable object instead of relying on hidden global prompt state.
    ``path`` identifies the versioned source file, ``content`` stores its exact
    text, and ``sha256`` fingerprints that text for experiment artifacts. The
    ``render`` method replaces only the declared conversation placeholder, so
    braces or instructions inside untrusted messages are never interpreted as
    template syntax.
    """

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


def load_prompt(path: Path) -> VersionedSecurityPromptTemplate:
    """Load a prompt by path and compute its stable content hash."""
    content = path.read_text(encoding="utf-8")
    return VersionedSecurityPromptTemplate(
        path=path,
        content=content,
        sha256=hashlib.sha256(content.encode()).hexdigest(),
    )
