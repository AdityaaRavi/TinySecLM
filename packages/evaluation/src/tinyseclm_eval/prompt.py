"""Provide evaluation-facing imports for canonical prompt loading and hashing.

The aliases make the evaluation package's dependency explicit while leaving
prompt rendering, path tracking, and content hashing centralized in core.
"""

from tinyseclm_core.prompts import VersionedSecurityPromptTemplate, load_prompt

__all__ = ["VersionedSecurityPromptTemplate", "load_prompt"]
