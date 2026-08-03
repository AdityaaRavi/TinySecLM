"""Provide evaluation-facing imports for the canonical assessment parser.

This compatibility boundary keeps evaluation call sites readable while ensuring
Inspect scorers and inference backends use exactly the same parsing rules. No
evaluation-specific recovery or label mapping belongs in this module.
"""

from tinyseclm_core.parsing import ParsedSecurityAssessment, parse_assessment

__all__ = ["ParsedSecurityAssessment", "parse_assessment"]
