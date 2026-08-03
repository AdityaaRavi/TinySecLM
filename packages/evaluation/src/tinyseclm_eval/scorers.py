"""Score canonical binary assessments within Inspect AI sample execution.

The scorer parses generated JSON with the shared core parser, records validity,
risk score, raw output, and warnings on each sample, and reports label
correctness. Dataset-level classification metrics are computed later from the
exported per-sample records.
"""

from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import TaskState

from tinyseclm_core.errors import ModelOutputError
from tinyseclm_core.parsing import parse_assessment


@scorer(metrics=[accuracy()])
def phishing_assessment_scorer() -> Scorer:
    """Score label correctness and retain parsing details per sample."""

    async def score(state: TaskState, target: Target) -> Score:
        raw_output = state.output.completion
        try:
            parsed = parse_assessment(raw_output)
        except ModelOutputError as exc:
            return Score(
                value=INCORRECT,
                answer=None,
                explanation=str(exc),
                metadata={"parse_valid": False, "raw_output": raw_output},
            )
        answer = parsed.assessment.label.value
        return Score(
            value=CORRECT if answer == target.text else INCORRECT,
            answer=answer,
            metadata={
                "parse_valid": True,
                "risk_score": parsed.assessment.risk_score,
                "raw_output": raw_output,
                "parsing_warnings": list(parsed.warnings),
            },
        )

    return score
