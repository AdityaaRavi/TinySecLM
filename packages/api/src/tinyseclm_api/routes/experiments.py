"""Expose completed local evaluation summaries without exposing message content."""

from typing import Annotated

from fastapi import APIRouter, Depends

from tinyseclm_api.dependencies import get_settings
from tinyseclm_api.settings import TinySecApiSettings
from tinyseclm_core.schemas import EvaluationExperimentSummary
from tinyseclm_eval.experiments import list_completed_evaluation_experiments

router = APIRouter(prefix="/v1")


@router.get("/experiments", response_model=list[EvaluationExperimentSummary])
async def list_experiments(
    settings: Annotated[TinySecApiSettings, Depends(get_settings)],
) -> list[EvaluationExperimentSummary]:
    """List completed experiment metrics from the configured local results directory."""
    return list_completed_evaluation_experiments(settings.experiments_dir)
