"""Build the Inspect AI task for canonical binary phishing detection.

The task loads canonical JSONL, selects a requested split, renders the versioned
prompt into Inspect samples, configures generation, attaches reproducibility
metadata, and applies the canonical assessment scorer. It contains no
source-dataset or model-runtime-specific transformations.
"""

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate

from tinyseclm_datasets.io import read_jsonl
from tinyseclm_eval.metadata import collect_run_metadata
from tinyseclm_eval.prompt import load_prompt
from tinyseclm_eval.scorers import phishing_assessment_scorer

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _resolve_path(value: str) -> Path:
    """Resolve CLI paths even when Inspect changes to the task directory."""
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    return _REPO_ROOT / path


@task
def phishing_binary(
    dataset_path: str = "data/fixtures/sample_benchmark.jsonl",
    split: str = "test",
    prompt_path: str = "configs/prompts/phishing_binary_v1.txt",
    temperature: float = 0.0,
    max_output_tokens: int = 128,
) -> Task:
    """Build an Inspect task from canonical JSONL and a versioned prompt."""
    prompt = load_prompt(_resolve_path(prompt_path))
    records = [
        record for record in read_jsonl(_resolve_path(dataset_path)) if record.split.value == split
    ]
    if not records:
        raise ValueError(f"no records for split {split!r} in {dataset_path}")
    samples = [
        Sample(
            id=record.example_id,
            input=prompt.render(record.messages),
            target=record.label.value,
            metadata={
                "example_id": record.example_id,
                "dataset": record.provenance.source_dataset,
                "dataset_version": record.provenance.source_version,
                "split": record.split.value,
                "prompt_path": str(prompt.path),
                "prompt_sha256": prompt.sha256,
            },
        )
        for record in records
    ]
    return Task(
        dataset=MemoryDataset(samples=samples, name="tinyseclm-canonical"),
        solver=generate(),
        scorer=phishing_assessment_scorer(),
        config=GenerateConfig(temperature=temperature, max_tokens=max_output_tokens),
        metadata={
            **collect_run_metadata(_REPO_ROOT),
            "dataset_path": dataset_path,
            "dataset_split": split,
            "prompt_path": str(prompt.path),
            "prompt_sha256": prompt.sha256,
            "decoding": {
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            },
        },
    )
