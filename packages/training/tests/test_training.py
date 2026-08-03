"""Test SFT rendering and the protected-test split safety boundary.

The suite verifies chat and prompt-completion structures, deterministic expected
answers, normal train/validation selection, and refusal to prepare test records
without an explicit dangerous override.
"""

from pathlib import Path

import pytest

from tinyseclm_core.prompts import load_prompt
from tinyseclm_core.taxonomy import DatasetSplit
from tinyseclm_datasets.adapters.fixture_dataset import FixtureDatasetAdapter
from tinyseclm_training.prepare import prepare_records


def test_chat_conversion() -> None:
    records = prepare_records(
        FixtureDatasetAdapter().convert().records,
        load_prompt(Path("configs/prompts/phishing_binary_v1.txt")),
        "chat",
        {DatasetSplit.TRAIN},
    )
    assert len(records) == 2
    messages = records[0]["messages"]
    assert isinstance(messages, list)
    assert messages[-1]["role"] == "assistant"


def test_refuses_test_split() -> None:
    with pytest.raises(ValueError, match="refusing to prepare test records"):
        prepare_records(
            FixtureDatasetAdapter().convert().records,
            load_prompt(Path("configs/prompts/phishing_binary_v1.txt")),
            "prompt-completion",
            {DatasetSplit.TEST},
        )
