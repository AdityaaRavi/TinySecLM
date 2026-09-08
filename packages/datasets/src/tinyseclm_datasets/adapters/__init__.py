"""Collect the small set of dataset adapters maintained in this repository.

Imports are intentionally explicit so adding a supported source requires a
reviewable registry change and never executes dynamically discovered code.
"""

from tinyseclm_datasets.adapters.fixture_dataset import FixtureDatasetAdapter
from tinyseclm_datasets.adapters.meajor_v2 import MeajorV2DatasetAdapter

__all__ = ["FixtureDatasetAdapter", "MeajorV2DatasetAdapter"]
