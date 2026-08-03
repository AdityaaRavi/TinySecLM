"""Expose the supported dataset adapters through one explicit public mapping.

Dataset-native formats remain inside adapter modules; callers use the registry
to select an adapter that emits canonical records and conversion diagnostics.
"""

from tinyseclm_datasets.registry import DATASET_ADAPTERS

__all__ = ["DATASET_ADAPTERS"]
