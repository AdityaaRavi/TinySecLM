"""Map user-facing dataset names to reviewed adapter implementations.

The static mapping is the single registration point used by the dataset CLI.
It deliberately avoids dynamic imports so available conversion code is obvious
and auditable.
"""

from tinyseclm_datasets.adapters import FixtureDatasetAdapter

DATASET_ADAPTERS = {"fixture": FixtureDatasetAdapter}
