"""Centralize versions for persisted records and the local HTTP contract.

Consumers record these constants in artifacts or health responses so a saved
dataset and a client-visible API can evolve independently and incompatibilities
can be identified explicitly.
"""

API_SCHEMA_VERSION = "v1"
CANONICAL_SCHEMA_VERSION = "1.0"
