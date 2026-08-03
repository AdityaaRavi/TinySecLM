"""Route package for TinySecLM's stable local HTTP contract.

Endpoint implementations are separated into health and versioned analysis
modules so the application factory can compose them without placing model or
configuration logic in this package initializer.
"""
