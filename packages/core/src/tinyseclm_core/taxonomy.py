"""Initial task and label taxonomy."""

from enum import StrEnum


class TaskType(StrEnum):
    """Supported research tasks."""

    BINARY_PHISHING_DETECTION = "binary_phishing_detection"


class SecurityLabel(StrEnum):
    """Canonical binary labels."""

    BENIGN = "benign"
    PHISHING = "phishing"


class DatasetSplit(StrEnum):
    """Canonical dataset splits."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
