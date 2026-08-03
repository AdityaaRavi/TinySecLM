"""Define controlled identifiers shared by data, training, and evaluation.

These string enums give canonical meaning to task types, security labels,
dataset splits, and tactic annotations. Source-native labels are translated at
adapter boundaries and must never leak into downstream package logic.
"""

from enum import StrEnum


class SecurityTaskType(StrEnum):
    """Canonical identifiers for prediction tasks supported by TinySecLM.

    Dataset examples store one of these values so adapters, training converters,
    and evaluators agree on the meaning of a label without carrying a source
    dataset's terminology downstream. The enum currently contains only binary
    phishing detection and is the controlled extension point for future tasks.
    """

    BINARY_PHISHING_DETECTION = "binary_phishing_detection"


class SecurityLabel(StrEnum):
    """Dataset- and runtime-independent verdicts for the initial task.

    Adapters explicitly map native labels into this enum, while assessments and
    metrics use it as the stable output vocabulary. ``BENIGN`` means the example
    is not labeled as phishing; it is not a guarantee that every link or action
    in the message is safe. Additional task-specific labels should be introduced
    deliberately rather than inferred from arbitrary source strings.
    """

    BENIGN = "benign"
    PHISHING = "phishing"


class DatasetSplit(StrEnum):
    """Canonical dataset partitions and their permitted research purpose.

    Every example stores one split so data-selection rules can be enforced after
    conversion. ``TRAIN`` may update model weights, ``VALIDATION`` may guide model
    or prompt selection, and ``TEST`` is protected for final measurement. The
    training-data converter checks this enum and refuses to emit test examples
    unless a deliberately dangerous override is supplied.
    """

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
