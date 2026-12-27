"""Mishra and Soni 2022 v1. Keep spam distinct from phishing and group SMS templates."""

import csv
import hashlib
import io
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from tinyseclm_core.schemas import CanonicalSecurityExample, DatasetProvenance, Message
from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, SecurityTaskType

SHA = "9bbf3188fdad81495d8e82825648b9b63b53fc86841a3d26c02629990b233cc3"


def sms_key(text: str) -> str:
    """Match the experiment's email normalization."""
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def template_split(text: str) -> DatasetSplit:
    """Keep case, punctuation, number and web-address variants together."""
    template = re.sub(r"https?://\S+|www\.\S+", " url ", text.lower())
    template = re.sub(r"\d+", " number ", template)
    bucket = int(sms_key(re.sub(r"[\W_]+", " ", template)), 16) % 10
    return DatasetSplit.VALIDATION if bucket < 2 else DatasetSplit.TRAIN


def convert_sms(
    rows: Iterable[tuple[str, str]], excluded: set[str]
) -> tuple[list[CanonicalSecurityExample], Counter[str]]:
    """Reject unknown labels and quarantine conflicts and cross-source overlaps."""
    groups: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    skipped: Counter[str] = Counter()
    for i, (label, text) in enumerate(rows, start=2):
        if label.lower() not in ("spam", "ham", "smishing") or not text.strip():
            raise ValueError(f"invalid row {i}")
        groups[sms_key(text)].append((i, label, text))
    records = []
    for key, group in groups.items():
        i, label, text = group[0]
        if len({r[1].lower() for r in group}) > 1:
            skipped["conflict"] += len(group)
        elif label.lower() == "spam":
            skipped["generic_spam"] += len(group)
        elif key in excluded:
            skipped["overlap"] += len(group)
        else:
            skipped["duplicate"] += len(group) - 1
            records.append(
                CanonicalSecurityExample(
                    example_id="mishra-v1-" + key,
                    task=SecurityTaskType.BINARY_PHISHING_DETECTION,
                    label=SecurityLabel.PHISHING
                    if label.lower() == "smishing"
                    else SecurityLabel.BENIGN,
                    native_label=label,
                    messages=[Message(role="sender", text=text)],
                    split=template_split(text),
                    provenance=DatasetProvenance(
                        source_dataset="SMS Phishing Dataset",
                        source_version="1",
                        source_record_id=str(i),
                        source_url="https://doi.org/10.17632/f45bkkt8pr.1",
                        license_id="CC-BY-4.0",
                        attribution="Sandhya Mishra and Devpriya Soni (2022)",
                        transformations=[
                            "TEXT only",
                            "normalized deduplication",
                            "template hash split",
                        ],
                    ),
                )
            )
    return records, skipped


def read_sms(path: Path, excluded: set[str]) -> tuple[list[CanonicalSecurityExample], Counter[str]]:
    """Read only the verified CSV inside the public Download All archive."""
    with zipfile.ZipFile(path) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith("/Dataset_5971.zip")]
        data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("SMS checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as dataset:
        reader = csv.reader(io.StringIO(dataset.read("Dataset_5971.csv").decode("utf-8-sig")))
        if next(reader) != ["LABEL", "TEXT", "URL", "EMAIL", "PHONE"]:
            raise ValueError("SMS schema")
        return convert_sms(((label, text) for label, text, _, _, _ in reader), excluded)
