"""Pinned real-world validation corpora. Read texts locally without fetching their links."""

import csv
import hashlib
import html
import io
import re
import zipfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from tinyseclm_core.schemas import CanonicalSecurityExample, DatasetProvenance, Message
from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, SecurityTaskType

from .historical_mail import historical_key

ARCHIVE = {
    "152": ((2, 3), "31f5e67149de076eeb822bb9f5d75ce077a3e38c912e659da9db9d660e5a060f"),
    "351": ((5, 6), "cb463b8afa43216d6893ef890dbb0be5a0f1db593d12a7172dc490168123e501"),
    "774": ((5,), "596c236daaea6477f67b121a1537d30417832e6b4db4eda05e5a3925d6326c80"),
}
SOURCES = {
    "puget": (
        "per-article",
        "https://blogs.pugetsound.edu/infosec/the-phish-tank/",
        "2020-22",
        "University of Puget Sound",
        "NOASSERTION",
    ),
    "ncsu": (
        "d125c394af792faeb2b71b3f7100cad3b4cece02aff78cb4ec1fb9e7db90f230",
        "https://github.com/wspr-ncsu/sms-phishing",
        "a4f18cedc9909cbf8234eea3c2028080a1e95cd4",
        "WSPR NCSU",
        "MIT",
    ),
    "smishx": (
        "8d65e373b17477c34e8f1c619e6f59d249e8fca21276cabdd03a55d11a469285",
        "https://github.com/yizhu-joy/SmishX",
        "116a8c827741e0572563f678d25ed04306b1e3ff",
        "Wang et al. SmishX",
        "MIT",
    ),
    "finance": (
        "58ec802e4de8768643e3be0badbaedb3ae5017a273e8f3898e72f6a29cbc96ad",
        "https://doi.org/10.17632/znsk27yk3h.1",
        "1",
        "Al Rafi Ahmed and Gazi Faizul Islam",
        "CC-BY-4.0",
    ),
    "lovefraud": (
        "10f6e672618e3f32e455065fbfe03c4f7ec531051485cfac45c4437e5c9544e9",
        "https://doi.org/10.17632/kmhvb4x5d8.1",
        "1",
        "Pamela Faber",
        "CC-BY-4.0",
    ),
}
LABELS = {
    "puget": {"phishing": 1},
    "ncsu": {"phishing": 1},
    "smishx": {"legitimate": 0, "smishing": 1, "spam": -1},
    "finance": {"scam": 1, "ham": 0},
    "lovefraud": {"scam conversation": 1},
}
PAY = re.compile(
    r"(?i)\b(?:gift cards?|itunes|bitcoin|send.{0,25}money|"
    r"transfer.{0,25}money|steam cards?|wire transfer|western union)\b"
)


def window(text: str) -> str:
    """Remove standalone speaker identifiers and take a bounded first payment-related excerpt."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    names = Counter(line for line in lines if len(line) < 32 and re.fullmatch(r"[\w ]+", line))
    other = next((name for name, _ in names.most_common() if name != "PFB"), None)
    cleaned = "\n".join(
        "A:" if line == "PFB" else "B:" if line == other else line for line in lines
    )
    match = PAY.search(cleaned)
    if not match:
        return ""
    start = max(0, match.start() - 260)
    return cleaned[start : start + 650]


def read_transfer(root: Path, source: str) -> tuple[list[tuple[str, str, str]], Counter[str]]:
    """Validate upstream bytes, row schema and any exclusions before conversion."""
    skips: Counter[str] = Counter()
    if source == "puget":
        cases = []
        for article, (indices, digest) in ARCHIVE.items():
            page = (root / "puget" / (article + ".html")).read_text()
            block = re.search(r"<article\b.*?</article>", page, re.S)
            if not block:
                raise ValueError("missing article")
            parts = re.findall(r"<p\b[^>]*>(.*?)</p>", block[0], re.S)
            body = " ".join(
                " ".join(html.unescape(re.sub(r"<[^>]*>", " ", parts[i])).split()) for i in indices
            )
            if hashlib.sha256(body.encode()).hexdigest() != digest:
                raise ValueError("changed body")
            cases.append((article, "phishing", body))
        return cases, skips
    if source in ("finance", "lovefraud"):
        with zipfile.ZipFile(root / (source + ".zip")) as z:
            files = [z.read(k) for k in sorted(z.namelist())]
    else:
        files = [(root / (source + ".csv")).read_bytes()]
    if hashlib.sha256(b"".join(files)).hexdigest() != SOURCES[source][0]:
        raise ValueError("source drift")
    out = []
    if source == "lovefraud":
        for i, raw in enumerate(files, 1):
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp1252")
            excerpt = window(text)
            if excerpt:
                out.append((str(i), "scam conversation", excerpt))
            else:
                skips["no_payment_marker"] += 1
        return out, skips
    reader = csv.reader(io.StringIO(files[0].decode("utf-8-sig")))
    expected = {
        "finance": ["label", "message"],
        "smishx": ["SMS", "label", "if_URL", "if_phone", "if_email"],
        "ncsu": ["messageID", "objectID", "destination number", "message", "time", "error in time"],
    }
    if next(reader) != expected[source]:
        raise ValueError("header")
    for i, row in enumerate(reader, 2):
        if source == "ncsu":
            # The pinned file has one extra field between message and Unix timestamp.
            _, _, _, text, _, stamp, uncertainty = row
            if float(stamp) + float(uncertainty) >= 1672531200:
                skips["after_2022"] += 1
                continue
            label = "phishing"
        elif source == "smishx":
            text, label, _, _, _ = row
        else:
            label, text = row
        out.append((str(i), label, text))
    return out, skips


def convert_transfer(
    source: str, rows: Iterable[tuple[str, str, str]], excluded: set[str]
) -> tuple[list[CanonicalSecurityExample], Counter[str]]:
    """Map native labels and remove conflicts, duplicates and known split collisions."""
    _, url, version, author, license_id = SOURCES[source]
    skips: Counter[str] = Counter()
    groups: dict[str, list[tuple[str, str, str]]] = {}
    for index, label, text in rows:
        if label not in LABELS[source]:
            raise ValueError("unknown native label")
        if not text.strip():
            skips["empty"] += 1
        else:
            groups.setdefault(historical_key(text), []).append((index, label, text))
    records = []
    for key, group in sorted(groups.items()):
        index, label, text = group[0]
        if len({x[1] for x in group}) > 1:
            skips["conflict"] += len(group)
        elif LABELS[source][label] < 0:
            skips["generic_spam"] += len(group)
        elif key in excluded:
            skips["overlap"] += len(group)
        elif re.search(r"[\u0980-\u09ff]", text):
            skips["bengali_script"] += len(group)
        else:
            skips["duplicate"] += len(group) - 1
            records.append(
                CanonicalSecurityExample(
                    example_id=f"{source}-{key}",
                    task=SecurityTaskType.BINARY_PHISHING_DETECTION,
                    label=SecurityLabel.PHISHING if LABELS[source][label] else SecurityLabel.BENIGN,
                    native_label=label,
                    messages=[Message(role="sender", text=text)],
                    split=DatasetSplit.VALIDATION,
                    provenance=DatasetProvenance(
                        source_dataset=source,
                        source_version=version,
                        source_url=url + index if source == "puget" else url,
                        source_record_id=index,
                        license_id=license_id,
                        attribution=author,
                        transformations=[
                            "payment window, speaker aliases"
                            if source == "lovefraud"
                            else "message only",
                            "normalized deduplication",
                        ],
                    ),
                )
            )
    return records, skips
