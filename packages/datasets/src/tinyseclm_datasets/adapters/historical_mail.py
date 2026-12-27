"""One-sided historical validation cohorts. Never treat generic spam as phishing."""

import hashlib
import mailbox
import tarfile
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path

from tinyseclm_core.schemas import CanonicalSecurityExample, DatasetProvenance, Message
from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, SecurityTaskType

SOURCES = {
    "nazario": (
        "phishing-2021",
        "636707cff42245d1482e4ae8a2c03369717a5e06bf9d1a0f4ec5dcd846661cee",
        "https://monkey.org/~jose/phishing/phishing-2021",
        "Jose Nazario",
        "2021",
        "phishing",
    ),
    "apache": (
        "hard_ham.tar.bz2",
        "ce2ce67880643dbde65ea7f85bffbfe4417349c4bd80b6b0de56262ae6b0a9c9",
        "https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2",
        "Apache SpamAssassin",
        "20030228",
        "hard_ham",
    ),
    "uci": (
        "uci-sms.zip",
        "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
        "https://archive.ics.uci.edu/dataset/228/sms",
        "Almeida and Hidalgo",
        "2012",
        "ham",
    ),
}


class HistoricalMailVisibleText(HTMLParser):
    """Extract text without fetching resources."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"style", "script", "head"}:
            self.hidden += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"style", "script", "head"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def visible(raw: bytes) -> str:
    """Read one inline MIME body. Ignore attachments, headers and hidden HTML."""
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    assert isinstance(msg, EmailMessage)
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        text = str(part.get_content())
    except LookupError:
        text = bytes(part.get_payload(decode=True) or b"").decode("utf8", "replace")
    if part.get_content_type() == "text/html":
        parser = HistoricalMailVisibleText()
        parser.feed(text)
        parser.close()
        text = " ".join(parser.parts)
    return " ".join(text.split())


def historical_rows(root: Path, source: str) -> Iterator[tuple[str, str]]:
    """Check pinned archives and never extract files to disk."""
    name, sha, _, _, _, label = SOURCES[source]
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("source drift")
    if source == "uci":
        with zipfile.ZipFile(path) as z:
            for line in z.read("SMSSpamCollection").decode().split("\n"):
                if line:
                    native, body = line.split("\t", 1)
                    yield native, body
    elif source == "apache":
        with tarfile.open(path, "r:bz2") as archive:
            for entry in archive:
                if entry.isfile() and entry.name.split("/")[-1] != "cmds":
                    f = archive.extractfile(entry)
                    assert f is not None
                    yield label, visible(f.read())
    else:
        box = mailbox.mbox(str(path), create=False)
        try:
            for k in box.iterkeys():
                yield label, visible(box.get_bytes(k))
        finally:
            box.close()


def historical_key(text: str) -> str:
    """Hash normalized content for overlap detection."""
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def cohort(
    source: str, rows: Iterable[tuple[str, str]], excluded: set[str]
) -> tuple[list[CanonicalSecurityExample], Counter[str]]:
    """Return canonical validation examples and complete exclusion counts."""
    _, _, url, author, version, expected = SOURCES[source]
    skipped: Counter[str] = Counter()
    records = []
    seen = set()
    for i, (label, text) in enumerate(rows, 1):
        key = historical_key(text)
        if source == "uci" and label == "spam":
            skipped["generic_spam"] += 1
        elif label != expected:
            raise ValueError("unknown native label")
        elif not text.strip():
            skipped["empty_body"] += 1
        elif key in excluded:
            skipped["overlap"] += 1
        elif key in seen:
            skipped["duplicate"] += 1
        else:
            seen.add(key)
            records.append(
                CanonicalSecurityExample(
                    example_id=f"{source}-{version}-{key}",
                    task=SecurityTaskType.BINARY_PHISHING_DETECTION,
                    label=SecurityLabel.PHISHING if label == "phishing" else SecurityLabel.BENIGN,
                    native_label=label,
                    messages=[Message(role="sender", text=text)],
                    split=DatasetSplit.VALIDATION,
                    provenance=DatasetProvenance(
                        source_dataset=source,
                        source_version=version,
                        source_record_id=str(i),
                        source_url=url,
                        attribution=author,
                        license_id=None if source == "apache" else "CC-BY-4.0",
                        transformations=[
                            "SMS text" if source == "uci" else "visible MIME body",
                            "normalized deduplication",
                        ],
                    ),
                )
            )
    return records, skipped
