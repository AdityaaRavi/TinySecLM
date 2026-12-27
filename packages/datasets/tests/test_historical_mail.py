"""Offline fixtures for historical validation sources."""

import pytest

from tinyseclm_datasets.adapters.historical_mail import cohort, historical_key, visible


@pytest.mark.parametrize(
    ("source", "native", "expected"),
    [
        ("nazario", "phishing", "phishing"),
        ("apache", "hard_ham", "benign"),
        ("uci", "ham", "benign"),
    ],
)
def test_historical_mapping(source: str, native: str, expected: str) -> None:
    rows = [(native, "Meeting"), (native, "meeting "), (native, "Held"), (native, " ")]
    data, counts = cohort(source, rows, {historical_key("held")})
    assert counts == {"duplicate": 1, "overlap": 1, "empty_body": 1}
    assert len(data) == 1 and data[0].split == "validation"
    assert data[0].label == expected and data[0].native_label == native
    assert data[0].provenance.source_dataset == source
    assert (
        cohort(source, rows[::-1], {historical_key("Held")})[0][0].example_id == data[0].example_id
    )
    with pytest.raises(ValueError):
        cohort(source, [("unknown", "body")], set())


def test_historical_visible() -> None:
    raw = (
        b"Subject: hidden\nContent-Type: text/html\n\n"
        b"<head>secret</head><p>Visible</p><script>ignored</script>"
    )
    assert visible(raw) == "Visible"
    assert cohort("uci", [("spam", "Ad")], set())[1]["generic_spam"] == 1
