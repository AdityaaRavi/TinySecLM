"""Frozen behavioral probes. No fitting or content logging."""

import json
import re

import numpy as np
from historical_eval import DEST, OUT, ROOT, load_encoder, predict, quick, trial
from joint_eval import inputs, metrics

from tinyseclm_datasets.adapters.smishing_2022 import read_sms

URL = re.compile(r"(?i)(?:https?://|www\.)\S+")
FIELDS = re.compile(r"(?:^|\n\n)(From domain|To domain|Date|Subject|Body|URLs|Attachment types):\n")


def sections(t: str) -> dict[str, str]:
    """Parse the frozen MeAJOR display format."""
    parts = FIELDS.split(t)
    return {k: v for k, v in zip(parts[1::2], parts[2::2], strict=True)}


def main() -> None:
    """Report paired changes on validation and cue rates on training."""
    tok, model = load_encoder(ROOT / "small")
    model.to("mps")
    result = {}
    data = np.load(OUT / "tokens.npz")
    strict = inputs()
    all_text = [
        quick.body(json.loads(line))
        for line in (quick.bench / "inputs.jsonl").read_text().splitlines()
    ]
    seen = {bytes(r) for v in ("body", "full") for r in data[v][:-5000]}
    seen.update(map(bytes, np.pad(np.load(OUT / "sms.npz")["train"], ((0, 0), (0, 128)))))
    keep = data["keep"]
    for v in ("body", "full"):
        keep &= [bytes(r) not in seen for r in data[v][-5000:]]
    ids = np.flatnonzero(keep)
    rng = np.random.default_rng(42)
    sample = rng.choice(len(ids), 1024, replace=False)
    x = [all_text[ids[i]] for i in sample]
    y = strict["full"][1][sample]
    b = [trial.body_only(t) for t in x]
    print("matches", np.mean(data["val"][ids] == strict["full"][1]), flush=True)

    def audit(name, views, y, cap, expected):
        baseline = None
        for key, text in views.items():
            p = np.array(predict(model, tok, text, cap))
            if baseline is None:
                baseline = p
                if not np.array_equal(p >= 0.5, expected >= 0.5):
                    raise ValueError("baseline drift")
            stats = metrics(y, p)
            stats["flips"] = int(((baseline >= 0.5) != (p >= 0.5)).sum())
            stats["mad"] = float(np.mean(abs(baseline - p)))
            result[name + "_" + key] = stats
            print(
                name,
                key,
                round(stats["accuracy"], 4),
                stats["fp"],
                stats["fn"],
                stats["flips"],
                round(stats["mad"], 4),
                flush=True,
            )

    def shuffle(t):
        words = t.split()
        rng.shuffle(words)
        return " ".join(words)

    def select(t, fields):
        return "\n\n".join(f"{k}:\n{v}" for k, v in sections(t).items() if k in fields)

    saved = np.load(ROOT / "small/int8.npz")
    audit(
        "email",
        dict(
            full=x,
            headers=[select(t, {"From domain", "To domain", "Date", "Subject"}) for t in x],
            domains_date=[select(t, {"From domain", "To domain", "Date"}) for t in x],
            no_domains_date=[select(t, {"Subject", "Body", "URLs", "Attachment types"}) for t in x],
            body=b,
            shuffled_body=[shuffle(t) for t in b],
            no_url_body=[URL.sub("", t) for t in b],
            no_digits_body=[re.sub(r"\d+", "", t) for t in b],
        ),
        y,
        256,
        saved["full"][sample],
    )
    sms = np.load(OUT / "sms.npz")
    raw, _ = read_sms(trial.ROOT / "artifacts/raw/mendeley-f45bkkt8pr-v1.zip", set())
    lookup = {row.example_id: row.messages[0].text for row in raw}
    s = [lookup[k] for k in sms["validation_ids"]]
    audit(
        "sms",
        dict(
            original=s,
            no_links=[URL.sub("", t) for t in s],
            no_digits=[re.sub(r"\d+", "", t) for t in s],
            shuffled=[shuffle(t) for t in s],
        ),
        sms["validation_labels"],
        128,
        saved["sms"],
    )
    counts = {}

    def count(source, t, target):
        record = counts.setdefault(
            source + str(target), dict(n=0, link=0, digits=0, long=0, action=0, domain=0, date=0)
        )
        body = trial.body_only(t) if source == "email" else t
        record["n"] += 1
        record["link"] += int(bool(URL.search(body)))
        record["digits"] += int(bool(re.search(r"\d", body)))
        record["long"] += int(len(body) > 300)
        record["action"] += int(
            bool(re.search(r"(?i)\b(verify|password|click|account|urgent)\b", body))
        )
        record["domain"] += int("From domain:\n" in t)
        record["date"] += int("Date:\n" in t)

    with quick.train.open() as f:
        for line, target in zip(f, data["train"], strict=True):
            count("email", quick.body(json.loads(line)), target)
    for k, target in zip(sms["train_ids"], sms["train_labels"], strict=True):
        count("sms", lookup[k], target)
    print(counts)
    result["train"] = counts
    (DEST / "behavior.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
