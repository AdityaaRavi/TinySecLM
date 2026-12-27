"""Compare frozen small INT8 and Q6 on matched historical and academic cohorts."""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from historical_eval import (
    OUT,
    RAW,
    ROOT,
    SOURCES,
    historical_key,
    historical_rows,
    load_encoder,
    predict,
    quick,
    qwen,
    read_sms,
    template,
    trial,
)

from tinyseclm_datasets.adapters.scam_transfer import convert_transfer, read_transfer

DEST = trial.ROOT / "artifacts/transfer-v2"
TRANSACTION = re.compile(
    r"(?i)\b(?:otp|one.time|verif\w*|code|debited|credited|account|payment|order|"
    r"deliver\w*|transaction|balance|bank|bkash|card|deposit|withdraw\w*)\b"
)


def main() -> None:
    """Freeze splits before inference, then store IDs and scores only."""
    DEST.mkdir(exist_ok=True)
    tok, model = load_encoder(ROOT / "small")
    excluded = set()
    templates = set()

    def add(text: str) -> None:
        excluded.add(historical_key(text))
        templates.add(template(text))

    for path in (quick.train, quick.bench / "inputs.jsonl"):
        with path.open() as f:
            for line in f:
                text = quick.body(json.loads(line))
                add(text)
                add(trial.body_only(text))
    sms, _ = read_sms(RAW / "mendeley-f45bkkt8pr-v1.zip", set())
    for row in sms + trial.challenge():
        add("\n".join(m.text for m in row.messages))
    for name in SOURCES:
        for _, text in historical_rows(RAW, name):
            add(text)
    data = np.load(OUT / "tokens.npz")
    seen = {bytes(r) for v in ("body", "full") for r in data[v]}
    texts = np.load(OUT / "sms.npz")
    for v in ("train", "validation"):
        seen.update(map(bytes, np.pad(texts[v], ((0, 0), (0, 128)))))
    groups = {}
    report = {}
    for name in ("finance", "smishx", "lovefraud", "ncsu", "puget"):
        raw, skips = read_transfer(RAW, name)
        rows, other = convert_transfer(name, raw, excluded)
        skips.update(other)
        cap = 256 if name == "lovefraud" else 128
        accepted = []
        for row in rows:
            text = row.messages[0].text
            ids = tok(text, truncation=True, max_length=cap)["input_ids"]
            token_key = np.pad(np.array(ids, dtype=np.uint16), (0, 256 - len(ids))).tobytes()
            if template(text) in templates:
                skips["template"] += 1
            elif token_key in seen:
                skips["tokens"] += 1
            else:
                accepted.append(row)
                add(text)
                seen.add(token_key)
        selected = accepted[:128] if name == "ncsu" else accepted
        groups[name] = selected
        report[name] = dict(skips=skips, eligible=len(accepted), selected=len(selected))
        print(name, report[name], Counter(r.label for r in selected), flush=True)
    (DEST / "selection.json").write_text(json.dumps(report, indent=2))
    if "qwen" not in sys.argv:
        model.to("mps")
    for name, rows in groups.items():
        if not rows or ("puget-only" in sys.argv and name != "puget"):
            continue
        texts = [r.messages[0].text for r in rows]
        output = {}
        if "qwen" in sys.argv or "puget-only" in sys.argv:
            for i in range(0, len(rows), 64):
                batch = rows[i : i + 64]
                preds = qwen(batch)
                output.update({r.example_id: p for r, p in zip(batch, preds, strict=True)})
                (DEST / (name + "-qwen.json")).write_text(json.dumps(output))
                print(name, len(output), flush=True)
        if "qwen" not in sys.argv:
            output = {}
            probs = predict(model, tok, texts, 256 if name == "lovefraud" else 128)
            for r, p, t in zip(rows, probs, texts, strict=True):
                output[r.example_id] = dict(
                    p=p,
                    y=quick.label(r.label),
                    transaction=bool(TRANSACTION.search(t)),
                    digit=bool(re.search(r"\d", t)),
                    url=bool(re.search(r"(?i)https?://|www\.", t)),
                )
            (DEST / (name + "-small.json")).write_text(json.dumps(output))
    paths = [
        Path(__file__),
        trial.GGUF,
        ROOT / "small/int8.safetensors",
        quick.train,
        trial.ROOT / "configs/prompts/phishing_binary_v1.txt",
        OUT / "tokens.npz",
        OUT / "sms.npz",
        trial.ROOT / "packages/datasets/src/tinyseclm_datasets/adapters/scam_transfer.py",
    ]
    (DEST / "manifest.json").write_text(
        json.dumps(
            dict(
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                files={str(p.relative_to(trial.ROOT)): quick.digest(p) for p in paths},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
