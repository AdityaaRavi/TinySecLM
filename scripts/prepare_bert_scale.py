"""Prepare only pinned MeAJOR train and validation views locally."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import context_trial as trial
import numpy as np

ROOT = trial.ROOT
OUT = ROOT / "artifacts/bert-scale-v1"
quick = trial.quick


def key(t: str) -> str:
    return hashlib.sha256(trial.norm(t).encode()).hexdigest()


def encode(tok: Any, texts: list[str]) -> np.ndarray:
    parts = []
    for i in range(0, len(texts), 512):
        batch = tok(
            texts[i : i + 512],
            max_length=256,
            padding="max_length",
            truncation=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        parts.append(np.asarray(batch["input_ids"], dtype=np.uint16))
    return np.concatenate(parts)


def main() -> None:
    """Exclude body overlaps from derived validation and preserve all train rows."""
    from transformers import BertTokenizer

    meta = json.loads((trial.OUT / "manifest.json").read_text())
    paths = [
        quick.train,
        trial.BERT / "vocab.txt",
        trial.BERT / "config.json",
        trial.BERT / "pytorch_model.bin",
    ]
    for p in paths:
        if quick.digest(p) != meta["files"][str(p.relative_to(ROOT))]:
            raise ValueError(p.name)
    manifest = json.loads((quick.bench / "manifest.json").read_text())
    for name, sha in manifest["files_sha256"].items():
        if quick.digest(quick.bench / name) != sha:
            raise ValueError(name)
    challenge = {key("\n".join(m.text for m in e.messages)) for e in trial.challenge()}
    inputs = list(map(json.loads, (quick.bench / "inputs.jsonl").read_text().splitlines()))
    labels = {
        r["example_id"]: quick.label(r["label"])
        for r in map(json.loads, (quick.bench / "labels.jsonl").read_text().splitlines())
    }
    val = [quick.body(r) for r in inputs]
    y = [labels[r["example_id"]] for r in inputs]
    train = []
    targets = []
    with quick.train.open() as f:
        for line in f:
            r = json.loads(line)
            train.append(quick.body(r))
            targets.append(quick.label(json.loads(r["messages"][-1]["content"])["label"]))
    if len(train) != 87012 or len(val) != 5000:
        raise ValueError("split counts")
    full = set(map(key, train))
    bodies = list(map(trial.body_only, train))
    body_set = set(map(key, bodies))
    if full.intersection(map(key, val)) or challenge.intersection(full | body_set):
        raise ValueError("leak")
    vb = list(map(trial.body_only, val))
    keep = [
        bool(t) and key(t) not in body_set and key(t) not in full and key(v) not in body_set
        for t, v in zip(vb, val, strict=True)
    ]
    info = dict(
        train=len(train),
        phishing=sum(targets),
        unique=len(full),
        unique_body=len(body_set),
        empty_body=bodies.count(""),
        validation=len(val),
        clean=sum(keep),
        benchmark=manifest["benchmark_id"],
        source={str(p.relative_to(ROOT)): quick.digest(p) for p in paths},
        validation_hashes=manifest["files_sha256"],
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    print(info, flush=True)
    OUT.mkdir(exist_ok=False)
    tok = BertTokenizer.from_pretrained(trial.BERT)
    payload = {"train": np.array(targets), "val": np.array(y), "keep": np.array(keep)}
    for name, rows in [
        ("body", [b or t for b, t in zip(bodies, train, strict=True)] + vb),
        ("full", train + val),
    ]:
        payload[name] = encode(tok, rows)
        print(name, "at cap", int(sum(payload[name][:, -1] != 0)), flush=True)
    np.savez_compressed(OUT / "tokens.npz", **payload)
    info["tokens"] = quick.digest(OUT / "tokens.npz")
    info["prepare"] = quick.digest(Path(__file__))
    (OUT / "data.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
