"""Frozen cross-source audit. Persist IDs and scores only."""

import json
import re
import subprocess
import sys
from collections import Counter
from typing import Any

import numpy as np
import torch
from joint_eval import NAMES, OUT, ROOT, BertForSequenceClassification, BertTokenizer, quick, trial
from joint_startup import load_encoder
from tokenizers import Tokenizer

from tinyseclm_core.errors import ModelOutputError
from tinyseclm_core.parsing import parse_assessment
from tinyseclm_core.schemas import CanonicalSecurityExample
from tinyseclm_datasets.adapters.historical_mail import (
    SOURCES,
    cohort,
    historical_key,
    historical_rows,
)
from tinyseclm_datasets.adapters.smishing_2022 import read_sms

DEST = trial.ROOT / "artifacts/historical-v1"
RAW = trial.ROOT / "artifacts/raw"


def template(text: str) -> str:
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text.lower())
    return historical_key(re.sub(r"[\W_]+", " ", re.sub(r"\d+", " number ", text)))


def prepare() -> dict[str, list[CanonicalSecurityExample]]:
    """Exclude repeats of both sources, token collisions and template matches."""
    excluded = set()
    templates = set()

    def add(t: str) -> None:
        excluded.add(historical_key(t))
        templates.add(template(t))

    for path in (quick.train, quick.bench / "inputs.jsonl"):
        with path.open() as f:
            for line in f:
                text = quick.body(json.loads(line))
                add(text)
                add(trial.body_only(text))
    sms, _ = read_sms(RAW / "mendeley-f45bkkt8pr-v1.zip", set())
    for row in sms + trial.challenge():
        add("\n".join(m.text for m in row.messages))
    data = np.load(OUT / "tokens.npz")
    seen = {bytes(r) for v in ("body", "full") for r in data[v]}
    texts = np.load(OUT / "sms.npz")
    for v in ("train", "validation"):
        seen.update(map(bytes, np.pad(texts[v], ((0, 0), (0, 128)))))
    tok = BertTokenizer.from_pretrained(trial.BERT)
    groups = {}
    report = {}
    for name in SOURCES:
        rows, skips = cohort(name, historical_rows(RAW, name), excluded)
        accepted = []
        for row in sorted(rows, key=lambda r: r.example_id):
            text = row.messages[0].text
            ids = tok(text, truncation=True, max_length=128 if name == "uci" else 256)["input_ids"]
            token_key = np.pad(np.array(ids, dtype=np.uint16), (0, 256 - len(ids))).tobytes()
            if template(text) in templates:
                skips["template"] += 1
            elif token_key in seen:
                skips["tokens"] += 1
            elif not quick.words(text):
                skips["no_word_features"] += 1
            else:
                accepted.append(row)
                add(text)
                seen.add(token_key)
        groups[name] = accepted
        report[name] = dict(eligible=len(accepted), skips=skips)
        print(name, report[name], flush=True)
    DEST.mkdir(exist_ok=True)
    (DEST / "selection.json").write_text(json.dumps(report, indent=2))
    return groups


def qwen(rows: list[CanonicalSecurityExample]) -> list[int | None]:
    """Evaluate existing local Q6 with bounded inputs."""
    predictions = []
    tokenizer = Tokenizer.from_file(str(trial.TEACHER / "tokenizer.json"))
    clipped = 0
    with subprocess.Popen(
        [trial.OUT / "qwen", trial.GGUF], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        assert proc.stdin and proc.stdout
        for row in rows:
            prompt = trial.render(trial.PROMPT.render(row.messages))
            text = row.messages[0].text
            if len(tokenizer.encode(prompt, add_special_tokens=False).ids) > 1000:
                clipped += 1
                while len(tokenizer.encode(prompt, add_special_tokens=False).ids) > 1000:
                    text = text[: int(len(text) * 0.9)]
                    prompt = trial.render(
                        trial.PROMPT.render([row.messages[0].model_copy(update={"text": text})])
                    )
            proc.stdin.write(json.dumps(prompt) + "\n")
            proc.stdin.flush()
            raw = json.loads(proc.stdout.readline())["raw"]
            try:
                predictions.append(quick.label(parse_assessment(raw).assessment.label))
            except ModelOutputError:
                predictions.append(None)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("runner failed")
    print("clipped", clipped, flush=True)
    return predictions


@torch.inference_mode()
def predict(model: Any, tok: Any, texts: list[str], width: int) -> list[float]:
    """Return phishing probabilities under the fixed token cap."""
    probs = []
    for i in range(0, len(texts), 64):
        batch = tok(
            texts[i : i + 64],
            padding="max_length",
            truncation=True,
            max_length=width,
            return_tensors="pt",
        ).to("mps")
        probs.extend(model(**batch).logits.softmax(-1)[:, 1].cpu().tolist())
    if not np.isfinite(probs).all():
        raise ValueError("nonfinite")
    return probs


def main() -> None:
    """Score all eligible rows with encoders and the same bounded subset with Qwen."""
    groups = prepare()
    weights = np.fromfile(quick.out / "fast.bin", dtype="<f4")
    for model_name in ["qwen"] if "qwen" in sys.argv else ["quick", *NAMES, "int8"]:
        if model_name == "int8":
            tok, model = load_encoder(ROOT / "small")
            model.to("mps")
        elif model_name in NAMES:
            tok = BertTokenizer.from_pretrained(trial.BERT)
            model = (
                BertForSequenceClassification.from_pretrained(ROOT / model_name).to("mps").eval()
            )
        result = {}
        for name, rows in groups.items():
            texts = [r.messages[0].text for r in rows]
            if model_name == "quick":
                values = [
                    int(
                        float(weights[-1])
                        + sum(float(weights[i]) for i in set(map(int, quick.words(t))))
                        >= 0
                    )
                    for t in texts
                ]
            elif model_name == "qwen":
                values = qwen(rows)
            else:
                values = predict(model, tok, texts, 128 if name == "uci" else 256)
            result[name] = {r.example_id: v for r, v in zip(rows, values, strict=True)}
            for subset in (rows,):
                print(
                    model_name,
                    name,
                    Counter(
                        None if (v := result[name][r.example_id]) is None else int(v >= 0.5)
                        for r in subset
                    ),
                    flush=True,
                )
            (DEST / (model_name + "-scores.json")).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
