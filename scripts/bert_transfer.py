"""Evaluate email-trained encoders and adapt the selected one to real SMS locally."""

import json
import sys
import time
from typing import Any

import context_trial as trial
import numpy as np
import torch
from prepare_bert_scale import OUT, encode, key, quick
from transformers import BertForSequenceClassification, BertTokenizer

from tinyseclm_datasets.adapters.smishing_2022 import SHA, read_sms


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Score fixed 0.5 predictions with all rows accounted for."""
    if len(y) != len(p) or not np.isfinite(p).all():
        raise ValueError("invalid scores")
    pos = p >= 0.5
    tp = int(y[pos].sum())
    fp = int(pos.sum() - tp)
    fn = int(y.sum() - tp)
    return dict(
        count=len(y),
        tp=tp,
        fp=fp,
        fn=fn,
        accuracy=1 - (fp + fn) / len(y),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / int(y.sum()),
        f1=2 * tp / (2 * tp + fp + fn),
        fpr=fp / int((y == 0).sum()),
        fnr=fn / int(y.sum()),
        valid=1.0,
        brier=float(np.mean((y - p) ** 2)),
    )


def dataset() -> None:
    """Exclude all normalized train and validation matches before assigning SMS examples."""
    held = set()
    for path in (quick.train, quick.bench / "inputs.jsonl"):
        with path.open() as source:
            for line in source:
                text = quick.body(json.loads(line))
                held.update([key(text), key(trial.body_only(text))])
    held.update(key("\n".join(m.text for m in e.messages)) for e in trial.challenge())
    records, skips = read_sms(trial.ROOT / "artifacts/raw/mendeley-f45bkkt8pr-v1.zip", held)
    info: dict[str, Any] = dict(source=SHA, excluded=skips)
    tok = BertTokenizer.from_pretrained(trial.BERT)
    payload = {}
    for split in ("train", "validation"):
        rows = [r for r in records if r.split == split]
        payload[split] = encode(tok, [r.messages[0].text for r in rows])[:, :128].copy()
        # Preserve the final separator when clipping long SMS.
        payload[split][:, -1] = np.where(payload[split][:, -1] != 0, tok.sep_token_id, 0)
        y = np.array([quick.label(r.label) for r in rows])
        payload[split + "_labels"] = y
        info[split] = dict(count=len(y), phishing=int(y.sum()))
        payload[split + "_ids"] = np.array([r.example_id for r in rows])
    print(info)
    np.savez_compressed(OUT / "sms.npz", **payload)
    info["digest"] = quick.digest(OUT / "sms.npz")
    (OUT / "sms.json").write_text(json.dumps(info, indent=2))


def evaluate() -> None:
    """Compare selected checkpoints on both inputs, SMS and context pairs."""
    device = "mps"
    torch.manual_seed(42)
    tok = BertTokenizer.from_pretrained(trial.BERT)
    challenge = trial.challenge()
    if quick.digest(trial.DATA) != json.loads((trial.OUT / "manifest.json").read_text())["data"]:
        raise ValueError("challenge")
    cx = encode(tok, ["\n".join(m.text for m in e.messages) for e in challenge])[:, :128]
    cy = np.array([quick.label(e.label) for e in challenge])
    data = np.load(OUT / "tokens.npz")
    keep = data["keep"]
    y = data["val"]
    sx = np.load(OUT / "sms.npz")
    for stem in ("data", "sms"):
        manifest = json.loads((OUT / (stem + ".json")).read_text())
        filename = "tokens.npz" if stem == "data" else "sms.npz"
        if quick.digest(OUT / filename) != manifest.get("tokens", manifest.get("digest")):
            raise ValueError("changed inputs")
    if set(map(bytes, sx["train"])) & set(map(bytes, sx["validation"])):
        raise ValueError("SMS token overlap")
    seen = {r.tobytes() for v in ("body", "full") for r in data[v][: -len(y)]}
    for v in ("body", "full"):
        keep &= [r.tobytes() not in seen for r in data[v][-len(y) :]]
    matrix = {v: data[v][-len(y) :] for v in ["full", "body"]}
    matrix.update(sms=sx["validation"], challenge=cx)
    scores = {}
    views = ["mixed", "full", "body"]
    for v in views:
        meta = json.loads((OUT / v / "run.json").read_text())
        if quick.digest(OUT / v / "model.safetensors") != meta["model"]:
            raise ValueError("checkpoint mismatch")
        scores[v] = max(np.mean(list(epoch.values())) for epoch in meta["history"])
    winner = max(scores, key=scores.get)
    print("selected", winner, scores, flush=True)
    for name in [*views, "sms"]:
        folder = OUT / (winner if name == "sms" else name)
        model = BertForSequenceClassification.from_pretrained(folder).to(device)
        if name == "sms":
            folder = OUT / name
            folder.mkdir()
            adapt(model, sx, device)
            model.save_pretrained(folder)
            tok.save_pretrained(folder)
            (folder / "run.json").write_text(
                json.dumps(
                    dict(
                        base=winner,
                        seed=42,
                        epochs=2,
                        lr=2e-5,
                        batch=32,
                        torch=str(torch.__version__),
                        device=device,
                        model=quick.digest(folder / "model.safetensors"),
                        script=quick.digest(trial.ROOT / "scripts/bert_transfer.py"),
                    ),
                    indent=2,
                )
            )
        result = {}
        predictions = {}
        model.eval()
        with torch.no_grad():
            for view, x in matrix.items():
                labels = (
                    cy if view == "challenge" else sx["validation_labels"] if view == "sms" else y
                )
                start = time.perf_counter()
                chunks = []
                for i in range(0, len(x), 64):
                    batch = torch.tensor(x[i : i + 64].astype("int64"), device=device)
                    chunks.append(
                        model(input_ids=batch, attention_mask=batch.ne(0).long())
                        .logits.softmax(-1)[:, 1]
                        .cpu()
                        .numpy()
                    )
                p = np.concatenate(chunks)
                predictions[view] = p
                result[view] = metrics(labels, p)
                result[view]["elapsed"] = time.perf_counter() - start
                if view in ("full", "body"):
                    result[view + "_clean"] = metrics(y[keep], p[keep])
                if view == "challenge":
                    result[view]["pairs"] = int(((p >= 0.5) == cy).reshape(-1, 2).all(axis=1).sum())
                print(name, view, result[view], flush=True)
        np.savez_compressed(folder / "predictions.npz", **predictions)
        (folder / "metrics.json").write_text(json.dumps(result, indent=2))


def adapt(model: Any, sx: Any, device: str) -> None:
    """Two fixed epochs of real SMS supervision. No validation-based threshold tuning."""
    x = sx["train"]
    y = sx["train_labels"]
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    weights = torch.tensor([1.0, float(np.sqrt((y == 0).sum() / y.sum()))], device=device)
    for epoch in range(2):
        order = rng.permutation(len(x))
        for i in range(0, len(x), 32):
            ix = order[i : i + 32]
            batch = torch.tensor(x[ix].astype("int64"), device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(input_ids=batch, attention_mask=batch.ne(0).long()).logits
            loss = torch.nn.functional.cross_entropy(
                logits, torch.tensor(y[ix], device=device), weight=weights
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print("sms epoch", epoch + 1, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        dataset()
    elif sys.argv[1] == "evaluate":
        evaluate()
    else:
        raise ValueError("use prepare or evaluate")
