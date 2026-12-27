"""Evaluate joint classifiers and quantize the winner on frozen validation sets."""

import json
import sys
from pathlib import Path
from typing import Any

import context_trial as trial
import numpy as np
import torch
import transformers
from bert_transfer import metrics
from prepare_bert_scale import OUT, encode, quick
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import BertForSequenceClassification, BertTokenizer

ROOT = trial.ROOT / "artifacts/joint-v1"
NAMES = ("mini", "small", "minilm")


class JointEncoderInt8Layer(nn.Module):
    """Store symmetric int8 rows, expanding only the current operation to FP32."""

    def __init__(self, layer: nn.Linear | nn.Embedding):
        super().__init__()
        self.embedding = isinstance(layer, nn.Embedding)
        weight = layer.weight.detach()
        scale = weight.abs().amax(dim=1, keepdim=True) / 127
        scale[scale == 0] = 1
        self.register_buffer("scale", scale)
        self.register_buffer("weight", (weight / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer(
            "bias", None if self.embedding or layer.bias is None else layer.bias.detach()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embedding:
            return self.weight[x].float() * self.scale[x]
        return F.linear(x, self.weight.float() * self.scale, self.bias)


def compress(model: nn.Module) -> None:
    """Replace every dense projection and embedding recursively."""
    for name, layer in list(model.named_children()):
        if isinstance(layer, (nn.Linear, nn.Embedding)):
            setattr(model, name, JointEncoderInt8Layer(layer))
        else:
            compress(layer)


def summarize(y: np.ndarray, p: np.ndarray, q: np.ndarray | None = None) -> dict[str, Any]:
    """Measure selective errors and optionally replay Q6 on uncertain rows."""
    result = metrics(y, p)
    correct = (p >= 0.5) == y
    if q is not None:
        if (
            q.shape != y.shape
            or not np.isin(q, [0, 1]).all()
            or not np.array_equal(y, np.tile([0, 1], len(y) // 2))
        ):
            raise ValueError("invalid paired replay")
        result["pairs"] = int(correct.reshape(-1, 2).all(1).sum())
        result["ranked"] = int((p[1::2] > p[::2]).sum())
    for t in (0.9, 0.95, 0.99):
        keep = np.maximum(p, 1 - p) >= t
        stats = dict(
            accepted=int(keep.sum()),
            errors=int((keep & ~correct).sum()),
            misses=int((keep & ~correct & (y == 1)).sum()),
        )
        if q is not None:
            cascade = np.where(keep, p >= 0.5, q)
            stats.update(
                cascade_errors=int((cascade != y).sum()), cascade_fn=int((cascade < y).sum())
            )
        result[str(t)] = stats
    return result


def inputs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Apply the same strict validation mask to both email views."""
    tok = BertTokenizer.from_pretrained(trial.BERT)
    challenge = trial.challenge()
    manifest = json.loads((trial.OUT / "manifest.json").read_text())
    if quick.digest(trial.DATA) != manifest["data"] or manifest["ids"] != [
        e.example_id for e in challenge
    ]:
        raise ValueError("challenge")
    cx = encode(tok, ["\n".join(m.text for m in e.messages) for e in challenge])[:, :128]
    cy = np.array([quick.label(e.label) for e in challenge])
    data = np.load(OUT / "tokens.npz")
    keep = data["keep"]
    y = data["val"]
    sx = np.load(OUT / "sms.npz")
    seen = {r.tobytes() for v in ("body", "full") for r in data[v][: -len(y)]}
    seen.update(map(bytes, np.pad(sx["train"], ((0, 0), (0, 128)))))
    for v in ("body", "full"):
        keep &= [r.tobytes() not in seen for r in data[v][-len(y) :]]
    for rows in (sx["validation"], cx):
        if seen.intersection(map(bytes, np.pad(rows, ((0, 0), (0, 128))))):
            raise ValueError("train overlap")
    sets = {v: (data[v][-len(y) :][keep], y[keep]) for v in ("full", "body")}
    sets.update(sms=(sx["validation"], sx["validation_labels"]), challenge=(cx, cy))
    return sets


@torch.inference_mode()
def evaluate(name: str, quant: bool = False) -> None:
    """Persist probabilities and metrics for the final checkpoint."""
    folder = ROOT / name
    meta = json.loads((folder / "run.json").read_text())
    path = folder / "model.safetensors"
    if [
        quick.digest(p) for p in (OUT / "tokens.npz", OUT / "sms.npz", folder / "config.json", path)
    ] != [*meta["checks"][:3], meta["model"]]:
        raise ValueError("artifact drift")
    model = BertForSequenceClassification.from_pretrained(folder).eval()
    stem = "int8" if quant else "fp32"
    if quant:
        compress(model)
        path = folder / "int8.safetensors"
        save_file(model.state_dict(), path)
        model.load_state_dict(load_file(path), strict=True)
    model.to("mps")
    q = np.array([r["pred"] for r in json.loads((trial.OUT / "q6.json").read_text())])
    report = dict(
        bytes=path.stat().st_size,
        digest=quick.digest(path),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        script=quick.digest(Path(__file__)),
    )
    preds = {}
    for view, (x, y) in inputs().items():
        p = np.empty(len(y))
        for start in range(0, len(y), 64):
            ids = torch.tensor(x[start : start + 64].astype("int32"), device="mps")
            p[start : start + len(ids)] = (
                model(ids, attention_mask=ids.ne(0)).logits.softmax(-1)[:, 1].cpu().numpy()
            )
        preds[view] = p
        report[view] = summarize(y, p, q if view == "challenge" else None)
        if view == "challenge":
            report[view]["multi_turn_pairs"] = int(
                ((p[-12:] >= 0.5) == y[-12:]).reshape(-1, 2).all(1).sum()
            )
        if quant:
            prior = np.load(folder / "fp32.npz")[view]
            report[view]["flips"] = int(((prior >= 0.5) != (p >= 0.5)).sum())
        print(name, stem, view, report[view]["f1"], flush=True)
    report["score"] = (
        (report["full"]["f1"] + report["body"]["f1"]) / 2
        + report["sms"]["f1"]
        + report["challenge"]["f1"]
    ) / 3
    np.savez(folder / (stem + ".npz"), **preds)
    (folder / (stem + ".json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for candidate in sys.argv[1:]:
        if candidate == "quantize":
            scores = {n: json.loads((ROOT / n / "fp32.json").read_text())["score"] for n in NAMES}
            print(scores, flush=True)
            evaluate(max(NAMES, key=lambda n: scores[n]), True)
        elif candidate in NAMES:
            evaluate(candidate)
        else:
            raise ValueError(candidate)
