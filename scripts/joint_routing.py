"""Replay the fixed Q6 predictions at different deep review budgets."""

import json
from pathlib import Path

import numpy as np
from joint_eval import ROOT, metrics, trial


def replay(folder: Path) -> None:
    """Use label-blind uncertainty order, breaking ties in original row order."""
    data = trial.challenge()
    if [e.example_id for e in data] != json.loads((trial.OUT / "manifest.json").read_text())["ids"]:
        raise ValueError("changed order")
    y = np.array([trial.quick.label(e.label) for e in data])
    q = np.array([r["pred"] for r in json.loads((trial.OUT / "q6.json").read_text())])
    p = np.load(folder / "int8.npz")["challenge"]
    if q.shape != y.shape or p.shape != y.shape or not np.isin(q, [0, 1]).all():
        raise ValueError("invalid replay")
    order = np.argsort(abs(p - 0.5), kind="stable")
    results = []
    for n in range(len(p) + 1):
        pred = (p >= 0.5).astype(int)
        pred[order[:n]] = q[order[:n]]
        # Only hard decisions are replayed. A Brier score would require probabilities.
        scores = metrics(y, pred)
        del scores["brier"]
        scores.update(deferred=n, pairs=int((pred == y).reshape(-1, 2).all(1).sum()))
        if n in (0, 7, 18, 36, 54, 72):
            print(n, scores["tp"], scores["fp"], scores["pairs"])
        results.append(scores)
    (folder / "routing.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    for file in ROOT.glob("*/int8.npz"):
        replay(file.parent)
