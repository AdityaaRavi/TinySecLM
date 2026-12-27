"""Fit an offline binary word-hash classifier for constrained iOS extensions."""

import hashlib
import json
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

root = Path(__file__).resolve().parents[2]
processed = root / "artifacts/processed"
train = processed / "meajor-v2-content-hash-lora-v2/mlx-lora-data/train.jsonl"
bench = processed / "meajor-validation5000-v1"
out = root / "artifacts/ios-model"
size = 65536


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(message: str) -> list[str]:
    """Mirror the unsigned 16-bit rolling hash in Swift."""
    tokens = []
    for word in re.findall(rb"[a-z0-9]+", message.encode().lower()):
        h = 0
        for byte in word:
            h = (31 * h + byte) % size
        tokens.append(str(h))
    return tokens


def body(row: dict[str, Any]) -> str:
    text: str = row["messages"][1]["content"]
    return text.split("Conversation:\n[0] sender: ", 1)[1]


def label(value: str) -> int:
    return {"phishing": 1, "benign": 0}[value]


def main() -> None:
    """Only fit on the pinned train split, then evaluate frozen validation."""
    if digest(train) != "1bdf6ef74613241f94fb88bc3621b273cee788e0456f493f04ea8a70dfb8a314":
        raise ValueError("Unexpected training data")
    manifest = json.loads((bench / "manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        if digest(bench / name) != expected:
            raise ValueError(name)
    vectorizer = CountVectorizer(analyzer=words, binary=True, vocabulary=map(str, range(size)))
    y = []
    with train.open() as source:

        def inputs() -> Any:
            for line in source:
                row = json.loads(line)
                y.append(label(json.loads(row["messages"][2]["content"])["label"]))
                yield body(row)

        x = vectorizer.fit_transform(inputs())
    model = LogisticRegression(C=1, solver="liblinear", random_state=42, max_iter=200)
    model.fit(x, y)
    weights = np.append(model.coef_[0], model.intercept_).astype("<f4")
    labels = {
        r["example_id"]: label(r["label"])
        for r in map(json.loads, (bench / "labels.jsonl").read_text().splitlines())
    }
    examples = list(map(json.loads, (bench / "inputs.jsonl").read_text().splitlines()))
    truth = [labels[r["example_id"]] for r in examples]
    scores = vectorizer.transform(map(body, examples)) @ weights[:-1] + weights[-1]
    results = classification_report(truth, scores >= 0, output_dict=True)
    out.mkdir(exist_ok=True)
    weights.tofile(out / "fast.bin")
    report = dict(
        metrics=results,
        validation=manifest["benchmark_id"],
        train_sha256=digest(train),
        train_rows=len(y),
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        runtime=platform.platform(),
        script=digest(Path(__file__)),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        model=digest(out / "fast.bin"),
        seed=42,
    )
    print(report)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
