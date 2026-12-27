"""Aggregate the aligned historical decisions without exporting text."""

import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
import transformers
from bert_transfer import metrics
from historical_eval import DEST, NAMES, ROOT, quick, trial

from tinyseclm_datasets.adapters.historical_mail import SOURCES


def main() -> None:
    """Require identical cohorts and report both source-specific and composite errors."""
    counts = json.loads((DEST / "selection.json").read_text())
    report = {}
    baseline = {}
    for name in ["quick", *NAMES, "int8", "qwen"]:
        scores = json.loads((DEST / (name + "-scores.json")).read_text())
        if set(scores) != set(SOURCES):
            raise ValueError("missing source")
        summary = {}
        for key, group in scores.items():
            if len(group) != counts[key]["eligible"] or set(group) != baseline.setdefault(
                key, set(group)
            ):
                raise ValueError("inconsistent IDs")
            p = np.array([v for v in group.values() if v is not None])
            if not np.isfinite(p).all():
                raise ValueError("invalid output")
            summary[key] = dict(n=len(group), valid=len(p), flagged=int(sum(p >= 0.5)))
            if name in (*NAMES, "int8"):
                accept = np.maximum(p, 1 - p) >= 0.99
                summary[key].update(
                    confident=int(accept.sum()),
                    wrong=int((accept & ((p >= 0.5) != (key == "nazario"))).sum()),
                )
        email = [(k, v) for k in ("nazario", "apache") for v in scores[k].values() if v is not None]
        email_metrics = metrics(
            np.array([k == "nazario" for k, _ in email], dtype=int), np.array([v for _, v in email])
        )
        if name in ("quick", "qwen"):
            del email_metrics["brier"]
        print(name, summary, round(email_metrics["f1"], 4))
        report[name] = dict(sources=summary, valid_email=email_metrics)
    files = [
        trial.GGUF,
        trial.ROOT / "configs/prompts/phishing_binary_v1.txt",
        quick.out / "fast.bin",
        quick.train,
        ROOT / "small/int8.safetensors",
        trial.TEACHER / "tokenizer.json",
        *[ROOT / n / "model.safetensors" for n in NAMES],
        *Path(__file__).parent.glob("historical*.py"),
        Path(__file__).parent / "bert_behavior.py",
    ]
    report["run"] = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        runtime=platform.platform(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        sha256={str(f.relative_to(trial.ROOT)): quick.digest(f) for f in files},
    )
    (DEST / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
