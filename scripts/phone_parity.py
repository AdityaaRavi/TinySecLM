"""Compare Core ML and research INT8 decisions on fixed public challenge IDs."""

import json

import coremltools as ct
import numpy as np
from joint_eval import ROOT, BertTokenizer, trial


def main() -> None:
    """Run batch-one verification in the macOS CPU runtime."""
    model = ct.models.MLModel(
        str(trial.ROOT / "artifacts/ios-model/JointSmall.mlpackage"),
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    tok = BertTokenizer.from_pretrained(trial.BERT)
    xs = ["\n".join(m.text for m in r.messages) for r in trial.challenge()]
    ids = tok(xs, truncation=True, padding="max_length", max_length=256, return_tensors="np")[
        "input_ids"
    ]
    scores = np.vstack([model.predict({"ids": x[None, :].astype(np.int32)})["scores"] for x in ids])
    if scores.shape != (72, 2) or not np.isfinite(scores).all():
        raise ValueError("invalid outputs")
    reference = np.load(ROOT / "small/int8.npz")["challenge"]
    report = dict(
        changed=int(((scores[:, 1] >= scores[:, 0]) != (reference >= 0.5)).sum()), total=len(xs)
    )
    print(report)
    (trial.ROOT / "artifacts/ios-model/parity.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
