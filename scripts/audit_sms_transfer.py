"""Check whether SMS validation depends on near-duplicate training examples."""

import json

import numpy as np
from bert_transfer import metrics
from prepare_bert_scale import OUT, ROOT
from sklearn.feature_extraction.text import TfidfVectorizer

from tinyseclm_datasets.adapters.smishing_2022 import read_sms


def main() -> None:
    """Report a post-hoc similarity slice without tuning model decisions."""
    records, _ = read_sms(ROOT / "artifacts/raw/mendeley-f45bkkt8pr-v1.zip", set())
    texts = {e.example_id: e.messages[0].text for e in records}
    data = np.load(OUT / "sms.npz")
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32)
    train = vectorizer.fit_transform(texts[i] for i in data["train_ids"])
    valid = vectorizer.transform(texts[i] for i in data["validation_ids"])
    similarities = (valid @ train.T).max(axis=1).toarray().ravel()
    keep = similarities < 0.75
    report = {"excluded": int(sum(~keep))}
    for view in ("mixed", "sms"):
        p = np.load(OUT / view / "predictions.npz")["sms"]
        report[view] = metrics(data["validation_labels"][keep], p[keep])
    print(report)
    (OUT / "similarity.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
