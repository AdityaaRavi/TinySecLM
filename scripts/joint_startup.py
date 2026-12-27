"""Time local CPU inference directly from a joint encoder's int8 checkpoint."""

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from joint_eval import NAMES, ROOT, compress, trial
from safetensors.torch import load_file
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer


def load_encoder(folder: Path) -> tuple[BertTokenizer, BertForSequenceClassification]:
    """Construct only metadata before mapping the compressed tensors."""
    tokenizer = BertTokenizer.from_pretrained(folder, local_files_only=True)
    config = BertConfig.from_pretrained(folder, local_files_only=True)
    with torch.device("meta"):
        model = BertForSequenceClassification(config)
        compress(model)
    model.load_state_dict(load_file(folder / "int8.safetensors"), strict=True, assign=True)
    embeddings = model.bert.embeddings
    # These nonpersistent buffers are absent from the checkpoint.
    embeddings.position_ids = torch.arange(config.max_position_embeddings).expand((1, -1))
    embeddings.token_type_ids = torch.zeros_like(embeddings.position_ids)
    return tokenizer, model.eval()


@torch.inference_mode()
def main(name: str) -> None:
    """Use real tokenization and a batch of one on the same prompts as Qwen."""
    torch.set_num_threads(2)
    folder = ROOT / name
    rows = trial.challenge()[:10]
    timings = []
    for row in rows:
        message = "\n".join(m.text for m in row.messages)
        for warm in [False, True]:
            start = time.perf_counter()
            if not warm:
                tok, model = load_encoder(folder)
            batch = tok(message, return_tensors="pt", max_length=128, truncation=True)
            p = model(**batch).logits.softmax(-1)[0, 1].item()
            timings.append(
                dict(id=row.example_id, warm=warm, ms=(time.perf_counter() - start) * 1000, p=p)
            )
        del tok, model
    for warm in [False, True]:
        ms = [r["ms"] for r in timings if r["warm"] == warm]
        print(name, warm, min(ms), statistics.median(ms), max(ms))
    (folder / "startup.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    if sys.argv[1] not in NAMES:
        raise ValueError("unknown encoder")
    main(sys.argv[1])
