"""Three bounded full-split BERT-Mini trials. Prepare tokens locally first."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/bert-scale-v1"
BASE = ROOT / "artifacts/models/bert-mini-387825c"
VIEWS = ("full", "body", "mixed")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.8.0",
        "transformers==4.57.6",
        "peft==0.18.0",
        "trl==0.26.2",
        "accelerate==1.12.0",
        "bitsandbytes==0.48.2",
        "datasets==4.4.2",
        "pydantic==2.12.5",
    )
    .add_local_file(OUT / "tokens.npz", "/data/tokens.npz")
    .add_local_file(BASE / "config.json", "/base/config.json")
    .add_local_file(BASE / "pytorch_model.bin", "/base/pytorch_model.bin")
)
app = modal.App("tinyseclm-bert-mini-v1")


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@app.function(
    image=image,
    gpu="L4",
    cpu=(2, 2),
    memory=(12288, 12288),
    timeout=5400,
    retries=0,
    max_containers=3,
)
def train(view: str, checksum: str) -> tuple[bytes, dict[str, Any]]:
    """Train on every real training ID each epoch, selecting by clean validation F1."""
    import numpy as np
    import torch
    import transformers
    from safetensors.torch import save
    from transformers import BertForSequenceClassification, get_linear_schedule_with_warmup

    if digest(Path("/data/tokens.npz")) != checksum or view not in VIEWS:
        raise ValueError(view)
    start = time.monotonic()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    with np.load("/data/tokens.npz") as data:
        y = torch.tensor(data["train"], device="cuda")
        truth = data["val"]
        keep = data["keep"]
        tokens = {v: torch.tensor(data[v].astype("int32"), device="cuda") for v in VIEWS[:2]}
    model = BertForSequenceClassification.from_pretrained(
        "/base", local_files_only=True, num_labels=2
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0.01, fused=True)
    n = len(y)
    epochs = 3
    steps = ((n + 127) // 128) * epochs
    lr = get_linear_schedule_with_warmup(opt, steps // 10, steps)

    def forward(x: Any) -> Any:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=x, attention_mask=x.ne(0).long()).logits.float()

    history = []
    best = -1.0
    checkpoint = b""
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(n)
        mix = torch.tensor(np.random.default_rng(42 + epoch).random(n) < 0.5, device="cuda")
        for step, i in enumerate(range(0, n, 128)):
            ix = torch.as_tensor(order[i : i + 128], device="cuda")
            x = tokens["body" if view == "body" else "full"][ix]
            if view == "mixed":
                x = torch.where(mix[ix, None], tokens["body"][ix], x)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(forward(x), y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lr.step()
            if step % 200 == 0:
                print(view, epoch, step, round(time.monotonic() - start), loss.item(), flush=True)
        model.eval()
        scores = {}
        with torch.no_grad():
            for name, t in tokens.items():
                p = (
                    torch.cat([forward(x).softmax(-1)[:, 1] for x in t[n:].split(128)])
                    .cpu()
                    .numpy()
                )
                if not np.isfinite(p).all():
                    raise ValueError("non-finite")
                pred = p[keep] >= 0.5
                target = truth[keep]
                scores[name] = float(2 * (pred * target).sum() / (pred.sum() + target.sum()))
        metric = (scores["body"] + scores["full"]) / 2
        history.append(scores)
        print(view, epoch, scores, flush=True)
        if metric > best:
            best = metric
            selected = epoch + 1
            checkpoint = save({k: v.cpu().contiguous() for k, v in model.state_dict().items()})
    return checkpoint, dict(
        view=view,
        history=history,
        epoch=selected,
        steps=steps,
        seconds=time.monotonic() - start,
        gpu=torch.cuda.get_device_name(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
        seed=42,
        tokens=checksum,
    )


@app.local_entrypoint()
def run() -> None:
    """Launch one bounded sweep, keeping only selected weights and metrics locally."""
    meta = json.loads((OUT / "data.json").read_text())
    if digest(OUT / "tokens.npz") != meta["tokens"]:
        raise ValueError("token drift")
    if any((OUT / v).exists() for v in VIEWS):
        raise FileExistsError("existing sweep")
    for weights, report in train.map(
        VIEWS, kwargs={"checksum": meta["tokens"]}, order_outputs=False
    ):
        folder = OUT / report["view"]
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(weights)
        for name in ("config.json", "vocab.txt"):
            (folder / name).write_bytes((BASE / name).read_bytes())
        report.update(script=digest(Path(__file__)), model=digest(folder / "model.safetensors"))
        (folder / "run.json").write_text(json.dumps(report, indent=2))
        print(report)
