"""Bounded joint encoder experiment using verified local arrays only."""

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/bert-scale-v1"
BASE = ROOT / "artifacts/models/bert-mini-387825c"
base_image = (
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
    .add_local_file(DATA / "tokens.npz", "/data/tokens.npz")
    .add_local_file(BASE / "config.json", "/base/config.json")
    .add_local_file(BASE / "pytorch_model.bin", "/base/pytorch_model.bin")
)


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


OUT = ROOT / "artifacts/joint-v1"
MODELS = {"mini": "bert-mini-387825c", "small": "bert-small-606e4d5", "minilm": "minilm-3276f0f"}
image = base_image.add_local_file(DATA / "sms.npz", "/data/sms.npz")
for name, path in MODELS.items():
    if name != "mini":
        for filename in ("config.json", "pytorch_model.bin"):
            image = image.add_local_file(
                ROOT / "artifacts/models" / path / filename, f"/{name}/{filename}"
            )
app = modal.App("tinyseclm-joint-v1")


@app.function(
    image=image,
    gpu="L4",
    cpu=(2, 2),
    memory=(12288, 12288),
    timeout=3600,
    retries=0,
    max_containers=3,
)
def fit(name: str, checks: list[str]) -> tuple[bytes, dict[str, Any]]:
    """Run a fixed three epochs using identical mixed views and SMS sampling."""
    import numpy as np
    import torch
    import transformers
    from safetensors.torch import save
    from transformers import BertForSequenceClassification, get_linear_schedule_with_warmup

    start = time.monotonic()
    torch.manual_seed(42)
    base = "/base" if name == "mini" else "/" + name
    paths = [
        "/data/tokens.npz",
        "/data/sms.npz",
        base + "/config.json",
        base + "/pytorch_model.bin",
    ]
    if [digest(Path(p)) for p in paths] != checks:
        raise ValueError("drift")
    data = np.load(paths[0])
    sms = np.load(paths[1])
    n = len(data["train"])
    y = torch.tensor(np.concatenate([data["train"], sms["train_labels"]]), device="cuda")
    sms_x = np.pad(sms["train"], ((0, 0), (0, 128)))
    full, body = [
        torch.tensor(np.vstack([data[v][:n], sms_x]).astype("int32"), device="cuda")
        for v in ("full", "body")
    ]
    model, info = BertForSequenceClassification.from_pretrained(
        base, num_labels=2, local_files_only=True, output_loading_info=True
    )
    if set(info["missing_keys"]) - {
        "classifier.weight",
        "classifier.bias",
        "bert.pooler.dense.weight",
        "bert.pooler.dense.bias",
    }:
        raise ValueError(info["missing_keys"])
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0.01, fused=True)
    rng = np.random.default_rng(42)
    order = np.concatenate([np.arange(n), np.tile(np.arange(n, len(y)), 4)])
    steps = ((len(order) + 127) // 128) * 3
    schedule = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    for epoch in range(3):
        shuffled = rng.permutation(order)
        mix = torch.tensor(rng.random(len(y)) < 0.5, device="cuda")
        for step, i in enumerate(range(0, len(order), 128)):
            ix = torch.as_tensor(shuffled[i : i + 128], device="cuda")
            x = torch.where(mix[ix, None], body[ix], full[ix])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=x.ne(0).long()).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step % 400 == 0:
                print(name, epoch, step, round(time.monotonic() - start), loss.item(), flush=True)
    weights = save({k: v.cpu().contiguous() for k, v in model.state_dict().items()})
    return weights, dict(
        name=name,
        checks=checks,
        steps=steps,
        seed=42,
        seconds=time.monotonic() - start,
        gpu=torch.cuda.get_device_name(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        params=sum(p.numel() for p in model.parameters()),
        fresh=info["missing_keys"],
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
    )


@app.local_entrypoint()
def launch() -> None:
    """Run once and preserve all weights locally."""
    checks = [
        json.loads((DATA / "data.json").read_text())["tokens"],
        json.loads((DATA / "sms.json").read_text())["digest"],
    ]
    bases = [ROOT / "artifacts/models" / path for path in MODELS.values()]
    if {digest(p / "vocab.txt") for p in bases} != {
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
    }:
        raise ValueError("vocab")
    if OUT.exists():
        raise FileExistsError(OUT)
    hashes = [[*checks, digest(p / "config.json"), digest(p / "pytorch_model.bin")] for p in bases]
    for weights, meta in fit.map(list(MODELS), hashes, order_outputs=False):
        name = meta["name"]
        folder = OUT / name
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(weights)
        for f in ("config.json", "vocab.txt"):
            shutil.copyfile(ROOT / "artifacts/models" / MODELS[name] / f, folder / f)
        meta.update(
            model=digest(folder / "model.safetensors"),
            script=digest(Path(__file__)),
            git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        )
        (folder / "run.json").write_text(json.dumps(meta, indent=2))
        print(meta, flush=True)
