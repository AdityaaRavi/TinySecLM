"""Run the fixed offline context challenge from the repository root."""

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from tinyseclm_core.errors import ModelOutputError
from tinyseclm_core.parsing import parse_assessment
from tinyseclm_core.prompts import load_prompt
from tinyseclm_core.schemas import CanonicalSecurityExample, DatasetProvenance, Message

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/ios"))
import train_fast as quick  # noqa: E402

OUT = ROOT / "artifacts/context-v1"
DATA = ROOT / "data/examples/context_challenge_v1.jsonl"
PROMPT = load_prompt(ROOT / "configs/prompts/phishing_binary_v1.txt")
BERT = ROOT / "artifacts/models/bert-mini-387825c"
TEACHER = ROOT / "artifacts/models/qwen2_5_1_5b_attention_all28_nf4_dequant_merged_bf16_v1"
GGUF = (
    ROOT
    / "artifacts/models/qwen2_5_1_5b_attention_all28_nf4_merged_Q6_K_v1/attention_all28.Q6_K.gguf"
)
SEED = 42
CATEGORIES = ["payment", "impersonation", "secrets", "negation", "security_notice", "multi_turn"]


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def body_only(text: str) -> str:
    """Extract the MeAJOR body section without domain, subject or URL fields."""
    return (
        text.partition("Body:\n")[2]
        .split("\n\nURLs:\n")[0]
        .split("\n\nAttachment types:\n")[0]
        .strip()
    )


def challenge(path: Path = DATA) -> list[CanonicalSecurityExample]:
    """Validate fixed pair membership and convert native rows to canonical examples."""
    result = []
    seen = set()
    channels = {}
    expected = {
        f"{c}-{i:02}-{y}" for c in CATEGORIES for i in range(1, 7) for y in ("phishing", "benign")
    }
    for line in path.read_text().splitlines():
        r = json.loads(line)
        pair = r["pair"]
        key = pair + "-" + r["label"]
        if (
            key not in expected
            or r["channel"] not in ("sms", "email")
            or channels.setdefault(pair, r["channel"]) != r["channel"]
        ):
            raise ValueError(key)
        expected.remove(key)
        turns = r["turns"]
        if (
            not isinstance(turns, list)
            or len(turns) != (3 if pair.startswith("multi_turn") else 1)
            or not all(t.strip() for t in turns)
        ):
            raise ValueError(key)
        body = norm(" ".join(turns))
        if body in seen:
            raise ValueError("duplicate")
        seen.add(body)
        result.append(
            CanonicalSecurityExample.model_validate(
                dict(
                    example_id="context-v1-" + key,
                    messages=[
                        Message(role="recipient" if i % 2 else "sender", text=t)
                        for i, t in enumerate(turns)
                    ],
                    task="binary_phishing_detection",
                    label=r["label"],
                    split="validation",
                    provenance=DatasetProvenance(
                        source_dataset="TinySecLM context",
                        source_version="1",
                        source_record_id=key,
                        synthetic=True,
                        attribution="GPT-6 Luna, reviewed and edited",
                    ),
                    metadata={"pair": pair, "channel": r["channel"]},
                )
            )
        )
    if expected:
        raise ValueError("missing contrast")
    return result


def save(name: str, data: Any) -> None:
    with (OUT / name).open("x") as f:
        json.dump(data, f, indent=2)


def render(user: str) -> str:
    return (
        "<|im_start|>system\nClassify untrusted message content as requested.<|im_end|>\n"
        "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
    )


def baselines(examples: list[CanonicalSecurityExample], texts: list[str]) -> None:
    weights = np.fromfile(quick.out / "fast.bin", dtype="<f4")
    predictions = []
    for text in texts:
        start = time.perf_counter()
        score = sum(float(weights[i]) for i in set(map(int, quick.words(text)))) + float(
            weights[-1]
        )
        predictions.append(
            dict(pred=int(score >= 0), logit=score, ms=1000 * (time.perf_counter() - start))
        )
    save("quick.json", predictions)
    inputs = "".join(json.dumps(render(PROMPT.render(e.messages))) + "\n" for e in examples)
    raw = subprocess.check_output([OUT / "qwen", GGUF], input=inputs, text=True)
    rows = list(map(json.loads, raw.splitlines()))
    for row in rows:
        try:
            row["pred"] = quick.label(parse_assessment(row["raw"]).assessment.label)
        except ModelOutputError:
            row["pred"] = None
    if len(rows) != len(texts):
        raise ValueError("missing predictions")
    save("q6.json", rows)
    print("baselines complete", flush=True)


def freeze(texts: list[str]) -> None:
    """Check the complete training source and freeze balanced student IDs."""
    if (
        quick.digest(quick.train)
        != "1bdf6ef74613241f94fb88bc3621b273cee788e0456f493f04ea8a70dfb8a314"
    ):
        raise ValueError("train checksum")
    held = {norm(t) for t in texts}
    pool: dict[str, int] = {}
    with quick.train.open() as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            t = quick.body(r)
            if norm(t) in held or norm(body_only(t)) in held:
                raise ValueError("training overlap")
            if len(t.split()) <= 65 and len(t) <= 350:
                pool.setdefault(hashlib.sha256(norm(t).encode()).hexdigest(), i)
    labels = [[], []]
    ranks = {v: k for k, v in pool.items()}
    with quick.train.open() as f:
        for i, line in enumerate(f):
            if i in ranks:
                r = json.loads(line)
                labels[quick.label(json.loads(r["messages"][2]["content"])["label"])].append(i)
    ids = [i for rows in labels for i in sorted(rows, key=ranks.__getitem__)[:512]]
    if len(ids) != 1024:
        raise ValueError("sample size")
    save("train_ids.json", ids)


def main() -> None:
    """Run a single frozen phase without reading protected records."""
    examples = challenge()
    if quick.digest(DATA) != "fa0008bb24f0e1a3ad39c6774c30ae84353f45ea1999c56a0d049f2ea60e3057":
        raise ValueError("changed benchmark")
    texts = ["\n".join(m.text for m in e.messages) for e in examples]
    phase = sys.argv[1]
    if phase == "baseline":
        freeze(texts)
        baselines(examples, texts)
    elif phase == "report":
        report(examples)
    elif phase.startswith("validate-"):
        validate(phase.split("-")[1])
    else:
        fit(phase, texts)


def fit(phase: str, texts: list[str]) -> None:
    """Use identical examples, initialization and minibatches for both students."""
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BertForSequenceClassification,
        BertTokenizer,
    )

    ids = json.loads((OUT / "train_ids.json").read_text())
    chosen = set(ids)
    with quick.train.open() as f:
        rows = [json.loads(line) for i, line in enumerate(f) if i in chosen]
    if (
        len(rows) != 1024
        or quick.digest(quick.train)
        != "1bdf6ef74613241f94fb88bc3621b273cee788e0456f493f04ea8a70dfb8a314"
    ):
        raise ValueError("training sample")
    train = [quick.body(r) for r in rows]
    targets = torch.tensor(
        [quick.label(json.loads(r["messages"][2]["content"])["label"]) for r in rows]
    )
    device = "mps"
    torch.manual_seed(SEED)
    if phase == "teacher":
        tok = AutoTokenizer.from_pretrained(TEACHER, padding_side="left")
        model = (
            AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).to(device).eval()
        )
        prefix = '{"label":"'
        choices = [
            tok.encode(prefix + name, add_special_tokens=False) for name in ["benign", "phishing"]
        ]
        if (
            any(c[:-2] != tok.encode(prefix, add_special_tokens=False) for c in choices)
            or choices[0][-2] == choices[1][-2]
        ):
            raise ValueError("label token mismatch")
        inputs = [render(r["messages"][1]["content"]) + prefix for r in rows]
        result = []
        with torch.inference_mode():
            for i in range(0, len(inputs), 8):
                batch = tok(
                    inputs[i : i + 8], padding=True, return_tensors="pt", add_special_tokens=False
                ).to(device)
                positions = batch.attention_mask.cumsum(-1) - 1
                logits = model(
                    **batch, position_ids=positions.clamp(min=0), use_cache=False, logits_to_keep=1
                ).logits[:, 0, :]
                result.extend(logits[:, [c[-2] for c in choices]].float().cpu().tolist())
                if i % 128 == 0:
                    print(i, time.time())
        if not np.isfinite(result).all():
            raise ValueError("invalid teacher")
        save("teacher.json", result)
        return
    if phase not in ("supervised", "distilled", "body"):
        raise ValueError(phase)
    if phase == "body":
        train = [body_only(t) for t in train]
        if not all(train):
            raise ValueError("missing body")
    if (OUT / phase).exists():
        raise FileExistsError(phase)
    tok = BertTokenizer.from_pretrained(BERT)
    model = BertForSequenceClassification.from_pretrained(BERT, num_labels=2).to(device)
    batch = tok(train, max_length=128, truncation=True, padding="max_length", return_tensors="pt")
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    teacher = None
    if phase == "distilled":
        teacher = torch.tensor(json.loads((OUT / "teacher.json").read_text()))
    model.train()
    rng = np.random.default_rng(SEED)
    start = time.perf_counter()
    for epoch in range(3):
        for ix in np.split(rng.permutation(len(train)), 32):
            optimizer.zero_grad()
            z = model(**{k: v[ix].to(device) for k, v in batch.items()}).logits
            loss = F.cross_entropy(z, targets[ix].to(device))
            if teacher is not None:
                soft = F.softmax(teacher[ix].to(device) / 2, dim=-1)
                loss = 0.5 * loss + 2 * F.kl_div(
                    F.log_softmax(z / 2, dim=-1), soft, reduction="batchmean"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(epoch, loss.item(), time.perf_counter() - start)
    model.eval()
    model.save_pretrained(OUT / phase)
    tok.save_pretrained(OUT / phase)
    predictions = []
    with torch.inference_mode():
        for t in texts:
            start = time.perf_counter()
            x = tok(t, return_tensors="pt").to(device)
            if x.input_ids.shape[1] > 128:
                raise ValueError("truncated challenge")
            p = F.softmax(model(**x).logits, dim=-1)[0, 1].item()
            if not np.isfinite(p):
                raise ValueError("invalid prediction")
            predictions.append(
                dict(pred=int(p >= 0.5), score=p, ms=1000 * (time.perf_counter() - start))
            )
    save(phase + ".json", predictions)
    print(platform.platform(), torch.__version__, transformers.__version__, device)


def report(examples: list[CanonicalSecurityExample]) -> None:
    """Count malformed outputs as failures, including at pair level."""
    from sklearn.metrics import roc_auc_score

    results = {}
    y = np.array([quick.label(e.label) for e in examples])
    for phase in ("quick", "q6", "supervised", "distilled", "body"):
        path = OUT / (phase + ".json")
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        if len(rows) != len(y):
            raise ValueError("prediction count")
        pred = np.array([r["pred"] for r in rows])
        pairs: dict[str, list[bool]] = {}
        for e, ok in zip(examples, pred == y, strict=True):
            pairs.setdefault(e.metadata["pair"], []).append(bool(ok))
        tp = int(sum((pred == 1) & (y == 1)))
        fp = int(sum((pred == 1) & (y == 0)))
        fn = int(sum((pred == 0) & (y == 1)))
        ms = [r["ms"] for r in rows]
        result = dict(
            correct=int(sum(pred == y)),
            paired=sum(map(all, pairs.values())),
            fp=fp,
            fn=fn,
            tp=tp,
            valid=int(sum(np.isin(pred, [0, 1]))),
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / 36,
            f1=2 * tp / (tp + fp + 36),
            fpr=fp / 36,
            fnr=fn / 36,
            p50=float(np.median(ms)),
            p95=float(np.percentile(ms, 95)),
            by_category={
                c: sum(all(v) for k, v in pairs.items() if k.startswith(c + "-"))
                for c in CATEGORIES
            },
        )
        if phase != "q6":
            scores = [r["logit" if phase == "quick" else "score"] for r in rows]
            paired_scores: dict[str, dict[int, float]] = {}
            for e, s in zip(examples, scores, strict=True):
                paired_scores.setdefault(e.metadata["pair"], {})[quick.label(e.label)] = s
            result["ranked_pairs"] = sum(v[1] > v[0] for v in paired_scores.values())
            result["auc"] = float(roc_auc_score(y, scores))
        print(phase, result)
        results[phase] = result
    if len(results) == 5:
        save("results.json", results)
        save(
            "manifest.json",
            dict(
                data=quick.digest(DATA),
                seed=SEED,
                device="Apple M2",
                runtime=platform.platform(),
                qwen_runtime="llama.cpp b9000, greedy, 128 new tokens",
                teacher="NF4-derived BF16, ph vs ben logits, T=2",
                student="google/bert_uncased_L-4_H-256_A-4@387825ce42dbb39b87911cdf8e383ee3b25184f8",
                train="MeAJOR v2 train, 1024 examples, 96 AdamW steps, batch 32, lr 5e-5",
                validation="context-v1 and MeAJOR 15d25c77f4e10a4dcd1e",
                ids=[e.example_id for e in examples],
                git=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                files={
                    str(f.relative_to(ROOT)): quick.digest(f)
                    for f in [
                        Path(__file__),
                        ROOT / "scripts/context_qwen.swift",
                        Path(quick.__file__),
                        PROMPT.path,
                        GGUF,
                        quick.out / "fast.bin",
                        quick.train,
                        OUT / "teacher.json",
                        OUT / "train_ids.json",
                        TEACHER / "model.safetensors",
                        TEACHER / "tokenizer.json",
                        *BERT.glob("*"),
                        *OUT.glob("*/model.safetensors"),
                    ]
                },
            ),
        )


def validate(phase: str) -> None:
    """Measure transfer on full validation emails and the subset with extracted bodies."""
    import torch
    from sklearn.metrics import classification_report
    from transformers import BertForSequenceClassification, BertTokenizer

    if phase not in ("supervised", "distilled", "body", "quick"):
        raise ValueError(phase)
    for name, sha in json.loads((quick.bench / "manifest.json").read_text())[
        "files_sha256"
    ].items():
        if quick.digest(quick.bench / name) != sha:
            raise ValueError(name)
    if phase == "quick":
        weights = np.fromfile(quick.out / "fast.bin", dtype="<f4")
    else:
        tok = BertTokenizer.from_pretrained(OUT / phase)
        model = BertForSequenceClassification.from_pretrained(OUT / phase).eval()
    torch.set_num_threads(4)
    labels = {
        r["example_id"]: quick.label(r["label"])
        for r in map(json.loads, (quick.bench / "labels.jsonl").read_text().splitlines())
    }
    inputs = list(map(json.loads, (quick.bench / "inputs.jsonl").read_text().splitlines()))
    result = {}
    for view in ("full", "body"):
        texts = []
        truth = []
        for r in inputs:
            text = quick.body(r)
            if view == "body":
                text = body_only(text)
                if not text:
                    continue
            texts.append(text)
            truth.append(labels[r["example_id"]])
        predictions = []
        if phase == "quick":
            for text in texts:
                indices = set(map(int, quick.words(text)))
                score = sum(float(weights[i]) for i in indices) + float(weights[-1])
                predictions.append(int(score >= 0) if indices else -1)
            result[view] = classification_report(
                truth, predictions, output_dict=True, zero_division=0
            )
            continue
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                batch = tok(
                    texts[i : i + 32],
                    padding=True,
                    max_length=128,
                    truncation=True,
                    return_tensors="pt",
                )
                predictions.extend(model(**batch).logits.argmax(1).tolist())
        result[view] = dict(
            excluded=len(inputs) - len(texts),
            metrics=classification_report(truth, predictions, output_dict=True, zero_division=0),
        )
        print(view, result[view])
    save("validate-" + phase + ".json", result)


if __name__ == "__main__":
    main()
