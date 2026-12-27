"""Offline tests for joint encoder compression and routing diagnostics."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import joint_eval as joint  # noqa: E402


def test_joint_compression() -> None:
    net = torch.nn.Sequential(torch.nn.Embedding(4, 3), torch.nn.Linear(3, 2))
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].weight[1].copy_(torch.tensor([-1.0, 0.0, 1.0]))
        net[1].weight.fill_(0.5)
    ids = torch.tensor([[0, 1]])
    expected = net(ids)
    joint.compress(net)
    assert net[0].weight.dtype == net[1].weight.dtype == torch.int8
    torch.testing.assert_close(net(ids), expected)


def test_joint_routing() -> None:
    y = np.array([0, 1, 0, 1])
    p = np.array([0.01, 0.01, 0.55, 0.98])
    result = joint.summarize(y, p, y)
    assert result["pairs"] == 0
    assert result["0.95"] == dict(accepted=3, errors=1, misses=1, cascade_errors=1, cascade_fn=1)
    with pytest.raises(ValueError, match="paired replay"):
        joint.summarize(y, p, y[:-1])
    with pytest.raises(ValueError, match="invalid scores"):
        joint.summarize(y, np.full(4, np.nan))


def test_joint_mapped_checkpoint(tmp_path: Path) -> None:
    from joint_startup import load_encoder
    from transformers import BertConfig

    config = BertConfig(
        vocab_size=8,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
    )
    config.save_pretrained(tmp_path)
    (tmp_path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\n")
    model = joint.BertForSequenceClassification(config).eval()
    joint.compress(model)
    joint.save_file(model.state_dict(), tmp_path / "int8.safetensors")
    tok, loaded = load_encoder(tmp_path)
    ids = tok("a b", return_tensors="pt")
    torch.testing.assert_close(model(**ids).logits, loaded(**ids).logits)
