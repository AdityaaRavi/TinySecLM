"""Convert the frozen joint BERT-Small to Core ML with per-channel INT8 weights."""

import coremltools as ct
import numpy as np
import torch
from joint_eval import ROOT, BertForSequenceClassification, trial


class PhoneBertLogits(torch.nn.Module):
    """Trace a fixed 256-token input with zero padding."""

    def __init__(self) -> None:
        super().__init__()
        self.net = BertForSequenceClassification.from_pretrained(
            ROOT / "small", attn_implementation="eager"
        ).eval()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        bert = self.net.bert
        emb = bert.embeddings
        x = emb.LayerNorm(
            emb.word_embeddings(ids)
            + emb.token_type_embeddings(torch.zeros_like(ids))
            + emb.position_embeddings.weight[:256].unsqueeze(0)
        )
        mask = ids.eq(0).float().reshape(1, 1, 1, 256) * -10000.0
        for block in bert.encoder.layer:
            attn = block.attention.self
            q, k, v = [
                fn(x).reshape(1, 256, 8, 64).transpose(1, 2)
                for fn in (attn.query, attn.key, attn.value)
            ]
            weights = torch.softmax(q @ k.transpose(-1, -2) / 8.0 + mask, dim=-1)
            h = (weights @ v).transpose(1, 2).reshape(1, 256, 512)
            x = block.attention.output(h, x)
            x = block.output(block.intermediate(x), x)
        return self.net.classifier(bert.pooler(x))


if __name__ == "__main__":
    net = PhoneBertLogits().eval()
    x = torch.ones((1, 256), dtype=torch.int32)
    probe = torch.arange(256, dtype=torch.int32).reshape(1, 256)
    probe[:, 40:] = 0
    torch.testing.assert_close(
        net(probe), net.net(probe, attention_mask=probe.ne(0).long()).logits, atol=1e-4, rtol=1e-4
    )
    traced = torch.jit.trace(net, x, check_trace=False)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="ids", shape=x.shape, dtype=np.int32)],
        outputs=[ct.TensorType(name="scores", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS17,
        skip_model_load=True,
    )
    opt = ct.optimize.coreml
    config = opt.OptimizationConfig(
        global_config=opt.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", weight_threshold=0
        )
    )
    model = opt.linear_quantize_weights(ml, config=config)
    model.save(str(trial.ROOT / "artifacts/ios-model/JointSmall.mlpackage"))
