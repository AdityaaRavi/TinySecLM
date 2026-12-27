"""Render a standalone comparison of synthetic challenge predictions only."""

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/context-v1"
MODELS = {
    "q6": "Qwen Q6_K",
    "quick": "Quick",
    "supervised": "BERT",
    "distilled": "Distilled BERT",
    "body": "Body-only BERT",
}


def main() -> None:
    """Build an offline review table from the frozen file and completed runs."""
    import hashlib

    path = ROOT / "data/examples/context_challenge_v1.jsonl"
    metadata = json.loads((OUT / "manifest.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["data"]:
        raise ValueError("Wrong challenge revision")
    rows = list(map(json.loads, path.read_text().splitlines()))
    predictions = {n: json.loads((OUT / f"{n}.json").read_text()) for n in MODELS}
    metrics = json.loads((OUT / "results.json").read_text())
    output = [
        """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TinySecLM · Context challenge</title>
<style>
body{font:16px/1.5 system-ui;background:#f2f5fa;color:#1f334d;
margin:4vw auto;padding:0 4vw;max-width:1100px}
article,section{background:white;border-radius:14px;margin:16px 0;padding:16px;overflow:auto}
h1,h3,p{margin:4px 0 12px} table{border-collapse:collapse;width:100%}
td,th{padding:8px;text-align:left;border-bottom:1px solid #e5eaf1;white-space:nowrap}
.good{color:#08674e}.miss{color:#a93219;background:#fff2ec}
select{padding:8px;border-radius:6px;font:inherit}small{color:#506581}
</style>
<small>TinySecLM / Validation / v1</small>
<h1>Context challenge</h1>
<p>36 pairs · 72 synthetic messages. A pair counts only when both calls are correct.
Each row below shows a model prediction. Red marks an error.</p>
<section><table><tr><th>Model</th><th>Correct</th><th>Pairs</th><th>Missed scams</th>
<th>False alarms</th><th>F1</th></tr>"""
    ]
    for name, title in MODELS.items():
        m = metrics[name]
        output.append(
            f"<tr><td>{title}</td><td>{m['correct']}/72</td><td>{m['paired']}/36</td>"
            f"<td>{m['fn']}</td><td>{m['fp']}</td><td>{m['f1']:.3f}</td></tr>"
        )
    output.append(
        '</table></section><label>Show <select id="filter"><option value="">All pairs</option>'
    )
    for name, title in MODELS.items():
        output.append(f'<option value="{name}">{title} errors</option>')
    output.append("</select></label>")
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        if a["pair"] != b["pair"] or [a["label"], b["label"]] != ["benign", "phishing"]:
            raise ValueError("Unexpected pairing")
        errors = " ".join(
            n for n, v in predictions.items() if v[i]["pred"] != 0 or v[i + 1]["pred"] != 1
        )
        output.append(
            f'<article class="{errors}"><h3>{html.escape(a["pair"])} · {a["channel"].upper()}</h3>'
        )
        for row in [a, b]:
            turns = " ".join(
                f"<b>{'Them' if j % 2 == 0 else 'You'}</b> {html.escape(t)}"
                for j, t in enumerate(row["turns"])
            )
            output.append(f"<p><small>{row['label'].upper()}</small><br>{turns}</p>")
        output.append(
            "<table><tr><th>Expected</th>"
            + "".join(f"<th>{t}</th>" for t in MODELS.values())
            + "</tr>"
        )
        for y in [0, 1]:
            output.append("<tr><th>" + ["Benign", "Phishing"][y] + "</th>")
            for p in predictions.values():
                pred = p[i + y]["pred"]
                title = {0: "Benign", 1: "Phishing", None: "Invalid"}[pred]
                output.append(f'<td class="{"good" if pred == y else "miss"}">{title}</td>')
            output.append("</tr>")
        output.append("</table></article>")
    output.append("""<script>
document.querySelector('select').onchange = e => {
  for (const pair of document.querySelectorAll('article'))
    pair.hidden = !!e.target.value && !pair.classList.contains(e.target.value);
};
</script>""")
    (OUT / "review.html").write_text("\n".join(output))


if __name__ == "__main__":
    main()
