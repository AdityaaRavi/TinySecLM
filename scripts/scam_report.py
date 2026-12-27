"""Compute matched errors, disagreement and benign cue slices without displaying text."""

import json
import re
from typing import Any

from scam_transfer import DEST, RAW, historical_key, read_transfer


def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Return null for undefined metrics. Report invalid decisions separately."""
    valid = [r for r in rows if r[key] is not None]
    tp = sum(r[key] and r["y"] for r in valid)
    fp = sum(r[key] and not r["y"] for r in valid)
    fn = sum(not r[key] and r["y"] for r in valid)
    tn = len(valid) - tp - fp - fn
    return dict(
        n=len(rows),
        valid=len(valid),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        recall=tp / (tp + fn) if tp + fn else None,
        fnr=fn / (tp + fn) if tp + fn else None,
        fpr=fp / (fp + tn) if fp + tn else None,
        precision=tp / (tp + fp) if fp + tn and tp + fp else None,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fn and fp + tn else None,
    )


def main() -> None:
    """Verify matching IDs, reconstruct subgroups and measure escalation tradeoffs."""
    report = {}
    for name, selection in json.loads((DEST / "selection.json").read_text()).items():
        b = json.loads((DEST / (name + "-small.json")).read_text())
        q = json.loads((DEST / (name + "-qwen.json")).read_text())
        if b.keys() != q.keys() or len(b) != selection["selected"]:
            raise ValueError(name)
        raw, _ = read_transfer(RAW, name)
        texts = {name + "-" + historical_key(t): t for _, _, t in raw}
        groups: dict[str, list[dict[str, Any]]] = {"all": []}
        for i, row in b.items():
            if q[i] not in (0, 1, None) or not 0 <= row["p"] <= 1:
                raise ValueError("invalid score")
            row.update(bert=int(row["p"] >= 0.5), qwen=q[i])
            groups["all"].append(row)
            if not row["y"]:
                if row["transaction"]:
                    groups.setdefault("transaction", []).append(row)
                for key, pattern in {
                    "verification": r"\b(?:otp|one.time|verif\w*|passcode|code)\b",
                    "money": r"\b(?:debited|credited|payment|transaction|"
                    r"balance|deposit|withdraw\w*)\b",
                    "delivery": r"\b(?:order|deliver\w*)\b",
                }.items():
                    if re.search(pattern, texts[i], re.I):
                        groups.setdefault(key, []).append(row)
            elif name in ("finance", "smishx", "ncsu"):
                if not row["digit"]:
                    groups.setdefault("no_digits", []).append(row)
                if not row["url"]:
                    groups.setdefault("no_url_prefix", []).append(row)
        report[name] = {}
        for key, rows in groups.items():
            item = {model: summarize(rows, model) for model in ("bert", "qwen")}
            item["bert"]["brier"] = sum((r["p"] - r["y"]) ** 2 for r in rows) / len(rows)
            paired = [r for r in rows if r["qwen"] is not None]
            item["corrected"] = sum(r["bert"] != r["y"] == r["qwen"] for r in paired)
            item["regressed"] = sum(r["bert"] == r["y"] != r["qwen"] for r in paired)
            report[name][key] = item
            print(
                name,
                key,
                len(rows),
                [(item[m]["tp"], item[m]["fp"]) for m in ("bert", "qwen")],
                item["corrected"],
                item["regressed"],
            )
    (DEST / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
