"""Build the public research page from a fixed set of safe files and validation results."""

import os
import re
import shutil
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
OUT = ROOT / "dist/pages"
REPO = "https://github.com/AdityaaRavi/TinySecLM"
LABELS = (
    "Pretrained",
    "Q/V · last 8",
    "Q/V · last 16",
    "Q/V · all 28",
    "Q/K/V/O · last 16",
    "Q/K/V/O · all 28",
    "Merged BF16",
    "BF16 GGUF",
    "Q8_0",
    "iPhone Q6_K",
)


def checkpoint_chart(readme: str) -> str:
    """Read the model comparison table and reject missing or reordered checkpoints."""
    table = readme.split("| Checkpoint", 1)[1].split("\n\n", 1)[0]
    rows = [
        [field.strip() for field in line.replace("**", "").strip("|").split("|")]
        for line in table.splitlines()[2:]
    ]
    charts = []
    for metric, column in (("accuracy", 1), ("recall", 3), ("false", 4)):
        bars = []
        for label, row in zip(LABELS, rows, strict=True):
            if not all(word in row[0] for word in label.split()):
                raise ValueError(f"Unexpected checkpoint for {label}")
            score = row[column]
            if not re.fullmatch(r"\d{1,3}\.\d{2}%", score) or float(score[:-1]) > 100:
                raise ValueError(f"Invalid score for {label}")
            bars.append(
                f'<div class="bar">{label}<i style="--n:{score}"></i><span>{score}</span></div>'
            )
        charts.append(f'<div class="chart {metric}">{"".join(bars)}</div>')
    return "".join(charts)


def context_chart() -> str:
    """Show complete pairs solved on the fixed 36-pair challenge."""
    rows = []
    for label, count in (
        ("Qwen Q6_K", 28),
        ("Quick", 6),
        ("BERT-Mini", 2),
        ("BERT-Small", 2),
        ("MiniLM", 1),
    ):
        squares = "<i></i>" * count + "<i data-miss></i>" * (36 - count)
        rows.append(
            f'<div class="row">{label}<div aria-hidden="true">{squares}</div>'
            f"<span>{count}/36</span></div>"
        )
    return "".join(rows)


NOTES = (
    "README.md",
    "apps/ios/README.md",
    "docs/decisions.md",
    "docs/modal_validation.md",
    "docs/quantization.md",
    "docs/research/historical.md",
    "docs/research/qwen_baselines.md",
    "docs/research/bert_scale.md",
    "docs/research/context_challenge.md",
    "docs/research/federated_learning.md",
    "docs/research/scam_transfer.md",
    "docs/research/sms_filter.md",
)


def note_url(source: str) -> str:
    """Map a reviewed Markdown file to a flat site URL."""
    if source not in NOTES:
        raise ValueError(f"Unlisted study {source}")
    return source.removesuffix(".md").replace("/", "-") + ".html"


def render_notes() -> None:
    """Render the reviewed studies and preserve cross-study links and heading IDs."""
    revision = os.environ.get("GITHUB_SHA", "")
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    for source in NOTES:
        path = ROOT / source
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink {source}")
        text = path.read_text()
        # The main story already shows screenshots. Skip raw HTML in the notes.
        text = re.sub(r'<p align="center">.*?</p>|<!--.*?-->', "", text, flags=re.S)
        tokens = markdown.parse(text)
        for index, token in enumerate(tokens):
            if token.type == "heading_open":
                heading = tokens[index + 1].content.lower()
                token.attrSet("id", re.sub(r"[^\w -]", "", heading).replace(" ", "-"))
            for child in token.children or ():
                if child.type != "link_open":
                    continue
                href = str(child.attrGet("href"))
                if href.startswith(("#", "https://", "http://", "mailto:")):
                    continue
                dest, _, anchor = href.partition("#")
                target = (path.parent / dest).resolve().relative_to(ROOT).as_posix()
                if target in NOTES:
                    url = note_url(target)
                else:
                    if not (ROOT / target).exists():
                        raise ValueError(f"Missing source in {source}: {target}")
                    if not revision:
                        # Local files may have no remote counterpart yet.
                        child.attrs.pop("href")
                        child.attrSet("title", f"Repository path: {target}")
                        continue
                    kind = "tree" if (ROOT / target).is_dir() else "blob"
                    url = f"{REPO}/{kind}/{revision}/{target}"
                child.attrSet("href", url + ("#" + anchor if anchor else ""))
        body = markdown.renderer.render(tokens, markdown.options, {})
        title = escape(text.splitlines()[0].lstrip("# "))
        html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>{title} · TinySecLM</title><link rel="stylesheet" href="style.css">
        <link rel="icon" href="fish.png" type="image/png">
        <header class="wrap"><a class="brand" href="index.html" aria-label="TinySecLM home">
        <img src="fish.png" width="48" height="48" alt="">TinySecLM</a>
        <a href="README.html#citations">Citations</a></header>
        <main class="wrap study">{body}</main></html>"""
        (OUT / note_url(source)).write_text(html)


def validate_links() -> None:
    """Fail the build if a local page or fragment is missing."""
    pages = {p.name: p.read_text() for p in OUT.glob("*.html")}
    for name, page in pages.items():
        for href in re.findall(r'href="([^"]*)"', page):
            if href.startswith(("https://", "http://", "mailto:")):
                continue
            url, _, anchor = href.partition("#")
            if not (OUT / (url or name)).is_file() or (
                anchor and f'id="{anchor}"' not in pages.get(url or name, "")
            ):
                raise ValueError(f"Broken link in {name}: {href}")


def build() -> None:
    """Stage only the published assets and check local links before deployment."""
    readme = (ROOT / "README.md").read_text()
    page = (SITE / "index.html").read_text()
    page = page.replace("@repo", note_url("README.md"))
    page = re.sub(r'@doc/([^"#]+)', lambda match: note_url(match[1]), page)
    for key, markup in (("chart", checkpoint_chart(readme)), ("pairs", context_chart())):
        marker = f"<!-- {key} -->"
        if page.count(marker) != 1:
            raise ValueError(f"Expected one {key} slot")
        page = page.replace(marker, markup)
    assets = [SITE / "style.css", SITE / "catch.png", SITE / "fish.png"]
    for name in ("archivo", "ibm-plex-mono", "instrument-serif"):
        assets.extend(SITE / "fonts" / (name + suffix) for suffix in (".woff2", "-LICENSE.txt"))
    assets.extend(ROOT / f"docs/pics/ios-{step}.png" for step in ("share", "check", "sms"))
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "fonts").mkdir(parents=True)
    for source in assets:
        target = OUT / "fonts" if source.parent.name == "fonts" else OUT
        if source.is_symlink():
            raise ValueError(f"Unexpected symlink {source}")
        shutil.copyfile(source, target / source.name)
    render_notes()
    for reference in re.findall(r'src="([^"#]+)"', page) + re.findall(
        r'url\(["\']?([^"\')]+)', (SITE / "style.css").read_text()
    ):
        if not reference.startswith("https://") and not (OUT / reference).is_file():
            raise ValueError(f"Missing asset {reference}")
    (OUT / "index.html").write_text(page)
    validate_links()


if __name__ == "__main__":
    build()
