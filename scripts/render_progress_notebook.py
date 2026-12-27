"""Execute the content-free progress notebook and export a self-contained HTML report."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Render saved results offline; never launch inference or access message records."""
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebook", type=Path, default=ROOT / "notebooks/lora_and_quantization_progress.ipynb"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "artifacts/reports/validation5000"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for key, directory in (
        ("MPLCONFIGDIR", ROOT / "artifacts/.matplotlib"),
        ("JUPYTER_RUNTIME_DIR", ROOT / "artifacts/.jupyter-runtime"),
        ("IPYTHONDIR", ROOT / "artifacts/.ipython"),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    notebook = nbformat.read(args.notebook, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(
        notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}
    )
    client.execute()
    executed = output / f"{args.notebook.stem}.ipynb"
    nbformat.write(notebook, executed)
    exporter = HTMLExporter(template_name="lab")
    exporter.exclude_input = True
    body, _ = exporter.from_notebook_node(notebook)
    html = output / f"{args.notebook.stem}.html"
    html.write_text(body)
    print(f"Executed notebook: {executed}")
    print(f"Presentation HTML: {html}")


if __name__ == "__main__":
    main()
