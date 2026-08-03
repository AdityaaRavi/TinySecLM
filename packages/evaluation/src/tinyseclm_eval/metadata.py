"""Collect lightweight environment metadata for reproducible evaluation runs.

Helpers capture timestamps, Git revision, platform details, and relevant package
versions when available. Missing optional metadata is represented explicitly so
local evaluation does not require a bespoke experiment-tracking service.
"""

import importlib.metadata
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_commit(repo_root: Path) -> str | None:
    """Return the current commit when Git metadata is available."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def collect_run_metadata(repo_root: Path) -> dict[str, Any]:
    """Collect small local metadata without building an experiment tracker."""
    packages = {}
    for name in ("inspect-ai", "pydantic", "scikit-learn", "tinyseclm-eval"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(repo_root),
        "device": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "python": platform.python_version(),
        },
        "package_versions": packages,
    }
