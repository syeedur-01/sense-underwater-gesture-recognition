"""scripts/freeze_environment.py
=============================
Write ``requirements-lock.txt``: the exact package set of the virtualenv that ran
the reported experiments.

``requirements.txt`` states ranges; this file states what was installed. The two
serve different purposes and both are kept: the ranges describe intent, the lock
records the environment a reported number came from.

Regenerating the file from a different environment overwrites the record, so run it
only on the environment that produced the reported results.

Usage (from the project root, venv active):
    python scripts/freeze_environment.py
"""

from __future__ import annotations

import io
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:  # pragma: no cover - Windows console fallback
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "requirements-lock.txt"

#: Packages whose exact version determines a reported result; listed in the header
#: so the provenance of a number can be read without scanning the full freeze.
KEY_PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "timm",
    "sentence-transformers",
    "albumentations",
    "opencv-python",
)


def pip_freeze() -> list[str]:
    """Return the installed distributions as ``name==version`` lines."""
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def main() -> None:
    frozen = pip_freeze()
    versions = {line.split("==")[0].lower(): line for line in frozen if "==" in line}

    key_lines = [versions[name] for name in KEY_PACKAGES if name in versions]
    missing = [name for name in KEY_PACKAGES if name not in versions]

    header = [
        "# Environment lock for the reported experiments",
        "#",
        f"# Generated: {date.today().isoformat()}",
        f"# Python: {platform.python_version()} ({platform.python_implementation()})",
        f"# Platform: {platform.platform()}",
        "# Source: pip freeze of the project virtualenv that ran the reported evaluations.",
        "# Regenerate: python scripts/freeze_environment.py",
        "#",
        "# Key packages:",
        *[f"#   {line}" for line in key_lines],
        "#",
        "",
    ]

    OUTPUT.write_text("\n".join(header + frozen) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({len(frozen)} distributions)")
    if missing:
        print(f"WARNING: not installed, so not recorded: {', '.join(missing)}")


if __name__ == "__main__":
    main()
