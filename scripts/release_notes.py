"""Prints a version's part of CHANGELOG.md, for its GitHub release (.github/workflows/release.yml).

python scripts/release_notes.py 0.3.0
"""

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"
REPO = "https://github.com/slegroux/kiln"


def notes(changelog: str, version: str) -> str:
    """The text under ``## [version]``, its links to files in the repo made whole."""
    part = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", changelog, re.M | re.S
    )
    if part is None or not part[1].strip():
        raise ValueError(f"CHANGELOG.md has no notes under ## [{version}]")
    body = re.sub(r"\]\((?!https?:|#)([^)]+)\)", rf"]({REPO}/blob/v{version}/\1)", part[1].strip())
    wheel = f"{REPO}/releases/download/v{version}/kiln_gl-{version}-py3-none-any.whl"
    install = f'uv add "kiln-gl[sound] @ {wheel}"'
    return f"Install it with `{install}`.\n\n{body}\n"


if __name__ == "__main__":
    sys.stdout.write(notes(CHANGELOG.read_text(), sys.argv[1]))
