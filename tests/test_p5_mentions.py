"""p5.js, Processing and py5 are named only on their own page and where it is linked from.

Allowed: the page (``docs/p5js-to-kiln.qmd``), its checker and its tests, this file, and one
pointer line each in ``README.md`` and ``docs/index.qmd``. Everywhere else in the tracked
code, examples and docs sources a mention fails. Rendered output (``docs/_freeze``,
``docs/_site``) is not scanned. No GPU needed, so CI runs it.
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# What is scanned: git pathspecs, relative to the repository root.
SCOPE = (
    "src",
    "examples",
    "scripts",
    "tests",
    "docs/**/*.qmd",
    "docs/*.py",
    "README.md",
    "NOTICE",
    "examples/NOTICE",
)
SKIPPED = ("docs/_freeze/", "docs/_site/")

ALLOWED = {
    "docs/p5js-to-kiln.qmd",
    "scripts/check_p5_map.py",
    "tests/test_p5_map.py",
    "tests/test_p5_mentions.py",
}
# One line each, and it must link to the page.
POINTERS = {"README.md", "docs/index.qmd"}
PAGE_LINK = "p5js-to-kiln.qmd"

# p5, p5.js, p5js and py5 as tokens, and Processing capitalised, as the framework is written:
# "post-processing" and "processing" in prose don't match.
MENTION = re.compile(r"\b(?:p5(?:\.js|js)?|py5)\b|\bProcessing\b")


def _tracked() -> list[str]:
    """The text files in SCOPE, as paths relative to the root."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--", *(f":(glob){p}" for p in SCOPE)],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout.decode()
        paths = [p for p in out.split("\0") if p]
    except (OSError, subprocess.CalledProcessError):  # not a git checkout: walk the tree
        paths = sorted(
            {str(f.relative_to(ROOT)) for p in SCOPE for f in ROOT.glob(p) if f.is_file()}
            | {
                str(f.relative_to(ROOT))
                for p in SCOPE
                if (ROOT / p).is_dir()
                for f in (ROOT / p).rglob("*")
                if f.is_file()
            }
        )
    return [p for p in paths if not p.startswith(SKIPPED) and "__pycache__" not in p]


def _text(path: str) -> str | None:
    """The file's text, or None for a binary file (a font, an image)."""
    data = (ROOT / path).read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _violations(files: dict[str, str]) -> list[str]:
    """Every mention outside the allowed files and pointer lines, as ``path:line: text``."""
    found = []
    for path, text in sorted(files.items()):
        if path in ALLOWED:
            continue
        lines = [(n, line) for n, line in enumerate(text.splitlines(), 1) if MENTION.search(line)]
        if path in POINTERS and len(lines) == 1 and PAGE_LINK in lines[0][1]:
            continue
        found += [f"{path}:{n}: {line.strip()}" for n, line in lines]
    return found


def test_p5js_and_processing_are_named_only_on_their_page_and_its_pointers():
    files = {p: t for p in _tracked() if (t := _text(p)) is not None}
    assert "README.md" in files and "examples/showcase.py" in files  # the scan sees the repo
    assert not _violations(files), "\n".join(_violations(files))


def test_a_mention_in_an_example_fails():
    files = {"examples/01_graphics.py": "import kiln\n# After a p5.js sketch.\n"}
    assert _violations(files) == ["examples/01_graphics.py:2: # After a p5.js sketch."]


def test_a_second_pointer_line_or_one_without_the_link_fails():
    link = "Coming from [openFrameworks](of-to-kiln.qmd) or [p5.js](p5js-to-kiln.qmd)?\n"
    assert _violations({"docs/index.qmd": link}) == []
    assert len(_violations({"docs/index.qmd": link + "Processing users, too.\n"})) == 2
    assert _violations({"README.md": "Coming from p5.js?\n"}) == ["README.md:1: Coming from p5.js?"]


def test_the_pattern_matches_the_names_and_not_ordinary_words():
    for text in ("p5.js", "p5js", "p5.Vector", "a p5 sketch", "py5", "as in Processing,"):
        assert MENTION.search(text), text
    for text in ("post-processing", "image processing", "np5", "p55", "py50", "Processings"):
        assert not MENTION.search(text), text
