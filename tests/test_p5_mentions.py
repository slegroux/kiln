"""p5.js, Processing and py5 are named only on their own page and where it is linked from.

Allowed: the page (``docs/p5js-to-kiln.qmd``), its checker and its tests, this file, and
pointer lines in ``README.md``, ``docs/index.qmd``, ``docs/getting-started.qmd`` and the navbar
menu of ``docs/_quarto.yml``: there, every line that names p5.js must also link to its page.
Every other tracked text file fails on a mention: code, examples,
scripts, benchmarks, docs sources, CI workflows, ``pyproject.toml``. Rendered output
(``docs/_freeze``, ``docs/_site``, ``docs/.quarto``, ``docs/reference``) and binary files are
not scanned. No GPU needed, so CI runs it.

The pattern matches p5.js however it is spelled (``p5.js``, ``P5.js``, ``p5js``, and the
``p5js.org`` URLs), its classes (``p5.Vector``), py5, ``processing.org`` URLs, and
``Processing`` capitalised, as the framework is written. A bare ``p5`` (a variable) and
lower-case "processing" ("image processing", "post-processing") don't match. Known false
positive: a sentence that starts with "Processing" in its ordinary sense. Reword the sentence
rather than allowing it.
"""

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Rendered docs output under docs/: the p5.js page's freeze names p5.js, and the rest is
# git-ignored build output.
_RENDERED = {"_freeze", "_site", ".quarto", "reference"}
# Git-ignored directories, skipped when the tree is walked outside a git checkout.
_UNTRACKED = {
    ".git",
    ".venv",
    ".omc",
    ".pytest_cache",
    ".ruff_cache",
    ".quarto",
    "__pycache__",
    "build",
    "dist",
}

ALLOWED = {
    "docs/p5js-to-kiln.qmd",
    "scripts/check_p5_map.py",
    "tests/test_p5_map.py",
    "tests/test_p5_mentions.py",
}
# Pointer files: every line that names p5.js must link to the page.
POINTERS = {"README.md", "docs/index.qmd", "docs/getting-started.qmd", "docs/_quarto.yml"}
PAGE_LINK = "p5js-to-kiln.qmd"

MENTION = re.compile(
    r"(?i:\bp5[ .-]?js\b|\bpy5\b|\bprocessing\.org\b)|\bp5\.(?:sound|[A-Z]\w*)|\bProcessing\b"
)


def _tracked() -> list[str]:
    """Every tracked file outside the rendered docs, as paths relative to the root."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout.decode()
        paths = [p for p in out.split("\0") if p]
    except (OSError, subprocess.CalledProcessError):  # not a git checkout: walk the tree
        paths = []
        for folder, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in _UNTRACKED]
            paths += [
                (Path(folder) / f).relative_to(ROOT).as_posix()
                for f in files
                if f not in _UNTRACKED  # .git is a file in a worktree
            ]
    return [
        p
        for p in paths
        if not (p.startswith("docs/") and p.split("/")[1] in _RENDERED) and "__pycache__" not in p
    ]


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
        if path in POINTERS:
            lines = [(n, line) for n, line in lines if PAGE_LINK not in line]
        found += [f"{path}:{n}: {line.strip()}" for n, line in lines]
    return found


def test_p5js_and_processing_are_named_only_on_their_page_and_its_pointers():
    files = {p: t for p in _tracked() if (t := _text(p)) is not None}
    assert "README.md" in files and any(p.startswith("examples/") for p in files)
    assert not _violations(files), "\n".join(_violations(files))


def test_a_mention_in_an_example_fails():
    files = {"examples/01_graphics.py": "import kiln\n# After a p5.js sketch.\n"}
    assert _violations(files) == ["examples/01_graphics.py:2: # After a p5.js sketch."]


def test_a_mention_in_a_config_file_fails():
    files = {"pyproject.toml": 'keywords = ["creative coding", "P5.js"]\n'}
    assert _violations(files) == ['pyproject.toml:1: keywords = ["creative coding", "P5.js"]']


def test_a_pointer_line_must_link_to_the_page():
    link = "Coming from [p5.js](p5js-to-kiln.qmd)?\n"
    assert _violations({"docs/index.qmd": link}) == []
    assert _violations({"docs/getting-started.qmd": link + link}) == []
    assert _violations({"docs/index.qmd": link + "Processing users, too.\n"}) == [
        "docs/index.qmd:2: Processing users, too."
    ]
    assert _violations({"README.md": "Coming from p5.js?\n"}) == ["README.md:1: Coming from p5.js?"]
    assert _violations({"docs/gallery.qmd": link}) == ["docs/gallery.qmd:1: " + link.strip()]


def test_the_navbar_menu_line_is_a_pointer():
    menu = "          - { text: p5.js, href: p5js-to-kiln.qmd }\n"
    assert _violations({"docs/_quarto.yml": menu}) == []
    split = "          - text: p5.js\n            href: p5js-to-kiln.qmd\n"
    assert len(_violations({"docs/_quarto.yml": split})) == 1


def test_the_pattern_matches_the_names_and_not_ordinary_words():
    for text in (
        "p5.js",
        "P5.js",
        "p5js",
        "P5JS",
        "p5 js",
        "p5.Vector",
        "p5.sound",
        "see https://p5js.org/reference/",
        "py5",
        "Py5",
        "https://processing.org/reference/",
        "as in Processing,",
    ):
        assert MENTION.search(text), text
    for text in (
        "post-processing",
        "image processing",
        "p5 = np.zeros(5)",
        "a p5 sketch",
        "self.p5.x",
        "np5",
        "p55",
        "py50",
        "Processings",
    ):
        assert not MENTION.search(text), text
