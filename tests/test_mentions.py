"""openFrameworks, p5.js, Processing and py5 are named only where the naming plan allows.

**openFrameworks** (``openFrameworks`` however it is cased or spaced, an ``ofX`` or ``ofxX``
identifier such as ``ofDrawCircle`` or ``ofxGui``, ``of::``, an ``OF_`` constant, ``OF's`` or
``oF``) appears only in:

- licence attribution for ported code: ``NOTICE``, ``examples/NOTICE``, the header (the
  module docstring) of a ported example, a link to an original example's source
  (``https://github.com/openframeworks/...``, as the gallery gives), a remix's on-screen
  credit (``after openFrameworks' polylineBlobsExample``) in ``examples/``, and the credit
  line of a remix card in ``docs/gallery.qmd``, which is the whole line
  ``Remix of [*polylineBlobsExample*](https://github.com/openframeworks/...) by openFrameworks``
  and nothing else;
- ``CHANGELOG.md``, which is history: it records the names Kiln inherited and replaced;
- its migration page, ``docs/of-to-kiln.qmd``, its checker ``scripts/check_api_map.py`` and
  that checker's test;
- one origin sentence, in ``docs/naming.qmd``;
- pointer lines in ``README.md``, ``docs/index.qmd``, ``docs/getting-started.qmd`` and the
  navbar menu of ``docs/_quarto.yml``, each of which must link to the page.

**p5.js, Processing and py5** appear only on their page (``docs/p5js-to-kiln.qmd``), its
checker and its tests, and in pointer lines in the same four files that link to that page.

Every other tracked text file fails on a mention: code, examples, scripts, benchmarks, docs
sources, CI workflows, ``pyproject.toml``. Rendered output (``docs/_freeze``, ``docs/_site``,
``docs/.quarto``, ``docs/reference``) and binary files are not scanned. No GPU needed, so CI
runs it.

The p5 pattern matches p5.js however it is spelled (``p5.js``, ``P5.js``, ``p5js``, and the
``p5js.org`` URLs), its classes (``p5.Vector``), py5, ``processing.org`` URLs, and
``Processing`` capitalised. A bare ``p5`` (a variable) and lower-case "processing"
("image processing") don't match. The oF pattern matches "openFrameworks" in any case, with or
without a space (``openframeworks.cc``, "Open Frameworks"). The ``ofX``/``ofxX`` identifiers,
``of::``, ``oF``, ``OF's`` and ``OF_X`` are case-sensitive, so ``offset``/``of_x`` don't match
(an ``of`` identifier needs a capital after it), and neither do "of", "OF" or "off". A source
link (``https://github.com/openframeworks/...``) is removed from the line before it is checked.
"""

import ast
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

# Pointer files: every line that names a framework must link to its page, as the .qmd
# source or, in the README that PyPI shows, the rendered .html on the docs site.
POINTERS = {"README.md", "docs/index.qmd", "docs/getting-started.qmd", "docs/_quarto.yml"}

P5 = re.compile(
    r"(?i:\bp5[ .-]?js\b|\bpy5\b|\bprocessing\.org\b)|\bp5\.(?:sound|[A-Z]\w*)|\bProcessing\b"
)
OF = re.compile(r"(?i:open\s?frameworks)|\bofx?[A-Z]\w*|\bof::\w|\boF\b|\bOF(?:_[A-Z]|'s)")

# (pattern, its page, files allowed to name it anywhere)
RULES = (
    (
        P5,
        "p5js-to-kiln.qmd",
        {
            "docs/p5js-to-kiln.qmd",
            "scripts/check_p5_map.py",
            "tests/test_p5_map.py",
            "tests/test_mentions.py",
        },
    ),
    (
        OF,
        "of-to-kiln.qmd",
        {
            "docs/of-to-kiln.qmd",
            "scripts/check_api_map.py",
            "tests/test_api_map.py",
            "tests/test_mentions.py",
            "NOTICE",
            "examples/NOTICE",
            "CHANGELOG.md",
        },
    ),
)
# Attribution: a link to a ported example's source, a remix's on-screen credit (in the
# examples only), and a remix card's credit line (in the gallery only, as the whole line).
SOURCE_LINK = re.compile(r"https://github\.com/openframeworks/\S*")
CREDIT = re.compile(r"\bafter openFrameworks' \w+Example\b")
CREDITED = ("examples/",)
CREDIT_LINE = re.compile(
    r"Remix of \[\*\w+Example\*\]\(https://github\.com/openframeworks/[^\s)]+\) by openFrameworks"
)
CREDIT_LINE_FILE = "docs/gallery.qmd"
# The one origin sentence.
ORIGIN = ("docs/naming.qmd", "started from openFrameworks' and was redesigned for Python")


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


def _header_lines(path: str, text: str) -> int:
    """The number of lines of a ported example's header (its module docstring), else 0."""
    if not (path.startswith("examples/") and path.endswith(".py")):
        return 0
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0
    doc = tree.body[0] if tree.body else None
    is_doc = isinstance(doc, ast.Expr) and isinstance(getattr(doc, "value", None), ast.Constant)
    return doc.end_lineno if is_doc and "MIT" in (ast.get_docstring(tree) or "") else 0


def _violations(files: dict[str, str]) -> list[str]:
    """Every mention outside the allowed files and lines, as ``path:line: text``."""
    found = []
    for path, text in sorted(files.items()):
        header = _header_lines(path, text)
        for n, line in enumerate(text.splitlines(), 1):
            for pattern, page, allowed in RULES:
                if path in allowed or not pattern.search(line):
                    continue
                if path in POINTERS and (page in line or page.replace(".qmd", ".html") in line):
                    continue
                if pattern is OF:
                    rest = SOURCE_LINK.sub("", line)
                    if path.startswith(CREDITED):
                        rest = CREDIT.sub("", rest)
                    if path == CREDIT_LINE_FILE and CREDIT_LINE.fullmatch(line.strip()):
                        continue
                    origin = path == ORIGIN[0] and ORIGIN[1] in line
                    if n <= header or origin or not OF.search(rest):
                        continue
                found.append(f"{path}:{n}: {line.strip()}")
                break
    return found


def test_frameworks_are_named_only_where_allowed():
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
    site = "Coming from [p5.js](https://slegroux.github.io/kiln/p5js-to-kiln.html)?\n"
    assert _violations({"README.md": site}) == []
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
        assert P5.search(text), text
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
        assert not P5.search(text), text


def test_an_of_mention_in_a_docstring_fails():
    files = {"src/kiln/app.py": '"""Base class. Equivalent to ofBaseApp."""\n'}
    assert _violations(files) == ['src/kiln/app.py:1: """Base class. Equivalent to ofBaseApp."""']
    assert len(_violations({"docs/tutorials/shapes.qmd": "As in oF, y points down.\n"})) == 1
    assert len(_violations({"docs/gallery.qmd": "a port of an openFrameworks example\n"})) == 1


def test_of_attribution_page_origin_and_pointers_are_allowed():
    assert _violations({"NOTICE": "examples/: ported from the openFrameworks examples\n"}) == []
    assert _violations({"docs/of-to-kiln.qmd": "| `ofDrawCircle` | `kiln.circle` |\n"}) == []
    origin = "Its vocabulary started from openFrameworks' and was redesigned for Python.\n"
    assert _violations({"docs/naming.qmd": origin}) == []
    assert len(_violations({"docs/naming.qmd": origin + "As in oF.\n"})) == 1
    ported = '"""Port of ofGraphicsExample (openFrameworks, MIT)."""\nkiln.circle()  # as in oF\n'
    assert _violations({"examples/01_graphics.py": ported}) == [
        "examples/01_graphics.py:2: kiln.circle()  # as in oF"
    ]
    source = "A port of [`vboExample`](https://github.com/openframeworks/openFrameworks/tree/x):\n"
    assert _violations({"docs/gallery.qmd": source}) == []
    assert len(_violations({"docs/gallery.qmd": "A port of oF's " + source})) == 1
    credit = '    "after openFrameworks\' gpuParticleSystemExample",\n'
    assert _violations({"examples/remix_sparks.py": credit}) == []
    link = "Coming from [openFrameworks](of-to-kiln.qmd) or [p5.js](p5js-to-kiln.qmd)?\n"
    assert _violations({"docs/index.qmd": link}) == []
    assert len(_violations({"README.md": "If you know openFrameworks, ...\n"})) == 1


def test_the_of_pattern_skips_ordinary_words():
    for text in (
        "openFrameworks",
        "OpenFrameworks",
        "OPENFRAMEWORKS",
        "Open Frameworks",
        "see openframeworks.cc",
        "ofDrawCircle",
        "ofBaseApp::setup",
        "ofxGui",
        "OF_BLENDMODE_ADD",
        "OF's",
        "as in oF.",
        "oF's",
        "of::draw",
    ):
        assert OF.search(text), text
    for text in ("offset", "of_x", "one of them", "OF", "off", "proof", "Ofx", "OF_", "ofx"):
        assert not OF.search(text), text


def test_the_changelog_and_the_credit_rules():
    assert _violations({"CHANGELOG.md": "The names inherited from openFrameworks.\n"}) == []
    credit = '    "after openFrameworks\' gpuParticleSystemExample",\n'
    assert _violations({"examples/remix_sparks.py": credit}) == []
    # The on-screen credit is for the examples only; the gallery has its credit lines.
    assert len(_violations({"docs/gallery.qmd": credit})) == 1
    source = "https://github.com/openframeworks/x/y"
    line = f"Remix of [*gpuParticleSystemExample*]({source}) by openFrameworks\n"
    assert _violations({"docs/gallery.qmd": line}) == []
    assert len(_violations({"docs/gallery.qmd": line.replace("Remix", "A remix")})) == 1
    assert len(_violations({"docs/gallery.qmd": line.rstrip() + " and oF's\n"})) == 1
    # The link text is a *<Name>Example* and the URL has no ")": nothing else passes as a credit.
    for name in ("ofDrawCircle", "ofxGui", "OF_BLENDMODE_ADD"):
        planted = line.replace("gpuParticleSystemExample", name)
        assert len(_violations({"docs/gallery.qmd": planted})) == 1, name
    smuggled = (
        f"Remix of [*fooExample*]({source})ofDrawCircle(https://github.com/openframeworks/y)"
        " by openFrameworks\n"
    )
    assert len(_violations({"docs/gallery.qmd": smuggled})) == 1
    assert len(_violations({"docs/index.qmd": line})) == 1
    assert len(_violations({"docs/remixes.qmd": line})) == 1
    assert len(_violations({"src/kiln/gui.py": "# after openFrameworks' guiExample\n"})) == 1
