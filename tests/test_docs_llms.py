"""The page for coding agents (docs/llms.txt): every example runs, every call it lists is real."""

import ast
import functools
import inspect
import re
import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest

import kiln
from kiln.testing import pinned_clock, render_frames

ROOT = Path(__file__).parent.parent
PAGE = (Path(kiln.__file__).parent / "llms.txt").read_text()  # installed with the package
CALLS = re.findall(
    r"^(kiln\.[\w.]+)\((.*?)\)(?:  .*)?$", PAGE.split("```text\n")[1].split("```")[0], re.M
)
PAGES_WITH_INSTALL = ("index.qmd", "getting-started.qmd", "llms.txt")
EXAMPLES = re.findall(r"^```python\n(.*?)^```", PAGE, re.S | re.M)


def _sketch(code: str) -> str:
    return re.search(r"^class (\w+)\(kiln\.App\)", code, re.M).group(1)


def test_the_page_is_short_and_is_published():
    assert len(PAGE.split()) < 2500
    assert len(EXAMPLES) >= 9
    assert (ROOT / "docs" / "llms.txt").read_text() == PAGE  # the package's is a link
    assert "- llms.txt" in (ROOT / "docs" / "_quarto.yml").read_text()  # copied to the site's root
    assert "llms.txt" in (ROOT / "README.md").read_text()


def _parameters(arguments: str) -> tuple[list, bool]:
    """(kind, name, default) of each parameter written in the list, and whether it ends in `...`."""
    more = arguments.endswith("...")
    code = arguments.removesuffix("...").rstrip(", ")
    args = ast.parse(f"def f({code}): pass").body[0].args
    defaults = [None] * (len(args.args) - len(args.defaults)) + args.defaults
    found = [(1, a.arg, d) for a, d in zip(args.args, defaults, strict=True)]
    if args.vararg:
        found.append((2, args.vararg.arg, None))
    found += [(3, a.arg, d) for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)]
    return [(k, n, d if d is None else repr(ast.literal_eval(d))) for k, n, d in found], more


@pytest.mark.parametrize(("name", "arguments"), CALLS, ids=[name for name, _ in CALLS])
def test_every_call_listed_has_exactly_these_arguments(name, arguments):
    real = functools.reduce(getattr, name.split(".")[1:], kiln)
    parameters = list(inspect.signature(real).parameters.values())
    if parameters and parameters[0].name == "self":
        parameters = parameters[1:]
    empty = inspect.Parameter.empty
    have = [
        (max(1, int(p.kind)), p.name, None if p.default is empty else repr(p.default))
        for p in parameters
    ]
    listed, more = _parameters(arguments)
    assert listed == (have[: len(listed)] if more else have)
    assert more == (len(have) > len(listed))


def test_every_line_of_the_list_is_checked():
    lines = [x for x in PAGE.split("```text\n")[1].split("```")[0].splitlines() if x]
    assert len(CALLS) == len(lines)


@pytest.mark.gpu
@pytest.mark.parametrize("code", EXAMPLES, ids=_sketch)
def test_every_example_runs_and_draws(code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # one saves a picture
    shutil.copy(ROOT / "tests" / "data" / "notes.jsonl", tmp_path / "take.jsonl")  # one plays it
    sketch = tmp_path / "sketch.py"  # a file, as the page says: an agent's step needs its source
    sketch.write_text(code)
    app = runpy.run_path(str(sketch))[_sketch(code)]()
    frames = []

    def on_frame(pixels):
        frames.append(pixels.copy())
        if "Sequencer" in code:
            kiln.sound.offline.render(1 / 60)

    with pinned_clock(60):
        render_frames(app, frames=45, size=(640, 360), on_frame=on_frame)
    assert len(np.unique(frames[-1].reshape(-1, 4), axis=0)) > 1, "an empty frame"
    assert (frames[2] != frames[-1]).any(), "nothing moves"
    if "save(" in code:
        assert (tmp_path / "frame.png").is_file()


def test_every_install_line_is_for_this_version():
    # The wheel's address holds the version twice; a release that forgets one leaves an old link.
    pages = [ROOT / "README.md", *(ROOT / "docs" / p for p in PAGES_WITH_INSTALL)]
    for page in pages:
        wheels = re.findall(r"releases/download/v([\d.]+)/kiln_gl-([\d.]+)-py3", page.read_text())
        assert wheels, page
        assert set(wheels) == {(kiln.__version__, kiln.__version__)}, page


def test_no_page_installs_kiln_by_its_name_alone():
    # By name alone, someone without Kiln gets PyPI's 0.2.0. Getting started says when that works.
    for page in [ROOT / "README.md", *(ROOT / "docs").rglob("*.qmd"), ROOT / "docs" / "llms.txt"]:
        if page.name != "getting-started.qmd" and "reference" not in page.parts:
            assert not re.search(
                r'(pip install|uv add) "?kiln-gl(\[[\w,]+\])?["`]', page.read_text()
            ), page
