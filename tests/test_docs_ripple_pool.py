"""The ripple pool tutorial shows the example's own source: a changed example fails until the
page is rendered again (the freeze is keyed on the page, not on the example)."""

import inspect
import json
import textwrap
from pathlib import Path

from conftest import load_example

FROZEN = (
    Path(__file__).parent.parent / "docs/_freeze/tutorials/ripple-pool/execute-results/html.json"
)


def test_the_tutorials_snippets_are_the_examples_current_source():
    pool = load_example("33_ripple_pool.py")
    page = json.loads(FROZEN.read_text())["result"]["markdown"]
    shown = [pool.STEP, pool.SHADE]
    for function in (pool.WaveSim.step,):
        shown.append(textwrap.dedent(inspect.getsource(function)))
    shown += [
        textwrap.dedent(inspect.getsource(f))
        for f in (pool.RipplePool.open_camera, pool.RipplePool.watch)
    ]
    stale = [code.strip().splitlines()[0] for code in shown if code.strip() not in page]
    assert not stale, (
        f"docs/tutorials/ripple-pool.qmd shows an older source for {stale}: render it again"
    )


def test_the_page_quotes_the_motion_settings_that_motion_has():
    """The page's numbers about kiln.Motion (its figures too) come from src/kiln/motion.py."""
    import inspect

    import kiln
    from kiln import motion

    text = (Path(__file__).parent.parent / "docs/tutorials/ripple-pool.qmd").read_text()
    signature = inspect.signature(kiln.Motion)
    assert signature.parameters["size"].default == (144, 90)  # "144 x 90", "8:5"
    assert signature.parameters["smoothing"].default == 0.1  # "0.1 s"
    assert motion._THRESHOLD == 0.02 and motion._LIGHT_JUMP == 0.03
    for quoted in ("144 \\times 90", "0.1 s", "past 0.02", "more than 0.03"):
        assert quoted in text, f"the page no longer says {quoted!r}: update the check or the page"
