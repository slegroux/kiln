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
    for function in (pool.WaveSim.step, pool.Motion.shrink, pool.Motion.update):
        shown.append(textwrap.dedent(inspect.getsource(function)))
    shown += [
        textwrap.dedent(inspect.getsource(f))
        for f in (pool.RipplePool.open_camera, pool.RipplePool.watch)
    ]
    stale = [code.strip().splitlines()[0] for code in shown if code.strip() not in page]
    assert not stale, (
        f"docs/tutorials/ripple-pool.qmd shows an older source for {stale}: render it again"
    )
