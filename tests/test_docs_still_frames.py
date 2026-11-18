"""Every one-frame still in the docs is the picture a live run keeps showing.

Kiln keeps the drawing style (fill, stroke, blend, tint, rect_mode, ...) from one frame to
the next; only the transform resets. A sketch that changes the style partway through
``draw`` and never sets it back draws its second frame differently from its first, so the
docs' still (frame 1) is not what ``kiln.run()`` shows. This runs each page's python cells
in order, as the Quarto kernel does, with ``still`` replaced by a check: every still of one
frame, without scripted input, is rendered for two frames on still's clock, and the two must
be pixel-identical. A video renders one frame here, and sound nothing.
"""

import contextlib
import importlib.util
import linecache
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pytest

from kiln.testing import pinned_clock, render_frames

pytestmark = [pytest.mark.gpu, pytest.mark.gpu_heavy]

DOCS = Path(__file__).resolve().parent.parent / "docs"
PAGES = sorted(
    p.relative_to(DOCS).as_posix()
    for p in [*DOCS.glob("*.qmd"), *DOCS.glob("tutorials/*.qmd")]
    # a still() call that sets neither frames nor events: a page with a still to check
    if re.search(r"(?<![\w.])still\((?![^\n]*\b(frames|events)=)", p.read_text())
)
CELL = re.compile(r"^```\{python\}[^\n]*\n(.*?)^```", re.S | re.M)

# Stills that change from frame to frame by design, as "page:sketch#n" (the n-th still() of
# that sketch name on the page) and why.
MOVING = {
    "tutorials/raw-shaders.qmd:RawTriangle#1": "the bands move with the shader's time uniform",
    "tutorials/noise-and-randomness.qmd:draw#1": "kiln.random re-rolls the colours each frame",
}


# Cells of a page that simulate for minutes before the sketch they feed is drawn, as the page
# says them and as the short form runs them: the same sketches are drawn, from a state a short
# run reaches too. The long form, under --all, runs the page as written. A line the page no
# longer has fails the short form, so this table can't go stale quietly.
SHORTENED = {
    "tutorials/ecosystems.qmd": [
        ("hunted.run(6000, hunters_at=1200)", "hunted.run(120, hunters_at=60)"),
        ("calm.run(6000)", "calm.run(120)"),
        (
            "while world.generation < 12 or world.time < 10:",
            "while world.generation < 1 or world.time < 1:",
        ),
    ],
}
assert set(SHORTENED) <= set(PAGES), (
    f"SHORTENED names pages with no one-frame still: {sorted(set(SHORTENED) - set(PAGES))}"
)
FORMS = [pytest.param(page, False, id=page) for page in PAGES] + [
    pytest.param(page, True, id=f"{page}-long", marks=pytest.mark.long)
    for page in SHORTENED
    if page in PAGES
]


def _load_render():
    spec = importlib.util.spec_from_file_location("_render", DOCS / "_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("page", "long"), FORMS)
def test_one_frame_stills_draw_their_second_frame_the_same(page, long, monkeypatch):
    render = _load_render()
    leaks, seen, moving = [], {}, set()

    def still(
        app_or_draw_fn, frames=1, size=(400, 300), events=(), pixel_ratio=1.0, with_gui=False, **_
    ):
        app = render._as_app(app_or_draw_fn)
        name = getattr(app_or_draw_fn, "__name__", type(app_or_draw_fn).__name__)
        seen[name] = seen.get(name, 0) + 1
        key = f"{page}:{name}#{seen[name]}"
        if frames != 1 or events:
            return
        kept = []
        with pinned_clock(render.STILL_FPS):
            render_frames(
                app,
                frames=2,
                size=size,
                pixel_ratio=pixel_ratio,
                with_gui=with_gui,
                on_frame=kept.append,
            )
        if np.array_equal(kept[0], kept[1]):
            return
        if key in MOVING:
            moving.add(key)
            return
        line = next(f.lineno for f in reversed(traceback.extract_stack()) if f.filename == page)
        leaks.append(f"{page}:{line} ({key})")

    def clip(app_or_draw_fn, size=(400, 300), **_):
        # One frame, for the setup that later cells read (``mandala.vbo``).
        render_frames(render._as_app(app_or_draw_fn), size=size)

    monkeypatch.setattr(render, "still", still)
    monkeypatch.setattr(render, "clip", clip)
    for quiet in "compact_video sound_page wait record_app record_visual save_frame".split():
        monkeypatch.setattr(render, quiet, lambda *a, **k: None)
    monkeypatch.setattr(render, "record", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "_render", render)
    monkeypatch.syspath_prepend(str(DOCS))
    monkeypatch.chdir((DOCS / page).parent)

    text = (DOCS / page).read_text()
    for written, shortened in () if long else SHORTENED.get(page, ()):
        assert written in text, f"{page} no longer says {written!r}: update SHORTENED"
        text = text.replace(written, shortened)
    # The kernel keeps each cell's source where inspect finds it (IPython puts it in
    # linecache), and an agents.Agent class compiles its step from that source.
    # numba keeps compiled code next to a source file, and these cells have none.
    monkeypatch.setitem(linecache.cache, page, (len(text), None, text.splitlines(True), page))
    monkeypatch.setattr("kiln.agents._compile.CACHE", False)
    namespace = {"__name__": "__main__"}
    for cell in CELL.finditer(text):
        source = cell.group(1)
        if re.search(r"^#\|\s*eval:\s*false", source, re.M):
            continue
        fence = text.count("\n", 0, cell.start()) + 1
        exec(compile("\n" * fence + source, page, "exec"), namespace)  # lines match the page

    stale = [key for key in MOVING if key.startswith(page + ":") and key not in moving]
    assert not stale, f"allowlisted stills that no longer change from frame to frame: {stale}"
    assert not leaks, "frame 2 differs from frame 1 (style left changed?):\n" + "\n".join(leaks)
