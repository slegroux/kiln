"""Every tutorial with a showcase panel opens with that panel: its crop, what it shows, a pointer.

The panel table is ``docs/_showcase.py``; the gallery's table and each tutorial's header are
printed from it. Pages are frozen, so this reads their frozen output: a stale page (its
``.qmd`` unchanged since the table was) fails here until its ``docs/_freeze`` folder is
deleted and the page re-rendered. No GPU needed.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CROP_KB = 32  # each crop is a small JPEG (most are under 20 KB; the busiest about 26)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


panels = _load("docs_showcase", DOCS / "_showcase.py")
if str(ROOT / "examples") not in sys.path:  # the showcase's _common helper sits next to it
    sys.path.insert(0, str(ROOT / "examples"))
showcase = _load("showcase_panels", ROOT / "examples" / "showcase.py")
PAGES = sorted({page for panel in panels.PANELS.values() for _, page in panel.tutorials})


def _frozen(page: str) -> str:
    """The markdown a page's cells produced, from its frozen output."""
    path = DOCS / "_freeze" / page / "execute-results" / "html.json"
    assert path.exists(), f"{page} has no frozen output: render it"
    return json.loads(path.read_text())["result"]["markdown"]


def test_the_table_covers_every_showcase_panel_and_names_real_tutorials():
    assert sorted(panels.PANELS) == sorted(name for _, name in showcase.PANELS)
    for panel in panels.PANELS.values():
        assert panel.verb in ("hover", "click", "drag", "use the controls in"), panel.verb
    for page in PAGES:
        assert (DOCS / "tutorials" / f"{page}.qmd").exists(), page


@pytest.mark.parametrize("page", PAGES)
def test_a_tutorial_with_a_panel_opens_with_its_crops(page):
    source = (DOCS / "tutorials" / f"{page}.qmd").read_text()
    assert f'header("{page}")' in source
    # The header comes before the first section.
    assert source.index(f'header("{page}")') < source.index("\n## ")
    shown = _frozen(f"tutorials/{page}")
    names = panels.panels_for(page)
    for name in names:
        n = panels.number(name)
        crop = DOCS / "media" / panels.crop_name(n)
        assert crop.exists(), f"{crop.name} is missing: run scripts/render_showcase.py"
        assert crop.stat().st_size < CROP_KB * 1024, f"{crop.name} is over {CROP_KB} KB"
        assert f"../media/{crop.name}" in shown
        assert f"**Showcase panel {n:02d}:** {panels.PANELS[name].shows}." in shown
    assert f"layout-ncol={len(names)}}}" in shown  # one column per panel
    assert f"`{panels.RUN}`, then {panels.try_it(names)}," in shown
    assert "../gallery.qmd#showcase" in shown


def test_tutorials_without_a_panel_have_no_header():
    for qmd in (DOCS / "tutorials").glob("*.qmd"):
        if qmd.stem not in PAGES:
            assert "_showcase" not in qmd.read_text(), qmd.name


def test_only_the_panels_a_tutorial_shows_are_cropped():
    crops = {p.name for p in (DOCS / "media").glob("showcase-*.jpg")}
    assert crops == {panels.crop_name(panels.number(name)) for name in panels.used_panels()}


def test_the_gallery_table_comes_from_the_same_panels():
    assert "gallery_table()" in (DOCS / "gallery.qmd").read_text()
    shown = _frozen("gallery")
    for name, (shows, tutorials, _) in panels.PANELS.items():
        n = panels.number(name)
        row = next((line for line in shown.splitlines() if line.startswith(f"| {n:02d} ")), None)
        assert row is not None, f"the gallery has no row for panel {n:02d} ({name})"
        assert shows in row
        for name, page in tutorials:
            assert f"[{name}](tutorials/{page}.qmd)" in row
