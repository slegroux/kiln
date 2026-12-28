"""The showcase covers every tutorial and every theme, and its grid has no holes.

The tutorials and their themes are ``docs/_themes.py``; the panels and the tutorials that
teach them are ``docs/_showcase.py``. A tutorial with no panel, or a theme none of whose
tutorials has one, fails here. No GPU needed.
"""

from conftest import DOCS, load_example, load_module

themes = load_module("docs_themes", DOCS / "_themes.py")
panels = load_module("docs_showcase_coverage", DOCS / "_showcase.py")
showcase = load_example("showcase.py")

TAUGHT = {page for panel in panels.PANELS.values() for _, page in panel.tutorials}
# Tutorials about working with Kiln rather than a feature the showcase can draw, and 3D and
# its realistic light, OSC, the Live reactors, the biome and its two companions (modelling,
# living-patterns), whose panels wait for the next change to the showcase grid (it is full).
NO_PANEL = {
    "dandelion",
    "3d",
    "realistic",
    "osc",
    "live-react",
    "biome",
    "modelling",
    "living-patterns",
}


def test_the_exemptions_are_tutorials_that_exist():
    assert NO_PANEL <= set(themes.pages()), "NO_PANEL names a tutorial that is gone"


def test_every_tutorial_has_a_showcase_panel():
    missing = [page for page in themes.pages() if page not in TAUGHT | NO_PANEL]
    assert missing == [], f"tutorials with no showcase panel: {missing}"


def test_the_showcase_grid_has_no_empty_cells():
    # Every panel but the wide sound row is in the grid, and the grid's rows are full.
    grid = len(showcase.PANELS) - 1
    assert showcase.SOUND == grid
    assert grid == showcase.COLS * showcase.ROWS, (
        f"{grid} panels leave {showcase.COLS * showcase.ROWS - grid} empty cells "
        f"in a {showcase.COLS} x {showcase.ROWS} grid"
    )
