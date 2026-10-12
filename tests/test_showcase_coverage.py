"""The showcase covers every tutorial and every theme, and its grid has no holes.

The tutorials and their themes are ``docs/_themes.py``; the panels and the tutorials that
teach them are ``docs/_showcase.py``. A tutorial with no panel, or a theme none of whose
tutorials has one, fails here. No GPU needed.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


themes = _load("docs_themes", DOCS / "_themes.py")
panels = _load("docs_showcase_coverage", DOCS / "_showcase.py")
if str(ROOT / "examples") not in sys.path:  # the showcase's _common helper sits next to it
    sys.path.insert(0, str(ROOT / "examples"))
showcase = _load("showcase_coverage", ROOT / "examples" / "showcase.py")

TAUGHT = {page for panel in panels.PANELS.values() for _, page in panel.tutorials}


def test_every_tutorial_has_a_showcase_panel():
    missing = [page for page in themes.pages() if page not in TAUGHT]
    assert missing == [], f"tutorials with no showcase panel: {missing}"


def test_every_theme_has_a_showcase_panel():
    missing = [
        theme
        for theme, tutorials in themes.THEMES.items()
        if not any(t.page in TAUGHT for t in tutorials)
    ]
    assert missing == [], f"themes with no showcase panel: {missing}"


def test_the_showcase_grid_has_no_empty_cells():
    # Every panel but the wide sound row is in the grid, and the grid's rows are full.
    grid = len(showcase.PANELS) - 1
    assert showcase.SOUND == grid
    assert grid == showcase.COLS * showcase.ROWS, (
        f"{grid} panels leave {showcase.COLS * showcase.ROWS - grid} empty cells "
        f"in a {showcase.COLS} x {showcase.ROWS} grid"
    )
