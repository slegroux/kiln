"""The API reference is one page per quartodoc section, and its index links every name.

No GPU needed. Skipped where the ``docs`` group (quartodoc) is not installed.
"""

import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
pytest.importorskip("quartodoc")

DOCS = Path(__file__).resolve().parent.parent / "docs"
CONFIG = yaml.safe_load((DOCS / "_quarto.yml").read_text())["quartodoc"]


def _pages():
    """Yields (page path, [documented names]) for each section of ``_quarto.yml``."""
    for section in CONFIG["sections"]:
        (page,) = section["contents"]
        assert page["kind"] == "page", f"section {section['title']!r} is not one page"
        names = [c["name"] if isinstance(c, dict) else c for c in page["contents"]]
        yield page["path"], names


def _index() -> str:
    """The reference index quartodoc would write, built without touching docs/."""
    from quartodoc import blueprint
    from quartodoc.autosummary import Builder

    builder = Builder.from_quarto_config(str(DOCS / "_quarto.yml"))
    return builder.renderer.summarize(blueprint(builder.layout, parser=builder.parser))


def test_index_links_every_name_on_its_section_page(monkeypatch):
    monkeypatch.chdir(DOCS)  # quartodoc imports docs/_renderer.py from the cwd
    index = _index()
    missing = []
    for path, names in _pages():
        assert f"({path}.qmd)" in index, f"index has no row for {path}"
        for name in names:
            if f"({path}.qmd#kiln.{name})" not in index:
                missing.append(f"{path}#{name}")
    assert not missing, f"names missing from the reference index: {missing}"


def test_sidebar_has_one_entry_per_section_page():
    sidebar = yaml.safe_load((DOCS / "_sidebar.yml").read_text())
    text = json.dumps(sidebar)
    for path, _ in _pages():
        assert f"reference/{path}.qmd" in text, f"sidebar has no entry for {path}"


def test_objects_inventory_points_at_section_pages():
    pages = {path for path, _ in _pages()}
    items = json.loads((DOCS / "objects.json").read_text())["items"]
    for item in items:
        page = item["uri"].split("#")[0].removeprefix("reference/").removesuffix(".html")
        if page != "index":
            assert page in pages, f"{item['name']} -> {item['uri']} is not a section page"
