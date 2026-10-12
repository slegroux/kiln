"""The API reference is one page per quartodoc section, and its index links every name.

No GPU needed. Skipped where the ``docs`` group (quartodoc) is not installed.
"""

import json
import re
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


@pytest.fixture
def builder(monkeypatch):
    """A quartodoc Builder for ``_quarto.yml``, with docs/_renderer.py's patches undone afterwards.

    quartodoc imports ``_renderer`` from the cwd, and that import patches ``Builder`` for the
    whole process; restore it (and forget the module and its style) so nothing else sees the patch.
    """
    import sys

    from quartodoc.autosummary import Builder
    from quartodoc.renderers.base import Renderer

    saved = Builder.write_index, Builder._generate_sidebar
    monkeypatch.chdir(DOCS)
    monkeypatch.syspath_prepend(str(DOCS))
    try:
        yield Builder.from_quarto_config(str(DOCS / "_quarto.yml"))
    finally:
        Builder.write_index, Builder._generate_sidebar = saved
        sys.modules.pop("_renderer", None)
        Renderer._registry.pop("kiln", None)


def _blueprint(builder):
    from quartodoc import blueprint

    return blueprint(builder.layout, parser=builder.parser)


def _index(builder) -> str:
    """The reference index quartodoc would write, built without touching docs/."""
    return builder.renderer.summarize(_blueprint(builder))


def test_index_links_every_name_on_its_section_page(builder):
    index = _index(builder)
    missing = []
    for path, names in _pages():
        assert f"({path}.qmd)" in index, f"index has no row for {path}"
        for name in names:
            if f"({path}.qmd#kiln.{name})" not in index:
                missing.append(f"{path}#{name}")
    assert not missing, f"names missing from the reference index: {missing}"


def _sidebar_hrefs(entries):
    for entry in entries:
        if isinstance(entry, str):
            yield entry
        elif "contents" in entry:
            yield from _sidebar_hrefs(entry["contents"])
        else:
            yield entry["href"]


def test_generated_sidebar_is_flat(builder):
    """One {text, href} entry per section page, not a section holding one link."""
    side = builder._generate_sidebar(_blueprint(builder))
    (sidebar,) = [s for s in side["website"]["sidebar"] if s.get("id") == builder.dir]
    entries = [e for e in sidebar["contents"] if not isinstance(e, str)]
    titles = {s["title"]: s["contents"][0]["path"] for s in CONFIG["sections"]}
    assert [e for e in entries if set(e) != {"text", "href"}] == [], "nested entries"
    assert {e["text"]: e["href"] for e in entries} == {
        t: f"reference/{p}.qmd" for t, p in titles.items()
    }


def test_generated_index_has_one_title(builder, tmp_path):
    builder.dir = str(tmp_path)
    text = Path(builder.write_index(_blueprint(builder))).read_text()
    assert text.startswith("---\ntitle: "), "title missing from the front matter"
    assert not [ln for ln in text.splitlines() if ln.startswith("# ")], "a second H1"


def test_committed_sidebar_matches_the_sections():
    sidebar = yaml.safe_load((DOCS / "_sidebar.yml").read_text())
    hrefs = set(_sidebar_hrefs(sidebar["website"]["sidebar"][0]["contents"]))
    assert hrefs == {"reference/index.qmd"} | {f"reference/{p}.qmd" for p, _ in _pages()}


def test_objects_inventory_points_at_section_pages():
    pages = {path for path, _ in _pages()}
    items = json.loads((DOCS / "objects.json").read_text())["items"]
    seen = set()
    for item in items:
        page = item["uri"].split("#")[0].removeprefix("reference/").removesuffix(".html")
        if page != "index":
            assert page in pages, f"{item['name']} -> {item['uri']} is not a section page"
            seen.add(page)
    assert seen == pages, f"sections with no entry in objects.json: {pages - seen}"


def _rendered_pages(builder):
    """Yields (page path, rendered text) for every section page, in memory."""
    for section in _blueprint(builder).sections:
        for page in section.contents:
            yield page.path, builder.renderer.render(page)


def _anchors(text):
    return re.findall(r"\{ ?#([^ }]+)", text)


def test_no_name_is_documented_in_two_sections(builder):
    names = [n for _, ns in _pages() for n in ns]
    assert len(names) == len(set(names)), {n for n in names if names.count(n) > 1}
    where = {}
    for path, text in _rendered_pages(builder):
        for anchor in _anchors(text):
            where.setdefault(anchor, []).append(path)
    twice = {a: p for a, p in where.items() if len(p) > 1}
    assert not twice, f"anchors on more than one page: {twice}"


def test_reference_page_links_have_anchors(builder):
    """Every in-page ](#x) link in a generated section page has a matching { #x }."""
    broken = []
    for path, text in _rendered_pages(builder):
        anchors = set(_anchors(text))
        broken += [f"{path}: #{a}" for a in re.findall(r"\]\(#([^)]+)\)", text) if a not in anchors]
    assert not broken, broken
