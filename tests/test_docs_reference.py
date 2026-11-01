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


CONVENTIONS = {"text": "Conventions", "href": "naming.qmd"}


def test_generated_sidebar_is_flat(builder):
    """Conventions, then one {text, href} entry per section page, not a section holding one link."""
    side = builder._generate_sidebar(_blueprint(builder))
    (sidebar,) = [s for s in side["website"]["sidebar"] if s.get("id") == builder.dir]
    assert sidebar["contents"][:2] == ["reference/index.qmd", CONVENTIONS]
    entries = [e for e in sidebar["contents"][2:] if not isinstance(e, str)]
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
    contents = sidebar["website"]["sidebar"][0]["contents"]
    assert contents[:2] == ["reference/index.qmd", CONVENTIONS], "run: quartodoc build"
    hrefs = set(_sidebar_hrefs(contents[2:]))
    assert hrefs == {f"reference/{p}.qmd" for p, _ in _pages()}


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


TAUGHT_IN = re.compile(r"^Taught in: (.+)$", re.MULTILINE)
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _heading_slugs(page):
    """The ids Quarto gives a page's headings: lower case, punctuation out, spaces to hyphens."""
    slugs = set()
    for line in page.read_text().splitlines():
        if line.startswith("#"):
            text = line.lstrip("#").strip().split(" {")[0]
            slugs.add(re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-"))
    return slugs


def test_every_page_has_taught_in(builder):
    """Each page's summary desc ends with a "Taught in:" line linking tutorials that exist.

    The line shows under the page's title and not on the index.
    """
    missing = []
    for section in CONFIG["sections"]:
        (page,) = section["contents"]
        found = TAUGHT_IN.search(page["summary"]["desc"])
        links = LINK.findall(found.group(1)) if found else []
        if not links:
            missing.append(page["path"])
        for _, href in links:
            file, _, fragment = href.partition("#")
            target = DOCS / "reference" / file
            assert target.is_file(), f"{page['path']}: Taught in links to a missing {href}"
            if fragment:
                assert fragment in _heading_slugs(target), (
                    f"{page['path']}: Taught in links to a missing heading {href}"
                )
    assert not missing, f"pages with no Taught in line: {missing}"
    for path, text in _rendered_pages(builder):
        body = text.split("---\n\n", 1)[1]
        assert body.startswith("Taught in: ["), f"{path}: Taught in is not under the title"
    assert "Taught in:" not in _index(builder)


def test_every_page_is_in_a_group(builder, monkeypatch):
    """GROUPS in _renderer.py lists every section page once; the index has a heading per group."""
    import _renderer

    grouped = [path for paths in _renderer.GROUPS.values() for path in paths]
    assert sorted(grouped) == sorted(path for path, _ in _pages())
    index = _index(builder)
    headings = [ln.removeprefix("## ") for ln in index.splitlines() if ln.startswith("## ")]
    assert headings == list(_renderer.GROUPS)
    assert index.count("\n### [") == len(grouped), "a section is not under its group"
    monkeypatch.setitem(_renderer.GROUPS, "Tools", _renderer.GROUPS["Tools"][:-1])
    with pytest.raises(ValueError, match="pages missing"):
        _index(builder)


def test_returns_rows_never_split(builder):
    """A return description that wraps onto a second line renders as one Returns row."""
    table = re.compile(r"### Returns[^\n]*\n\n((?:\|[^\n]*\n)+)")
    split = []
    for path, text in _rendered_pages(builder):
        for match in table.finditer(text + "\n"):
            lines = match.group(1).splitlines()[2:]  # past the header and its rule
            rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines]
            for first, second in zip(rows, rows[1:], strict=False):
                if first[1] == second[1] and not first[2].endswith("."):
                    split.append(f"{path}: {first[2][:40]}... | {second[2][:40]}")
    assert not split, f"Returns rows split in two: {split}"


def test_wrapped_tuple_return_keeps_the_tuple_type(builder):
    """A wrapped description of a tuple return is one row typed with the tuple, not its first part.

    ``Senses.nearest_of`` returns ``tuple[np.ndarray, np.ndarray]`` and documents the pair in one
    description that wraps: griffe hands each line one element of the tuple.
    """
    text = dict(_rendered_pages(builder))["agents"]
    section = text.split("nearest_of", 1)[1].split("### Returns", 1)[1]
    rows = [ln for ln in section.splitlines()[:6] if ln.startswith("|") and "ndarray" in ln]
    assert len(rows) == 1, rows
    assert "tuple" in rows[0] and "(index, distance)" in rows[0], rows[0]
