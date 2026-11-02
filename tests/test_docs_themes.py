"""The Tutorials menu and the tutorials index list the same pages, grouped by theme.

The table is ``docs/_themes.py``; the menu in ``docs/_quarto.yml`` is generated from it
(``python docs/_themes.py``) and the index prints its lists from it. A tutorial added without
a theme, or a menu or index out of step with the table, fails here. No GPU needed.
"""

import re

import yaml
from conftest import DOCS, load_module

themes = load_module("docs_themes", DOCS / "_themes.py")


def _files():
    return sorted(p.stem for p in (DOCS / "tutorials").glob("*.qmd") if p.stem != "index")


def _menu():
    """The Tutorials menu as {theme: [pages]}, from the real YAML."""
    quarto = yaml.safe_load((DOCS / "_quarto.yml").read_text())
    (menu,) = [m["menu"] for m in quarto["website"]["navbar"]["left"] if m["text"] == "Tutorials"]
    assert menu[0] == {"text": "Overview", "href": "tutorials/index.qmd"}
    grouped, current = {}, None
    for entry in menu[1:]:
        if entry["text"] == "---":
            continue
        if "href" not in entry:
            current = grouped.setdefault(entry["text"], [])
        else:
            current.append(entry["href"].removeprefix("tutorials/").removesuffix(".qmd"))
    return grouped


def test_every_tutorial_is_in_exactly_one_theme():
    listed = themes.pages()
    assert len(listed) == len(set(listed)), "a tutorial is in two themes"
    assert sorted(listed) == _files(), "tutorials/*.qmd and THEMES disagree: add it to a theme"


def test_every_theme_has_tutorials():
    assert all(themes.THEMES.values())


def test_menu_is_generated_from_themes():
    text = (DOCS / "_quarto.yml").read_text()
    block = text.split(themes.BEGIN + "\n")[1].split(themes.END + "\n")[0]
    assert block == themes.menu_block(), "run: python docs/_themes.py"


def test_menu_groups_match_themes():
    expected = {t: [x.page for x in ts] for t, ts in themes.THEMES.items()}
    menu = _menu()
    assert menu == expected
    assert list(menu) == list(expected)  # the same order


def test_index_lists_the_same_pages_in_the_same_order():
    text = (DOCS / "tutorials" / "index.qmd").read_text()
    assert "index_lists()" in text, "the index must print its lists from _themes.py"
    out = _printed(themes.index_lists)
    grouped, current = {}, None
    for line in out.splitlines():
        if line.startswith("### "):
            current = grouped.setdefault(line[4:], [])
        elif m := re.match(r"\| \[.+?\]\((.+?)\.qmd\) \|", line):
            current.append(m[1])
    assert grouped == {t: [x.page for x in ts] for t, ts in themes.THEMES.items()}


def _printed(fn):
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue()


def test_index_keeps_every_blurb():
    out = _printed(themes.index_lists)
    for ts in themes.THEMES.values():
        for t in ts:
            assert t.blurb in out


def test_whats_next_lists_every_theme_with_its_first_page():
    assert set(themes.THEME_BLURBS) == set(themes.THEMES), "a blurb for a theme that is not there"
    out = _printed(themes.whats_next)
    for theme, ts in themes.THEMES.items():
        assert f"[{theme}](tutorials/index.qmd#" in out
        assert themes.THEME_BLURBS[theme] in out
        assert f"[{ts[0].label}](tutorials/{ts[0].page}.qmd)" in out
    assert "whats_next()" in (DOCS / "getting-started.qmd").read_text()
