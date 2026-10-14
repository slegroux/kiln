"""The rendered gallery is a grid of tiles: each a lazy video (or a still), badged and filtered.

``docs/_gallery.lua`` builds the tiles from the cards in ``docs/gallery.qmd`` at render time and
``docs/assets/gallery.js`` plays, filters and opens them. These tests read the rendered page,
``docs/_site/gallery.html``, and skip when the docs have not been rendered
(``scripts/docs_publish.sh --render``). No GPU needed.
"""

from html.parser import HTMLParser
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
SITE = DOCS / "_site"
PAGE = SITE / "gallery.html"
# The examples whose scene draws a kiln.Gui panel.
GUI_SOURCES = {"09_gui.py", "20_gui_synth.py"}


class _Node:
    def __init__(self, tag, attrs, parent):
        self.tag, self.attrs, self.parent, self.children = tag, dict(attrs), parent, []
        self.classes = set((self.attrs.get("class") or "").split())

    def walk(self):
        yield self
        for child in self.children:
            if not isinstance(child, str):  # text
                yield from child.walk()

    def find_all(self, tag=None, cls=None):
        return [
            n
            for n in self.walk()
            if (tag is None or n.tag == tag) and (cls is None or cls in n.classes)
        ]

    def text(self):
        return "".join(c if isinstance(c, str) else c.text() for c in self.children)


class _Tree(HTMLParser):
    VOID = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "source",
        "track",
        "wbr",
    }

    def __init__(self):
        super().__init__()
        self.root = self.node = _Node("#root", [], None)

    def handle_starttag(self, tag, attrs):
        node = _Node(tag, attrs, self.node)
        self.node.children.append(node)
        if tag not in self.VOID:
            self.node = node

    def handle_startendtag(self, tag, attrs):
        self.node.children.append(_Node(tag, attrs, self.node))

    def handle_endtag(self, tag):
        node = self.node
        while node is not None and node.tag != tag:
            node = node.parent
        if node is not None and node.parent is not None:
            self.node = node.parent

    def handle_data(self, data):
        self.node.children.append(data)


@pytest.fixture(scope="module")
def page():
    if not PAGE.exists():
        pytest.skip("docs not rendered: run scripts/docs_publish.sh --render")
    tree = _Tree()
    tree.feed(PAGE.read_text(encoding="utf-8"))
    return tree.root


@pytest.fixture(scope="module")
def tiles(page):
    cards = page.find_all("section", "gallery-card")
    assert len(cards) >= 30, f"only {len(cards)} gallery cards"
    return cards


def _title(card):
    (h3,) = card.find_all("h3")
    return h3.text().strip()


def _badges(card):
    return {b.text().strip() for b in card.find_all("span", "gallery-badge")}


def _media(card):
    return [c for c in card.children if not isinstance(c, str) and "gallery-media" in c.classes]


def test_every_card_is_a_tile_with_lazy_media_and_its_poster(tiles):
    for card in tiles:
        name = _title(card)
        assert "data-tags" in card.attrs, f"{name}: not a tile (no data-tags)"
        (media,) = _media(card) or [None]
        assert media is not None, f"{name}: no .gallery-media cell"
        videos = media.find_all("video")
        if videos:
            (video,) = videos
            assert video.attrs.get("preload") == "none", (
                f"{name}: the video loads before it is on screen"
            )
            for attr in ("muted", "loop", "playsinline"):
                assert attr in video.attrs, f"{name}: the tile video is not {attr}"
            assert "autoplay" not in video.attrs and "controls" not in video.attrs, name
            assert "gallery-video" in video.classes, name
            poster = video.attrs.get("poster", "")
            assert poster and (SITE / poster).is_file(), f"{name}: no poster file {poster!r}"
            (source,) = video.find_all("source")
            assert (SITE / source.attrs["src"]).is_file(), f"{name}: no video file"
        else:
            # A still figure: its picture is the tile (none today; test_every_tile_is_a_video).
            (img,) = media.find_all("img")
            assert (SITE / img.attrs["src"]).is_file(), f"{name}: no picture {img.attrs['src']!r}"


def test_every_tile_is_a_video(tiles):
    """Everything on the gallery moves, so every tile is a video (no still is allowed)."""
    stills = [_title(c) for c in tiles if not _media(c)[0].find_all("video")]
    assert not stills, f"stills among the tiles: {stills}"


def test_sound_tiles_have_a_sound_badge(tiles):
    sounding = [c for c in tiles if any("data-sound" in v.attrs for v in c.find_all("video"))]
    assert len(sounding) >= 7
    for card in tiles:
        has_sound = card in sounding
        assert ("Sound" in _badges(card)) == has_sound, (
            f"{_title(card)}: Sound badge but no sound, or the reverse"
        )
        assert ("sound" in card.attrs["data-tags"].split()) == has_sound, _title(card)


def test_remix_tiles_have_a_remix_badge_and_a_credit(tiles):
    remixes = [c for c in tiles if "remix" in c.classes]
    assert len(remixes) == 9
    for card in tiles:
        name, is_remix = _title(card), card in remixes
        assert ("Remix" in _badges(card)) == is_remix, (
            f"{name}: Remix badge on a non-remix, or missing"
        )
        assert ("remixes" in card.attrs["data-tags"].split()) == is_remix, name
        if is_remix:
            (credit,) = card.find_all("div", "remix-credit")
            # Three credits name a source with no link to give (item 1 of the one-gallery plan).
            assert credit.text().strip().startswith("Remix of "), name


def test_gui_badge_marks_the_scenes_with_a_panel(tiles):
    for card in tiles:
        sources = {a.attrs.get("href", "").rsplit("/", 1)[-1] for a in card.find_all("a")}
        assert ("GUI" in _badges(card)) == bool(sources & GUI_SOURCES), _title(card)


def test_every_tile_falls_under_a_filter(page, tiles):
    (bar,) = page.find_all("div", "gallery-filters")
    buttons = bar.find_all("button", "gallery-filter")
    keys = [b.attrs["data-filter"] for b in buttons]
    assert keys == ["all", "agents", "sound", "graphics", "interaction", "remixes"]
    assert [b.attrs["aria-pressed"] for b in buttons] == ["true"] + ["false"] * 5
    for card in tiles:
        tags = card.attrs["data-tags"].split()
        assert tags and set(tags) <= set(keys[1:]), f"{_title(card)}: tags {tags} are not filters"
    counts = {
        b.attrs["data-filter"]: int(b.find_all("span", "gallery-filter-count")[0].text())
        for b in buttons
    }
    assert counts["all"] == len(tiles)
    for key in keys[1:]:
        assert counts[key] == sum(key in c.attrs["data-tags"].split() for c in tiles), key


def test_theme_sections_keep_their_anchors(page, tiles):
    themes = {s.attrs["id"]: s for s in page.find_all("section", "gallery-theme")}
    assert list(themes) == [
        "agents",
        "sound",
        "graphics",
        "interaction",
    ]  # gallery.html#sound still lands
    for card in tiles:
        node = card.parent
        while node is not None and "gallery-theme" not in node.classes:
            node = node.parent
        assert node is not None and node.attrs["id"] == card.attrs["data-tags"].split()[0], _title(
            card
        )
    (showcase,) = [s for s in page.find_all("section") if s.attrs.get("id") == "showcase"]
    assert "gallery-card" not in showcase.classes and "gallery-theme" not in showcase.classes


def test_gallery_js_is_included(page):
    scripts = [s.attrs.get("src", "") for s in page.find_all("script")]
    assert "assets/gallery.js" in scripts
    assert (SITE / "assets" / "gallery.js").is_file()
    assert any("kiln-gallery-js" in s.text() for s in page.find_all("script")), (
        "no first-paint class"
    )
