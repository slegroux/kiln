"""quartodoc renderer for Kiln: one reference page per section.

A section is a ``kind: page`` with a ``summary`` and the section's names as its
contents (see ``quartodoc:`` in ``_quarto.yml``). Compared with quartodoc's markdown
renderer this one

- writes the page title once (in front matter), with every name at level 2 (so Quarto search and the
  page outline list each name);
- writes an index with one entry per section page and a link to every name on it;
- shows each section page as one sidebar entry, not a section holding one link.
"""

from pathlib import Path

from plum import dispatch
from quartodoc import MdRenderer, layout
from quartodoc.autosummary import Builder


def _names(page):
    """Yield every documented name (Doc) on a page."""
    for item in page.contents:
        if isinstance(item, layout.Interlaced):
            yield from item.contents
        else:
            yield item


class Renderer(MdRenderer):
    style = "kiln"

    @dispatch
    def render(self, el: layout.Page):
        if not el.summary:
            return super().render(el)
        # The title goes in front matter so Quarto shows it once and the <title> reads
        # "<Section> - Kiln"; the names then sit at level 2.
        head = f'---\ntitle: "{el.summary.name}"\n---\n\n{el.summary.desc}'
        with self._increment_header():
            body = [self.render(item) for item in el.contents]
        return "\n\n".join([head, *body])

    @dispatch
    def summarize(self, el: layout.Section):
        pages = [c for c in el.contents if isinstance(c, layout.Page) and c.summary]
        if len(pages) != 1 or len(el.contents) != 1:
            return super().summarize(el)
        page = pages[0]
        links = " · ".join(
            f"[`{doc.name}`]({page.path}.qmd#{doc.anchor})" for doc in _names(page)
        )
        return f"## [{page.summary.name}]({page.path}.qmd)\n\n{page.summary.desc}\n\n{links}"


_write_index = Builder.write_index


def _titled_index(self, blueprint):
    """Give the index its title in front matter too."""
    path = Path(_write_index(self, blueprint))
    text = path.read_text()
    path.write_text(f'---\ntitle: "{self.title}"\n---\n' + text.split("\n", 1)[1])
    return str(path)


Builder.write_index = _titled_index

_generate_sidebar = Builder._generate_sidebar


def _flat_sidebar(self, blueprint, options=None):
    """Turn each section that holds one page link into a plain link entry."""
    side = _generate_sidebar(self, blueprint, options)
    for sidebar in side["website"]["sidebar"]:
        sidebar["contents"] = [
            {"text": c["section"], "href": c["contents"][0]}
            if isinstance(c, dict) and len(c.get("contents", [])) == 1
            and isinstance(c["contents"][0], str)
            else c
            for c in sidebar.get("contents", [])
        ]
    return side


Builder._generate_sidebar = _flat_sidebar
