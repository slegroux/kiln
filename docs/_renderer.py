"""quartodoc renderer for Kiln: one reference page per section.

A section is a ``kind: page`` with a ``summary`` and the section's names as its
contents (see ``quartodoc:`` in ``_quarto.yml``). Compared with quartodoc's markdown
renderer this one

- writes the page title once (in front matter), with every name at level 2 (so Quarto search and the
  page outline list each name);
- writes a "Taught in:" line under the title, linking the tutorials that teach the page (the last
  line of the page's ``summary.desc``, which quartodoc's config schema leaves no other room for);
- writes an index grouped under the ``GROUPS`` headings, one entry per section page with a link to
  every name on it;
- shows each section page as one sidebar entry, not a section holding one link, with the
  hand-written Conventions page (``CONVENTIONS``) first, right after the index;
- shows, for a class made only by a call (``MADE_BY``), that call instead of its constructor;
- keeps a Google-style return description that wraps onto a second line as one Returns row.
"""

import json
import re
from pathlib import Path

from griffe import Docstring, DocstringReturn, DocstringSectionReturns
from plum import dispatch
from quartodoc import MdRenderer, layout
from quartodoc.autosummary import Builder

# The index's headings, each with its section pages (their ``path:``) in order. Every section page
# must be listed here, or the build fails, so a new section cannot silently drop off the index.
GROUPS = {
    "Start here": ["app", "events"],
    "Drawing": ["drawing", "style", "transforms", "3d", "custom-shapes", "text", "math"],
    "Images and GPU": ["images-and-textures", "video", "mesh-and-vbo", "shader", "post", "nca"],
    "Agents": [
        "agents",
        "steering",
        "behaviour-trees",
        "fields",
        "evolution",
        "rhythm-and-voices",
        "messages-and-minds",
    ],
    "Sound": ["sound", "drums", "effects", "midi"],
    "Tools": ["gui", "osc", "notebook", "testing"],
}

# The one hand-written reference page: first in the sidebar, after the index.
CONVENTIONS = {"text": "Conventions", "href": "naming.qmd"}

# Classes made only by a call, whose constructor takes Kiln's internals: the page shows the
# call that makes one instead of the constructor's signature.
MADE_BY = {"agents.TreeView": "Drone.tree_view(pop)"}

TAUGHT_IN = re.compile(r"^Taught in: .+$", re.MULTILINE)


def _names(page):
    """Yield every documented name (Doc) on a page."""
    for item in page.contents:
        if isinstance(item, layout.Interlaced):
            yield from item.contents
        else:
            yield item


def _split_desc(summary):
    """A page summary's desc without its "Taught in:" line, and that line.

    Raises ``ValueError`` when the desc has no such line or more than one, so the build fails
    instead of a page quietly going out without its tutorials.
    """
    found = TAUGHT_IN.findall(summary.desc)
    if len(found) != 1:
        raise ValueError(
            f"page {summary.name!r} in _quarto.yml needs exactly one 'Taught in:' line in its "
            f"summary desc, found {len(found)}"
        )
    return TAUGHT_IN.sub("", summary.desc).strip(), found[0]


def _join_wrapped_returns(rows, annotation=None):
    """One row per return: a wrapped Google-style description is one row, not one per line.

    griffe's Google parser starts a new return at every line of the ``Returns:`` block that is not
    indented further, and gives each line the function's return ``annotation`` (the i-th element of
    it when it is a tuple), so a description that wraps renders as two rows. Such rows have no name
    and no type of their own: join each onto the row before it, typed with the whole annotation.
    A row with a type written in the docstring (``type: description``) is a return of its own.
    """
    inherited = {id(annotation)}
    if getattr(annotation, "is_tuple", False):
        inherited |= {id(element) for element in annotation.slice.elements}
    joined = []
    for row in rows:
        previous = joined[-1] if joined else None
        wrapped = (
            previous is not None
            and not row.name
            and not previous.name
            and id(row.annotation) in inherited
            and id(previous.annotation) in inherited
        )
        if wrapped:
            previous.description = f"{previous.description.rstrip()} {row.description.lstrip()}"
            previous.annotation = annotation
        else:
            joined.append(
                DocstringReturn(
                    name=row.name,
                    description=row.description,
                    annotation=row.annotation,
                    value=row.value,
                )
            )
    return joined


class Renderer(MdRenderer):
    style = "kiln"

    @dispatch
    def signature(self, el: layout.Doc):
        if el.name in MADE_BY:
            return f"```python\n{MADE_BY[el.name]}  # makes an {el.name}\n```"
        return super().signature(el)

    @dispatch
    def render(self, el: layout.Page):
        if not el.summary:
            return super().render(el)
        # The title goes in front matter so Quarto shows it once and the <title> reads
        # "<Section> - Kiln"; the names then sit at level 2.
        desc, taught_in = _split_desc(el.summary)
        title = f"---\ntitle: {json.dumps(el.summary.name)}\n---"
        head = "\n\n".join(filter(None, [title, taught_in, desc]))
        with self._increment_header():
            body = [self.render(item) for item in el.contents]
        return "\n\n".join([head, *body])

    @dispatch
    def render(self, el: Docstring):  # noqa: F811 (plum overload)
        # Remember whose docstring this is, so a wrapped Returns description can be typed with
        # the function's return annotation (a tuple, when it returns several values).
        self._return_annotation = getattr(el.parent, "annotation", None)
        try:
            return super().render(el)
        finally:
            self._return_annotation = None

    @dispatch
    def render(self, el: DocstringSectionReturns):  # noqa: F811 (plum overload)
        rows = _join_wrapped_returns(el.value, getattr(self, "_return_annotation", None))
        return super().render(DocstringSectionReturns(rows, title=el.title))

    @dispatch
    def summarize(self, el: layout.Doc, path: str | None = None, shorten: bool = False):
        # A class's attributes are not given headings of their own, so a link to one
        # would point at an anchor that does not exist: show them as plain text.
        if el.obj.is_attribute:
            return self._summary_row(f"`{el.name}`", self.summarize(el.obj))
        return super().summarize(el, path, shorten)

    @dispatch
    def summarize(self, el: layout.Section):  # noqa: F811 (plum overload)
        pages = [c for c in el.contents if isinstance(c, layout.Page) and c.summary]
        if len(pages) != 1 or len(el.contents) != 1:
            return super().summarize(el)
        page = pages[0]
        desc, _ = _split_desc(page.summary)
        links = " · ".join(f"[`{doc.name}`]({page.path}.qmd#{doc.anchor})" for doc in _names(page))
        return f"### [{page.summary.name}]({page.path}.qmd)\n\n{desc}\n\n{links}"

    @dispatch
    def summarize(self, el: layout.Layout):  # noqa: F811 (plum overload)
        """The index: a ``##`` heading per group of ``GROUPS``, with its section pages in order."""
        sections = {}
        for section in el.sections:
            page = section.contents[0] if len(section.contents) == 1 else None
            if not isinstance(page, layout.Page):
                raise ValueError(f"section {section.title!r} is not one page")
            sections[page.path] = section
        grouped = [path for paths in GROUPS.values() for path in paths]
        missing = sorted(set(sections) - set(grouped))
        unknown = sorted(set(grouped) - set(sections))
        repeated = sorted({p for p in grouped if grouped.count(p) > 1})
        if missing or unknown or repeated:
            found = (("missing", missing), ("unknown", unknown), ("repeated", repeated))
            problems = [f"{what} {paths}" for what, paths in found if paths]
            raise ValueError(f"GROUPS in _renderer.py: pages {', '.join(problems)}")
        blocks = []
        for group, paths in GROUPS.items():
            blocks.append(f"## {group}")
            blocks += [self.summarize(sections[path]) for path in paths]
        return "\n\n".join(blocks)


_write_index = Builder.write_index


def _titled_index(self, blueprint):
    """Give the index its title in front matter too."""
    path = Path(_write_index(self, blueprint))
    text = path.read_text()
    path.write_text(f"---\ntitle: {json.dumps(self.title)}\n---\n" + text.split("\n", 1)[1])
    return str(path)


if not getattr(Builder.write_index, "_kiln", False):  # not twice if reloaded
    _titled_index._kiln = True
    Builder.write_index = _titled_index

_generate_sidebar = Builder._generate_sidebar


def _flat_sidebar(self, blueprint, options=None):
    """Turn each section that holds one page link into a plain link entry; Conventions first."""
    side = _generate_sidebar(self, blueprint, options)
    for sidebar in side["website"]["sidebar"]:
        contents = [
            {"text": c["section"], "href": c["contents"][0]}
            if isinstance(c, dict)
            and len(c.get("contents", [])) == 1
            and isinstance(c["contents"][0], str)
            else c
            for c in sidebar.get("contents", [])
        ]
        if sidebar.get("id") == self.dir:
            contents.insert(1, dict(CONVENTIONS))  # after the index link
        sidebar["contents"] = contents
    return side


if not getattr(Builder._generate_sidebar, "_kiln", False):
    _flat_sidebar._kiln = True
    Builder._generate_sidebar = _flat_sidebar
