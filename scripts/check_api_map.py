"""Checks the openFrameworks mapping page and the API reference against ``kiln``.

Three checks, run with ``uv run python scripts/check_api_map.py``:

1. Every Kiln name in the tables of ``docs/of-to-kiln.qmd`` exists in ``kiln``.
2. Every name in ``kiln.__all__`` and the lazy sound names, every public name defined in
   ``kiln.testing``, every name in ``kiln.typing.__all__`` and every name in
   ``kiln.agents.__all__`` appears in those tables, and so
   does every public method, property and attribute of the ``kiln.agents`` classes
   (``agents.Population.sense``, ``agents.Tree.draw``, ``agents.Senses.count`` ...).
3. Every one of those names, except the members of the ``kiln.agents`` classes (which
   are documented on their class's page), is listed in a quartodoc section of
   ``docs/_quarto.yml``, so the API reference covers the whole public API.

It prints ``0 missing`` and exits 0 on success, or lists the gaps and exits 1.
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import kiln
import kiln.agents
import kiln.testing
import kiln.typing

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rename_api import doc_names  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "of-to-kiln.qmd"
QUARTO = ROOT / "docs" / "_quarto.yml"

CODE_SPAN = re.compile(r"`([^`]+)`")

# Until item 4 of the naming plan rewrites the docs, the pages and ``_quarto.yml`` still cite
# the old names of the rows ``scripts/rename_api.py`` has applied. The checkers read each one
# as its new name (and skip a removed one), so they keep guarding everything else. Item 4
# rewrites the docs and deletes this.
PENDING_DOCS = doc_names()
SPAN_HEAD = re.compile(
    r"^((?:kiln\.)?(?:testing\.|typing\.|agents\.)?)([A-Za-z_][\w.]*)(.*)$", re.S
)


def current(name: str) -> str:
    """Returns a cited name with an applied rename's old name read as the new one.

    A removed name comes back empty. Only the head of a span is translated, as in
    ``kiln.circle(x, y, r)`` -> ``kiln.circle(x, y, r)``.
    """
    m = SPAN_HEAD.match(name)
    if not m:
        return name
    head, dotted, tail = m.groups()
    parts = dotted.split(".")
    for k in (2, 1):
        key = ".".join(parts[:k])
        if len(parts) >= k and key in PENDING_DOCS:
            if not PENDING_DOCS[key]:
                return ""
            parts = PENDING_DOCS[key].split(".") + parts[k:]
            break
    if len(parts) > 1 and PENDING_DOCS.get(parts[0]):
        parts[0] = PENDING_DOCS[parts[0]]
    return head + ".".join(parts) + tail


# Attributes that agents' instances hold (set in ``__init__``, so not found on the class).
AGENT_ATTRIBUTES = {
    "Population": ("pos", "vel", "kind", "kinds", "intent", "dim", "senses"),
    "Senses": ("radius", "fov"),
    "Field": ("shape", "extent", "cell", "edge"),
    "FlowField": ("shape", "extent", "cell", "edge"),
    "Genome": ("pop",),
    "Brains": ("layers", "activation", "output"),
    "Tree": ("pop", "root"),
}


def table_names(text: str) -> list[str]:
    """Returns every code span in the ``Kiln`` column of the page's tables."""
    names: list[str] = []
    column = None
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            column = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if column is None:
            column = cells.index("Kiln") if "Kiln" in cells else -1
            continue
        if column < 0 or set("".join(cells)) <= set("-: "):
            continue
        if column < len(cells):
            names += CODE_SPAN.findall(cells[column])
    return names


def resolve(dotted: str):
    """Looks a table name up in ``kiln``. Raises AttributeError if it is missing."""
    path = re.sub(r"\(.*\)$", "", dotted).removeprefix("kiln.").split(".")
    if path[0] in ("testing", "typing", "agents"):
        obj = getattr(kiln, path[0])
        path = path[1:]
    else:
        obj = kiln
    for i, part in enumerate(path):
        try:
            obj = getattr(obj, part)
        except RuntimeError:  # a ``kiln.window`` property, which needs a running App
            obj = inspect.getattr_static(obj, part)
        except AttributeError:
            # An instance attribute of an agents class, such as ``Population.pos``.
            if i == 1 and part in AGENT_ATTRIBUTES.get(path[0], ()):
                return part
            raise
    return obj


def agents_members() -> list[str]:
    """Every public member of the ``kiln.agents`` classes, as ``agents.Class.member``."""
    found = []
    for name in kiln.agents.__all__:
        cls = getattr(kiln.agents, name)
        if not inspect.isclass(cls) or name == "Status":
            continue
        members = [n for n in vars(cls) if not n.startswith("_")]
        found += [f"agents.{name}.{n}" for n in (*members, *AGENT_ATTRIBUTES.get(name, ()))]
    return found


def public_names() -> dict[str, str]:
    """Maps every public name to its key: ``X``, ``testing.X``, ``typing.X`` or ``agents.X``."""
    lazy = (*kiln._SOUND_NAMES, *kiln._EFFECT_NAMES)
    names = {n: n for n in (*kiln.__all__, *lazy)}
    names.update({f"agents.{n}": f"agents.{n}" for n in kiln.agents.__all__})
    names.update({f"typing.{n}": f"typing.{n}" for n in kiln.typing.__all__})
    for n, obj in vars(kiln.testing).items():
        owned = getattr(obj, "__module__", None) == "kiln.testing"
        if not n.startswith("_") and owned and (inspect.isclass(obj) or inspect.isfunction(obj)):
            names[f"testing.{n}"] = f"testing.{n}"
    return names


def quartodoc_names(text: str) -> set[str]:
    """Returns the names listed in the quartodoc ``sections`` of ``_quarto.yml``."""
    block = text.split("\nquartodoc:", 1)[1]
    found = set()
    for line in block.splitlines():
        m = re.match(r"\s+- (?:name: )?([\w.]+)\s*$", line)
        if m and not line.lstrip().startswith("- title") and (name := current(m.group(1))):
            found.add(name)
    return found


def main() -> int:
    problems: list[str] = []
    mapped: set[str] = set()
    for name in filter(None, map(current, table_names(PAGE.read_text()))):
        bare = re.sub(r"\(.*\)$", "", name).removeprefix("kiln.")
        try:
            resolve(name)
        except AttributeError:
            problems.append(f"in the table but not in kiln: {name}")
            continue
        head = bare.split(".")
        if head[0] == "agents":
            mapped.update(".".join(head[:k]) for k in (2, 3) if len(head) >= k)
        else:
            sub = head[0] in ("testing", "typing") and len(head) > 1
            mapped.add(f"{head[0]}.{head[1]}" if sub else head[0])

    public = public_names()
    documented = quartodoc_names(QUARTO.read_text())
    for name in sorted(public):
        if name not in mapped:
            problems.append(f"public but not in the oF table: {name}")
        if name not in documented:
            problems.append(f"public but not in a quartodoc section of _quarto.yml: {name}")
    for name in agents_members():
        if name not in mapped:
            problems.append(f"public but not in the oF table: {name}")
    for name in sorted(documented - set(public)):
        # A method of a public class (``Vbo.draw_instanced``) may have a section of its own,
        # and so may a name in the ``kiln.sound`` module (``sound.note_to_freq``).
        head = name.split(".")[0]
        if "." in name and (head in public or head == "sound"):
            try:
                resolve(name)
                continue
            except AttributeError:
                pass
        problems.append(f"in a quartodoc section but not public: {name}")

    if problems:
        print("\n".join(problems))
        print(f"{len(problems)} missing")
        return 1
    print(f"checked {len(public) + len(agents_members())} public names")
    print("0 missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
