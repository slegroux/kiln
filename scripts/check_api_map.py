"""Checks the openFrameworks mapping page and the API reference against ``kiln``.

Three checks, run with ``uv run python scripts/check_api_map.py``:

1. Every Kiln name in the tables of ``docs/of-to-kiln.qmd`` exists in ``kiln``.
2. Every name in ``kiln.__all__`` and every public name defined in
   ``kiln.testing`` appears in those tables.
3. Every one of those names is listed in a quartodoc section of
   ``docs/_quarto.yml``, so the API reference covers the whole public API.

It prints ``0 missing`` and exits 0 on success, or lists the gaps and exits 1.
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import kiln
import kiln.testing

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "of-to-kiln.qmd"
QUARTO = ROOT / "docs" / "_quarto.yml"

CODE_SPAN = re.compile(r"`([^`]+)`")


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
    obj = kiln.testing if path[0] == "testing" else kiln
    for part in path[1:] if path[0] == "testing" else path:
        obj = getattr(obj, part)
    return obj


def public_names() -> dict[str, str]:
    """Maps every public name to its top-level key: ``X`` or ``testing.X``."""
    names = {n: n for n in kiln.__all__}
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
        if m and not line.lstrip().startswith("- title"):
            found.add(m.group(1))
    return found


def main() -> int:
    problems: list[str] = []
    mapped: set[str] = set()
    for name in table_names(PAGE.read_text()):
        bare = re.sub(r"\(.*\)$", "", name).removeprefix("kiln.")
        try:
            resolve(name)
        except AttributeError:
            problems.append(f"in the table but not in kiln: {name}")
            continue
        head = bare.split(".")
        mapped.add(f"testing.{head[1]}" if head[0] == "testing" and len(head) > 1 else head[0])

    public = public_names()
    documented = quartodoc_names(QUARTO.read_text())
    for name in sorted(public):
        if name not in mapped:
            problems.append(f"public but not in the oF table: {name}")
        if name not in documented:
            problems.append(f"public but not in a quartodoc section of _quarto.yml: {name}")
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
    print(f"checked {len(public)} public names")
    print("0 missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
