"""Checks the openFrameworks mapping page against ``kiln``.

Run with ``uv run python scripts/check_api_map.py``: every Kiln name in the tables of
``docs/of-to-kiln.qmd`` (the code spans of each table's ``Kiln`` column) must exist in
``kiln`` and be public (no part of the dotted name starts with ``_``). It prints ``0 missing``
and exits 0 on success, or lists the gaps and exits 1.

The page maps only the names with an openFrameworks counterpart. That every public name is
documented on one page of the API reference is ``tests/test_docs_reference.py``'s
``test_every_public_name_is_on_a_reference_page``.
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import kiln
import kiln.agents
import kiln.notebook
import kiln.testing
import kiln.typing

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "of-to-kiln.qmd"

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
    """Looks a table name up in ``kiln``. Raises AttributeError if it is missing or private."""
    path = re.sub(r"\(.*\)$", "", dotted).removeprefix("kiln.").split(".")
    if any(part.startswith("_") for part in path):
        raise AttributeError(f"private name: {dotted}")
    obj = kiln
    for part in path:
        try:
            obj = getattr(obj, part)
        except RuntimeError:  # a ``kiln.window`` property, which needs a running App
            obj = inspect.getattr_static(obj, part)
    return obj


def main() -> int:
    names = table_names(PAGE.read_text())
    problems: list[str] = []
    for name in names:
        try:
            resolve(name)
        except AttributeError:
            problems.append(f"in the table but not in kiln: {name}")

    if problems:
        print("\n".join(problems))
        print(f"{len(problems)} missing")
        return 1
    print(f"checked {len(names)} table names")
    print("0 missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
