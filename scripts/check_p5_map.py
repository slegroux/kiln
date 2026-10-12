"""Checks that every Kiln name on the p5.js page exists in ``kiln``.

Run with ``uv run python scripts/check_p5_map.py``. It reads ``docs/p5js-to-kiln.qmd`` and
checks the code spans outside fenced code:

1. Every table on the page has a ``Kiln`` column, so a typo in a header can't hide a table.
2. Every code span in the ``Kiln`` column. A span is a Kiln name when it starts with
   ``kiln.`` or ``testing.``, or with a class of ``kiln`` (``App.draw``, ``Fbo.begin``), and
   must then exist in ``kiln``. Otherwise it must be plain Python, a builtin (``range``) or a
   name in one of the modules in ``PYTHON`` (``np.interp``), and must exist there. Any other
   span is reported, so a Kiln name misspelled without its prefix is caught too.
3. Every code span in the prose, tables included, that starts with a class of ``kiln``
   (``App.update``, ``Image.update``), and every ``kiln.`` name anywhere inside a span,
   arguments included (the ``kiln.Key.LEFT`` of ``kiln.get_key_pressed(kiln.Key.LEFT)``).

It prints ``0 unknown names`` and exits 0 on success, or lists the unknown names and exits 1.
The reverse check, that every public name is mapped, is ``scripts/check_api_map.py``'s; this
page maps only the names a p5.js user reaches for.
"""

from __future__ import annotations

import builtins
import importlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_api_map import CODE_SPAN, current, resolve, table_names  # noqa: E402

import kiln  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "p5js-to-kiln.qmd"

# Python modules a span in the Kiln column may name instead of Kiln, by the name the page
# uses (``np.interp``).
PYTHON = {
    "np": "numpy",
    "math": "math",
    "random": "random",
    "time": "time",
    "json": "json",
    "pathlib": "pathlib",
}

FENCE = re.compile(r"^(```|~~~)")
DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.\w+)*")
NESTED = re.compile(r"(?<![\w.])kiln(?:\.\w+)+")


def prose(text: str) -> str:
    """Returns the page without its fenced code blocks."""
    kept, fenced = [], False
    for line in text.splitlines():
        if FENCE.match(line.lstrip()):
            fenced = not fenced
            continue
        if not fenced:
            kept.append(line)
    return "\n".join(kept)


def tables_without_kiln(text: str) -> list[str]:
    """Returns the header row of every table that has no ``Kiln`` column."""
    headers, in_table = [], False
    for line in text.splitlines():
        row = line.strip()
        if not row.startswith("|"):
            in_table = False
            continue
        if not in_table and "Kiln" not in [c.strip() for c in row.strip("|").split("|")]:
            headers.append(row)
        in_table = True
    return headers


def kiln_class_name(span: str) -> str | None:
    """Returns the dotted name a span starts with when it is a class of ``kiln``, else None."""
    m = DOTTED.match(span)
    if m and m.group(0)[:1].isupper() and m.group(0).split(".")[0] in kiln.__all__:
        return m.group(0)
    return None


def is_kiln_name(span: str) -> bool:
    """Tells whether a Kiln-column span names something in ``kiln``."""
    return span.startswith(("kiln.", "testing.")) or kiln_class_name(span) is not None


def python_name(span: str) -> str | None:
    """Returns the dotted name of a span headed by a builtin or a ``PYTHON`` module, else None."""
    bare = re.sub(r"\(.*\)$", "", span)
    if not re.fullmatch(DOTTED, bare):
        return None
    head = bare.split(".")[0]
    return bare if head in PYTHON or hasattr(builtins, head) else None


def resolve_python(dotted: str):
    """Looks a Python name up in its module or in builtins. Raises AttributeError if missing."""
    head, *rest = dotted.split(".")
    obj = importlib.import_module(PYTHON[head]) if head in PYTHON else getattr(builtins, head)
    for part in rest:
        obj = getattr(obj, part)
    return obj


def main() -> int:
    text = prose(PAGE.read_text())
    unknown = [f"a table without a Kiln column: {h}" for h in tables_without_kiln(text)]
    checked: set[str] = set()
    python: set[str] = set()
    for span in filter(None, map(current, table_names(text))):
        if is_kiln_name(span):
            checked.add(re.sub(r"\(.*\)$", "", span))
        elif (name := python_name(span)) is not None:
            python.add(name)
        else:
            unknown.append(f"in the Kiln column but neither Kiln nor Python: {span}")
    for span in filter(None, map(current, CODE_SPAN.findall(text))):
        checked.update(filter(None, map(current, NESTED.findall(span))))
        if (name := kiln_class_name(span)) is not None:
            checked.add(name)
    for span in sorted(checked):
        try:
            resolve(span)
        except AttributeError:
            unknown.append(f"cited but not in kiln: {span}")
    for name in sorted(python):
        try:
            resolve_python(name)
        except AttributeError:
            unknown.append(f"in the Kiln column but not in Python: {name}")

    if unknown:
        print("\n".join(unknown))
        print(f"{len(unknown)} unknown names")
        return 1
    print(f"checked {len(checked)} Kiln names and {len(python)} Python names")
    print("0 unknown names")
    return 0


if __name__ == "__main__":
    sys.exit(main())
