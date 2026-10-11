"""Checks that every Kiln name on the p5.js page exists in ``kiln``.

Run with ``uv run python scripts/check_p5_map.py``. It reads ``docs/p5js-to-kiln.qmd`` and
checks two kinds of code span:

1. Every code span in the ``Kiln`` column of the page's tables. A span is a Kiln name when it
   starts with ``kiln.`` or ``testing.``, or with a class of ``kiln`` (``App.draw``,
   ``Fbo.begin``), and must then exist in ``kiln``. Otherwise it must be plain Python: a
   builtin (``range``) or a name from one of the modules in ``PYTHON`` (``np.interp``). Any
   other span is reported, so a Kiln name misspelled without its prefix is caught too.
2. Every code span in the page's prose and tables that starts with ``kiln.``.

It prints ``0 unknown names`` and exits 0 on success, or lists the unknown names and exits 1.
The reverse check, that every public name is mapped, belongs to the openFrameworks page
(``scripts/check_api_map.py``); this page maps only the names a p5.js user reaches for.
"""

from __future__ import annotations

import builtins
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_api_map import CODE_SPAN, resolve, table_names  # noqa: E402

import kiln  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "p5js-to-kiln.qmd"

# Python modules a span in the Kiln column may name instead of Kiln (``np.interp``).
PYTHON = {"np", "math", "random", "time", "json", "pathlib"}

FENCE = re.compile(r"^(```|~~~)")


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


def is_kiln_name(span: str) -> bool:
    """Tells whether a Kiln-column span names something in ``kiln``."""
    head = re.sub(r"\(.*\)$", "", span).split(".")[0]
    if span.startswith(("kiln.", "testing.")):
        return True
    return head[:1].isupper() and head in kiln.__all__


def is_python_name(span: str) -> bool:
    """Tells whether a Kiln-column span is a builtin or a name from a module in ``PYTHON``."""
    bare = re.sub(r"\(.*\)$", "", span)
    if not re.fullmatch(r"[A-Za-z_][\w.]*", bare):
        return False
    head = bare.split(".")[0]
    return head in PYTHON or ("." not in bare and hasattr(builtins, bare))


def main() -> int:
    text = PAGE.read_text()
    unknown: list[str] = []
    checked: set[str] = set()
    python = 0
    for span in table_names(text):
        if is_kiln_name(span):
            checked.add(span)
        elif is_python_name(span):
            python += 1
        else:
            unknown.append(f"in the Kiln column but neither Kiln nor Python: {span}")
    checked.update(s for s in CODE_SPAN.findall(prose(text)) if s.startswith("kiln."))
    for span in sorted(checked):
        try:
            resolve(span)
        except AttributeError:
            unknown.append(f"cited but not in kiln: {span}")

    if unknown:
        print("\n".join(unknown))
        print(f"{len(unknown)} unknown names")
        return 1
    print(f"checked {len(checked)} Kiln names and {python} Python names")
    print("0 unknown names")
    return 0


if __name__ == "__main__":
    sys.exit(main())
