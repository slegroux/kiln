"""Counts, file by file, where Kiln's source touches zengl or the GL context.

Run from the repository root::

    uv run python spikes/wgpu/touch_count.py            # one row per file, then the total
    uv run python spikes/wgpu/touch_count.py --verbose  # also every counted line

It parses each ``.py`` file under ``src/kiln`` with ``ast`` (comments and
docstrings never count) and counts these kinds of touch, one count per node:

``import``  an ``import zengl`` or ``from zengl import ...`` statement.
``zengl.``  an attribute read on the name ``zengl`` (``zengl.bind``, ``zengl.init``).
``ctx``     the identifier ``ctx`` or ``_ctx``, as a name or an attribute
            (``self.ctx``, ``renderer.ctx``). Files that ``import ast`` are
            skipped for this kind, because there ``ctx`` is the AST node
            context (``node.ctx``), not a GL context.
``method``  a call of a zengl-only method name on any object (pipeline, image,
            buffer, framebuffer, blit, mipmaps), or a no-argument ``render``,
            ``new_frame`` or ``end_frame`` on a GL-looking receiver (see ``heur``).
``attr``    a read or write of a zengl pipeline or image field: viewport,
            clear_value, uniforms, vertex_count, instance_count, first_vertex.
``fmt``     a string constant that is a zengl format (``"rgba8unorm"``,
            ``"rgba32float"``, ``"r8unorm"``, ``"3f"``, ``"4nu1"``) or the
            instance step suffix ``"/i"``.
``kw``      a zengl-specific keyword argument, or a dict key, subscript or
            ``.get`` string naming one (``vertex_buffers=``, ``resources=``,
            ``layout=``, ``topology=``, ``framebuffer``, ``viewport``, ``blend``,
            ``cull_face``). Counted only in files that already have an
            import, ``zengl.``, ``ctx`` or ``method`` hit, because words like
            ``depth=`` and ``layout=`` mean other things elsewhere.
``heur``    a ``.read``, ``.write``, ``.clear`` call, or a one-argument ``.release``,
            whose receiver chain contains a GL-looking name (ctx, image, buffer,
            buffers, pipeline, pipelines, target, generation, template). These
            method names are also used by files and by Kiln's own classes, so
            this column is a heuristic, not a fact; it is included in the totals.

The ``lines`` column is the number of distinct source lines with any hit (one
``self.ctx.image(...)`` line is a ``ctx`` hit and a ``method`` hit but one line);
it is the figure to quote. ``total`` is the sum of the kind columns.

A file is listed when it has at least one ``import``, ``zengl.``, ``ctx``,
``method`` or ``heur`` hit; ``fmt`` and ``attr`` hits in a file with none of
those are not counted.

What it cannot see: an alias of a zengl object under another name
(``make = self.ctx.buffer`` is seen through ``ctx``, but ``p = pipelines.get(k);
p.render()`` is seen only through the method name); calls that reach GL through
a Kiln wrapper (``Texture.upload`` counts nowhere, though it ends in
``image.write``); the number of GL calls a counted line makes at run time;
``getattr`` with a computed name; and GL work done by C code. The count is of
source touch points, not of the work a port would take: one ``ctx.pipeline(...)``
line stands for a whole pipeline description.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "kiln"

METHODS = {"pipeline", "image", "buffer", "framebuffer", "blit", "mipmaps"}
NO_ARGS_METHODS = {"render", "new_frame", "end_frame"}
ATTRS = {"viewport", "clear_value", "uniforms", "vertex_count", "instance_count", "first_vertex"}
KEYWORDS = {
    "vertex_buffers", "vertex_shader", "fragment_shader", "layout", "resources", "uniforms",
    "framebuffer", "topology", "vertex_count", "instance_count", "first_vertex", "viewport",
    "blend", "cull_face", "depth", "stencil", "template", "includes", "index_buffer",
    "color_mask", "access", "levels", "instance",
}
AMBIGUOUS = {"read", "write", "clear", "release"}
GL_NAMES = {"ctx", "_ctx", "image", "buffer", "buffers", "pipeline", "pipelines", "target", "generation", "template"}
FORMAT = re.compile(r"^((r|rg|rgb|rgba)\d+(unorm|snorm|uint|sint|float)|\d+n?[fiu]\d?|/i)$")
KINDS = ("import", "zengl.", "ctx", "method", "attr", "fmt", "kw", "heur")


def chain(node: ast.expr) -> list[str]:
    """The names along ``a.b.c`` (an attribute chain), left to right."""
    parts: list[str] = []
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        if isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        else:
            node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return parts[::-1]


def docstring_nodes(tree: ast.Module) -> set[int]:
    """The ids of the string nodes that are docstrings."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def scan(path: Path) -> tuple[dict[str, int], list[tuple[int, str, str]]]:
    """Counts the touches in one file; also returns (line, kind, source line) for each."""
    source = path.read_text()
    tree = ast.parse(source)
    lines = source.splitlines()
    docstrings = docstring_nodes(tree)
    parents = {id(child): parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    uses_ast = any(isinstance(n, ast.Import) and any(a.name == "ast" for a in n.names) for n in ast.walk(tree))
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "zengl" for a in node.names):
            hits.append((node.lineno, "import"))
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "zengl":
            hits.append((node.lineno, "import"))
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "zengl":
                hits.append((node.lineno, "zengl."))
            elif node.attr in ("ctx", "_ctx") and not uses_ast:
                hits.append((node.lineno, "ctx"))
            elif node.attr in ATTRS:
                hits.append((node.lineno, "attr"))
        elif isinstance(node, ast.Name) and node.id in ("ctx", "_ctx") and not uses_ast:
            hits.append((node.lineno, "ctx"))
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                receiver = GL_NAMES & set(chain(func.value))
                no_args = not node.args and not node.keywords
                if func.attr in METHODS or (func.attr in NO_ARGS_METHODS and no_args and receiver):
                    hits.append((node.lineno, "method"))
                elif func.attr in AMBIGUOUS and receiver and (func.attr != "release" or len(node.args) == 1):
                    hits.append((node.lineno, "heur"))
            hits.extend((kw.value.lineno, "kw") for kw in node.keywords if kw.arg in KEYWORDS)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            parent = parents.get(id(node))
            if FORMAT.match(node.value):
                hits.append((node.lineno, "fmt"))
            elif node.value in KEYWORDS and (
                (isinstance(parent, ast.Dict) and node in parent.keys)
                or isinstance(parent, ast.Subscript)
                or (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute) and parent.func.attr == "get")
            ):
                hits.append((node.lineno, "kw"))

    kinds = {kind for _, kind in hits}
    if not kinds & {"import", "zengl.", "ctx", "method", "heur"}:
        return dict.fromkeys(KINDS + ("lines",), 0), []
    if not kinds & {"import", "zengl.", "ctx", "method"}:
        hits = [h for h in hits if h[1] == "heur"]
    counts = dict.fromkeys(KINDS + ("lines",), 0)
    for _, kind in hits:
        counts[kind] += 1
    counts["lines"] = len({line for line, _ in hits})
    return counts, [(line, kind, lines[line - 1].strip()[:90]) for line, kind in sorted(hits)]


def main() -> int:
    verbose = "--verbose" in sys.argv
    rows = []
    for path in sorted(ROOT.rglob("*.py")):
        counts, hits = scan(path)
        if hits:
            rows.append((counts["lines"], path.relative_to(ROOT.parent.parent), counts, hits))
    rows.sort(key=lambda row: (-row[0], str(row[1])))
    width = max(len(str(r[1])) for r in rows)
    print(f"{'file':<{width}}  " + " ".join(f"{k:>6}" for k in KINDS) + "   total  lines")
    for lines, rel, counts, hits in rows:
        print(f"{str(rel):<{width}}  " + " ".join(f"{counts[k]:>6}" for k in KINDS) + f"  {sum(counts[k] for k in KINDS):>6} {lines:>6}")
        if verbose:
            for line, kind, text in hits:
                print(f"    {line:>5} {kind:<7} {text}")
    grand = {k: sum(r[2][k] for r in rows) for k in KINDS + ("lines",)}
    outside = sum(r[0] for r in rows if r[1].name != "renderer.py")
    print(f"{'TOTAL':<{width}}  " + " ".join(f"{grand[k]:>6}" for k in KINDS) + f"  {sum(grand[k] for k in KINDS):>6} {grand['lines']:>6}")
    print(f"files listed: {len(rows)}; besides renderer.py: {len(rows) - 1} files, {outside} touch lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
