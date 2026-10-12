"""The 0.2.0 rename codemod: rewrites Kiln code from the old names to the new ones.

The spec is ``docs/naming.yml`` (old -> new). This script applies the rows it can apply
mechanically and lists the rest as deferred, each with the slice that will take it. Run it with
``uv run python scripts/rename_api.py``:

- with no flags it rewrites the ``.py`` files under ``src``, ``tests``, ``examples``,
  ``scripts`` and ``bench`` with libcst, definitions in ``src/kiln`` included;
- ``--check`` rewrites nothing, reports every old name still in the code for the rows applied so
  far, and exits 1 if there is one;
- ``--rows`` prints the classification: every row of the spec, applied now or deferred (and to
  which slice).

It is idempotent: a second run finds nothing to change. Docs (``.qmd``) are not touched yet.

Kinds of applied rows:

- ``name``: an identifier renamed everywhere it appears (function, class, method, property,
  keyword, parameter, import, attribute), in ``__all__`` and other strings that are exactly the
  old name, and inside double-backtick spans in strings (docstrings).
- ``member``: an enum member, ``Key.ESC`` -> ``Key.ESCAPE``.
- ``property``: a getter method that becomes a read-only property: ``x.get_texture()`` ->
  ``x.texture``, and the definition gains ``@property``.
- ``hinted``: a method whose old name another class also uses for something else; it is renamed
  only on receivers whose source matches a hint (``vbo.set_attribute`` but not
  ``mesh.set_attribute``), and in its own class.
- ``degrees``: ``rotate_deg(d)`` -> ``rotate(math.radians(d))``, importing ``math``.
- ``drop``: a call statement deleted (``set_circle_resolution(n)``, a no-op).
- ``is_kind``: ``is_kind(name=k)`` -> ``is_kind(k)`` (the keyword now names the node).
"""

# ruff: noqa: N802  (libcst visitor methods are named after node classes)

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import libcst as cst
import libcst.matchers as m
import yaml
from libcst.codemod import CodemodContext
from libcst.codemod.visitors import AddImportsVisitor

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "docs" / "naming.yml"
DIRS = ("src", "tests", "examples", "scripts", "bench")
SELF = Path(__file__).resolve()


@dataclass(frozen=True)
class Rule:
    """One applied row: the spec key, the kind of rewrite, the old and new identifiers."""

    key: str
    kind: str
    old: str
    new: str
    cls: str | None = None  # the class that owns a method, for hinted rows
    hint: str | None = None  # a regex the receiver's source must match, for hinted rows


# --- the rows applied now (slice 2b-1: pure one-to-one renames) -----------------------------

NAMES = {
    # shapes and bulk
    "draw_circle": "circle",
    "draw_rectangle": "rect",
    "draw_line": "line",
    "draw_triangle": "triangle",
    "draw_bezier": "bezier",
    "draw_curve": "curve",
    "draw_circles": "circles",
    "draw_rectangles": "rects",
    "draw_lines": "lines",
    # transforms
    "rotate_rad": "rotate",
    "rotate_z_rad": "rotate",
    "load_identity_matrix": "reset_matrix",
    "load_matrix": "reset_matrix",
    "mult_matrix": "apply_matrix",
    "get_current_matrix": "current_matrix",
    # style settings that keep their call shape
    "set_rect_mode": "rect_mode",
    "set_poly_mode": "winding",
    "set_curve_resolution": "curve_resolution",
    "get_style": "current_style",
    # math/random
    "next_pow2": "next_power_of_two",
    "seed_random": "random_seed",
    # input
    "DragInfo": "DropInfo",
    "App.drag_event": "App.files_dropped",
    # text
    "TrueTypeFont": "Font",
    "TrueTypeFont.string_width": "Font.text_width",
    "TrueTypeFont.string_bounding_box": "Font.text_bounds",
    "TrueTypeFont.ascender_height": "Font.ascent",
    "TrueTypeFont.descender_height": "Font.descent",
    "Rectangle": "Rect",
    # textures and fbos
    "Texture.load_data": "Texture.upload",
    "Texture.read_to_pixels": "Texture.read",
    "Fbo.read_to_pixels": "Fbo.read",
    # vbo
    "Vbo.set_vertex_data": "Vbo.upload_vertices",
    "Vbo.set_color_data": "Vbo.upload_colors",
    "Vbo.set_tex_coord_data": "Vbo.upload_tex_coords",
    "Vbo.set_normal_data": "Vbo.upload_normals",
    "Vbo.set_index_data": "Vbo.upload_indices",
    "Vbo.set_attribute_data": "Vbo.upload_attribute",
    "Vbo.set_mesh": "Vbo.upload_mesh",
    "Vbo.update_vertex_data": "Vbo.write_vertices",
    "Vbo.update_color_data": "Vbo.write_colors",
    "Vbo.update_tex_coord_data": "Vbo.write_tex_coords",
    "Vbo.update_normal_data": "Vbo.write_normals",
    "Vbo.update_index_data": "Vbo.write_indices",
    "Vbo.update_attribute_data": "Vbo.write_attribute",
    # agents (the property and the constructor keyword)
    "Field.diffuse": "Field.diffusion",
    "Field.regrow": "Field.regrowth",
    # testing
    "Scroll": "MouseScroll",
}
MEMBERS = {"Key.ESC": "Key.ESCAPE", "Key.DEL": "Key.DELETE"}
PROPERTIES = {
    "Image.get_texture": "Image.texture",
    "Fbo.get_texture": "Fbo.texture",
    "Image.is_allocated": "Image.allocated",
    "Texture.is_allocated": "Texture.allocated",
    "Fbo.is_allocated": "Fbo.allocated",
    "Shader.is_loaded": "Shader.loaded",
    "Mesh.get_num_vertices": "Mesh.vertex_count",
    "Mesh.get_num_indices": "Mesh.index_count",
    "Vbo.get_num_vertices": "Vbo.vertex_count",
    "Vbo.get_num_indices": "Vbo.index_count",
    "Vbo.get_num_instances": "Vbo.instance_count",
}
# Old names another class uses too: renamed on receivers that match the hint, and in the class.
HINTED = {
    "Vbo.set_attribute": ("Vbo.upload_attribute", r"(?i)vbo"),
    "SoundStream.setup": ("SoundStream.open", r"(?i)stream"),
}
DEGREES = {"rotate_deg": "rotate", "rotate_z_deg": "rotate"}
# Old names that are also plain words or other things' names: not rewritten in strings and
# comments (``"Scroll."`` in prose, a GLSL ``diffuse`` variable).
AMBIGUOUS_WORDS = {"Scroll", "Rectangle", "diffuse", "regrow"}
WORD = re.compile(r"\b\w+\b(?:\(\))?")
QUOTED = re.compile(r"(`(?:[\w.]*\.)?)(" + "|".join(AMBIGUOUS_WORDS) + r")\b")
DROPPED = {"set_circle_resolution"}
IS_KIND = "is_kind"

# --- the rows deferred to later slices -----------------------------------------------------

LIVE = "2b-2 live objects (window, mouse, keys, clock, master/mic)"
WITH = "2b-3 context managers"
COLOUR = "2b-4 colour model (fill/stroke/tint, text)"
MODES = "2b-5 blend(), StrEnum modes, run() keywords"
LATER = "unassigned: the call shape changes (signature, merge or property pair)"

DEFERRED_PREFIX = [  # (key regex, slice), first match wins
    (
        r"^(set_window_title|set_fullscreen|toggle_fullscreen|set_vertical_sync|get_width"
        r"|get_height|get_window_size|set_escape_quits_app|set_background_color"
        r"|get_background_color|set_background_auto|get_background_auto)$",
        LIVE,
    ),
    (r"^(App\.mouse_[xy]|get_mouse_.*|get_previous_mouse_.*|get_key_pressed)$", LIVE),
    (
        r"^(get_elapsed_time.*|reset_elapsed_time_counter|get_frame_num|get_frame_rate"
        r"|set_frame_rate|get_last_frame_time|fixed_steps)$",
        LIVE,
    ),
    (r"^(get_level|get_spectrum|get_waveform|get_sound_volume|set_sound_volume)$", LIVE),
    (r"^\(frame", LIVE),
    (r"^(push_|pop_|begin_shape|end_shape|set_style)", WITH),
    (r"^(Image|Texture)\.(bind|unbind)$|^(Fbo|Shader)\.(begin|end)$", WITH),
    (
        r"^(Color\.|Style\.|set_color|set_hex_color|fill|no_fill|set_stroke_color|no_stroke"
        r"|set_line_width|draw_bitmap_string|TrueTypeFont\.draw_string)",
        COLOUR,
    ),
    (r"^(enable_|disable_|BlendMode|PolyWindingMode|get_rect_mode)", MODES),
]


def rules() -> list[Rule]:
    """Every applied row as a ``Rule``."""
    out = []
    for key, new in NAMES.items():
        out.append(Rule(key, "name", key.split(".")[-1], new.split(".")[-1]))
    for key, new in MEMBERS.items():
        out.append(Rule(key, "member", key.split(".")[-1], new.split(".")[-1], key.split(".")[0]))
    for key, new in PROPERTIES.items():
        out.append(Rule(key, "property", key.split(".")[-1], new.split(".")[-1]))
    for key, (new, hint) in HINTED.items():
        cls, old = key.split(".")
        out.append(Rule(key, "hinted", old, new.split(".")[-1], cls, hint))
    for key, new in DEGREES.items():
        out.append(Rule(key, "degrees", key, new))
    for key in DROPPED:
        out.append(Rule(key, "drop", key, ""))
    out.append(Rule(IS_KIND, "is_kind", "name", ""))
    return out


def load_spec() -> dict:
    return yaml.safe_load(SPEC.read_text())


def classify(spec: dict) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Splits the spec into (applied, unchanged, {slice: deferred keys})."""
    applied = {r.key for r in rules()}
    unchanged, deferred = [], {}
    for key, new in spec.items():
        if key == "_new" or key in applied:
            continue
        cls, _, member = key.partition(".")
        if new == key or (member and new == f"{NAMES.get(cls)}.{member}"):
            unchanged.append(key)  # or a member that follows its class's rename
            continue
        where = next((s for pat, s in DEFERRED_PREFIX if re.search(pat, key)), LATER)
        deferred.setdefault(where, []).append(key)
    missing = applied - set(spec) - {IS_KIND}
    if missing:
        raise SystemExit(f"applied rows not in {SPEC.name}: {sorted(missing)}")
    return sorted(applied), unchanged, deferred


# --- the transformer -----------------------------------------------------------------------


def _source(node: cst.CSTNode) -> str:
    return cst.Module([]).code_for_node(node)


def _hinted(rule: Rule, receiver: cst.BaseExpression, classes: list[str]) -> bool:
    """Tells whether a hinted method's receiver is its class: by the hint, or ``self`` inside it."""
    if isinstance(receiver, cst.Name) and receiver.value == "self":
        return bool(classes) and classes[-1] == rule.cls
    return re.search(rule.hint, _source(receiver)) is not None


class Renamer(cst.CSTTransformer):
    def __init__(self, context: CodemodContext):
        super().__init__()
        self.context = context
        self.names = {r.old: r.new for r in rules() if r.kind == "name"}
        self.members = {(r.cls, r.old): r.new for r in rules() if r.kind == "member"}
        self.props = {r.old: r.new for r in rules() if r.kind == "property"}
        self.hinted = {r.old: r for r in rules() if r.kind == "hinted"}
        self.classes: list[str] = []
        # old names rewritten as words in strings and comments: messages, docstrings, examples
        self.words = {o: n for o, n in self.names.items() if o not in AMBIGUOUS_WORDS}
        self.words.update({f"{o}()": n for o, n in self.props.items()})
        self.words.update(self.props)

    # classes, so a definition knows its owner
    def visit_ClassDef(self, node):
        self.classes.append(node.name.value)

    def leave_ClassDef(self, original, updated):
        self.classes.pop()
        return updated

    # plain names: functions, classes, parameters, keywords, locals
    def leave_Name(self, original, updated):
        new = self.names.get(updated.value)
        return updated.with_changes(value=new) if new else updated

    def leave_Attribute(self, original, updated):
        attr = updated.attr.value
        value = updated.value
        owner = (
            value.attr.value if isinstance(value, cst.Attribute) else getattr(value, "value", None)
        )
        if (owner, attr) in self.members:
            return updated.with_changes(attr=cst.Name(self.members[(owner, attr)]))
        rule = self.hinted.get(attr)
        if rule and _hinted(rule, value, self.classes):
            return updated.with_changes(attr=cst.Name(rule.new))
        return updated

    def leave_Call(self, original, updated):
        func = updated.func
        # x.get_texture() -> x.texture
        if isinstance(func, cst.Attribute) and func.attr.value in self.props and not updated.args:
            return func.with_changes(attr=cst.Name(self.props[func.attr.value]))
        name = func.attr.value if isinstance(func, cst.Attribute) else getattr(func, "value", None)
        # rotate_deg(d) -> rotate(math.radians(d))
        if name in DEGREES and len(updated.args) == 1:
            AddImportsVisitor.add_needed_import(self.context, "math")
            radians = cst.parse_expression("math.radians(x)").with_changes(
                args=[updated.args[0].with_changes(comma=cst.MaybeSentinel.DEFAULT)]
            )
            new_func = (
                func.with_changes(attr=cst.Name(DEGREES[name]))
                if isinstance(func, cst.Attribute)
                else cst.Name(DEGREES[name])
            )
            return updated.with_changes(func=new_func, args=[cst.Arg(radians)])
        # is_kind(name=k) -> is_kind(k)
        if name == IS_KIND and not any(a.keyword is None for a in updated.args):
            args = [
                a.with_changes(keyword=None, equal=cst.MaybeSentinel.DEFAULT)
                if a.keyword and a.keyword.value == "name"
                else a
                for a in updated.args
            ]
            return updated.with_changes(args=args)
        return updated

    # definitions
    def leave_FunctionDef(self, original, updated):
        name = updated.name.value
        owner = self.classes[-1] if self.classes else None
        rule = self.hinted.get(name)
        if rule and owner == rule.cls:
            return updated.with_changes(name=cst.Name(rule.new))
        if name in self.props and owner:
            prop = cst.Decorator(cst.Name("property"))
            return updated.with_changes(
                name=cst.Name(self.props[name]), decorators=[prop, *updated.decorators]
            )
        return updated

    def leave_Assign(self, original, updated):
        # enum members: ``ESC = 27`` inside ``class Key``
        owner = self.classes[-1] if self.classes else None
        targets = []
        for t in updated.targets:
            tgt = t.target
            if isinstance(tgt, cst.Name) and (owner, tgt.value) in self.members:
                t = t.with_changes(target=cst.Name(self.members[(owner, tgt.value)]))
            targets.append(t)
        return updated.with_changes(targets=targets)

    # strings: exactly an old name (``__all__``, getattr), or ``old`` spans in docstrings
    def leave_SimpleString(self, original, updated):
        raw = updated.value
        prefix = re.match(r"^[a-zA-Z]*", raw).group(0)
        quote = raw[len(prefix) :]
        if "b" in prefix.lower():
            return updated
        q = quote[:3] if quote[:3] in ('"""', "'''") else quote[:1]
        body = quote[len(q) : -len(q)]
        if body in self.names and "." not in body:
            return updated.with_changes(value=f"{prefix}{q}{self.names[body]}{q}")
        new_body = self._words(body)
        if new_body != body:
            return updated.with_changes(value=f"{prefix}{q}{new_body}{q}")
        return updated

    def leave_FormattedStringText(self, original, updated):
        return updated.with_changes(value=self._words(updated.value))

    def leave_Comment(self, original, updated):
        return updated.with_changes(value=self._words(updated.value))

    def _words(self, text: str) -> str:
        text = WORD.sub(lambda w: self._word(w.group(0)), text)
        for key, (new, _) in HINTED.items():  # ``SoundStream.setup`` in prose, qualified only
            text = re.sub(rf"\b{re.escape(key)}\b", new, text)
        # an ambiguous old name is rewritten only as code: ``Rectangle``, ``Field.diffuse``
        return QUOTED.sub(lambda w: w.group(1) + self.names[w.group(2)], text)

    def _word(self, token: str) -> str:
        if token in self.words:
            return self.words[token]
        if token.endswith("()") and token[:-2] in self.words:
            return self.words[token[:-2]] + "()"
        return token

    # dropped calls: delete ``set_circle_resolution(n)`` statements
    def leave_SimpleStatementLine(self, original, updated):
        body = updated.body
        if len(body) == 1 and m.matches(body[0], m.Expr(m.Call())):
            func = body[0].value.func
            name = (
                func.attr.value if isinstance(func, cst.Attribute) else getattr(func, "value", "")
            )
            if name in DROPPED:
                return cst.RemoveFromParent()
        return updated


def rewrite(path: Path) -> bool:
    src = path.read_text()
    try:
        tree = cst.parse_module(src)
    except cst.ParserSyntaxError as e:
        print(f"skip (syntax): {path}: {e}", file=sys.stderr)
        return False
    context = CodemodContext()
    tree = tree.visit(Renamer(context))
    tree = AddImportsVisitor(context).transform_module(tree)
    if tree.code != src:
        path.write_text(tree.code)
        return True
    return False


# --- the check -----------------------------------------------------------------------------


class Finder(cst.CSTVisitor):
    """Collects every remaining use of an applied old name, as (line, name)."""

    METADATA_DEPENDENCIES = (cst.metadata.PositionProvider,)

    def __init__(self):
        super().__init__()
        self.found: list[tuple[int, str]] = []
        rs = rules()
        self.names = {r.old for r in rs if r.kind == "name"} | set(DEGREES) | DROPPED
        self.props = {r.old for r in rs if r.kind == "property"}
        self.members = {(r.cls, r.old) for r in rs if r.kind == "member"}
        self.hinted = {r.old: r for r in rs if r.kind == "hinted"}
        self.classes: list[str] = []

    def _add(self, node, name):
        self.found.append((self.get_metadata(cst.metadata.PositionProvider, node).start.line, name))

    def visit_ClassDef(self, node):
        self.classes.append(node.name.value)

    def leave_ClassDef(self, node):
        self.classes.pop()

    def visit_Name(self, node):
        if node.value in self.names:
            self._add(node, node.value)

    def visit_Attribute(self, node):
        attr, value = node.attr.value, node.value
        owner = (
            value.attr.value if isinstance(value, cst.Attribute) else getattr(value, "value", None)
        )
        if (owner, attr) in self.members:
            self._add(node, f"{owner}.{attr}")
        if attr in self.props:
            self._add(node, attr)
        rule = self.hinted.get(attr)
        if rule and _hinted(rule, value, self.classes):
            self._add(node, f"{rule.cls}.{attr}")

    def visit_FunctionDef(self, node):
        name = node.name.value
        owner = self.classes[-1] if self.classes else None
        if name in self.props and owner:
            self._add(node, name)
        rule = self.hinted.get(name)
        if rule and owner == rule.cls:
            self._add(node, f"{rule.cls}.{name}")

    def visit_Call(self, node):
        func = node.func
        name = func.attr.value if isinstance(func, cst.Attribute) else getattr(func, "value", None)
        if name == IS_KIND and any(a.keyword and a.keyword.value == "name" for a in node.args):
            if not any(a.keyword is None for a in node.args):
                self._add(node, "is_kind(name=)")

    def visit_SimpleString(self, node):
        body = node.evaluated_value
        if isinstance(body, str) and body in self.names:
            self._add(node, body)


def check(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        if path == SELF:
            continue
        tree = cst.metadata.MetadataWrapper(cst.parse_module(path.read_text()))
        finder = Finder()
        tree.visit(finder)
        for line, name in finder.found:
            print(f"{path.relative_to(ROOT)}:{line}: {name}")
        total += len(finder.found)
    print(f"{total} old names")
    return 1 if total else 0


def files() -> list[Path]:
    out = []
    for d in DIRS:
        out += sorted(p for p in (ROOT / d).rglob("*.py") if "__pycache__" not in p.parts)
    return [p for p in out if p != SELF]


def doc_names() -> dict[str, str]:
    """Old -> new for the applied rows that the Coming-from pages can cite, until item 4.

    Keys are ``name`` or ``Class.member`` (``draw_circle``, ``Key.ESC``, ``Vbo.set_mesh``).
    """
    out = {}
    for key, new in {**NAMES, **MEMBERS, **PROPERTIES}.items():
        out[key] = new
    for key, (new, _) in HINTED.items():
        out[key] = new
    for key, new in DEGREES.items():
        out[key] = new
    out.update(dict.fromkeys(DROPPED, ""))
    return out


QUARTO = ROOT / "docs" / "_quarto.yml"
QUARTO_ENTRY = re.compile(r"^(\s+- (?:name: )?)([\w.]+)(\s*)$")
QUARTO_EXCLUDE = re.compile(r"^(\s+exclude: \[)([^\]]*)(\].*)$")
MEMBER_NAMES = {
    k.split(".")[-1]: v.split(".")[-1] for k, v in {**NAMES, **PROPERTIES}.items() if "." in k
} | {k.split(".")[-1]: v[0].split(".")[-1] for k, v in HINTED.items()}


def rewrite_quarto(text: str) -> str:
    """Renames the API reference's entries in ``docs/_quarto.yml``; drops removed and repeated.

    The reference build fails on a name that no longer exists, so this config moves with the
    code; the docs pages wait for item 4.
    """
    names = doc_names()
    lines, seen, block = [], set(), False
    for line in text.split("\n"):
        block = block or line.startswith("quartodoc:")
        mt = QUARTO_ENTRY.match(line) if block else None
        if mt and not line.lstrip().startswith("- title"):
            ns, _, bare = (
                mt.group(2).rpartition(".")
                if mt.group(2).startswith(("testing.", "agents."))
                else ("", "", mt.group(2))
            )
            new = names.get(bare, bare)
            new = f"{ns}.{new}" if ns and new else new
            if not new or new in seen:
                continue
            seen.add(new)
            line = mt.group(1) + new + mt.group(3)
        if block and (ex := QUARTO_EXCLUDE.match(line)):
            # ``exclude: [set_attribute, ...]`` on a class: its members by their bare names
            members = [m.strip() for m in ex.group(2).split(",")]
            members = [MEMBER_NAMES.get(m, m) for m in members]
            line = ex.group(1) + ", ".join(dict.fromkeys(filter(None, members))) + ex.group(3)
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report old names; rewrite nothing")
    parser.add_argument("--rows", action="store_true", help="print the row classification")
    args = parser.parse_args(argv)
    spec = load_spec()
    applied, unchanged, deferred = classify(spec)
    if args.rows:
        print(f"applied ({len(applied)}):")
        for key in applied:
            print(f"  {key} -> {spec.get(key, 'is_kind(kind)')}")
        for where, keys in deferred.items():
            print(f"deferred to {where} ({len(keys)}):")
            for key in keys:
                print(f"  {key} -> {spec[key]}")
        print(f"unchanged: {len(unchanged)}")
        return 0
    if args.check:
        stale = rewrite_quarto(QUARTO.read_text()) != QUARTO.read_text()
        if stale:
            print(f"{QUARTO.relative_to(ROOT)}: old names in the quartodoc sections")
        return check(files()) or int(stale)
    changed = [p for p in files() if rewrite(p)]
    quarto = rewrite_quarto(QUARTO.read_text())
    if quarto != QUARTO.read_text():
        QUARTO.write_text(quarto)
        changed.append(QUARTO)
    for p in changed:
        print(f"rewrote {p.relative_to(ROOT)}")
    print(f"{len(changed)} files rewritten")
    return 0


if __name__ == "__main__":
    sys.exit(main())
