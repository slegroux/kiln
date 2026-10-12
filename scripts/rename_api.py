"""The 0.2.0 rename codemod: rewrites Kiln code from the old names to the new ones.

The spec is ``docs/naming.yml`` (old -> new). This script applies the rows it can apply
mechanically and lists the rest as deferred, each with the slice that will take it. Run it with
``uv run python scripts/rename_api.py``:

- with no flags it rewrites the ``.py`` files under ``src``, ``tests``, ``examples``,
  ``scripts`` and ``bench`` with libcst, definitions in ``src/kiln`` included, then runs
  ``ruff check --fix`` and ``ruff format`` on the files it changed; give paths to rewrite only
  those files or directories (another branch's or repo's code, say);
- ``--check`` rewrites nothing, reports every old name still in the code for the rows applied so
  far, and exits 1 if there is one;
- ``--rows`` prints the classification: every row of the spec, applied now or deferred (and to
  which slice).

It is idempotent: a second run finds nothing to change. Docs (``.qmd``) are not touched yet.

Kinds of applied rows:

- ``name``: an identifier renamed everywhere it appears (function, class, method, property,
  keyword, parameter, import, attribute), in ``__all__`` and other strings that are exactly the
  old name, and as a whole word in strings and comments. A list or set of strings, or a dict's
  string keys, counts as a list of names like ``__all__`` (a coverage test's exemption list).
- ``member``: an enum member, ``Key.ESC`` -> ``Key.ESCAPE``.
- ``property``: a getter method that becomes a read-only property: ``x.get_texture()`` ->
  ``x.texture``, and the definition gains ``@property``.
- ``hinted``: a member whose old name another class also uses for something else. It is renamed
  on receivers with an identifier that matches the hint (``vbo.set_attribute``, ``audio_stream
  .setup``, but not ``mesh.set_attribute`` or ``upstream.setup``), as a keyword of a call to its
  class (``Field(diffuse=...)``), and inside its own class (``self.diffuse``, parameters,
  strings). Other receivers are left as they are and listed as notes.
- ``degrees``: ``rotate_deg(d)`` -> ``rotate(math.radians(d))``, importing ``math``; the old
  definition is deleted.
- ``drop``: a call statement deleted (``set_circle_resolution(n)``, a no-op), with its
  definition, imports and ``__all__`` entry.
- ``is_kind``: ``is_kind(name=k)`` -> ``is_kind(k)`` (the keyword now names the node), only when
  the call has no positional argument and no ``kind=``.
- ``module``: ``from kiln.window import X`` -> ``from kiln._window import X`` (``from kiln import
  window`` is the live object since slice 2b-2, and is left alone); likewise ``from
  kiln.graphics.style import Style`` -> ``from kiln.graphics._style import Style`` and
  ``kiln.graphics.shape`` -> ``kiln.graphics._shape`` (``kiln.graphics.style`` and ``shape``
  are the scope functions since slice 2b-3).
- ``live`` (slice 2b-2): live state moves onto ``kiln.window``, ``mouse``, ``keys``, ``clock`` and
  the sound's ``master``/``mic``. On a receiver that holds the object (``kiln`` or an alias of
  it, and ``utils``, ``events``, ``sound`` or ``effects`` when the file imports them from
  kiln) or a bare name imported from kiln: a getter call becomes an attribute
  (``kiln.get_mouse_x()`` -> ``kiln.mouse.x``), a pressed getter with a literal key or button
  becomes membership (``get_key_pressed(Key.UP)`` -> ``Key.UP in kiln.keys``; with ``None`` or
  nothing, ``kiln.keys.pressed``), a setter statement becomes an assignment
  (``set_window_title(t)`` -> ``window.title = t``, in a one-line suite too), a function
  becomes a method (``fixed_steps`` -> ``clock.fixed_steps``; ``get_spectrum(n_bands=,
  source="input")`` -> ``mic.spectrum(bands=)``), a getter passed as a value becomes a
  ``lambda``, the imports follow (``from kiln import get_mouse_x`` -> ``from kiln import
  mouse``), and reading ``self.mouse_x`` in an ``App`` subclass (or a subclass of one in the
  file) becomes ``kiln.mouse.x``. Old names in prose follow too. Reported as hand fixes: a
  setter inside an expression; a pressed getter whose argument may be ``None`` (it meant
  "any"); a sound ``source`` chosen at run time; a string naming an old function
  (``mock.patch.object(kiln, "get_elapsed_time")``); assigning to or deleting an old name (a
  monkeypatch) or ``self.mouse_x`` in an App; ``app.mouse_x``; an aliased import (``from kiln
  import get_mouse_x as mx``); a bare old name under ``from kiln import *``; an old function
  on a module that holds no object (``analysis.get_level``); the old module's attributes on
  ``kiln.window`` (``window.GlfwWindow``); and a local that shadows an imported object
  (``keys = []`` beside ``from kiln import get_key_pressed``), which stops the file being
  written. ``self.mouse_x`` in a class whose base comes from another file is a note.

- ``scope`` (slice 2b-3): a scope's paired calls in one block become a ``with`` block over the
  statements between them: ``push_matrix``/``pop_matrix`` -> ``with transform():``,
  ``push_style``/``pop_style`` -> ``with style():``, ``begin_shape``/``end_shape(close)`` ->
  ``with shape(close=close):``, ``fbo.begin``/``.end`` and ``shader.begin``/``.end`` -> ``with
  fbo:``, ``texture.bind``/``.unbind`` and ``image.bind``/``.unbind`` -> ``with texture:``.
  Pairs nest, and a pair right inside another shares its ``with``. Inside the block, a closing
  call right before a ``return`` or ``raise`` (or the ``continue``/``break`` of a loop around the
  block) goes, and an ``if``/``else`` whose every branch ends with the closing call ends the
  block. ``set_style(s)`` -> ``style(s)``. Imports and ``__all__`` follow. Reported as hand
  fixes: a scope call with no partner in its block (a conditional scope, crossed scopes, a
  scope spanning methods, which takes ``contextlib.ExitStack``), a closing call in a
  ``finally``, a nested closing call no jump follows, and a scope call inside a longer line.

What it reports instead of rewriting (each one exits 1, and the file is still written unless
it says otherwise):

- a renamed function whose new name a local already binds (``rect = ...; draw_rectangle(*rect)``
  would become ``rect(*rect)``): the file is **not** written;
- ``getattr``/``hasattr``/``setattr`` with a string that names a getter that became a property
  (``getattr(img, "get_texture")()`` must become ``img.texture`` by hand);
- two definitions of one name in a block after the rename (``rotate_rad`` and ``rotate_z_rad``
  both become ``rotate``): merge them by hand;
- a file that does not parse or that the rewrite cannot build: the file is not written.

Hand fixes that stay hand fixes (the ``2b-1`` slice report lists them): the merge of the two
``reset_matrix`` definitions into ``reset_matrix(m=None)``, the ``_as_texture`` lookup in
``shader.py`` (reported above), and prose that names an old method in plain words
(``SoundStream().setup()`` in a code string, ``set_*_data`` in a message).
"""

# ruff: noqa: N802  (libcst visitor methods are named after node classes)

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import libcst as cst
import libcst.matchers as m
import yaml
from libcst.codemod import CodemodContext
from libcst.codemod.visitors import AddImportsVisitor
from libcst.metadata import (
    BuiltinAssignment,
    MetadataWrapper,
    PositionProvider,
    ScopeProvider,
)

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "docs" / "naming.yml"
DIRS = ("src", "tests", "examples", "scripts", "bench")
SELF = Path(__file__).resolve()
# files left alone: this script, and its tests' fixtures (old names on purpose)
SKIP = {SELF, ROOT / "tests" / "test_rename_api.py"}
# a line that names an old name on purpose (``App``'s guard against ``drag_event``) ends with
# this comment: the rewrite leaves the line's nodes alone and the check skips them
KEEP = re.compile(r"#\s*rename_api:\s*keep\b")


def keep_lines(src: str) -> set[int]:
    return {i for i, line in enumerate(src.splitlines(), 1) if KEEP.search(line)}


@dataclass(frozen=True)
class Rule:
    """One applied row: the spec key, the kind of rewrite, the old and new identifiers."""

    key: str
    kind: str
    old: str
    new: str
    cls: str | None = None  # the class that owns a method, for hinted rows
    hint: str | None = None  # a regex one identifier of the receiver must match, for hinted rows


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
    "set_style": "style",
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
# Old names another class or plain code uses too (a material's ``diffuse``): renamed on
# receivers with an identifier that matches the hint, in calls to the class, and in the class.
# A Field's hint takes the names the docs and tests give fields (``food``, ``trail``).
HINTED = {
    "Vbo.set_attribute": ("Vbo.upload_attribute", r"vbos?"),
    "SoundStream.setup": ("SoundStream.open", r"streams?"),
    "Field.diffuse": ("Field.diffusion", r"fields?|food|trails?"),
    "Field.regrow": ("Field.regrowth", r"fields?|food|trails?"),
}
DEGREES = {"rotate_deg": "rotate", "rotate_z_deg": "rotate"}
# Old names that are also plain words or other things' names: not rewritten in strings and
# comments (``"Scroll."`` in prose, a GLSL ``diffuse`` variable) except inside backticks, and
# as exact strings only in ``__all__`` and other lists of names (``_name_strings``).
AMBIGUOUS_WORDS = {"Scroll", "Rectangle", "diffuse", "regrow"}
WORD = re.compile(r"\b\w+\b(?:\(\))?")
QUOTED = re.compile(r"(`(?:[\w.]*\.)?)(" + "|".join(sorted(AMBIGUOUS_WORDS)) + r")\b")
DROPPED = {"set_circle_resolution"}
IS_KIND = "is_kind"
# modules moved: ``from kiln.window import X``; ``kiln.graphics.style`` and ``shape`` are the
# scope functions since slice 2b-3, so their modules went private
MODULES = {
    "kiln.window": "kiln._window",
    "kiln.graphics.style": "kiln.graphics._style",
    "kiln.graphics.shape": "kiln.graphics._shape",
}
REFLECTION = {"getattr", "hasattr", "setattr", "delattr"}

# --- slice 2b-2: live state moves onto the objects ``window``, ``mouse``, ``keys``, ``clock``
# and the sound's ``master``/``mic``. Each old function goes; its calls are rewritten on a
# receiver that holds the object (``kiln.get_mouse_x()`` -> ``kiln.mouse.x``) or as a bare
# name imported from kiln (``get_mouse_x()`` -> ``mouse.x``, ``from kiln import mouse``).

# getter call -> attribute
LIVE_GETTERS = {
    "get_width": "window.width",
    "get_height": "window.height",
    "get_window_size": "window.size",
    "get_background_color": "window.background",
    "get_background_auto": "window.auto_clear",
    "get_mouse_x": "mouse.x",
    "get_mouse_y": "mouse.y",
    "get_previous_mouse_x": "mouse.previous_x",
    "get_previous_mouse_y": "mouse.previous_y",
    "get_elapsed_time": "clock.time",
    "get_frame_num": "clock.frame",
    "get_frame_rate": "clock.fps",
    "get_last_frame_time": "clock.dt",
    "get_sound_volume": "master.volume",
}
# a getter with an optional argument: no argument -> attribute, one -> membership
# (``get_mouse_pressed(b)`` -> ``b in mouse.buttons``)
LIVE_MEMBERSHIP = {
    "get_mouse_pressed": ("mouse.pressed", "mouse.buttons"),
    "get_key_pressed": ("keys.pressed", "keys"),
}
MILLIS = {"get_elapsed_time_millis": "int(clock.time * 1000)"}
# setter call statement -> assignment (``set_window_title(t)`` -> ``window.title = t``); several
# arguments make a tuple; anywhere but a statement it is a hand fix
LIVE_SETTERS = {
    "set_window_title": "window.title",
    "set_fullscreen": "window.fullscreen",
    "set_vertical_sync": "window.vsync",
    "set_escape_quits_app": "window.exit_on_escape",
    "set_background_color": "window.background",
    "set_background_auto": "window.auto_clear",
    "set_frame_rate": "clock.target_fps",
    "set_sound_volume": "master.volume",
}
TOGGLES = {"toggle_fullscreen": "window.fullscreen"}  # -> ``window.fullscreen = not ...``
# function -> method of the object, the arguments kept (``n_bands=`` -> ``bands=``)
LIVE_METHODS = {
    "reset_elapsed_time_counter": "clock.reset",
    "fixed_steps": "clock.fixed_steps",
    "get_level": "master.level",
    "get_spectrum": "master.spectrum",
    "get_waveform": "master.waveform",
}
LIVE_KEYWORDS = {"get_spectrum": {"n_bands": "bands"}}
# the sound readings' ``source`` argument picks the object: "input" -> ``mic``
SOURCE_ARG = {"get_level": 0, "get_spectrum": 1, "get_waveform": 1}
# ``self.mouse_x`` in an App -> ``kiln.mouse.x``
APP_ATTRS = {"mouse_x": "mouse.x", "mouse_y": "mouse.y"}
LIVE_ALL = {**LIVE_GETTERS, **MILLIS, **LIVE_SETTERS, **TOGGLES, **LIVE_METHODS}
LIVE_ALL.update({k: v[0] for k, v in LIVE_MEMBERSHIP.items()})
# where each object lives: the modules (resolved through the file's imports) that hold it
HOMES = {
    "window": {"kiln", "kiln.utils"},
    "clock": {"kiln", "kiln.utils"},
    "mouse": {"kiln", "kiln.events"},
    "keys": {"kiln", "kiln.events"},
    "master": {"kiln", "kiln.sound", "kiln.sound.effects"},
    "mic": {"kiln", "kiln.sound", "kiln.sound.effects"},
}
# modules that held an old function but hold no object: ``analysis.get_level()`` is a hand fix
OLD_HOMES = {"kiln.graphics", "kiln.sound.analysis", "kiln.sound.stream"}
# what ``kiln.window`` has; another attribute is the old module's (``window.GlfwWindow``)
WINDOW_MEMBERS = {
    "width",
    "height",
    "size",
    "title",
    "fullscreen",
    "vsync",
    "background",
    "auto_clear",
    "exit_on_escape",
}
# a pressed getter's argument that cannot be None (``None`` meant "any"): ``Key.UP``, ``27``,
# ``ord("a")``; any other argument is a hand fix
PRESSED_LITERAL = re.compile(r"(?:\w+\.)*(?:Key|MouseButton)\.\w+|\d+|ord\((?:\"\w\"|'\w')\)")
# an old name in prose after a module receiver the prose pass skips (``kiln.utils.get_width()``)
PROSE_DOTTED = re.compile(
    r"\b(?:kiln\.)?(?:sound\.)?(?:utils|events|sound|effects|analysis|stream|graphics)\.("
    + "|".join(sorted(LIVE_ALL, key=len, reverse=True))
    + r")\b"
)
# done by hand in this slice: the ``(frame, name, *args)`` event tuples of ``render_frames``
HAND = {'(frame, "mouse_move", x, y) tuples'}
# old names in prose: ``kiln.get_frame_num()`` -> ``kiln.clock.frame``, ``set_x(v)`` ->
# ``window.x = v``; not after ``glfw.`` or a receiver that already names the object
LIVE_PROSE = re.compile(
    r"(?<![\w.])((?:kiln\.)?)("
    + "|".join(sorted(LIVE_ALL, key=len, reverse=True))
    + r")\b(\(([^()]*)\))?"
)

# scopes (slice 2b-3): paired calls become ``with`` blocks
# module functions: old name -> (kind, opens); a kind's ``with`` item is its new function
SCOPE_FUNCS = {
    "push_matrix": ("transform", True),
    "pop_matrix": ("transform", False),
    "push_style": ("style", True),
    "pop_style": ("style", False),
    "begin_shape": ("shape", True),
    "end_shape": ("shape", False),
}
# methods (zero arguments, as statements): old name -> (kind, opens); ``with receiver:``
SCOPE_METHODS = {"begin": ("begin", True), "end": ("begin", False)}
SCOPE_METHODS |= {"bind": ("bind", True), "unbind": ("bind", False)}
SCOPE_NEW = {kind for kind, _ in SCOPE_FUNCS.values()}
SCOPE_ROWS = {  # spec key -> the name the docs map reads it as, until item 4
    **{k: v[0] for k, v in SCOPE_FUNCS.items()},
    **{f"{cls}.{meth}": cls for cls in ("Fbo", "Shader") for meth in ("begin", "end")},
    **{f"{cls}.{meth}": cls for cls in ("Image", "Texture") for meth in ("bind", "unbind")},
}
JUMPS = (cst.Return, cst.Raise)
LOOP_JUMPS = (cst.Continue, cst.Break)
NOT_INTO = (cst.FunctionDef, cst.ClassDef, cst.Lambda)

# --- the rows deferred to later slices -----------------------------------------------------

LIVE = "2b-2 live objects (window, mouse, keys, clock, master/mic)"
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
    for key, new in LIVE_ALL.items():
        out.append(Rule(key, "live", key, new))
    for old, new in APP_ATTRS.items():
        out.append(Rule(f"App.{old}", "live", old, new, "App"))
    for key in HAND:
        out.append(Rule(key, "hand", key, ""))
    for key, new in SCOPE_ROWS.items():
        out.append(Rule(key, "scope", key.split(".")[-1], new))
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
    """Tells whether a hinted member's receiver is its class.

    ``self`` counts inside the class; otherwise one word of the receiver's source, split at
    dots, underscores, digits and camel case, must match the hint whole (``audio_stream``,
    ``SoundStream()`` and ``self.vbo2`` match, ``upstream`` does not).
    """
    if isinstance(receiver, cst.Name) and receiver.value == "self":
        return bool(classes) and classes[-1] == rule.cls
    words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", _source(receiver))
    return any(re.fullmatch(rule.hint, w, re.IGNORECASE) for w in words)


def _call_name(func: cst.BaseExpression) -> str | None:
    if isinstance(func, cst.Attribute):
        return func.attr.value
    return getattr(func, "value", None)


def _dotted(node: cst.BaseExpression | None) -> str:
    return _source(node) if node is not None else ""


def _is_all(node: cst.Assign) -> bool:
    return any(m.matches(t.target, m.Name("__all__")) for t in node.targets)


def _name_strings(node: cst.List | cst.Set | cst.Dict) -> set[int]:
    """The ids of a list's or set's string elements, or of a dict's string keys.

    Such a collection is read as a list of public names, like ``__all__``: the exemption list
    of a coverage test (``elsewhere = {"FlowField": "..."}``) or a set of names to skip.
    """
    if isinstance(node, cst.Dict):
        parts = [el.key for el in node.elements if isinstance(el, cst.DictElement)]
    else:
        parts = [el.value for el in node.elements if isinstance(el, cst.Element)]
    return {id(p) for p in parts if isinstance(p, cst.SimpleString)}


class Bindings(cst.CSTVisitor):
    """The names a file binds to Kiln by import: ``{"utils": "kiln.utils", "k": "kiln"}``.

    ``kiln`` itself always resolves to the package; ``star`` holds the modules imported with ``*``.
    """

    def __init__(self):
        super().__init__()
        self.names: dict[str, str] = {}
        self.star: set[str] = set()

    def visit_Import(self, node):
        for a in node.names:
            name = _dotted(a.name)
            if name == "kiln" or name.startswith("kiln."):
                local = _dotted(a.asname.name) if a.asname else name.split(".")[0]
                self.names[local] = name if a.asname else "kiln"

    def visit_ImportFrom(self, node):
        module = _dotted(node.module)
        if node.relative or not (module == "kiln" or module.startswith("kiln.")):
            return
        if isinstance(node.names, cst.ImportStar):
            self.star.add(module)
            return
        for a in node.names:
            local = _dotted(a.asname.name) if a.asname else _dotted(a.name)
            self.names[local] = f"{module}.{_dotted(a.name)}"

    def lookup(self, receiver: str) -> str | None:
        """The Kiln module or object ``receiver`` names (``utils`` -> ``kiln.utils``), or None."""
        head, dot, rest = receiver.partition(".")
        base = self.names.get(head, "kiln" if head == "kiln" else None)
        return base + dot + rest if base else None


def bindings(tree: cst.Module | MetadataWrapper) -> Bindings:
    found = Bindings()
    tree.visit(found)
    return found


def _obj(old: str) -> str:
    return LIVE_ALL[old].split(".")[0].removeprefix("int(")


def _live_target(old: str, receiver: str, binds: Bindings) -> str | None:
    """``receiver.`` + the new spelling's object, if ``receiver`` is a module that holds it."""
    return f"{receiver}." if binds.lookup(receiver) in HOMES[_obj(old)] else None


def _misplaced(node: cst.Attribute, binds: Bindings) -> bool:
    """``analysis.get_level``: an old function on a module that holds no object."""
    return node.attr.value in LIVE_ALL and binds.lookup(_dotted(node.value)) in OLD_HOMES


def _old_window_attr(node: cst.Attribute, binds: Bindings) -> bool:
    """``window.GlfwWindow`` after ``from kiln import window``: the old module's attribute."""
    attr = node.attr.value
    return (
        binds.lookup(_dotted(node.value)) == "kiln.window"
        and attr not in WINDOW_MEMBERS
        and not attr.startswith("__")
    )


def _is_app(node: cst.ClassDef, apps: set[str], binds: Bindings) -> bool:
    """Tells whether a class subclasses ``kiln.App``, directly or through a class of the file."""
    for base in node.bases:
        name = _dotted(base.value)
        if base.keyword:
            continue
        if name in apps or binds.lookup(name) in ("kiln.App", "kiln.app.App"):
            return True
    return False


def _is_store(node: cst.CSTNode, parent: cst.CSTNode | None) -> bool:
    """Tells whether ``node`` is assigned to or deleted (``kiln.get_x = f``, ``del x.y``)."""
    if isinstance(parent, (cst.AssignTarget, cst.Del)):
        return True
    return isinstance(parent, (cst.AugAssign, cst.AnnAssign)) and parent.target is node


def _app_receiver(receiver: cst.BaseExpression) -> bool:
    """``app.mouse_x``, ``self.app.mouse_x``: a receiver whose last name is ``app``."""
    return re.search(r"(?:^|\.)app$", _dotted(receiver), re.IGNORECASE) is not None


# parents an ``x in view`` can stand in without parentheses (``not``: only that unary; see
# ``_bare``)
BARE_COMPARISON = (
    cst.Assert,
    cst.Arg,
    cst.BooleanOperation,
    cst.UnaryOperation,
    cst.If,
    cst.While,
    cst.IfExp,
    cst.Return,
    cst.Assign,
    cst.AnnAssign,
    cst.Expr,
    cst.Element,
    cst.GeneratorExp,
    cst.ListComp,
    cst.FormattedStringExpression,
)


@dataclass
class Outcome:
    """What a rewrite produced: the code, the problems that need a hand fix, the notes."""

    code: str
    errors: list[str] = field(default_factory=list)  # each one makes the run exit 1
    notes: list[str] = field(default_factory=list)  # left as is on purpose, worth a look
    write: bool = True  # False when the code must not be written (a collision, a failure)


class Renamer(cst.CSTTransformer):
    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(
        self, context: CodemodContext, keep: set[int] = frozenset(), binds: Bindings | None = None
    ):
        super().__init__()
        self.context = context
        self.keep = keep
        self.binds = binds or Bindings()
        self.names = {r.old: r.new for r in rules() if r.kind == "name"}
        self.members = {(r.cls, r.old): r.new for r in rules() if r.kind == "member"}
        self.props = {r.old: r.new for r in rules() if r.kind == "property"}
        self.hinted = {r.old: r for r in rules() if r.kind == "hinted"}
        self.classes: list[str] = []
        self.attrs: set[int] = set()  # ids of the Names that are an Attribute's attr
        self.in_all = 0
        self.name_strings: set[int] = set()  # ids of strings in a list of names (_name_strings)
        self.errors: list[str] = []
        self.notes: list[str] = []
        # old names rewritten as words in strings and comments: messages, docstrings, examples
        self.words = {o: n for o, n in self.names.items() if o not in AMBIGUOUS_WORDS}
        self.words.update({f"{o}()": n for o, n in self.props.items()})
        self.words.update(self.props)
        self.stack: list[cst.CSTNode] = []  # the nodes being visited, outermost first
        self.apps: list[bool] = []  # per enclosing class: does it subclass App?
        self.app_classes: set[str] = set()  # the file's App subclasses, for their subclasses
        self.all_classes: set[str] = set()
        self.maybe_apps: list[bool] = []  # per enclosing class: a base from another file?
        self.imported_live: dict[str, str] = {}  # old live name imported bare -> its module

    def _line(self, node: cst.CSTNode) -> int:
        return self.get_metadata(PositionProvider, node).start.line

    def on_visit(self, node):
        self.stack.append(node)
        return super().on_visit(node)

    def on_leave(self, original, updated):
        try:
            out = super().on_leave(original, updated)
        finally:
            self.stack.pop()
        pos = self.get_metadata(PositionProvider, original, None) if self.keep else None
        if pos and pos.start.line == pos.end.line and pos.start.line in self.keep:
            return original  # a ``# rename_api: keep`` line
        return out

    def _parent(self) -> cst.CSTNode | None:
        """The parent of the node being left."""
        return self.stack[-2] if len(self.stack) > 1 else None

    # live state: ``kiln.get_mouse_x()`` -> ``kiln.mouse.x`` and the rest of slice 2b-2
    def _live(self, func: cst.BaseExpression) -> tuple[str, str] | None:
        """(prefix, old name) when ``func`` is a live row's old function on a holder."""
        if isinstance(func, cst.Attribute) and func.attr.value in LIVE_ALL:
            prefix = _live_target(func.attr.value, _dotted(func.value), self.binds)
            return (prefix, func.attr.value) if prefix else None
        if isinstance(func, cst.Name) and func.value in self.imported_live:
            return ("", func.value)
        return None

    def _live_call(self, original: cst.Call, updated: cst.Call, prefix: str, old: str):
        parent = self._parent()
        args = updated.args
        line = self._line(original)
        if old in LIVE_SETTERS or old in TOGGLES:
            if not isinstance(parent, cst.Expr):
                self.errors.append(
                    f"{line}: {old}(...) is not a statement: rewrite it as an assignment to "
                    f"{LIVE_ALL[old]} by hand"
                )
            return updated  # the statement becomes an assignment in leave_SimpleStatementLine
        if old in LIVE_GETTERS or old in MILLIS:
            if args:
                self.errors.append(f"{line}: {old}() takes no arguments: rewrite it by hand")
                return updated
            if old in MILLIS:
                return cst.parse_expression(f"int({prefix}clock.time * 1000)")
            return cst.parse_expression(prefix + LIVE_GETTERS[old])
        if old in LIVE_MEMBERSHIP:
            attr, view = LIVE_MEMBERSHIP[old]
            if not args or (len(args) == 1 and m.matches(args[0].value, m.Name("None"))):
                return cst.parse_expression(prefix + attr)  # None meant any button or key
            if len(args) > 1 or args[0].star:
                self.errors.append(f"{line}: {old}(...) has odd arguments: rewrite it by hand")
                return updated
            if not PRESSED_LITERAL.fullmatch(_source(args[0].value)):
                self.errors.append(
                    f"{line}: {old}({_source(args[0].value)}): None there meant any, so write "
                    f"`x in {prefix}{view}` or `{prefix}{attr}` by hand"
                )
                return updated
            comparison = cst.Comparison(
                left=args[0].value,
                comparisons=[cst.ComparisonTarget(cst.In(), cst.parse_expression(prefix + view))],
            )
            bare = isinstance(parent, BARE_COMPARISON) and not (
                isinstance(parent, cst.UnaryOperation) and not isinstance(parent.operator, cst.Not)
            )
            if not bare:
                comparison = comparison.with_changes(
                    lpar=[cst.LeftParen()], rpar=[cst.RightParen()]
                )
            return comparison
        # a method of the object: the arguments go along, ``source=`` picks master or mic
        target = LIVE_METHODS[old]
        renames = LIVE_KEYWORDS.get(old, {})
        if old in SOURCE_ARG:
            index = SOURCE_ARG[old]
            source = next((a for a in args if a.keyword and a.keyword.value == "source"), None)
            positional = [a for a in args if a.keyword is None]
            if source is None and len(positional) > index:
                source = positional[index]
            if source is not None:
                value = source.value
                picked = value.evaluated_value if isinstance(value, cst.SimpleString) else None
                if picked not in ("input", "output"):
                    self.errors.append(
                        f"{line}: {old}(source={_source(value)}) picks its source at run time: "
                        "use kiln.master or kiln.mic by hand"
                    )
                    return updated
                if picked == "input":
                    target = target.replace("master.", "mic.")
                    if not prefix:  # a bare name: ``mic`` is imported beside ``master``
                        module = self.imported_live[old]
                        AddImportsVisitor.add_needed_import(self.context, module, "mic")
                args = [a for a in args if a is not source]
        new_args = []
        for a in args:
            if a.keyword and a.keyword.value in renames:
                a = a.with_changes(keyword=cst.Name(renames[a.keyword.value]))
            new_args.append(a)
        if new_args:
            new_args[-1] = new_args[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)
        return updated.with_changes(func=cst.parse_expression(prefix + target), args=new_args)

    def _live_reference(self, original: cst.Attribute, prefix: str, old: str):
        """``kiln.get_frame_rate`` passed as a callback -> ``lambda: kiln.clock.fps``."""
        if old in LIVE_METHODS:
            return cst.parse_expression(prefix + LIVE_METHODS[old])
        if old in LIVE_SETTERS or old in TOGGLES:
            self.errors.append(
                f"{self._line(original)}: {_source(original)} is used as a value: rewrite it "
                f"by hand ({LIVE_ALL[old]} is a property now)"
            )
            return None
        expr = f"int({prefix}clock.time * 1000)" if old in MILLIS else prefix + LIVE_ALL[old]
        return cst.parse_expression(f"lambda: {expr}")

    def _live_assign(self, call: cst.Call, prefix: str, old: str) -> cst.Assign | None:
        """A setter statement as an assignment: ``set_window_title(t)`` -> ``window.title = t``."""
        if old in TOGGLES:
            target = cst.parse_expression(prefix + TOGGLES[old])
            value = cst.UnaryOperation(cst.Not(), target)
        else:
            target = cst.parse_expression(prefix + LIVE_SETTERS[old])
            if len(call.args) == 1 and call.args[0].star == "*":
                values = [call.args[0].value]  # ``set_background_color(*CLAY)``: the iterable
            else:
                values = [a.value for a in call.args if not a.star]
            if not values or len(values) != len(call.args):
                return None
            value = values[0] if len(values) == 1 else cst.Tuple([cst.Element(v) for v in values])
        return cst.Assign(targets=[cst.AssignTarget(target)], value=value)

    def _live_words(self, text: str) -> str:
        return LIVE_PROSE.sub(self._live_word, text)

    @staticmethod
    def _live_word(mt: re.Match) -> str:
        head, old, call, args = mt.groups()
        args = (args or "").strip()
        if old in TOGGLES:
            new = head + TOGGLES[old]
            return f"{new} = not {new}" if call else new
        if old in LIVE_SETTERS:
            new = head + LIVE_SETTERS[old]
            return f"{new} = {args}" if args else new
        if old in LIVE_MEMBERSHIP:
            attr, view = LIVE_MEMBERSHIP[old]
            return f"{args} in {head}{view}" if args else head + attr
        if old in MILLIS:
            return f"int({head}clock.time * 1000)" if call else f"{head}clock.time"
        if old in LIVE_GETTERS:
            return head + LIVE_GETTERS[old]
        for k, v in LIVE_KEYWORDS.get(old, {}).items():
            args = re.sub(rf"\b{k}\b", v, args)
        return head + LIVE_METHODS[old] + (f"({args})" if call else "")

    def _in_class(self, rule: Rule) -> bool:
        return bool(self.classes) and self.classes[-1] == rule.cls

    # classes, so a definition knows its owner
    def visit_ClassDef(self, node):
        self.classes.append(node.name.value)
        self.apps.append(_is_app(node, self.app_classes, self.binds))
        if self.apps[-1]:
            self.app_classes.add(node.name.value)
        self.maybe_apps.append(
            not self.apps[-1]
            and any(
                _dotted(b.value) not in self.all_classes | {"object"}
                and self.binds.lookup(_dotted(b.value)) is None
                for b in node.bases
                if not b.keyword
            )
        )
        self.all_classes.add(node.name.value)

    def leave_ClassDef(self, original, updated):
        self.classes.pop()
        self.apps.pop()
        self.maybe_apps.pop()
        return updated

    # plain names: functions, classes, parameters, keywords, locals
    def visit_Attribute(self, node):
        self.attrs.add(id(node.attr))

    def leave_Name(self, original, updated):
        new = self.names.get(updated.value)
        if new:
            return updated.with_changes(value=new)
        rule = self.hinted.get(updated.value)
        if rule and id(original) not in self.attrs and self._in_class(rule):
            # inside the class: parameters, locals, ``@diffuse.setter``
            return updated.with_changes(value=rule.new)
        return updated

    def leave_Attribute(self, original, updated):
        attr = updated.attr.value
        value = updated.value
        line = self._line(original)
        store = _is_store(original, self._parent())
        if attr in APP_ATTRS:
            if m.matches(value, m.Name("self")) and self.apps and self.apps[-1]:
                if store:
                    self.errors.append(
                        f"{line}: self.{attr} is assigned in an App, but App.{attr} is gone "
                        f"and kiln.{APP_ATTRS[attr]} is read-only: rename the attribute by hand"
                    )
                    return updated
                AddImportsVisitor.add_needed_import(self.context, "kiln")
                return cst.parse_expression("kiln." + APP_ATTRS[attr])
            if _app_receiver(value):
                self.errors.append(
                    f"{line}: {_source(original)} reads App.{attr}, which is gone: read "
                    f"kiln.{APP_ATTRS[attr]} by hand"
                )
            elif m.matches(value, m.Name("self")) and self.maybe_apps and self.maybe_apps[-1]:
                self.notes.append(
                    f"{line}: self.{attr} left as is: if {self.classes[-1]} subclasses kiln.App "
                    f"in another file, read kiln.{APP_ATTRS[attr]}"
                )
        if _old_window_attr(original, self.binds):
            self.errors.append(
                f"{line}: {_source(original)}: kiln.window is the live window now, the module "
                "is kiln._window: import it from there by hand"
            )
        if attr in LIVE_ALL and _misplaced(original, self.binds):
            self.errors.append(
                f"{line}: {_source(original)} is gone: use kiln.{LIVE_ALL[attr]} by hand"
            )
        if attr in LIVE_ALL and not isinstance(self._parent(), cst.Call):
            prefix = _live_target(attr, _dotted(value), self.binds)
            if prefix and store:
                self.errors.append(
                    f"{line}: {_source(original)} is assigned or deleted (a monkeypatch?): "
                    f"patch kiln.{LIVE_ALL[attr]} by hand"
                )
                return updated
            if prefix:
                return self._live_reference(original, prefix, attr) or updated
        owner = (
            value.attr.value if isinstance(value, cst.Attribute) else getattr(value, "value", None)
        )
        if (owner, attr) in self.members:
            return updated.with_changes(attr=cst.Name(self.members[(owner, attr)]))
        rule = self.hinted.get(attr)
        if rule:
            if _hinted(rule, value, self.classes):
                return updated.with_changes(attr=cst.Name(rule.new))
            if not m.matches(value, m.Name("self") | m.Call(func=m.Name("super"))):
                self.notes.append(
                    f"{self._line(original)}: {_source(original)} left as is "
                    f"(the receiver does not look like a {rule.cls})"
                )
        return updated

    def leave_Call(self, original, updated):
        func = updated.func
        name = _call_name(func)
        live = self._live(func)
        if live:
            return self._live_call(original, updated, *live)
        if isinstance(func, cst.Name) and name in LIVE_ALL and self.binds.star:
            self.errors.append(
                f"{self._line(original)}: {name}() comes from `from kiln import *`: it is "
                f"{LIVE_ALL[name]} now; import {_obj(name)} and rewrite it by hand"
            )
        # getattr(img, "get_texture") would now read the property: report it
        if name in REFLECTION and len(original.args) >= 2:
            arg = original.args[1].value
            if isinstance(arg, cst.SimpleString) and arg.evaluated_value in self.props:
                self.errors.append(
                    f"{self._line(original)}: {name}(..., {arg.value}) names a getter that is "
                    f"now the property {self.props[arg.evaluated_value]}: rewrite it by hand"
                )
        # x.get_texture() -> x.texture
        if isinstance(func, cst.Attribute) and func.attr.value in self.props and not updated.args:
            return func.with_changes(attr=cst.Name(self.props[func.attr.value]))
        # rotate_deg(d) -> rotate(math.radians(d))
        if name in DEGREES and len(updated.args) == 1 and not updated.args[0].keyword:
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
        # is_kind(name=k) -> is_kind(k); not is_kind(k, name=n) or is_kind(kind=k, name=n)
        if name == IS_KIND:
            keywords = {a.keyword.value for a in updated.args if a.keyword}
            positional = any(a.keyword is None and not a.star for a in updated.args)
            if "name" in keywords and "kind" not in keywords and not positional:
                first = next(a for a in updated.args if a.keyword and a.keyword.value == "name")
                rest = [a for a in updated.args if a is not first]
                first = first.with_changes(
                    keyword=None, equal=cst.MaybeSentinel.DEFAULT, comma=cst.MaybeSentinel.DEFAULT
                )
                args = [first, *(a.with_changes(comma=cst.MaybeSentinel.DEFAULT) for a in rest)]
                return updated.with_changes(args=args)
        # Field(diffuse=...) -> Field(diffusion=...)
        if any(r.cls == name for r in self.hinted.values()):
            args = []
            for a in updated.args:
                rule = self.hinted.get(a.keyword.value) if a.keyword else None
                if rule and rule.cls == name:
                    a = a.with_changes(keyword=cst.Name(rule.new))
                args.append(a)
            return updated.with_changes(args=args)
        return updated

    # definitions
    def leave_FunctionDef(self, original, updated):
        name = updated.name.value
        owner = self.classes[-1] if self.classes else None
        if owner is None and name in DROPPED | set(DEGREES):
            return cst.RemoveFromParent()  # the removed function itself
        rule = self.hinted.get(original.name.value)
        if rule and owner == rule.cls:
            return updated.with_changes(name=cst.Name(rule.new))
        if name in self.props and owner:
            prop = cst.Decorator(cst.Name("property"))
            return updated.with_changes(
                name=cst.Name(self.props[name]), decorators=[prop, *updated.decorators]
            )
        return updated

    def visit_Assign(self, node):
        self.in_all += _is_all(node)

    def visit_List(self, node):
        self.name_strings |= _name_strings(node)

    def visit_Set(self, node):
        self.name_strings |= _name_strings(node)

    def visit_Dict(self, node):
        self.name_strings |= _name_strings(node)

    def leave_Assign(self, original, updated):
        if _is_all(original):
            self.in_all -= 1
            if isinstance(updated.value, (cst.List, cst.Tuple)):
                return updated.with_changes(value=self._all(updated.value))
        # enum members: ``ESC = 27`` inside ``class Key``
        owner = self.classes[-1] if self.classes else None
        targets = []
        for t in updated.targets:
            tgt = t.target
            if isinstance(tgt, cst.Name) and (owner, tgt.value) in self.members:
                t = t.with_changes(target=cst.Name(self.members[(owner, tgt.value)]))
            targets.append(t)
        return updated.with_changes(targets=targets)

    def _all(self, seq: cst.List | cst.Tuple) -> cst.List | cst.Tuple:
        """``__all__``: removed names dropped, a degrees name renamed, repeats dropped."""
        elements, seen = [], set()
        for el in seq.elements:
            if isinstance(el.value, cst.SimpleString):
                value = el.value.evaluated_value
                if value in DROPPED:
                    continue
                if value in DEGREES:
                    value = DEGREES[value]
                    el = el.with_changes(value=cst.SimpleString(f'"{value}"'))
                if value in seen:
                    continue
                seen.add(value)
            elements.append(el)
        return seq.with_changes(elements=elements)

    # imports: a dropped name goes, a degrees name is renamed, repeats go, moved modules
    def leave_ImportFrom(self, original, updated):
        module = _dotted(updated.module)
        if module in MODULES:
            updated = updated.with_changes(module=cst.parse_expression(MODULES[module]))
        # ``from kiln import window`` is the live object now (slice 2b-2), not the module
        if isinstance(updated.names, cst.ImportStar):
            return updated
        aliases, seen = [], set()
        for a in updated.names:
            name = _dotted(a.name)
            if name in DROPPED:
                continue
            if name in LIVE_ALL and not updated.relative:
                obj = _obj(name)
                if module not in HOMES[obj]:
                    self.errors.append(
                        f"{self._line(original)}: from {module} import {name}: {obj} is not "
                        f"there; import it from kiln by hand"
                    )
                elif a.asname:
                    self.errors.append(
                        f"{self._line(original)}: from {module} import {name} as "
                        f"{_dotted(a.asname.name)}: import {obj} and rewrite the calls by hand"
                    )
                else:
                    self.imported_live[name] = module
                    name = obj
                    a = a.with_changes(name=cst.Name(obj), asname=None)
            if name in DEGREES:
                name = DEGREES[name]
                a = a.with_changes(name=cst.Name(name))
            key = (name, _dotted(a.asname.name) if a.asname else None)
            if key in seen:
                continue
            seen.add(key)
            aliases.append(a)
        if not aliases:
            return cst.RemoveFromParent()
        last = aliases[-1]
        if updated.rpar is None:  # no parentheses: no trailing comma
            aliases[-1] = last.with_changes(comma=cst.MaybeSentinel.DEFAULT)
        return updated.with_changes(names=aliases)

    # strings: exactly an old name (``__all__``, getattr), or old names as words in prose
    def leave_SimpleString(self, original, updated):
        raw = updated.value
        prefix = re.match(r"^[a-zA-Z]*", raw).group(0)
        quote = raw[len(prefix) :]
        if "b" in prefix.lower():
            return updated
        q = quote[:3] if quote[:3] in ('"""', "'''") else quote[:1]
        body = quote[len(q) : -len(q)]
        if body in self.names and "." not in body:
            if body not in AMBIGUOUS_WORDS or self.in_all or id(original) in self.name_strings:
                return updated.with_changes(value=f"{prefix}{q}{self.names[body]}{q}")
            return updated  # ``set_uniform("Rectangle")``: not ours
        rule = self.hinted.get(body)
        if rule:  # ``self._rate("diffuse", rate)`` inside Field; elsewhere not ours
            if self._in_class(rule):
                return updated.with_changes(value=f"{prefix}{q}{rule.new}{q}")
            return updated
        if body in self.props:
            return updated  # a reflective lookup: leave_Call reports it
        if body in LIVE_ALL:
            self.errors.append(
                f"{self._line(original)}: the string {raw} names {body}, now {LIVE_ALL[body]}: "
                "rewrite it by hand"
            )
            return updated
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
        for key, (new, _) in HINTED.items():  # ``SoundStream.setup`` in prose, qualified
            text = re.sub(rf"\b{re.escape(key)}\b", new, text)
            rule = self.hinted[key.split(".")[1]]
            if self._in_class(rule):  # and as a plain word inside its class's own docstrings
                text = re.sub(rf"(?<![\w.]){rule.old}\b", rule.new, text)
        text = self._live_words(text)
        # an ambiguous old name is rewritten only as code: ``Rectangle``, and ``diffuse``
        # inside class Field (``Field.diffuse`` is qualified, above)
        return QUOTED.sub(self._quoted, text)

    def _quoted(self, w: re.Match) -> str:
        old = w.group(2)
        if old in self.names:
            return w.group(1) + self.names[old]
        rule = self.hinted[old]
        return w.group(1) + rule.new if self._in_class(rule) else w.group(0)

    def _word(self, token: str) -> str:
        if token in self.words:
            return self.words[token]
        if token.endswith("()") and token[:-2] in self.words:
            return self.words[token[:-2]] + "()"
        return token

    # dropped calls and collapsed aliases: delete ``set_circle_resolution(n)`` statements and
    # ``upload_attribute = upload_attribute`` (was ``set_attribute_data = set_attribute``)
    def leave_SimpleStatementSuite(self, original, updated):
        # ``if x: kiln.set_frame_rate(60)``: the setter statements of a one-line suite
        return updated.with_changes(body=self._setter_statements(original, updated.body))

    def _setter_statements(self, original, body):
        """Each setter call statement in ``body`` as an assignment (``window.title = t``)."""
        statements = []
        for st in body:
            if m.matches(st, m.Expr(m.Call())):
                live = self._live(st.value.func)
                if live and (live[1] in LIVE_SETTERS or live[1] in TOGGLES):
                    assign = self._live_assign(st.value, *live)
                    if assign is None:
                        self.errors.append(
                            f"{self._line(original)}: {live[1]}(...) has odd arguments: "
                            "rewrite it by hand"
                        )
                    else:
                        st = assign.with_changes(semicolon=st.semicolon)
            statements.append(st)
        return statements

    def leave_SimpleStatementLine(self, original, updated):
        updated = updated.with_changes(body=self._setter_statements(original, updated.body))
        body = updated.body
        if len(body) == 1 and m.matches(body[0], m.Expr(m.Call())):
            if _call_name(body[0].value.func) in DROPPED:
                return cst.RemoveFromParent()
        if len(body) == 1 and isinstance(body[0], cst.Assign) and len(body[0].targets) == 1:
            tgt, value = body[0].targets[0].target, body[0].value
            if isinstance(tgt, cst.Name) and isinstance(value, cst.Name):
                if tgt.value == value.value and _source(original) != _source(updated):
                    return cst.RemoveFromParent()
        return updated


class Collisions(cst.CSTVisitor):
    """Finds the renames whose new name a local already binds: ``rect`` in ``rect(*rect)``.

    A live name imported bare counts too: ``get_key_pressed`` becomes ``keys``, which a local
    ``keys = [...]`` would shadow. Reported rather than qualified as ``kiln.keys``, as the other
    collisions are: the file keeps the import style its author chose.
    """

    METADATA_DEPENDENCIES = (ScopeProvider, PositionProvider)

    def __init__(self, binds: Bindings | None = None):
        super().__init__()
        self.names = {r.old: r.new for r in rules() if r.kind == "name"} | DEGREES
        self.names |= {old: kind for old, (kind, _) in SCOPE_FUNCS.items()}
        for local, full in (binds or Bindings()).names.items():
            if local in LIVE_ALL and full.rpartition(".")[0] in HOMES[_obj(local)]:
                self.names[local] = _obj(local)  # ``from kiln import get_key_pressed``
        self.skip: set[int] = set()
        self.found: list[str] = []

    def visit_Attribute(self, node):
        self.skip.add(id(node.attr))

    def visit_Arg(self, node):
        if node.keyword is not None:
            self.skip.add(id(node.keyword))

    def visit_Name(self, node):
        new = self.names.get(node.value)
        if not new or id(node) in self.skip:
            return
        scope = self.get_metadata(ScopeProvider, node, None)
        if scope is None or new not in scope:
            return
        binders = [
            a
            for a in scope[new]
            if not isinstance(a, BuiltinAssignment)
            and not isinstance(getattr(a, "node", None), (cst.Import, cst.ImportFrom))
        ]
        if binders:
            line = self.get_metadata(PositionProvider, node).start.line
            self.found.append(
                f"{line}: {node.value} -> {new} collides with a local {new}: rename it by hand"
            )


class Duplicates(cst.CSTVisitor):
    """Finds two definitions of one new name in a block: ``rotate_rad`` and ``rotate_z_rad``."""

    METADATA_DEPENDENCIES = (PositionProvider,)
    NEW = {r.new for r in rules() if r.kind in ("name", "property", "hinted")} | set(
        DEGREES.values()
    )

    def __init__(self):
        super().__init__()
        self.found: list[str] = []

    def _block(self, body):
        seen = set()
        for stmt in body:
            if not isinstance(stmt, cst.FunctionDef) or stmt.name.value not in self.NEW:
                continue
            if any(m.matches(d.decorator, m.Attribute(attr=m.Name())) for d in stmt.decorators):
                continue  # ``@x.setter``
            if stmt.name.value in seen:
                line = self.get_metadata(PositionProvider, stmt).start.line
                self.found.append(
                    f"{line}: a second definition of {stmt.name.value}: merge them by hand"
                )
            seen.add(stmt.name.value)

    def visit_Module(self, node):
        self._block(node.body)

    def visit_IndentedBlock(self, node):
        self._block(node.body)


# --- scopes: paired calls become ``with`` blocks (slice 2b-3) ------------------------------


def _scope_call(stmt: cst.CSTNode) -> tuple[tuple[str, str], bool, cst.Call] | None:
    """((kind, receiver), opens, call) when ``stmt`` is a scope's opening or closing call."""
    if not isinstance(stmt, cst.SimpleStatementLine) or len(stmt.body) != 1:
        return None
    if not m.matches(stmt.body[0], m.Expr(m.Call())):
        return None
    call = stmt.body[0].value
    func = call.func
    name = func.value if isinstance(func, cst.Name) else _call_name(func)
    if name in SCOPE_FUNCS:
        kind, opens = SCOPE_FUNCS[name]
        if opens and call.args:
            return None
        return (kind, ""), opens, call
    if isinstance(func, cst.Attribute) and name in SCOPE_METHODS and not call.args:
        kind, opens = SCOPE_METHODS[name]
        return (kind, _source(func.value)), opens, call
    return None


def _blocks(node: cst.CSTNode):
    """The statement blocks directly inside a compound statement, with whether each is a loop's."""
    loop = isinstance(node, (cst.For, cst.While))
    for child in node.children:
        if isinstance(child, cst.IndentedBlock):
            yield child, loop
        elif isinstance(child, (cst.Else, cst.If, cst.ExceptHandler, cst.Finally)):
            yield from _blocks(child)
        elif isinstance(child, cst.BaseSuite):
            continue  # a one-line suite: no scope call is rewritten there
        elif isinstance(child, cst.CSTNode) and not isinstance(child, cst.BaseExpression):
            if isinstance(child, (cst.ExceptStarHandler, cst.MatchCase)):
                yield from _blocks(child)


class Scopes(cst.CSTTransformer):
    """Folds a scope's opening call, the statements after it and its closing call into ``with``.

    ``push_matrix(); ...; pop_matrix()`` in one block becomes ``with transform(): ...``;
    ``push_style``/``pop_style`` -> ``with style()``, ``begin_shape``/``end_shape(close)`` ->
    ``with shape(close=close)``, ``fbo.begin``/``fbo.end`` and ``texture.bind``/``.unbind``
    -> ``with fbo:``/``with texture:``. Pairs nest; one pair right inside another becomes one
    ``with a, b:``. Inside the block, a closing call right before a ``return`` or ``raise``
    (or a ``continue``/``break`` of a loop around the block) goes, since ``with`` closes the
    scope on the way out; and an ``if``/``else`` whose every branch ends with the closing call
    ends the block. Anything else stays as it is, for ``unfolded`` to report.
    """

    def __init__(self):
        super().__init__()
        self.plans: dict[int, dict[int, tuple[int, cst.Call | None]]] = {}
        self.drop: set[int] = set()  # ids of closing statements the ``with`` replaces

    # planning, top-down: a block's pairs, before its inner blocks are planned
    def visit_Module(self, node):
        self._plan(node)

    def visit_IndentedBlock(self, node):
        self._plan(node)

    def _plan(self, block):
        body = block.body
        stack: list[tuple[int, tuple[str, str]]] = []
        pairs: dict[int, tuple[int, cst.Call | None]] = {}
        for idx, st in enumerate(body):
            if id(st) in self.drop:
                continue
            sc = _scope_call(st)
            if sc:
                kind, opens, call = sc
                if opens:
                    stack.append((idx, kind))
                elif stack and stack[-1][1] == kind:
                    i, _ = stack.pop()
                    if self._inner_closers(body[i + 1 : idx], kind):
                        pairs[i] = (idx, call)
                else:
                    stack.clear()  # crossed or unbalanced: the rest is for a hand fix
            elif stack and isinstance(st, cst.If):
                ends = self._branch_ends(st, stack[-1][1])
                if ends is not None:
                    i, kind = stack.pop()
                    if self._inner_closers([*body[i + 1 : idx], st], kind, ends):
                        pairs[i] = (idx, None)
                        self.drop.update(id(e) for e in ends)
        if pairs:
            self.plans[id(block)] = pairs

    def _branch_ends(self, node: cst.If, kind) -> list[cst.CSTNode] | None:
        """The closing calls that end every branch of an ``if``/``elif``/``else``, or None."""
        ends, call_src = [], None
        branch = node
        while True:
            body = branch.body
            if not isinstance(body, cst.IndentedBlock) or not body.body:
                return None
            last = body.body[-1]
            sc = _scope_call(last)
            if not sc or sc[0] != kind or sc[1]:
                return None
            if call_src is not None and _source(sc[2]) != call_src:
                return None  # ``end_shape(True)`` here and ``end_shape()`` there
            call_src = _source(sc[2])
            ends.append(last)
            orelse = branch.orelse
            if orelse is None:
                return None
            if isinstance(orelse, cst.Else):
                body = orelse.body
                if not isinstance(body, cst.IndentedBlock) or not body.body:
                    return None
                last = body.body[-1]
                sc = _scope_call(last)
                if not sc or sc[0] != kind or sc[1] or _source(sc[2]) != call_src:
                    return None
                ends.append(last)
                return ends
            branch = orelse

    def _inner_closers(self, stmts, kind, ends=()) -> bool:
        """Marks the closing calls nested in ``stmts`` that a jump follows; False if one is not."""
        found: list[cst.CSTNode] = []
        ok = True
        skip = {id(e) for e in ends}

        def walk(block_body, loops: int):
            nonlocal ok
            opened = 0  # the block's own scopes of this kind: their closing calls pair there
            for n, st in enumerate(block_body):
                sc = _scope_call(st)
                if sc and sc[0] == kind and sc[1]:
                    opened += 1
                elif sc and sc[0] == kind and opened:
                    opened -= 1
                elif sc and sc[0] == kind and id(st) not in skip:
                    after = block_body[n + 1] if n + 1 < len(block_body) else None
                    jump = (
                        after.body[0]
                        if isinstance(after, cst.SimpleStatementLine) and after.body
                        else None
                    )
                    if isinstance(jump, JUMPS) or (isinstance(jump, LOOP_JUMPS) and not loops):
                        found.append(st)
                    else:
                        ok = False
                if isinstance(st, cst.BaseCompoundStatement) and not isinstance(st, NOT_INTO):
                    for blk, loop in _blocks(st):
                        walk(blk.body, loops + loop)

        for st in stmts:
            if isinstance(st, cst.BaseCompoundStatement) and not isinstance(st, NOT_INTO):
                for blk, loop in _blocks(st):
                    walk(blk.body, loop)
        if ok:
            self.drop.update(id(f) for f in found)
        return ok

    # rewriting, bottom-up
    def leave_Module(self, original, updated):
        return updated.with_changes(body=self._fold(original, updated))

    def leave_IndentedBlock(self, original, updated):
        body = self._fold(original, updated)
        if not body:
            body = [cst.SimpleStatementLine([cst.Pass()])]
        return updated.with_changes(body=body)

    def _fold(self, original, updated):
        pairs = self.plans.get(id(original), {})
        orig, upd = original.body, updated.body
        drop = self.drop

        def item(k: int, closer: cst.Call | None) -> cst.WithItem:
            call = upd[k].body[0].value
            func = call.func
            name = func.value if isinstance(func, cst.Name) else func.attr.value
            if name in SCOPE_FUNCS:
                new = SCOPE_FUNCS[name][0]
                func = (
                    cst.Name(new)
                    if isinstance(func, cst.Name)
                    else func.with_changes(attr=cst.Name(new))
                )
                args = []
                if new == "shape" and closer is not None and closer.args:
                    first = closer.args[0]
                    if first.keyword is None:
                        first = first.with_changes(
                            keyword=cst.Name("close"),
                            equal=cst.AssignEqual(
                                cst.SimpleWhitespace(""), cst.SimpleWhitespace("")
                            ),
                        )
                    args = [first.with_changes(comma=cst.MaybeSentinel.DEFAULT)]
                return cst.WithItem(cst.Call(func, args))
            return cst.WithItem(func.value)

        def comments(lines) -> list[cst.EmptyLine]:
            return [ln for ln in lines if ln.comment is not None]

        def build(lo: int, hi: int) -> list[cst.BaseStatement]:
            out, k = [], lo
            while k < hi:
                if id(orig[k]) in drop:
                    k += 1
                    continue
                if k not in pairs:
                    out.append(upd[k])
                    k += 1
                    continue
                end, closer = pairs[k]
                items = [item(k, closer)]
                footer = []
                head = upd[k]
                a, b = k + 1, (end if closer is not None else end + 1)
                if closer is not None:
                    footer += comments(upd[end].leading_lines)
                # one pair right inside another: ``with a, b:``
                while (
                    closer is not None
                    and a in pairs
                    and pairs[a][1] is not None
                    and pairs[a][0] == b - 1
                    and not comments(upd[a].leading_lines)
                    and not upd[a].trailing_whitespace.comment
                ):
                    inner_end, inner_closer = pairs[a]
                    items.append(item(a, inner_closer))
                    footer = comments(upd[inner_end].leading_lines) + footer
                    a, b = a + 1, b - 1
                items = [
                    it.with_changes(comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")))
                    if n < len(items) - 1
                    else it
                    for n, it in enumerate(items)
                ]
                inner = build(a, b) or [cst.SimpleStatementLine([cst.Pass()])]
                out.append(
                    cst.With(
                        items=items,
                        body=cst.IndentedBlock(
                            body=inner,
                            header=head.trailing_whitespace,
                            footer=[ln.with_changes(indent=True) for ln in footer],
                        ),
                        leading_lines=head.leading_lines,
                    )
                )
                k = end + 1
            return out

        if not pairs and not any(id(st) in drop for st in orig):
            return upd
        return build(0, len(orig))


class ScopeImports(cst.CSTTransformer):
    """After the folds: imports of the old scope functions become the new ones, and ``__all__``.

    An old name still used (a scope left for a hand fix) keeps its import.
    """

    def __init__(self, used: set[str]):
        super().__init__()
        self.used = used

    def leave_ImportFrom(self, original, updated):
        if isinstance(updated.names, cst.ImportStar):
            return updated
        aliases, have = [], {_dotted(a.name) for a in updated.names}
        changed = False
        for a in updated.names:
            name = _dotted(a.name)
            if name in SCOPE_FUNCS and not a.asname and name not in self.used:
                changed = True
                new = SCOPE_FUNCS[name][0]
                if new in self.used and new not in have:
                    have.add(new)
                    aliases.append(a.with_changes(name=cst.Name(new)))
                continue
            aliases.append(a)
        if not changed:
            return updated
        if not aliases:
            return cst.RemoveFromParent()
        if updated.rpar is None:
            aliases[-1] = aliases[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)
        return updated.with_changes(names=aliases)

    def leave_Assign(self, original, updated):
        if not _is_all(original) or not isinstance(updated.value, (cst.List, cst.Tuple)):
            return updated
        elements, seen = [], set()
        for el in updated.value.elements:
            if isinstance(el.value, cst.SimpleString):
                value = el.value.evaluated_value
                if value in SCOPE_FUNCS:
                    value = SCOPE_FUNCS[value][0]
                    el = el.with_changes(value=cst.SimpleString(f'"{value}"'))
                if value in seen:
                    continue
                seen.add(value)
            elements.append(el)
        values = [_string(el) for el in updated.value.elements]
        # a sorted ``__all__`` stays sorted (``set_style`` became ``style`` in place already)
        rest = [v for v in values if v not in SCOPE_NEW]
        if None not in values and rest == sorted(rest):
            commas = [el.comma for el in elements]
            elements = [
                el.with_changes(comma=c)
                for el, c in zip(sorted(elements, key=_string), commas, strict=True)
            ]
        if elements:  # the last element keeps the old last one's comma, or its lack
            elements[-1] = elements[-1].with_changes(comma=updated.value.elements[-1].comma)
        return updated.with_changes(value=updated.value.with_changes(elements=elements))


def _string(el: cst.BaseElement) -> str | None:
    """An ``__all__`` element's string, or None."""
    return el.value.evaluated_value if isinstance(el.value, cst.SimpleString) else None


class _Used(cst.CSTVisitor):
    """The bare names a module uses outside its imports, and the names its ``__all__`` lists."""

    def __init__(self):
        super().__init__()
        self.used: set[str] = set()
        self.attrs: set[int] = set()

    def visit_Import(self, node):
        return False

    def visit_ImportFrom(self, node):
        return False

    def visit_Attribute(self, node):
        self.attrs.add(id(node.attr))

    def visit_Name(self, node):
        if id(node) not in self.attrs:
            self.used.add(node.value)

    def visit_Assign(self, node):
        if _is_all(node) and isinstance(node.value, (cst.List, cst.Tuple)):
            for el in node.value.elements:
                if isinstance(el.value, cst.SimpleString):
                    v = el.value.evaluated_value
                    self.used.add(SCOPE_FUNCS[v][0] if v in SCOPE_FUNCS else v)


class Unfolded(cst.CSTVisitor):
    """Every scope call left after the folds, each with why it needs a hand fix."""

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, keep: set[int] = frozenset()):
        super().__init__()
        self.found: list[str] = []
        self.keep = keep
        self.functions: list[str] = []
        self.finally_depth = 0
        self.kinds: dict[tuple[str, str], set[str]] = {}  # kind -> functions that open/close

    def visit_FunctionDef(self, node):
        self.functions.append(node.name.value)

    def leave_FunctionDef(self, node):
        self.functions.pop()

    def visit_Finally(self, node):
        self.finally_depth += 1

    def leave_Finally(self, node):
        self.finally_depth -= 1

    def visit_SimpleStatementLine(self, node):
        sc = _scope_call(node)
        line = self.get_metadata(PositionProvider, node).start.line
        if line in self.keep:
            return
        if sc:
            kind, opens, call = sc
            what = _source(call.func)
            if self.finally_depth and not opens:
                why = "closes a scope in a `finally`: make it a `with` block by hand"
            else:
                why = (
                    "has no partner in its block (a conditional scope, crossed scopes, or one "
                    "spanning methods: use `with`, or contextlib.ExitStack across methods)"
                )
            self.found.append(f"{line}: {what}() {why}")
            return
        for st in node.body:  # a scope call inside a longer line, or as a value
            for call in m.findall(st, m.Call()):
                name = _call_name(call.func)
                if name in SCOPE_FUNCS:
                    self.found.append(f"{line}: {name}() is not a statement of its own: by hand")

    def visit_SimpleStatementSuite(self, node):
        line = self.get_metadata(PositionProvider, node).start.line
        for call in m.findall(node, m.Call()):
            if _call_name(call.func) in SCOPE_FUNCS and line not in self.keep:
                self.found.append(f"{line}: {_call_name(call.func)}() in a one-line suite: by hand")
        return False


def fold_scopes(code: str, keep: set[int] = frozenset()) -> tuple[str, list[str]]:
    """Folds the scope pairs in ``code`` into ``with`` blocks; returns (code, hand fixes)."""
    if not any(w in code for w in (*SCOPE_FUNCS, *SCOPE_METHODS)):
        return code, []
    tree = cst.parse_module(code).visit(Scopes())
    used = _Used()
    tree.visit(used)
    tree = tree.visit(ScopeImports(used.used))
    code = tree.code
    unfolded = Unfolded(keep_lines(code))
    MetadataWrapper(cst.parse_module(code)).visit(unfolded)
    return code, unfolded.found


def rewrite_source(src: str) -> Outcome:
    """Rewrites one file's source; problems come back as ``line: message`` strings."""
    try:
        wrapper = MetadataWrapper(cst.parse_module(src))
    except cst.ParserSyntaxError as e:
        return Outcome(src, [f"does not parse, skipped: {e}"], write=False)
    binds = bindings(wrapper)
    collisions = Collisions(binds)
    wrapper.visit(collisions)
    if collisions.found:
        return Outcome(src, [*collisions.found, "not rewritten"], write=False)
    context = CodemodContext()
    renamer = Renamer(context, keep_lines(src), binds)
    try:
        tree = wrapper.visit(renamer)
        tree = AddImportsVisitor(context).transform_module(tree)
        code = tree.code
        duplicates = Duplicates()
        MetadataWrapper(cst.parse_module(code)).visit(duplicates)
        code, unfolded = fold_scopes(code)
    except Exception as e:  # noqa: BLE001  (one file's failure is reported, the run goes on)
        return Outcome(src, [f"rewrite failed, skipped: {type(e).__name__}: {e}"], write=False)
    return Outcome(code, renamer.errors + duplicates.found + unfolded, renamer.notes)


def rewrite(path: Path) -> Outcome:
    out = rewrite_source(path.read_text())
    if out.write and out.code != path.read_text():
        path.write_text(out.code)
    return out


# --- the check -----------------------------------------------------------------------------


class Finder(cst.CSTVisitor):
    """Collects every remaining use of an applied old name, as (line, name)."""

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self):
        super().__init__()
        self.found: list[tuple[int, str]] = []
        rs = rules()
        self.names = {r.old for r in rs if r.kind == "name"} | set(DEGREES) | DROPPED
        self.names |= set(SCOPE_FUNCS)
        self.props = {r.old for r in rs if r.kind == "property"}
        self.members = {(r.cls, r.old) for r in rs if r.kind == "member"}
        self.hinted = {r.old: r for r in rs if r.kind == "hinted"}
        self.classes: list[str] = []
        self.attrs: set[int] = set()
        self.in_all = 0
        self.name_strings: set[int] = set()
        self.keep: set[int] = set()
        self.apps: list[bool] = []
        self.app_classes: set[str] = set()
        self.binds = Bindings()

    def _add(self, node, name):
        line = self.get_metadata(PositionProvider, node).start.line
        if line in self.keep:
            return
        self.found.append((self.get_metadata(PositionProvider, node).start.line, name))

    def visit_ClassDef(self, node):
        self.classes.append(node.name.value)
        self.apps.append(_is_app(node, self.app_classes, self.binds))
        if self.apps[-1]:
            self.app_classes.add(node.name.value)

    def leave_ClassDef(self, node):
        self.classes.pop()
        self.apps.pop()

    def visit_Assign(self, node):
        self.in_all += _is_all(node)

    def leave_Assign(self, node):
        self.in_all -= _is_all(node)

    def visit_List(self, node):
        self.name_strings |= _name_strings(node)

    def visit_Set(self, node):
        self.name_strings |= _name_strings(node)

    def visit_Dict(self, node):
        self.name_strings |= _name_strings(node)

    def visit_Name(self, node):
        if node.value in self.names:
            self._add(node, node.value)
        rule = self.hinted.get(node.value)
        if rule and id(node) not in self.attrs and self.classes and self.classes[-1] == rule.cls:
            self._add(node, f"{rule.cls}.{node.value}")

    def visit_Attribute(self, node):
        self.attrs.add(id(node.attr))
        attr, value = node.attr.value, node.value
        owner = (
            value.attr.value if isinstance(value, cst.Attribute) else getattr(value, "value", None)
        )
        if (owner, attr) in self.members:
            self._add(node, f"{owner}.{attr}")
        if attr in LIVE_ALL and (
            _live_target(attr, _dotted(value), self.binds) or _misplaced(node, self.binds)
        ):
            self._add(node, attr)
        if attr in APP_ATTRS and (
            (m.matches(value, m.Name("self")) and self.apps and self.apps[-1])
            or _app_receiver(value)
        ):
            self._add(node, f"App.{attr}")
        if _old_window_attr(node, self.binds):
            self._add(node, f"window.{attr} (the old module)")
        if attr in self.props:
            self._add(node, attr)
        rule = self.hinted.get(attr)
        if rule and _hinted(rule, value, self.classes):
            self._add(node, f"{rule.cls}.{attr}")

    def visit_SimpleStatementLine(self, node):
        sc = _scope_call(node)
        if sc and sc[0][1]:  # ``fbo.begin()``, ``texture.unbind()``
            self._add(node, f"{_source(sc[2].func)}()")

    def visit_FunctionDef(self, node):
        name = node.name.value
        owner = self.classes[-1] if self.classes else None
        if name in self.props and owner:
            self._add(node, name)
        if f"{owner}.{name}" in SCOPE_ROWS:
            self._add(node, f"{owner}.{name}")
        rule = self.hinted.get(name)
        if rule and owner == rule.cls:
            self._add(node, f"{rule.cls}.{name}")

    def visit_ImportFrom(self, node):
        if _dotted(node.module) in MODULES:
            self._add(node, _dotted(node.module))
        if not isinstance(node.names, cst.ImportStar) and _dotted(node.module).startswith("kiln"):
            for a in node.names:
                if _dotted(a.name) in LIVE_ALL:
                    self._add(node, _dotted(a.name))

    def visit_Call(self, node):
        name = _call_name(node.func)
        if isinstance(node.func, cst.Name) and name in LIVE_ALL and self.binds.star:
            self._add(node, f"{name} (from kiln import *)")
        if name == IS_KIND:
            keywords = {a.keyword.value for a in node.args if a.keyword}
            positional = any(a.keyword is None and not a.star for a in node.args)
            if "name" in keywords and "kind" not in keywords and not positional:
                self._add(node, "is_kind(name=)")
        for a in node.args:
            rule = self.hinted.get(a.keyword.value) if a.keyword else None
            if rule and rule.cls == name:
                self._add(a, f"{rule.cls}({a.keyword.value}=)")

    def visit_SimpleString(self, node):
        body = node.evaluated_value
        if not isinstance(body, str):
            return
        named = self.in_all or id(node) in self.name_strings
        if body in self.names and (body not in AMBIGUOUS_WORDS or named):
            self._add(node, body)
        elif body in self.props or body in LIVE_ALL:  # getattr(x, "get_texture")
            self._add(node, f'"{body}"')
        elif LIVE_PROSE.search(body):
            self._add(node, f"{LIVE_PROSE.search(body).group(2)} (in prose)")
        elif PROSE_DOTTED.search(body):
            self._add(node, f"{PROSE_DOTTED.search(body).group(1)} (in prose, on a module)")
        # a removed name in prose (``kiln.rotate_deg(angle)`` in a docstring example): the word
        # pass cannot rewrite it, since the call changes shape
        for word in sorted(set(re.findall(r"\w+", body)) & (set(DEGREES) | DROPPED)):
            if body != word:
                self._add(node, f"{word} (in prose)")


def check(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        if path in SKIP:
            continue
        try:
            tree = MetadataWrapper(cst.parse_module(path.read_text()))
        except cst.ParserSyntaxError as e:
            print(f"{_rel(path)}: does not parse: {e}")
            total += 1
            continue
        finder = Finder()
        finder.keep = keep_lines(path.read_text())
        finder.binds = bindings(tree)
        tree.visit(finder)
        duplicates = Duplicates()
        tree.visit(duplicates)
        for line, name in finder.found:
            print(f"{_rel(path)}:{line}: {name}")
        for problem in duplicates.found:
            print(f"{_rel(path)}:{problem}")
        total += len(finder.found) + len(duplicates.found)
    print(f"{total} old names")
    return 1 if total else 0


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def files(roots: list[Path] | None = None) -> list[Path]:
    out = []
    for d in roots or [ROOT / d for d in DIRS]:
        if d.is_file():
            out.append(d.resolve())
            continue
        out += sorted(p.resolve() for p in d.rglob("*.py") if "__pycache__" not in p.parts)
    return [p for p in out if p not in SKIP]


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
    # live rows: the property or method they became (``get_mouse_x`` -> ``mouse.x``)
    for key, new in LIVE_ALL.items():
        out[key] = new.removeprefix("int(").removesuffix(" * 1000)")
    out.update({f"App.{k}": f"kiln.{v}" for k, v in APP_ATTRS.items()})
    out.update(SCOPE_ROWS)  # ``push_matrix`` -> ``transform``, ``Fbo.begin`` -> ``Fbo``
    return out


QUARTO = ROOT / "docs" / "_quarto.yml"
QUARTO_ENTRY = re.compile(r"^(\s+- (?:name: )?)([\w.]+)(\s*)$")
QUARTO_EXCLUDE = re.compile(r"^(\s+exclude: \[)([^\]]*)(\].*)$")
# (class, member) -> new member, for ``exclude:`` lists; the class by its old and new name
MEMBER_NAMES = {}
for _key, _new in [*NAMES.items(), *PROPERTIES.items(), *((k, v[0]) for k, v in HINTED.items())]:
    if "." in _key:
        _cls, _member = _key.split(".")
        for _c in {_cls, NAMES.get(_cls, _cls)}:
            MEMBER_NAMES[(_c, _member)] = _new.split(".")[-1]


def rewrite_quarto(text: str) -> str:
    """Renames the API reference's entries in ``docs/_quarto.yml``; drops removed and repeated.

    The reference build fails on a name that no longer exists, so this config moves with the
    code; the docs pages wait for item 4.
    """
    names = doc_names()
    lines, seen, block, entry = [], set(), False, None
    for line in text.split("\n"):
        block = block or line.startswith("quartodoc:")
        mt = QUARTO_ENTRY.match(line) if block else None
        if mt and not line.lstrip().startswith("- title"):
            ns, _, bare = (
                mt.group(2).rpartition(".")
                if mt.group(2).startswith(("testing.", "agents."))
                else ("", "", mt.group(2))
            )
            entry = bare
            new = names.get(bare, bare)
            if bare in LIVE_ALL:  # one entry per object; the sound readings as Master methods
                obj, _, member = new.partition(".")
                new = obj if obj != "master" else ""
                if obj == "master" and bare in LIVE_METHODS:
                    new = f"Master.{member}"
            new = f"{ns}.{new}" if ns and new else new
            if not new or new in seen:
                continue
            seen.add(new)
            line = mt.group(1) + new + mt.group(3)
        if block and (ex := QUARTO_EXCLUDE.match(line)):
            # ``exclude: [set_attribute, ...]`` under ``- name: Vbo``: that class's members
            members = [m.strip() for m in ex.group(2).split(",")]
            members = [MEMBER_NAMES.get((entry, m), m) for m in members]
            line = ex.group(1) + ", ".join(dict.fromkeys(filter(None, members))) + ex.group(3)
        lines.append(line)
    return "\n".join(lines)


def ruff(paths: list[Path]) -> None:
    """Lints and formats the rewritten files: sorted imports, wrapped lines."""
    if not paths:
        return
    args = [str(p) for p in paths]
    for cmd in (["check", "--fix", "--quiet"], ["format", "--quiet"]):
        done = subprocess.run([sys.executable, "-m", "ruff", *cmd, *args], check=False)
        if done.returncode:
            print(f"ruff {cmd[0]} left problems (above): fix them by hand")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", type=Path, help="files or dirs (default: the repo)")
    parser.add_argument("--check", action="store_true", help="report old names; rewrite nothing")
    parser.add_argument("--rows", action="store_true", help="print the row classification")
    parser.add_argument("--no-ruff", action="store_true", help="skip ruff on rewritten files")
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
    quarto = QUARTO if not args.paths else None
    if args.check:
        stale = bool(quarto) and rewrite_quarto(quarto.read_text()) != quarto.read_text()
        if stale:
            print(f"{_rel(quarto)}: old names in the quartodoc sections")
        return check(files(args.paths)) or int(stale)
    changed, errors = [], 0
    for p in files(args.paths):
        before = p.read_text()
        out = rewrite(p)
        for note in out.notes:
            print(f"note: {_rel(p)}:{note}")
        for error in out.errors:
            print(f"error: {_rel(p)}:{error}")
        errors += len(out.errors)
        if p.read_text() != before:
            changed.append(p)
    if not args.no_ruff:
        ruff(changed)
    if quarto:
        text = rewrite_quarto(quarto.read_text())
        if text != quarto.read_text():
            quarto.write_text(text)
            changed.append(quarto)
    for p in changed:
        print(f"rewrote {_rel(p)}")
    print(f"{len(changed)} files rewritten, {errors} problems to fix by hand")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
