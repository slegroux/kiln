"""The 0.2.0 rename codemod: rewrites Kiln code from the old names to the new ones.

The spec is ``docs/naming.yml`` (old -> new). This script applies the rows it can apply
mechanically and lists the rest as deferred, each with the slice that will take it. Run it with
``uv run python scripts/rename_api.py``:

- with no flags it rewrites the ``.py`` files under ``src``, ``tests``, ``examples``,
  ``scripts`` and ``bench`` with libcst, definitions in ``src/kiln`` included, then runs
  ``ruff check --fix`` and ``ruff format`` on the files it changed; give paths to rewrite only
  those files or directories (another branch's or repo's code, say);
- ``--check`` rewrites nothing, reports every old name still in the code for the rows applied so
  far, and exits 1 if there is one. It also flags a bare ``kiln.transform()``, ``shape(...)``
  or argument-less ``style()`` statement (a no-op without ``with``). What may be an old name
  but is on a receiver not known to be Kiln's (``mesh.set_attribute``, ``conn.begin()``) is
  printed as a note, which counts only with ``--strict``;
- ``--rows`` prints the classification: every row of the spec, applied now or deferred (and to
  which slice).

It is idempotent: a second run finds nothing to change. Docs (``.qmd``) are not touched yet.

Internal migration tool: not hardened for arbitrary user code. It migrates this repo and
swarm, and is not shipped for users' code. Known limits, none of which occurs in either repo
(checked 2026-10-12):

- the 2b-6 object methods (``SHAPE_METHODS``) are rewritten on any receiver but ``self``, with
  no Kiln-receiver gating, in files with or without a kiln import, and ``--check`` counts them
  the same way: ``lc.set_colors("red")`` (matplotlib) becomes ``lc.colors = "red"``,
  ``el.get_attribute("href")`` (selenium) ``el.attributes["href"]``, ``prog.set_uniform(n, v)``
  ``prog[n] = v``, and a local class's own method is rewritten at its call sites;
- ``draw_ellipses`` sizes are halved element by element only in a list or tuple of number
  literals; a list holding names (``[[w, h]]``), a comprehension or a list variable becomes
  ``x / 2``, a ``TypeError`` at run time (numpy arrays are fine);
- ``random_uniform(high=5)`` becomes ``random(5, 1.0)``: a lone ``low``/``high`` keyword is
  read as ``low``;
- the old int-mode check flags any receiver's ``.blend``/``.winding``/``.rect_mode`` compared
  with an int (any operator), and ``int(X.Blend.ADD)`` on any ``X``, including another
  package's ``BlendMode``; ``style(rect_mode=1)`` is reported as ``style(1)``;
- ``BlendMode`` imported from another package under an alias is renamed inside that import,
  and a local ``class BlendMode`` in a file without a kiln import is renamed.

Kinds of applied rows:

- ``name``: an identifier renamed everywhere it appears (function, class, method, property,
  keyword, parameter, import, attribute), in ``__all__`` and other strings that are exactly the
  old name, and as a whole word in strings and comments. A list or set of strings, or a dict's
  string keys, counts as a list of names like ``__all__`` (a coverage test's exemption list)
  when it also holds a public Kiln name or its target says so (``skip``, ``exempt``,
  ``elsewhere``, ``names``); an ambiguous old name in any other collection (a UI's labels) is
  left as is, with a note.
- ``member``: an enum member, ``Key.ESC`` -> ``Key.ESCAPE``.
- ``property``: a getter method that becomes a read-only property: ``x.get_texture()`` ->
  ``x.texture``, and the definition gains ``@property``.
- ``hinted``: a member whose old name another class also uses for something else. It is renamed
  on receivers with an identifier that matches the hint (``vbo.set_attribute``, ``audio_stream
  .setup``, but not ``mesh.set_attribute`` or ``upstream.setup``), as a keyword of a call to its
  class (``Field(diffuse=...)``), and inside its own class (``self.diffuse``, parameters,
  strings), and on a receiver the file constructs as the class (``s = kiln.SoundStream()``).
  Other receivers are left as they are and listed as notes.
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
  Methods fold only on a Kiln receiver: one whose last name matches its class's hint
  (``self.fbo``, ``blur_shader``, ``img``; ``RECEIVER_HINTS``) or that the file constructs
  (``self.trails = kiln.Fbo(...)``, and its ``.texture``; ``Receivers``); any other receiver's
  ``begin``/``end``/``bind``/``unbind`` (a database's, pyglet's) is left as is, with a note.
  Pairs nest, and a pair right inside another shares its ``with``. Inside the block, a closing
  call right before a bare or simple-valued ``return`` or ``raise`` (``return``, ``return x``,
  ``raise Error``; or the ``continue``/``break`` of a loop around the block) goes, unless it is
  inside a ``try`` with a ``finally``; and an ``if``/``else`` whose every branch ends with the
  closing call ends the block. ``set_style(s)`` -> ``style(s)``. Imports and ``__all__``
  follow. A ``# rename_api: keep`` line is not folded. Reported as hand fixes: a scope call
  with no partner in its block (a conditional scope, crossed scopes, a closing call before a
  computed ``return``/``raise`` value or inside a ``try`` with a ``finally``, a scope spanning
  methods, which takes ``contextlib.ExitStack``), a closing call in a ``finally``, a nested
  closing call no jump follows, a receiver that is not a name or an attribute chain
  (``fbos[i].begin()``), and a scope call inside a longer line.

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
import functools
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
    # colour (slice 2b-4): the pure twins take the plain names
    "Color.get_lerped": "Color.lerp",
    "Color.get_inverted": "Color.invert",
    "Color.get_clamped": "Color.clamp",
    # modes (slice 2b-5): StrEnums named after their setting
    "BlendMode": "Blend",
    "PolyWindingMode": "Winding",
}
MEMBERS = {
    "Key.ESC": "Key.ESCAPE",
    "Key.DEL": "Key.DELETE",
    "BlendMode.DISABLED": "Blend.REPLACE",
}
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
    # colour (slice 2b-4)
    "Color.get_hex": "Color.hex",
    "Color.get_hue": "Color.hue",
    "Color.get_saturation": "Color.saturation",
    "Color.get_brightness": "Color.brightness",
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
AMBIGUOUS_WORDS = {"Scroll", "Rectangle", "diffuse", "regrow", "BlendMode"}
# Names other libraries use too (``skia.BlendMode``): renamed as a bare name unless the file
# imports it from elsewhere, and as an attribute only on a Kiln receiver (``kiln.BlendMode``).
KILN_ONLY = {"BlendMode"}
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
SCOPE_CLASSES = {"begin": ("Fbo", "Shader"), "bind": ("Texture", "Image")}
LOOP_JUMPS = (cst.Continue, cst.Break)
NOT_INTO = (cst.FunctionDef, cst.ClassDef, cst.Lambda)

# --- slice 2b-4: the colour model --------------------------------------------------------------
# One current colour became separate fill, stroke and tint colours. The rewrite is not
# mechanical: which new setter an old ``set_color(c)`` becomes depends on the drawing state at
# that point, so each function body is walked in statement order with the state the old calls
# set (fill on or off, an explicit stroke colour, the last colour set). Branches are walked
# with a copy each, and where they disagree the state is unknown from there on.

COLOUR_FUNCS = {
    "set_color",
    "set_hex_color",
    "fill",
    "no_fill",
    "set_stroke_color",
    "no_stroke",
    "set_line_width",
    "draw_bitmap_string",
    "draw_bitmap_string_highlight",
}
COLOUR_GONE = COLOUR_FUNCS - {"fill"}
COLOUR_NEW = ("fill", "stroke", "tint", "text", "style")
# the colour rows: spec key -> what the docs map reads it as, until item 4
COLOUR_ROWS = {
    "set_color": "fill",
    "set_hex_color": "fill",
    "fill": "fill",
    "no_fill": "fill",
    "set_stroke_color": "stroke",
    "no_stroke": "stroke",
    "set_line_width": "stroke",
    "draw_bitmap_string": "text",
    "draw_bitmap_string_highlight": "text",
    "TrueTypeFont.draw_string": "text",
}
# (``get_hex`` and the other getters are in PROPERTIES, ``get_lerped`` and the others in NAMES)
# Color's setters: a statement ``c.set_hue(h)`` -> ``c.hue = h``
COLOR_SETTERS = {
    "Color.set_hue": "hue",
    "Color.set_saturation": "saturation",
    "Color.set_brightness": "brightness",
}
# Color methods that edited in place and return a new Color now: ``c.lerp(d, t)`` as a
# statement -> ``c = c.lerp(d, t)`` on a receiver known to be a Color, else a hand fix
COLOR_RETURNS = ("lerp", "invert", "clamp")
# done by hand: ``set_hsb`` (a new colour, not an edit), ``limit()`` (255) and the in-place
# ``lerp``/``invert``/``clamp`` that now return a new Color (``--check`` flags bare statements)
COLOR_HAND = {"Color.set_hsb", "Color.limit", "Color.lerp", "Color.invert", "Color.clamp"}
# Style fields: ``style(line_width=2)`` keywords and the attributes of a style
STYLE_FIELDS = {
    "Style.color": "fill",
    "Style.stroke_color": "stroke",
    "Style.line_width": "stroke_width",
    "Style.blend_mode": "blend",
    "Style.poly_mode": "winding",
}
STYLE_KEYWORDS = {k.split(".")[1]: v for k, v in STYLE_FIELDS.items()}
# what draws: shapes and text take fill and stroke, objects' ``.draw()`` takes tint
SHAPE_CALLS = {
    "circle",
    "circles",
    "ellipse",
    "draw_ellipse",
    "draw_ellipses",
    "rect",
    "rects",
    "draw_rect_rounded",
    "draw_rect_rounded_corners",
    "line",
    "lines",
    "triangle",
    "bezier",
    "curve",
    "shape",
    "vertex",
    "vertices",
}
TEXT_CALLS = {"draw_bitmap_string", "draw_bitmap_string_highlight", "text", "draw_string"}
# the old keyword names, in their positional order
BITMAP_STRING = ("text", "x", "y", "scale")
HIGHLIGHT_STRING = ("text", "x", "y", "background", "foreground", "scale")
# Kiln calls that draw nothing (a helper call statement that is not one of these may draw)
# a receiver whose ``.draw()`` draws an image-like object, which takes tint
OBJECT_HINT = re.compile(
    r"(?:^|_)(?:img|image|tex|texture|fbo|mesh|vbo|field|food|trail|canvas|sprite|photo|jar"
    r"|layer|picture|grid|heat|scent|smell)s?\d*$",
    re.IGNORECASE,
)
# Kiln classes whose ``.draw()`` takes tint: ``kiln.Mesh(...).draw()``
OBJECT_CLASSES = {"Image", "Texture", "Fbo", "Mesh", "Vbo", "Field"}
QUIET_PREFIXES = ("upload", "write", "set_", "add_", "update")
# old method calls on any receiver (unique names): ``font.draw_string``, ``c.set_hue(h)``
COLOUR_METHODS = {"draw_string", "set_hue", "set_saturation", "set_brightness", "set_hsb"}
QUIET_CALLS = {
    "translate",
    "rotate",
    "scale",
    "reset_matrix",
    "apply_matrix",
    "rect_mode",
    "winding",
    "curve_resolution",
    "enable_alpha_blending",
    "disable_alpha_blending",
    "enable_blend_mode",
    "disable_blend_mode",
    "append",
    "extend",
}


# --- slice 2b-5: blend(), StrEnum modes ------------------------------------------------------
# A call on a Kiln receiver (``kiln.``) becomes the new expression, ``{r}`` being the receiver
# and ``{b}`` the file's ``Blend`` (bare when it imports it from kiln, else ``kiln.Blend``);
# ``{a}`` keeps the call's arguments (``enable_blend_mode(m)`` -> ``blend(m)``).
MODE_CALLS = {
    "enable_blend_mode": "{r}blend({a})",
    "enable_alpha_blending": "{r}blend({b}.ALPHA)",
    "disable_alpha_blending": "{r}blend({b}.REPLACE)",
    "disable_blend_mode": "{r}blend({b}.REPLACE)",
    "get_rect_mode": "{r}current_style().rect_mode",
}
# what the docs map reads them as, until item 4 (``get_rect_mode`` as removed: the reference
# lists ``current_style`` under Style already)
MODE_ROWS = {
    "enable_blend_mode": "blend",
    "enable_alpha_blending": "blend",
    "disable_alpha_blending": "blend",
    "disable_blend_mode": "blend",
    "get_rect_mode": "",
}
OLD_MEMBER = re.compile(r"\b(?:BlendMode|Blend)\.DISABLED\b")
# The modes took oF's or GL's ints before 2b-5 (``rect_mode(1)``, ``Blend(2)``); they take names
# now, so ``--check`` flags an int literal given to one (or ``int(Blend.ADD)``, or a Style
# field compared with an int, which is now always False).
MODE_ENUMS = {"Blend", "BlendMode", "Winding", "PolyWindingMode", "RectMode", "TextureFormat"}
MODE_ENUMS |= {"TextureFilter", "TextureWrap", "PrimitiveMode", "BufferUsage"}
MODE_SETTERS = {"blend", "enable_blend_mode", "winding", "rect_mode"}
MODE_METHODS = {"set_texture_min_mag_filter", "set_texture_wrap"}  # any receiver
MODE_FIELDS = {"blend", "rect_mode", "winding"}
# ``run()`` keywords (principle 7): a setter statement at the top of ``setup`` stays an
# assignment to the property (it is valid); the rewrite notes the keyword it could be.
RUN_KEYWORDS = {
    "window.title": "title",
    "window.fullscreen": "fullscreen",
    "window.vsync": "vsync",
    "window.background": "background",
    "window.auto_clear": "auto_clear",
    "window.exit_on_escape": "exit_on_escape",
    "clock.target_fps": "fps",
}


# --- slice 2b-6: call shapes -----------------------------------------------------------------
# Kiln functions whose arguments change (on a Kiln receiver, or imported bare from kiln):
# ``draw_ellipse(x, y, w, h)`` -> ``ellipse(x, y, w / 2, h / 2)`` (radii now, like ``circle``);
# ``draw_ellipses(xy, size)`` -> ``ellipses(xy, size / 2)``; ``draw_rect_rounded(.., r)`` ->
# ``rect(.., radius=r)`` and ``draw_rect_rounded_corners(.., tl, tr, br, bl)`` -> ``rect(..,
# radius=(tl, tr, br, bl))``; ``deg_to_rad(d)`` -> ``math.radians(d)``; ``random_uniform(a, b)``
# -> ``random(a, b)``.
SHAPE_FUNCS = {
    "draw_ellipse": "ellipse",
    "draw_ellipses": "ellipses",
    "draw_rect_rounded": "rect",
    "draw_rect_rounded_corners": "rect",
    "random_uniform": "random",
}
ANGLES = {"deg_to_rad": "math.radians", "rad_to_deg": "math.degrees"}
HALVED = {"draw_ellipse": (2, 3), "draw_ellipses": (1,)}  # the positions halved into radii
HALVED_KEYWORDS = {"w": "rx", "h": "ry", "size": "radii"}
CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
# Object methods, on any receiver (the names are Kiln's own), except as noted:
# a getter call -> the property
SHAPE_GETTERS = {
    "get_pixels": "pixels",
    "get_vertices": "vertices",
    "get_colors": "colors",
    "get_indices": "indices",
    "get_normals": "normals",
    "get_tex_coords": "tex_coords",
}
# a setter statement -> an assignment to the property (several arguments make a tuple)
SHAPE_SETTERS = {
    "set_from_pixels": "pixels",
    "set_vertices": "vertices",
    "set_colors": "colors",
    "set_indices": "indices",
    "set_normals": "normals",
    "set_tex_coords": "tex_coords",
    "set_texture_min_mag_filter": "filter",
    "set_texture_wrap": "wrap",
    "set_anchor_percent": "anchor",
    "set_anchor_point": "anchor_point",
}
SHAPE_CONSTANTS = {  # a statement -> the property set to a constant
    "enable_mipmaps": ("mipmaps", "True"),
    "disable_mipmaps": ("mipmaps", "False"),
    "reset_anchor": ("anchor", "None"),
}
# keyed state: ``x.set_uniform(name, *v)`` -> ``x[name] = v``, and the views
SHAPE_KEYED_SET = {
    "set_uniform": "",
    "set_uniform_texture": "",
    "set_attribute": ".attributes",  # a Vbo's is renamed upload_attribute first (HINTED)
    "set_pattern": ".patterns",
}
SHAPE_KEYED_GET = {"get_attribute": ".attributes", "pattern": ".patterns"}  # one argument
# draw variants -> a keyword of the plain draw: (new method, keyword, positional arguments
# before the keyword's value, or None for a flag)
SHAPE_DRAWS = {
    "draw_subsection": ("draw", "source", 4),
    "draw_wireframe": ("draw", "wireframe", None),
    "draw_instanced": ("draw", "instances", 3),
    "draw_elements_instanced": ("draw_elements", "instances", 2),
}
SHAPE_RENAMED = {"load_material_file": "load_material"}
VBO_HINT = r"vbos?"  # ``has_attribute``/``get_attribute_names``: a Vbo's or a Mesh's
SHAPE_METHODS = (
    set(SHAPE_GETTERS)
    | set(SHAPE_SETTERS)
    | set(SHAPE_CONSTANTS)
    | set(SHAPE_KEYED_SET)
    | set(SHAPE_KEYED_GET)
    | set(SHAPE_DRAWS)
    | set(SHAPE_RENAMED)
    | {"has_attribute", "get_attribute_names"}
)
# old names in prose (docstrings, comments, messages)
SHAPE_WORDS = {
    **SHAPE_FUNCS,
    **ANGLES,
    **SHAPE_GETTERS,
    **SHAPE_SETTERS,
    **SHAPE_RENAMED,
    "enable_mipmaps": "mipmaps",
    "disable_mipmaps": "mipmaps",
    "reset_anchor": "anchor",
    "draw_subsection": "draw",
    "draw_wireframe": "draw",
    "draw_instanced": "draw",
    "draw_elements_instanced": "draw_elements",
    "get_attribute_names": "attributes",
    "get_attribute": "attributes",
    "has_attribute": "attributes",
    "set_pattern": "patterns",
}
SHAPE_OLD = set(SHAPE_FUNCS) | set(ANGLES) | SHAPE_METHODS - {"pattern", "set_attribute"}
# what the docs map reads each row as, until item 4
SHAPE_ROWS = {
    "draw_ellipse": "ellipse",
    "draw_ellipses": "ellipses",
    "draw_rect_rounded": "rect",
    "draw_rect_rounded_corners": "rect",
    "deg_to_rad": "",
    "rad_to_deg": "",
    "random_uniform": "random",
    "Image.draw_subsection": "Image.draw",
    "Image.get_pixels": "Image.pixels",
    "Image.set_from_pixels": "Image.pixels",
    "Image.set_anchor_percent": "Image.anchor",
    "Image.set_anchor_point": "Image.anchor_point",
    "Image.reset_anchor": "Image.anchor",
    "Texture.set_texture_min_mag_filter": "Texture.filter",
    "Texture.set_texture_wrap": "Texture.wrap",
    "Texture.enable_mipmaps": "Texture.mipmaps",
    "Texture.disable_mipmaps": "Texture.mipmaps",
    "Texture.draw_subsection": "Texture.draw",
    "Texture.set_anchor_percent": "Texture.anchor",
    "Texture.set_anchor_point": "Texture.anchor_point",
    "Texture.reset_anchor": "Texture.anchor",
    "Shader.load_material_file": "Shader.load_material",
    "Shader.set_uniform": "Shader",
    "Shader.set_uniform_texture": "Shader",
    "Mesh.draw_wireframe": "Mesh.draw",
    **{f"Mesh.{p}_{n}": f"Mesh.{n}" for p in ("get", "set") for n in ("vertices", "colors")},
    **{f"Mesh.{p}_{n}": f"Mesh.{n}" for p in ("get", "set") for n in ("indices", "normals")},
    **{f"Mesh.{p}_tex_coords": "Mesh.tex_coords" for p in ("get", "set")},
    "Mesh.get_attribute": "Mesh.attributes",
    "Mesh.set_attribute": "Mesh.attributes",
    "Mesh.has_attribute": "Mesh.attributes",
    "Mesh.get_attribute_names": "Mesh.attributes",
    # read as removed: ``Vbo.draw`` and ``draw_elements`` have their own entries already
    "Vbo.draw_instanced": "",
    "Vbo.draw_elements_instanced": "",
    "Vbo.get_attribute_names": "Vbo.attribute_names",
    "Vbo.has_attribute": "Vbo.attribute_names",
    "GridParameter.pattern": "GridParameter.patterns",
    "GridParameter.set_pattern": "GridParameter.patterns",
}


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
    for key, new in COLOUR_ROWS.items():
        out.append(Rule(key, "colour", key.split(".")[-1], new))
    for key, new in COLOR_SETTERS.items():
        out.append(Rule(key, "colour", key.split(".")[-1], f"Color.{new}"))
    for key in COLOR_HAND:
        out.append(Rule(key, "hand", key.split(".")[-1], ""))
    for key, new in STYLE_FIELDS.items():
        out.append(Rule(key, "colour", key.split(".")[-1], f"Style.{new}"))
    for key, new in MODE_CALLS.items():
        out.append(Rule(key, "mode", key, new))
    for key, new in SHAPE_ROWS.items():
        out.append(Rule(key, "shape", key.split(".")[-1], new))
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


# a collection assigned to one of these is a list of names whatever it holds
NAME_LIST_TARGET = re.compile(r"__all__|names|exempt|skip|elsewhere", re.IGNORECASE)


@functools.cache
def _public_names() -> frozenset[str]:
    """Kiln's public names, old and new, from the spec: top-level names and class names."""
    spec = load_spec()
    out = {key.split(".")[0] for key in spec if key != "_new"}
    for value in [*spec.values(), *spec.get("_new", [])]:
        if isinstance(value, str) and (head := re.match(r"[A-Za-z_]\w*", value)):
            out.add(head.group(0))
    return frozenset(out - AMBIGUOUS_WORDS)


def _collection_strings(node: cst.List | cst.Set | cst.Dict) -> list[cst.SimpleString]:
    """A list's or set's string elements, or a dict's string keys."""
    if isinstance(node, cst.Dict):
        parts = [el.key for el in node.elements if isinstance(el, cst.DictElement)]
    else:
        parts = [el.value for el in node.elements if isinstance(el, cst.Element)]
    return [p for p in parts if isinstance(p, cst.SimpleString)]


def _name_strings(node: cst.List | cst.Set | cst.Dict, targets: list[str]) -> tuple[set, set]:
    """(ids of the strings of a list of names, ids of the strings of any other collection).

    A collection is read as a list of public names, like ``__all__``, when the name it is
    assigned to says so (``elsewhere = {"FlowField": "..."}``, ``skip = {...}``, see
    ``NAME_LIST_TARGET``) or when it also holds a public Kiln name that is not ambiguous
    (``{"Scroll", "draw_circle"}``). A UI's labels (``["Scroll", "Rectangle", "Pan"]``) are not.
    """
    strings = _collection_strings(node)
    ids = {id(p) for p in strings}
    named = bool(targets) and NAME_LIST_TARGET.search(targets[-1]) is not None
    if named or any(p.evaluated_value in _public_names() for p in strings):
        return ids, set()
    return set(), ids


def _targets(node: cst.Assign | cst.AnnAssign) -> str:
    """The source of an assignment's targets, for ``NAME_LIST_TARGET``."""
    if isinstance(node, cst.AnnAssign):
        return _dotted(node.target)
    return " ".join(_dotted(t.target) for t in node.targets)


class Bindings(cst.CSTVisitor):
    """The names a file binds to Kiln by import: ``{"utils": "kiln.utils", "k": "kiln"}``.

    ``kiln`` itself always resolves to the package; ``star`` holds the modules imported with ``*``.
    """

    def __init__(self):
        super().__init__()
        self.names: dict[str, str] = {}
        self.star: set[str] = set()
        self.foreign: set[str] = set()  # names imported from other packages

    def visit_Import(self, node):
        for a in node.names:
            name = _dotted(a.name)
            if name == "kiln" or name.startswith("kiln."):
                local = _dotted(a.asname.name) if a.asname else name.split(".")[0]
                self.names[local] = name if a.asname else "kiln"

    def visit_ImportFrom(self, node):
        module = _dotted(node.module)
        if node.relative or not (module == "kiln" or module.startswith("kiln.")):
            if not isinstance(node.names, cst.ImportStar):
                self.foreign |= {_dotted(a.asname.name if a.asname else a.name) for a in node.names}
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


def _foreign(node: cst.BaseExpression, binds: Bindings) -> bool:
    """Whether ``node`` (``skia.BlendMode``, or ``BlendMode`` imported from skia) is not Kiln's."""
    if isinstance(node, cst.Attribute):
        return binds.lookup(_dotted(node.value)) is None
    return isinstance(node, cst.Name) and node.value in binds.foreign


def _int_literal(node: cst.BaseExpression) -> bool:
    """``1`` or ``-1``."""
    if isinstance(node, cst.UnaryOperation):
        node = node.expression
    return isinstance(node, cst.Integer)


def bindings(tree: cst.Module | MetadataWrapper) -> Bindings:
    found = Bindings()
    tree.visit(found)
    return found


# Kiln classes a receiver can be resolved to, with the hint for those not in ``HINTED``: one
# word of the receiver's last name must match it (``self.blur_shader``, ``fbo2``, ``img``)
RECEIVER_HINTS = {"Fbo": r"fbos?", "Shader": r"shaders?", "Texture": r"tex|textures?"}
RECEIVER_HINTS |= {"Image": r"images?|imgs?"}
RECEIVER_HINTS |= {key.split(".")[0]: hint for key, (_, hint) in HINTED.items()}


def _chain(node: cst.BaseExpression) -> bool:
    """Tells whether ``node`` is a name or an attribute chain (``self.fbo``, not ``fbos[i]``)."""
    while isinstance(node, cst.Attribute):
        node = node.value
    return isinstance(node, cst.Name)


def _last_name(node: cst.BaseExpression) -> str:
    """The last identifier of a receiver: ``blur_shader`` in ``self.blur_shader``."""
    while True:
        if isinstance(node, cst.Attribute):
            return node.attr.value
        if isinstance(node, cst.Name):
            return node.value
        if isinstance(node, (cst.Subscript, cst.Call)):
            node = node.value if isinstance(node, cst.Subscript) else node.func
            continue
        return ""


class Receivers(cst.CSTVisitor):
    """The receivers a file constructs as Kiln objects: ``{"self.trails": "Fbo"}``.

    From ``x = kiln.Fbo(...)``, ``self.x = Fbo(...)`` (``Fbo`` imported from kiln) and
    ``x: kiln.Fbo = ...``, keyed by the target's source. A target the file assigns two Kiln
    classes to (``app.geometry = kiln.Mesh(...)`` here, ``kiln.Vbo(...)`` there) resolves to
    none. Shared by the scope fold, the renamer and ``--check``.
    """

    def __init__(self, binds: Bindings | None = None):
        super().__init__()
        self.binds = binds or Bindings()
        self.types: dict[str, str] = {}

    def _class(self, node: cst.BaseExpression | None) -> str | None:
        """The Kiln class ``node`` names (``kiln.Fbo``, or ``Fbo`` imported from kiln), or None."""
        if node is None or not _chain(node):
            return None
        found = self.binds.lookup(_dotted(node)) or ""
        cls = found.rsplit(".", 1)[-1]
        return cls if found.startswith("kiln.") and cls[:1].isupper() else None

    def _record(self, target: cst.BaseExpression, cls: str | None) -> None:
        if cls and _chain(target):
            key = _dotted(target)
            self.types[key] = cls if self.types.get(key, cls) == cls else ""  # "": ambiguous

    def constructed(self, node: cst.BaseExpression | None) -> str | None:
        return self._class(node.func) if isinstance(node, cst.Call) else None

    def visit_Assign(self, node):
        cls = self.constructed(node.value)
        for t in node.targets:
            self._record(t.target, cls)

    def visit_AnnAssign(self, node):
        cls = self.constructed(node.value) or self._class(node.annotation.annotation)
        self._record(node.target, cls)

    def kind(self, receiver: cst.BaseExpression) -> str | None:
        """The Kiln class ``receiver`` was constructed as in this file, or None."""
        if isinstance(receiver, cst.Call):
            return self.constructed(receiver)
        if not _chain(receiver):
            return None
        found = self.types.get(_dotted(receiver)) or None
        if (
            found is None
            and isinstance(receiver, cst.Attribute)
            and receiver.attr.value == "texture"
        ):
            if self.kind(receiver.value) in ("Fbo", "Image"):
                return "Texture"  # ``self.trails.texture``
        return found

    def is_a(self, receiver: cst.BaseExpression, classes: tuple[str, ...]) -> bool:
        """Tells whether ``receiver`` is one of ``classes``: constructed so, or by its hint."""
        if self.kind(receiver) in classes:
            return True
        words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", _last_name(receiver))
        return any(
            re.fullmatch(RECEIVER_HINTS[c], w, re.IGNORECASE) for c in classes for w in words
        )


def receivers(tree: cst.Module | MetadataWrapper, binds: Bindings) -> Receivers:
    found = Receivers(binds)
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
        self,
        context: CodemodContext,
        keep: set[int] = frozenset(),
        binds: Bindings | None = None,
        receivers_: Receivers | None = None,
    ):
        super().__init__()
        self.context = context
        self.keep = keep
        self.binds = binds or Bindings()
        self.names = {r.old: r.new for r in rules() if r.kind == "name"}
        self.members = {(r.cls, r.old): r.new for r in rules() if r.kind == "member"}
        # ``BlendMode.DISABLED``: the Name is renamed before its Attribute is left
        self.members |= {(NAMES.get(c, c), o): n for (c, o), n in self.members.items()}
        self.props = {r.old: r.new for r in rules() if r.kind == "property"}
        self.hinted = {r.old: r for r in rules() if r.kind == "hinted"}
        self.classes: list[str] = []
        self.attrs: set[int] = set()  # ids of the Names that are an Attribute's attr
        self.in_all = 0
        self.name_strings: set[int] = set()  # ids of strings in a list of names (_name_strings)
        self.other_strings: set[int] = set()  # ids of strings in any other collection
        self.targets: list[str] = []  # the enclosing assignments' targets
        self.receivers = receivers_ or Receivers(self.binds)
        self.errors: list[str] = []
        self.notes: list[str] = []
        # old names rewritten as words in strings and comments: messages, docstrings, examples
        self.words = {o: n for o, n in self.names.items() if o not in AMBIGUOUS_WORDS}
        self.words.update({f"{o}()": n for o, n in self.props.items()})
        self.words.update(self.props)
        for old, new in MODE_CALLS.items():  # ``disable_blend_mode()`` -> ``blend(Blend.REPLACE)``
            self.words[old] = self.words[f"{old}()"] = new.format(r="", b="Blend", a="")
        self.words["enable_blend_mode"] = "blend"  # its argument stays where it is
        for old, new in SHAPE_WORDS.items():  # ``draw_ellipse`` -> ``ellipse``, ``get_pixels()``
            self.words[old] = new
            self.words[f"{old}()"] = new if old in SHAPE_GETTERS else f"{new}()"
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
        bare = id(original) not in self.attrs
        if new and bare and updated.value in KILN_ONLY and updated.value in self.binds.foreign:
            return updated  # ``from skia import BlendMode``
        if new:
            return updated.with_changes(value=new)
        rule = self.hinted.get(updated.value)
        if rule and id(original) not in self.attrs and self._in_class(rule):
            # inside the class: parameters, locals, ``@diffuse.setter``
            return updated.with_changes(value=rule.new)
        return updated

    def leave_Attribute(self, original, updated):
        if original.attr.value in KILN_ONLY and _foreign(original, self.binds):
            return updated.with_changes(attr=original.attr)  # ``skia.BlendMode``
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
        if (owner, attr) in self.members and not (
            owner in KILN_ONLY and _foreign(original.value, self.binds)
        ):
            return updated.with_changes(attr=cst.Name(self.members[(owner, attr)]))
        rule = self.hinted.get(attr)
        if rule:
            if (
                _hinted(rule, value, self.classes)
                or self.receivers.kind(original.value) == rule.cls
            ):
                return updated.with_changes(attr=cst.Name(rule.new))
            mesh = attr in SHAPE_KEYED_SET  # a Mesh's set_attribute: the 2b-6 pass takes it
            if not mesh and not m.matches(value, m.Name("self") | m.Call(func=m.Name("super"))):
                self.notes.append(
                    f"{self._line(original)}: {_source(original)} left as is "
                    f"(the receiver does not look like a {rule.cls})"
                )
        return updated

    def _mode_call(self, original: cst.Call, updated: cst.Call, name: str):
        """``kiln.disable_blend_mode()`` -> ``kiln.blend(Blend.REPLACE)``, or None to leave it."""
        func = updated.func
        line = self._line(original)
        if isinstance(func, cst.Name):
            if self.binds.names.get(name, "").startswith("kiln"):
                self.errors.append(
                    f"{line}: {name}() is imported bare: rewrite it as "
                    f"{MODE_CALLS[name].format(r='', b='Blend', a='mode')} by hand"
                )
            return None
        if not isinstance(func, cst.Attribute):
            return None
        receiver = _dotted(func.value)
        if self.binds.lookup(receiver) not in ("kiln", "kiln.graphics"):
            return None
        if "{a}" in MODE_CALLS[name]:  # the arguments go along
            return updated.with_changes(func=func.with_changes(attr=cst.Name("blend")))
        if updated.args:
            self.errors.append(f"{line}: {name}() takes no arguments: rewrite it by hand")
            return None
        bare = any(self.binds.names.get(n, "").startswith("kiln.") for n in ("Blend", "BlendMode"))
        new = MODE_CALLS[name].format(r=f"{receiver}.", b="Blend" if bare else f"{receiver}.Blend")
        return cst.parse_expression(new)

    def leave_Call(self, original, updated):
        func = updated.func
        name = _call_name(func)
        live = self._live(func)
        if live:
            return self._live_call(original, updated, *live)
        if name in MODE_CALLS:
            mode = self._mode_call(original, updated, name)
            if mode is not None:
                return mode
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
        self.targets.append(_targets(node))

    def visit_AnnAssign(self, node):
        self.targets.append(_targets(node))

    def leave_AnnAssign(self, original, updated):
        self.targets.pop()
        return updated

    def _collection(self, node):
        named, other = _name_strings(node, self.targets)
        self.name_strings |= named
        self.other_strings |= other

    def visit_List(self, node):
        self._collection(node)

    def visit_Set(self, node):
        self._collection(node)

    def visit_Dict(self, node):
        self._collection(node)

    def leave_Assign(self, original, updated):
        self.targets.pop()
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
            if id(original) in self.other_strings:
                self.notes.append(
                    f"{self._line(original)}: {raw} left as is (its collection is not a list of "
                    f"Kiln names; if it is, it is {self.names[body]} now)"
                )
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
        text = OLD_MEMBER.sub("Blend.REPLACE", text)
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


def _statement_call(stmt: cst.CSTNode) -> cst.Call | None:
    """The call ``stmt`` is, when it is a line holding one call statement and nothing else."""
    if not isinstance(stmt, cst.SimpleStatementLine) or len(stmt.body) != 1:
        return None
    if not m.matches(stmt.body[0], m.Expr(m.Call())):
        return None
    return stmt.body[0].value


def _method_call(stmt: cst.CSTNode) -> cst.Call | None:
    """``x.begin()``, ``x.unbind()``: a zero-argument scope method call statement, any receiver."""
    call = _statement_call(stmt)
    if call is None or call.args or not isinstance(call.func, cst.Attribute):
        return None
    return call if call.func.attr.value in SCOPE_METHODS else None


def _scope_call(
    stmt: cst.CSTNode, kinds: Receivers | None = None
) -> tuple[tuple[str, str | None], bool, cst.Call] | None:
    """((kind, receiver), opens, call) when ``stmt`` is a scope's opening or closing call.

    A method counts only on a Kiln receiver (``kinds.is_a``); its receiver is None when it is
    not a name or an attribute chain (``fbos[i].begin()``), which never pairs.
    """
    call = _statement_call(stmt)
    if call is None:
        return None
    func = call.func
    name = func.value if isinstance(func, cst.Name) else _call_name(func)
    if name in SCOPE_FUNCS:
        kind, opens = SCOPE_FUNCS[name]
        if opens and call.args:
            return None
        return (kind, ""), opens, call
    if _method_call(stmt) is not None:
        kind, opens = SCOPE_METHODS[name]
        if kinds is None or not kinds.is_a(func.value, SCOPE_CLASSES[kind]):
            return None
        receiver = _source(func.value) if _chain(func.value) else None
        return (kind, receiver), opens, call
    return None


def _simple(node: cst.BaseExpression | None) -> bool:
    """A value whose evaluation reads no drawing state: a name, a literal, a tuple of those."""
    if node is None or isinstance(node, (cst.Name, cst.BaseNumber, cst.SimpleString)):
        return True
    if isinstance(node, cst.UnaryOperation):
        return _simple(node.expression)
    if isinstance(node, (cst.Tuple, cst.List)):
        return all(isinstance(el, cst.Element) and _simple(el.value) for el in node.elements)
    return False


def _bare_jump(jump: cst.BaseSmallStatement | None, loops: int) -> bool:
    """Tells whether a closing call right before ``jump`` can go: the ``with`` closes the scope.

    Only before a jump whose value is simple: ``return kiln.current_style()`` or ``raise
    Error(...)`` would be evaluated inside the scope instead of after it. A ``continue`` or
    ``break`` must leave the ``with`` (no loop between them).
    """
    if isinstance(jump, cst.Return):
        return _simple(jump.value)
    if isinstance(jump, cst.Raise):
        return _simple(jump.exc) and jump.cause is None
    return isinstance(jump, LOOP_JUMPS) and not loops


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

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, keep: set[int] = frozenset(), kinds: Receivers | None = None):
        super().__init__()
        self.plans: dict[int, dict[int, tuple[int, cst.Call | None]]] = {}
        self.drop: set[int] = set()  # ids of closing statements the ``with`` replaces
        self.keep = keep
        self.kinds = kinds or Receivers()

    def _sc(self, stmt):
        """``_scope_call``, except on a ``# rename_api: keep`` line."""
        sc = _scope_call(stmt, self.kinds)
        if sc and self.keep and self.get_metadata(PositionProvider, stmt).start.line in self.keep:
            return None
        return sc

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
            sc = self._sc(st)
            if sc and sc[0][1] is None:
                continue  # ``fbos[i].begin()``: never paired by its source; Unfolded reports it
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
            sc = self._sc(last)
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
                sc = self._sc(last)
                if not sc or sc[0] != kind or sc[1] or _source(sc[2]) != call_src:
                    return None
                ends.append(last)
                return ends
            branch = orelse

    def _inner_closers(self, stmts, kind, ends=()) -> bool:
        """Marks the closing calls nested in ``stmts`` that a jump follows; False if one is not.

        Not inside a ``try`` with a ``finally``: the ``finally`` would run inside the scope.
        """
        found: list[cst.CSTNode] = []
        ok = True
        skip = {id(e) for e in ends}

        def walk(block_body, loops: int, guarded: bool):
            nonlocal ok
            opened = 0  # the block's own scopes of this kind: their closing calls pair there
            for n, st in enumerate(block_body):
                sc = self._sc(st)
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
                    if not guarded and _bare_jump(jump, loops):
                        found.append(st)
                    else:
                        ok = False
                into(st, loops, guarded)

        def into(st, loops: int, guarded: bool):
            if isinstance(st, cst.BaseCompoundStatement) and not isinstance(st, NOT_INTO):
                guarded = guarded or (isinstance(st, cst.Try) and st.finalbody is not None)
                for blk, loop in _blocks(st):
                    walk(blk.body, loops + loop, guarded)

        for st in stmts:
            into(st, 0, False)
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

    def __init__(self, keep: set[int] = frozenset(), kinds: Receivers | None = None):
        super().__init__()
        self.found: list[str] = []
        self.notes: list[str] = []  # scope-like calls on receivers not known to be Kiln's
        self.keep = keep
        self.receivers = kinds or Receivers()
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
        sc = _scope_call(node, self.receivers)
        line = self.get_metadata(PositionProvider, node).start.line
        if line in self.keep:
            return
        if sc:
            kind, opens, call = sc
            what = _source(call.func)
            if kind[1] is None:
                why = "is on a receiver that is not a name or an attribute chain: by hand"
            elif self.finally_depth and not opens:
                why = "closes a scope in a `finally`: make it a `with` block by hand"
            else:
                why = (
                    "has no partner in its block (a conditional scope, crossed scopes, a "
                    "closing call before a `return`/`raise` of a computed value or inside a "
                    "`try` with a `finally`, or a scope spanning methods: use `with`, or "
                    "contextlib.ExitStack across methods)"
                )
            self.found.append(f"{line}: {what}() {why}")
            return
        call = _method_call(node)
        if call is not None:
            cls = " or ".join(SCOPE_CLASSES[SCOPE_METHODS[call.func.attr.value][0]])
            self.notes.append(
                f"{line}: {_source(call.func)}() left as is (the receiver is not known to be a "
                f"Kiln {cls}; if it is, make it a `with` block)"
            )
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


def fold_scopes(code: str) -> tuple[str, list[str], list[str]]:
    """Folds the scope pairs in ``code`` into ``with`` blocks; returns (code, hand fixes, notes).

    Methods fold only on Kiln receivers (``Receivers``); ``# rename_api: keep`` lines stay.
    """
    if not any(w in code for w in (*SCOPE_FUNCS, *SCOPE_METHODS)):
        return code, [], []
    wrapper = MetadataWrapper(cst.parse_module(code))
    kinds = receivers(wrapper, bindings(wrapper))
    tree = wrapper.visit(Scopes(keep_lines(code), kinds))
    used = _Used()
    tree.visit(used)
    tree = tree.visit(ScopeImports(used.used))
    code = tree.code
    wrapper = MetadataWrapper(cst.parse_module(code))
    unfolded = Unfolded(keep_lines(code), receivers(wrapper, bindings(wrapper)))
    wrapper.visit(unfolded)
    return code, unfolded.found, unfolded.notes


def _stable(node: cst.BaseExpression) -> bool:
    """A value that reads the same twice in a row: a name, an attribute chain, a literal."""
    if isinstance(node, (cst.Name, cst.BaseNumber, cst.SimpleString)):
        return True
    if isinstance(node, cst.Attribute):
        return _stable(node.value)
    if isinstance(node, cst.UnaryOperation):
        return _stable(node.expression)
    if isinstance(node, (cst.Tuple, cst.List)):
        return all(isinstance(el, cst.Element) and _stable(el.value) for el in node.elements)
    if isinstance(node, cst.Subscript):
        return _stable(node.value) and all(
            isinstance(s.slice, cst.Index) and _stable(s.slice.value) for s in node.slice
        )
    return False


def _hex_string(node: cst.BaseExpression) -> cst.SimpleString | None:
    """``0xCCCCCC`` -> ``"#cccccc"``; None when not an integer literal."""
    if isinstance(node, cst.Integer):
        v = int(node.value.replace("_", ""), 0)
        if 0 <= v <= 0xFFFFFF:
            return cst.SimpleString(f'"#{v:06x}"')
    return None


@dataclass
class Ink:
    """The drawing state the old calls set, as far as one function body tells."""

    fill: bool | None = None  # True: on; False: ``no_fill``; None: not known (assumed on)
    stroke: bool = False  # an explicit ``set_stroke_color`` in effect
    last: list[cst.Arg] | None = None  # the arguments of the last colour set, when stable
    outline: bool = False  # the stroke holds the old one colour (``stroke(c)`` under no_fill)
    off: bool = False  # a ``no_fill`` was seen and no ``fill()`` since (on some path)
    # the unknown entry state may be fill off: another function of the file leaves it off
    carried: str | None = None

    def copy(self) -> Ink:
        return Ink(self.fill, self.stroke, self.last, self.outline, self.off, self.carried)

    def merge(self, other: Ink) -> Ink:
        same = lambda a, b: a if a == b else None  # noqa: E731
        last = self.last if self.last is other.last else None
        return Ink(
            same(self.fill, other.fill),
            self.stroke or other.stroke,
            last,
            self.outline or other.outline,
            self.off or other.off,
            self.carried or other.carried,
        )


def _flatten(body, out: list) -> None:
    """Every statement in ``body`` in source order, nested blocks included (not defs)."""
    for stmt in body:
        out.append(stmt)
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            continue
        for block, _ in _blocks(stmt):
            _flatten(block.body, out)


class Colours:
    """Rewrites the colour calls of one module; see the module docstring."""

    def __init__(self, binds: Bindings, keep: set[int], positions):
        self.binds = binds
        self.keep = keep
        self.positions = positions
        self.errors: list[str] = []
        self.notes: list[str] = []
        self.bare_used: set[str] = set()  # new names emitted as bare names (imports follow)
        self.order: list = []
        self.index: dict[int, int] = {}
        self.locals: set[str] = set()
        self.globals: set[str] = set()
        self.explicit_strokes = False
        self.current = 0
        self.kinds_of = Receivers(binds)
        self.user_objects: set[str] = set()  # receivers built from a class not Kiln's
        self.unresolved: list[str] = []  # the ``X.draw()`` receivers of the last run looked at
        # the functions whose end state may be fill off, by the scope that holds them (the
        # line of their class or enclosing def, 0 for the module): the methods of one class
        # run in turn (``setup``, then ``draw`` frame after frame), so one leaving fill off
        # makes every entry state of the others unknown and maybe off
        self.leaves_off: dict[int, list[str]] = {}
        self.entries: dict[int, str] = {}  # the first walk's ``leaves_off``, joined
        self.scope = 0
        self.end = Ink()  # the end state of the last function walked
        self.colors: set[str] = set()  # receivers known to be Colors

    # resolution
    def colour_call(self, call: cst.Call) -> tuple[str, str | None] | None:
        """(old name, receiver source or None for a bare name) for a Kiln colour call."""
        func = call.func
        if isinstance(func, cst.Name) and func.value in COLOUR_FUNCS:
            looked = self.binds.lookup(func.value)
            if looked in (f"kiln.{func.value}", f"kiln.graphics.{func.value}") or (
                not looked and self.binds.star
            ):
                return func.value, None
        if isinstance(func, cst.Attribute) and func.attr.value in COLOUR_FUNCS:
            if self.binds.lookup(_dotted(func.value)) in ("kiln", "kiln.graphics"):
                return func.attr.value, _source(func.value)
        return None

    def line(self, node) -> int:
        pos = self.positions.get(node)
        return pos.start.line if pos else 0

    def make(self, receiver: str | None, name: str, args: list[cst.Arg]) -> cst.Call:
        if receiver is None:
            if name in self.locals or name in self.globals:
                self.errors.append(
                    f"{self.current}: the new {name}() would call a local "
                    f"named {name}: rename the local by hand"
                )
            self.bare_used.add(name)
            func = cst.Name(name)
        else:
            func = cst.parse_expression(f"{receiver}.{name}")
        args = [a.with_changes(comma=cst.MaybeSentinel.DEFAULT) for a in args]
        return cst.Call(func, args)

    def kinds(self, stmt) -> set[str]:
        """What the statements after ``stmt`` draw before the next colour is set.

        ``"object"`` is in it when any draw of the run is an object's ``.draw()``: the colour
        stays in effect for all of them. ``self.unresolved`` gets the receivers of the run's
        ``X.draw()`` calls whose kind is not known.
        """
        found: set[str] = set()
        self.unresolved = []
        start = self.index.get(id(stmt))
        if start is None:
            return {"unknown"}
        for later in self.order[start + 1 :]:
            call = _statement_call(later)
            if call is not None:
                hit = self.colour_call(call)
                if hit and hit[0] in ("set_color", "set_hex_color"):
                    break
            found |= self.draws(later, self.unresolved)
        return found

    def draws(self, stmt, unresolved: list[str] | None = None) -> set[str]:
        found: set[str] = set()
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            return found
        heads = [stmt]
        if not isinstance(stmt, cst.SimpleStatementLine):
            # a compound statement: only its header (``with shape():``, ``for ...``)
            heads = [
                getattr(stmt, "items", None)
                or getattr(stmt, "test", None)
                or getattr(stmt, "iter", None)
            ]
            heads = [h for h in heads if h is not None]
            if isinstance(stmt, cst.With):
                heads = [i.item for i in stmt.items]
        for head in heads:
            for call in _calls(head):
                name = _call_name(call.func)
                func = call.func
                if name in TEXT_CALLS:
                    found.add("text")
                elif name in SHAPE_CALLS:
                    found.add("shape")
                elif name == "draw" and isinstance(func, cst.Attribute):
                    if (
                        not isinstance(func.value, cst.Call)
                        and self.binds.lookup(_dotted(func.value)) is not None
                    ):
                        found.add("shape")  # ``agents.draw(tree)``
                    elif self.kinds_of.kind(func.value) in OBJECT_CLASSES or (
                        isinstance(func.value, cst.Call)
                        and _call_name(func.value.func) in OBJECT_CLASSES
                    ):
                        found.add("object")
                    elif _source(func.value) in self.user_objects:
                        found.add("unknown")  # ``grid = Grid()``: a class not Kiln's
                    elif OBJECT_HINT.search(_last_name(func.value)):
                        found.add("object")
                    else:
                        found.add("unknown")  # a helper's ``draw``
                        if unresolved is not None and not m.matches(
                            func.value, m.Name("self") | m.Name("cls") | m.Call()
                        ):
                            unresolved.append(_source(func.value))
                elif (
                    name in COLOUR_FUNCS
                    or name in QUIET_CALLS
                    or name in COLOUR_NEW
                    or (name or "").startswith(QUIET_PREFIXES)
                ):
                    pass  # draws nothing: a setting, or an upload before a draw
                elif (
                    isinstance(stmt, cst.SimpleStatementLine)
                    and m.matches(stmt.body[0], m.Expr(m.Call()))
                    and stmt.body[0].value is call
                ):
                    found.add("unknown")  # a helper may draw
        return found

    # the walk
    def function(
        self, body: list, params: cst.Parameters | None = None, entry: str | None = None
    ) -> list:
        self.locals = set()
        if params is not None:
            self.locals |= {
                p.name.value
                for p in (*params.params, *params.posonly_params, *params.kwonly_params)
            }
        for stmt in body:
            for target in _assigned(stmt):
                self.locals.add(target)
        self.order = []
        _flatten(body, self.order)
        self.index = {id(s): i for i, s in enumerate(self.order)}
        out, end = self.block(body, Ink(carried=entry))
        self.end = end
        return out

    def block(self, body, ink: Ink) -> tuple[list, Ink]:
        out = []
        for stmt in body:
            new, ink = self.statement(stmt, ink)
            out.extend(new)
        return out, ink

    def sub(self, block, ink: Ink):
        """Walks an IndentedBlock (or a one-line suite) with ``ink``; returns (block, ink)."""
        if isinstance(block, cst.IndentedBlock):
            body, ink = self.block(block.body, ink)
            return block.with_changes(body=body), ink
        return block, ink

    def statement(self, stmt, ink: Ink) -> tuple[list, Ink]:
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            saved = (self.order, self.index, self.locals, self.scope)
            outer, self.scope = self.scope, self.line(stmt)
            if isinstance(stmt, cst.FunctionDef):
                body = (
                    self.function(list(stmt.body.body), stmt.params, self.entries.get(outer))
                    if isinstance(stmt.body, cst.IndentedBlock)
                    else None
                )
                if body is not None and (
                    self.end.fill is False or (self.end.fill is None and self.end.off)
                ):
                    self.leaves_off.setdefault(outer, []).append(
                        f"{stmt.name.value}() (line {self.line(stmt)})"
                    )
                new = (
                    stmt
                    if body is None
                    else stmt.with_changes(body=stmt.body.with_changes(body=body))
                )
            else:
                body, _ = (
                    self.block(stmt.body.body, Ink())
                    if isinstance(stmt.body, cst.IndentedBlock)
                    else (None, None)
                )
                new = (
                    stmt
                    if body is None
                    else stmt.with_changes(body=stmt.body.with_changes(body=body))
                )
            self.order, self.index, self.locals, self.scope = saved
            return [new], ink
        if isinstance(stmt, cst.If):
            body, a = self.sub(stmt.body, ink.copy())
            orelse = stmt.orelse
            if orelse is None:
                b = ink
            elif isinstance(orelse, cst.If):
                [orelse], b = self.statement(orelse, ink.copy())
            else:
                inner, b = self.sub(orelse.body, ink.copy())
                orelse = orelse.with_changes(body=inner)
            return [stmt.with_changes(body=body, orelse=orelse)], a.merge(b)
        if isinstance(stmt, (cst.For, cst.While)):
            body, a = self.sub(stmt.body, ink.copy())
            orelse = stmt.orelse
            if orelse is not None:
                inner, _ = self.sub(orelse.body, a.copy())
                orelse = orelse.with_changes(body=inner)
            return [stmt.with_changes(body=body, orelse=orelse)], ink.merge(a)
        if isinstance(stmt, cst.With):
            scoped = any(
                _call_name(i.item.func) == "style"
                for i in stmt.items
                if isinstance(i.item, cst.Call)
            )
            body, a = self.sub(stmt.body, ink.copy())
            if scoped:
                self.style_items(stmt)
            return [stmt.with_changes(body=body)], ink if scoped else a
        if isinstance(stmt, cst.Try):
            body, a = self.sub(stmt.body, ink.copy())
            handlers = []
            for h in stmt.handlers:
                inner, b = self.sub(h.body, ink.copy())
                handlers.append(h.with_changes(body=inner))
                a = a.merge(b)
            orelse = stmt.orelse
            if orelse is not None:
                inner, a = self.sub(orelse.body, a)
                orelse = orelse.with_changes(body=inner)
            final = stmt.finalbody
            if final is not None:
                inner, a = self.sub(final.body, a)
                final = final.with_changes(body=inner)
            return [
                stmt.with_changes(body=body, handlers=handlers, orelse=orelse, finalbody=final)
            ], a
        if isinstance(stmt, cst.Match):
            cases, merged = [], None
            for case in stmt.cases:
                inner, b = self.sub(case.body, ink.copy())
                cases.append(case.with_changes(body=inner))
                merged = b if merged is None else merged.merge(b)
            last = stmt.cases[-1] if stmt.cases else None
            wildcard = (
                last is not None
                and last.guard is None
                and m.matches(last.pattern, m.MatchAs(pattern=None))
            )
            if merged is None or not wildcard:
                merged = ink if merged is None else merged.merge(ink)
            return [stmt.with_changes(cases=cases)], merged
        if isinstance(stmt, cst.SimpleStatementLine):
            return self.simple(stmt, ink)
        return [stmt], ink

    def style_items(self, stmt: cst.With) -> None:
        for item in stmt.items:
            if isinstance(item.item, cst.Call) and _call_name(item.item.func) == "style":
                for a in item.item.args:
                    if _old_style_keyword(a):
                        self.errors.append(
                            f"{self.line(stmt)}: style({a.keyword.value}=...) uses an old "
                            "Style field: rename it by hand (fill/stroke/stroke_width/blend/"
                            "winding)"
                        )

    def simple(self, stmt: cst.SimpleStatementLine, ink: Ink) -> tuple[list, Ink]:
        line = self.current = self.line(stmt)
        if line in self.keep:
            return [stmt], ink
        call = _statement_call(stmt)
        hit = self.colour_call(call) if call is not None else None
        if hit is None:
            self.stray(stmt)
            if (
                call is not None
                and isinstance(call.func, cst.Attribute)
                and call.func.attr.value in COLOR_RETURNS
                and self.binds.lookup(_dotted(call.func.value)) is None
            ):
                return self.color_method(stmt, call), ink
            if call is not None and _call_name(call.func) == "style":
                self.style_call(stmt, call)
            if (
                call is not None
                and isinstance(call.func, cst.Attribute)
                and call.func.attr.value == "draw_string"
                and not m.matches(call.func.value, m.Name("self") | m.Name("cls"))
            ):
                return self.draw_string(stmt, call, ink)
            return [stmt], ink
        name, receiver = hit
        args = list(call.args)
        calls: list[cst.Call] = []
        if any(a.keyword for a in args) and name not in (
            "draw_bitmap_string",
            "draw_bitmap_string_highlight",
        ):
            self.errors.append(f"{line}: {name}(...) with keywords: rewrite by hand")
            return [stmt], ink
        if name in ("set_color", "set_hex_color"):
            if name == "set_hex_color":
                hexed = _hex_string(args[0].value) if args else None
                if hexed is None:
                    self.errors.append(
                        f"{line}: set_hex_color with a computed value: "
                        "fill(kiln.Color.from_hex(h)) by hand"
                    )
                    return [stmt], ink
                args = [cst.Arg(hexed), *args[1:]]
            stable = all(_stable(a.value) for a in args)
            kinds = self.kinds(stmt)
            ink = ink.copy()
            ink.last = args if stable else None
            wants_tint = "object" in kinds
            wants_ink = bool(kinds - {"object"}) or not kinds
            if ink.fill is False:
                if ink.stroke:
                    if not wants_tint:
                        self.errors.append(
                            f"{line}: {name} under no_fill with a stroke colour "
                            "set: only text and objects took it; fix by hand"
                        )
                    calls.append(self.make(receiver, "tint", args))
                else:
                    if wants_ink:
                        calls.append(self.make(receiver, "stroke", args))
                        ink.outline = True
                        self.notes.append(f"{line}: {name} under no_fill -> stroke")
                    if wants_tint:
                        calls.append(self.make(receiver, "tint", args))
                        self.notes.append(f"{line}: {name} before an object's .draw() -> tint")
            else:
                if wants_ink or not wants_tint:
                    calls.append(self.make(receiver, "fill", args))
                    if (
                        ink.fill is None
                        and ink.carried
                        and not self.next_colour_first(stmt, ("no_fill", "fill"))
                    ):
                        self.notes.append(
                            f"{line}: {name} -> fill(c), but fill may be off here: "
                            f"{ink.carried} leaves it off (the last frame, another function); "
                            "if this outlined, write fill(None) and stroke(c) by hand"
                        )
                if wants_tint:
                    calls.append(self.make(receiver, "tint", args))
                    self.notes.append(f"{line}: {name} before an object's .draw() -> tint")
            if not wants_tint:
                for x in dict.fromkeys(self.unresolved):
                    self.notes.append(
                        f"{line}: {name} before {x}.draw(), which gets no tint: "
                        f"if {x} is an image, Fbo or mesh it needs tint(c)"
                    )
            if len(calls) > 1 and not stable:
                self.errors.append(
                    f"{line}: {name}'s colour is computed and goes to "
                    f"{len(calls)} setters: assign it to a name by hand"
                )
        elif name == "no_fill":
            ink = ink.copy()
            calls.append(self.make(receiver, "fill", [cst.Arg(cst.Name("None"))]))
            if ink.fill is not False and not ink.stroke and not ink.outline:
                if self.next_colour_first(stmt):
                    pass  # the set_color that follows becomes the stroke
                elif ink.last is not None:
                    calls.append(self.make(receiver, "stroke", ink.last))
                    ink.outline = True
                    self.notes.append(
                        f"{line}: no_fill outlines in the last colour -> stroke(<last colour>)"
                    )
                else:
                    self.errors.append(
                        f"{line}: no_fill outlines in a colour set elsewhere: add stroke(c) by hand"
                    )
            ink.fill = False
            ink.off = True
        elif name == "fill":
            if args:
                return [stmt], ink  # already the new fill(c)
            ink = ink.copy()
            if ink.fill is True and not ink.outline and ink.last is None:
                return [], ink  # fill was on: a no-op
            if self.next_colour_first(stmt):
                pass  # the set_color that follows becomes the fill
            elif ink.last is not None:
                calls.append(self.make(receiver, "fill", ink.last))
                self.notes.append(f"{line}: fill() -> fill(<last colour>)")
            else:
                self.errors.append(
                    f"{line}: fill() turns the fill back on in a colour set "
                    "elsewhere: fill(c) by hand"
                )
                ink.fill, ink.off = True, False
                return [stmt], ink
            if (
                ink.outline
                or (ink.fill is None and ink.carried)
                or (ink.fill is None and not ink.stroke and not self.explicit_strokes)
            ):
                # the stroke may hold an outline colour from an earlier no_fill (another
                # function, the last frame): in a file with no set_stroke_color, fill() meant
                # filled only
                calls.append(self.make(receiver, "stroke", [cst.Arg(cst.Name("None"))]))
                ink.outline = False
            ink.fill = True
            ink.off = False
        elif name == "set_stroke_color":
            calls.append(self.make(receiver, "stroke", args))
            ink = ink.copy()
            ink.stroke = not m.matches(args[0].value, m.Name("None")) if args else False
            ink.outline = False
        elif name == "no_stroke":
            calls.append(self.make(receiver, "stroke", [cst.Arg(cst.Name("None"))]))
            ink = ink.copy()
            if ink.fill is False and ink.stroke:
                if ink.last is not None:
                    calls[-1] = self.make(receiver, "stroke", ink.last)
                    ink.outline = True
                else:
                    self.errors.append(
                        f"{line}: no_stroke under no_fill outlines in a colour "
                        "set elsewhere: stroke(c) by hand"
                    )
            ink.stroke = False
        elif name == "set_line_width":
            calls.append(
                self.make(
                    receiver,
                    "stroke",
                    [
                        cst.Arg(
                            args[0].value,
                            keyword=cst.Name("width"),
                            equal=cst.AssignEqual(
                                cst.SimpleWhitespace(""), cst.SimpleWhitespace("")
                            ),
                        )
                    ],
                )
            )
        elif name == "draw_bitmap_string":
            pos = [a for a in args if not a.keyword]
            kw = [a for a in args if a.keyword]
            unknown = [a.keyword.value for a in kw if a.keyword.value not in BITMAP_STRING]
            if unknown or len(pos) > 4 or any(a.star for a in args):
                self.errors.append(
                    f"{line}: draw_bitmap_string(...) with "
                    f"{', '.join(unknown) or 'an unusual call'}: rewrite by hand"
                )
                return [stmt], ink
            # ``text=`` -> the first positional: ``kiln.text`` takes ``s`` positional-only
            pos += [
                a.with_changes(keyword=None, equal=cst.MaybeSentinel.DEFAULT)
                for a in kw
                if a.keyword.value == "text"
            ]
            kw = [a for a in kw if a.keyword.value != "text"]
            if len(pos) == 4:
                pos[3] = pos[3].with_changes(
                    keyword=cst.Name("scale"),
                    equal=cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace("")),
                )
            new_call = self.make(receiver, "text", [*pos, *kw])
            if ink.fill is False:
                return self.unfilled_text(stmt, receiver, new_call, ink), ink
            self.carried_text(ink)
            calls.append(new_call)
        elif name == "draw_bitmap_string_highlight":
            return self.highlight(stmt, receiver, args, ink)
        out = []
        for i, c in enumerate(calls):
            new = cst.SimpleStatementLine([cst.Expr(c)])
            if i == 0:
                new = new.with_changes(
                    leading_lines=stmt.leading_lines, trailing_whitespace=stmt.trailing_whitespace
                )
            out.append(new)
        if (
            not out
            and stmt.leading_lines
            and any(isinstance(ll.comment, cst.Comment) for ll in stmt.leading_lines)
        ):
            self.errors.append(f"{line}: a comment above a removed {name}() was dropped")
        return out, ink

    def color_method(self, stmt, call: cst.Call) -> list:
        """``c.lerp(d, t)`` as a statement did it in place; it returns a new Color now."""
        target = call.func.value
        what = f"{_source(call.func)}()"
        if _chain(target) and _source(target) in self.colors:
            self.notes.append(f"{self.current}: {what} as a statement -> {_source(target)} = ...")
            assign = cst.Assign([cst.AssignTarget(target)], call)
            return [stmt.with_changes(body=[assign])]
        self.errors.append(
            f"{self.current}: {what} as a statement: Color methods return a new Color now; "
            f"if {_source(target)} is a Color, write {_source(target)} = {what[:-2]}(...) by hand"
        )
        return [stmt]

    def next_colour_first(self, stmt, names=("set_color", "set_hex_color")) -> bool:
        """Tells whether one of ``names`` comes after ``stmt`` before anything draws."""
        start = self.index.get(id(stmt))
        if start is None:
            return False
        for later in self.order[start + 1 :]:
            call = _statement_call(later)
            hit = self.colour_call(call) if call is not None else None
            if hit and hit[0] in names and (hit[0] != "fill" or not call.args):
                return True
            if hit:
                continue
            if self.draws(later):
                return False
        return False

    def carried_text(self, ink: Ink) -> None:
        """Text with no colour set in this function, where fill may be off (it takes fill)."""
        if ink.fill is None and ink.carried and ink.last is None:
            self.notes.append(
                f"{self.current}: text drawn where fill may be off ({ink.carried} leaves it "
                "off; text takes fill now): add fill(c) before it by hand"
            )

    def highlight(self, stmt, receiver, args, ink) -> tuple[list, Ink]:
        line = self.line(stmt)
        names = HIGHLIGHT_STRING
        unknown = [a.keyword.value for a in args if a.keyword and a.keyword.value not in names]
        if unknown or len(args) > len(names) or any(a.star for a in args):
            self.errors.append(
                f"{line}: draw_bitmap_string_highlight(...) with "
                f"{', '.join(unknown) or 'an unusual call'}: rewrite by hand"
            )
            return [stmt], ink
        given = {}
        for i, a in enumerate(args):
            given[a.keyword.value if a.keyword else names[i]] = a.value
        if not all(n in given for n in ("text", "x", "y")):
            self.errors.append(f"{line}: draw_bitmap_string_highlight(...) lacks text, x or y")
            return [stmt], ink
        eq = cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace(""))
        text_args = [cst.Arg(given[n]) for n in ("text", "x", "y")]
        bg = given.get("background", cst.SimpleString('"black"'))
        text_args.append(cst.Arg(bg, keyword=cst.Name("background"), equal=eq))
        if "scale" in given:
            text_args.append(cst.Arg(given["scale"], keyword=cst.Name("scale"), equal=eq))
        fg = given.get("foreground", cst.SimpleString('"white"'))
        scope = self.make(receiver, "style", [cst.Arg(fg, keyword=cst.Name("fill"), equal=eq)])
        body = cst.IndentedBlock(
            [cst.SimpleStatementLine([cst.Expr(self.make(receiver, "text", text_args))])]
        )
        new = cst.With([cst.WithItem(scope)], body, leading_lines=stmt.leading_lines)
        return [new], ink

    def unfilled_text(self, stmt, receiver, call: cst.Call, ink: Ink) -> list:
        """Text drawn under no_fill took the one colour; it takes fill now, which is off."""
        line = self.line(stmt)
        if ink.last is None:
            self.errors.append(
                f"{line}: text drawn while fill is off (text takes fill "
                "now): add fill(c) before it by hand"
            )
            return [stmt.with_changes(body=[cst.Expr(call)])]
        self.notes.append(f"{line}: text under no_fill -> with style(fill=<last colour>)")
        eq = cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace(""))
        args = [a.with_changes(comma=cst.MaybeSentinel.DEFAULT) for a in ink.last]
        colour = (
            args[0].value if len(args) == 1 else cst.Tuple([cst.Element(a.value) for a in args])
        )
        scope = self.make(receiver, "style", [cst.Arg(colour, keyword=cst.Name("fill"), equal=eq)])
        body = cst.IndentedBlock([cst.SimpleStatementLine([cst.Expr(call)])])
        return [cst.With([cst.WithItem(scope)], body, leading_lines=stmt.leading_lines)]

    def draw_string(self, stmt, call, ink) -> tuple[list, Ink]:
        line = self.line(stmt)
        font = call.func.value
        prefix = self.text_prefix()
        eq = cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace(""))
        args = [a for a in call.args]
        if len(args) != 3 or any(a.keyword for a in args):
            self.errors.append(f"{line}: draw_string(...) with an unusual call: by hand")
            return [stmt], ink
        new_call = self.make(
            prefix, "text", [*args, cst.Arg(font, keyword=cst.Name("font"), equal=eq)]
        )
        if ink.fill is False:
            return self.unfilled_text(stmt, prefix, new_call, ink), ink
        self.carried_text(ink)
        return [stmt.with_changes(body=[cst.Expr(new_call)])], ink

    def text_prefix(self) -> str | None:
        for local, target in self.binds.names.items():
            if target == "kiln":
                return local
        return None

    def style_call(self, stmt, call) -> None:
        for a in call.args:
            if _old_style_keyword(a):
                self.errors.append(
                    f"{self.line(stmt)}: style({a.keyword.value}=...) uses an old Style field: "
                    "rename it by hand (fill/stroke/stroke_width/blend/winding)"
                )
                return

    def stray(self, stmt) -> None:
        """An old colour call that is not a statement of its own: a hand fix."""
        for c in _calls(stmt):
            hit = self.colour_call(c)
            if hit and (hit[0] != "fill" or not c.args):
                self.errors.append(
                    f"{self.line(stmt)}: {hit[0]}(...) inside a longer statement: rewrite by hand"
                )
                return
        for c in _lambda_calls(stmt):
            hit = self.colour_call(c)
            if hit and (hit[0] != "fill" or not c.args):
                self.errors.append(
                    f"{self.line(stmt)}: {hit[0]}(...) inside a lambda: rewrite by hand"
                )
                return


def _old_style_keyword(a: cst.Arg) -> bool:
    """``style(color=)``, ``style(line_width=)``..., or the old bool ``style(fill=False)``."""
    if not a.keyword:
        return False
    if a.keyword.value in STYLE_KEYWORDS:
        return True
    return a.keyword.value == "fill" and m.matches(a.value, m.Name("True") | m.Name("False"))


def _assigned(stmt) -> set[str]:
    """The names ``stmt`` binds anywhere inside it (not in nested defs): targets, loop names."""
    found: set[str] = set()

    class _V(cst.CSTVisitor):
        def visit_AssignTarget(self, n):
            for name in _target_names(n.target):
                found.add(name)

        def visit_For(self, n):
            found.update(_target_names(n.target))

        def visit_FunctionDef(self, n):
            return False

        def visit_Lambda(self, n):
            return False

    stmt.visit(_V())
    return found


def _target_names(node) -> list[str]:
    if isinstance(node, cst.Name):
        return [node.value]
    if isinstance(node, (cst.Tuple, cst.List)):
        return [n for el in node.elements for n in _target_names(el.value)]
    return []


def _lambda_calls(node) -> list[cst.Call]:
    """The calls inside the lambdas in ``node`` (``_calls`` skips them)."""
    found: list[cst.Call] = []

    class _V(cst.CSTVisitor):
        def visit_Lambda(self, n):
            found.extend(_calls(n.body))
            found.extend(_lambda_calls(n.body))
            return False

    node.visit(_V())
    return found


class _Built(cst.CSTVisitor):
    """The receivers a file builds from a class not Kiln's, and those it makes Colors."""

    def __init__(self, binds: Bindings):
        super().__init__()
        self.binds = binds
        self.user: set[str] = set()
        self.colors: set[str] = set()

    def _value(self, target, value) -> None:
        if not _chain(target):
            return
        key = _dotted(target)
        if isinstance(value, cst.Call) and _chain(value.func):
            found = self.binds.lookup(_dotted(value.func)) or ""
            name = _dotted(value.func)
            if found.startswith("kiln.Color") or found.startswith("kiln.color.Color"):
                self.colors.add(key)
            elif (
                isinstance(value.func, cst.Attribute)
                and value.func.attr.value in COLOR_RETURNS
                and _dotted(value.func.value) in self.colors
            ):
                self.colors.add(key)  # ``d = c.lerp(e, t)``
            elif not found.startswith("kiln") and name.rsplit(".", 1)[-1][:1].isupper():
                self.user.add(key)
        elif value is not None and _chain(value):
            found = self.binds.lookup(_dotted(value)) or ""
            if found.startswith("kiln.Color."):
                self.colors.add(key)  # ``c = kiln.Color.RED``

    def visit_Assign(self, node):
        for t in node.targets:
            self._value(t.target, node.value)

    def visit_AnnAssign(self, node):
        self._value(node.target, node.value)
        found = self.binds.lookup(_dotted(node.annotation.annotation)) or ""
        if _chain(node.annotation.annotation) and found in ("kiln.Color", "kiln.color.Color"):
            self.colors.add(_dotted(node.target))


def _calls(node) -> list[cst.Call]:
    found: list[cst.Call] = []

    class _V(cst.CSTVisitor):
        def visit_Call(self, n):
            found.append(n)

        def visit_Lambda(self, n):
            return False

    node.visit(_V())
    return found


class ColourImports(cst.CSTTransformer):
    """``from kiln import set_color, no_fill`` -> ``from kiln import fill``; adds what is used."""

    def __init__(self, used: set[str], still: set[str]):
        super().__init__()
        self.used = used
        self.still = still  # old names still called (hand fixes): their imports stay
        self.added = False

    def leave_ImportFrom(self, original, updated):
        module = _dotted(updated.module) if updated.module else ""
        if module not in ("kiln", "kiln.graphics") or isinstance(updated.names, cst.ImportStar):
            return updated
        had = {_dotted(a.name) for a in original.names} & COLOUR_FUNCS
        names = [
            a
            for a in updated.names
            if _dotted(a.name) not in COLOUR_GONE or _dotted(a.name) in self.still
        ]
        have = {_dotted(a.name) for a in names}
        if had and not self.added:
            for new in sorted(self.used - have):
                names.append(cst.ImportAlias(cst.Name(new)))
            self.added = True
        if not names:
            return cst.RemoveFromParent()
        names = [a.with_changes(comma=cst.MaybeSentinel.DEFAULT) for a in names]
        return updated.with_changes(names=names)


class _ColourModule(cst.CSTTransformer):
    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, colours: Colours):
        super().__init__()
        self.colours = colours

    def leave_Module(self, original, updated):
        self.colours.positions = {k: v for k, v in self.metadata[PositionProvider].items()}
        body = self.colours.function(list(original.body))
        return updated.with_changes(body=body)


def fold_colours(code: str) -> tuple[str, list[str], list[str]]:
    """Rewrites the colour calls in ``code``; returns (code, hand fixes, notes).

    Two walks: the first finds the functions that may end with fill off (``no_fill`` in
    ``setup``, or at the end of ``draw`` for the next frame). When there is one, every
    function beside it (the same class, module or enclosing def) starts from an unknown fill
    state that may be off, and the second walk notes each ``set_color`` that becomes
    ``fill(c)`` there before a draw (a caller's ``with style()`` often makes it moot).
    """
    words = (*COLOUR_FUNCS, "draw_string", "style(", *(f".{w}(" for w in COLOR_RETURNS))
    if not any(w in code for w in words):
        return code, [], []
    wrapper = MetadataWrapper(cst.parse_module(code))
    binds = bindings(wrapper)
    kinds = receivers(wrapper, binds)
    built = _Built(binds)
    wrapper.module.visit(built)
    names = {
        stmt.name.value
        for stmt in wrapper.module.body
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef))
    } | set().union(*(_assigned(stmt) for stmt in wrapper.module.body))

    def walk(entries: dict[int, str]) -> tuple[cst.Module, Colours]:
        colours = Colours(binds, keep_lines(code), {})
        colours.explicit_strokes = "set_stroke_color" in code
        colours.kinds_of = kinds
        colours.user_objects = built.user
        colours.colors = built.colors
        colours.globals = names
        colours.entries = entries
        return wrapper.visit(_ColourModule(colours)), colours

    tree, colours = walk({})
    if colours.leaves_off:
        tree, colours = walk({k: ", ".join(v) for k, v in colours.leaves_off.items()})
    if colours.bare_used:
        still = set()
        for c in _calls(tree):
            if isinstance(c.func, cst.Name) and c.func.value in COLOUR_GONE:
                still.add(c.func.value)
        tree = tree.visit(ColourImports(colours.bare_used, still))
    return tree.code, colours.errors, colours.notes


def _number(value: float) -> cst.BaseExpression:
    text = repr(int(value)) if float(value).is_integer() and isinstance(value, int) else repr(value)
    return cst.parse_expression(text)


NUMBER = (cst.Integer, cst.Float)
LOOSE = (cst.BinaryOperation, cst.BooleanOperation, cst.Comparison, cst.IfExp, cst.Lambda)


def _half(node: cst.BaseExpression) -> cst.BaseExpression:
    """``node / 2`` as source: ``40`` -> ``20``, ``2 * r`` -> ``r``, ``k * w`` -> ``k/2 * w``.

    Exact in floating point either way (halving only changes the exponent), so a halved
    argument draws the same pixels as the old ``w * 0.5``.
    """
    if m.matches(node, m.Name("None")):
        return node  # bulk's error for a missing size stays the error
    if isinstance(node, NUMBER):
        v = node.evaluated_value
        return _number(v // 2 if isinstance(v, int) and v % 2 == 0 else v / 2)
    if (
        isinstance(node, cst.UnaryOperation)
        and isinstance(node.operator, cst.Minus)
        and isinstance(node.expression, NUMBER)
    ):
        return cst.UnaryOperation(cst.Minus(), _half(node.expression))
    if isinstance(node, (cst.List, cst.Tuple)) and node.elements:
        if all(isinstance(e, cst.Element) for e in node.elements):
            halved = [e.with_changes(value=_half(e.value)) for e in node.elements]
            if all(not _divided(e.value) for e in halved):
                return node.with_changes(elements=halved)
    if isinstance(node, cst.BinaryOperation) and not node.lpar:
        op = node.operator
        if isinstance(op, cst.Multiply):
            for lit, other in ((node.left, node.right), (node.right, node.left)):
                if isinstance(lit, NUMBER):
                    if lit.evaluated_value == 2:
                        return other
                    swapped = lit is node.left
                    new = _half(lit)
                    return node.with_changes(
                        left=new if swapped else node.left, right=node.right if swapped else new
                    )
        if isinstance(op, cst.Divide) and isinstance(node.right, NUMBER):
            return node.with_changes(right=_number(node.right.evaluated_value * 2))
    value = node
    if isinstance(node, LOOSE) and not node.lpar:
        value = node.with_changes(lpar=[cst.LeftParen()], rpar=[cst.RightParen()])
    return cst.BinaryOperation(value, cst.Divide(), cst.Integer("2"))


def _divided(node: cst.BaseExpression) -> bool:
    return isinstance(node, cst.BinaryOperation) and isinstance(node.operator, cst.Divide)


class Shapes(cst.CSTTransformer):
    """Slice 2b-6: the call shapes (``SHAPE_FUNCS`` and the object methods above)."""

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, context: CodemodContext, binds: Bindings, kinds: Receivers):
        super().__init__()
        self.context = context
        self.binds = binds
        self.kinds = kinds
        self.errors: list[str] = []
        self.notes: list[str] = []
        self.stack: list[cst.CSTNode] = []

    def on_visit(self, node):
        self.stack.append(node)
        return super().on_visit(node)

    def on_leave(self, original, updated):
        try:
            return super().on_leave(original, updated)
        finally:
            self.stack.pop()

    def _line(self, node: cst.CSTNode) -> int:
        return self.get_metadata(PositionProvider, node).start.line

    def _parent(self) -> cst.CSTNode | None:
        return self.stack[-2] if len(self.stack) > 1 else None

    def _kiln(self, func: cst.BaseExpression) -> bool:
        """``kiln.draw_ellipse``, ``graphics.draw_ellipse``, or the name imported from kiln."""
        if isinstance(func, cst.Attribute):
            found = self.binds.lookup(_dotted(func.value)) or ""
            return found == "kiln" or found.startswith("kiln.")
        name = _call_name(func)
        return self.binds.names.get(name, "").startswith("kiln") or bool(self.binds.star)

    def _vbo(self, receiver: cst.BaseExpression) -> bool:
        if self.kinds.kind(receiver) == "Vbo":
            return True
        words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", _source(receiver))
        return any(re.fullmatch(VBO_HINT, w, re.IGNORECASE) for w in words)

    def _hand(self, node, text: str):
        self.errors.append(f"{self._line(node)}: {text}: rewrite it by hand")

    # --- functions ---------------------------------------------------------------------------
    def _function(self, original: cst.Call, updated: cst.Call, name: str):
        func = updated.func
        args = list(updated.args)
        if any(a.star for a in args):
            self._hand(original, f"{name}(*...)")
            return updated
        if name in ANGLES:
            AddImportsVisitor.add_needed_import(self.context, "math")
            return updated.with_changes(func=cst.parse_expression(ANGLES[name]))
        new = SHAPE_FUNCS[name]
        if name in HALVED:
            positions = HALVED[name]
            out = []
            for i, a in enumerate(args):
                if a.keyword is None and i in positions:
                    a = a.with_changes(value=_half(a.value))
                elif a.keyword and a.keyword.value in HALVED_KEYWORDS:
                    a = a.with_changes(
                        keyword=cst.Name(HALVED_KEYWORDS[a.keyword.value]), value=_half(a.value)
                    )
                out.append(a)
            args = out
        elif name == "draw_rect_rounded":
            if len(args) != 5 or any(a.keyword for a in args[:4]):
                self._hand(original, f"{name}(...) with odd arguments")
                return updated
            r = args[4]
            args[4] = cst.Arg(r.value, keyword=cst.Name("radius"), equal=_EQ)
        elif name == "draw_rect_rounded_corners":
            corners = args[4:]
            keyed = {a.keyword.value: a.value for a in corners if a.keyword}
            if len(args) != 8 or any(a.keyword for a in args[:4]):
                self._hand(original, f"{name}(...) with odd arguments")
                return updated
            if keyed and set(keyed) != set(CORNERS):
                self._hand(original, f"{name}(...) with mixed corner keywords")
                return updated
            values = [keyed[c] for c in CORNERS] if keyed else [a.value for a in corners]
            radius = cst.Tuple([cst.Element(v) for v in values])
            args = [*args[:4], cst.Arg(radius, keyword=cst.Name("radius"), equal=_EQ)]
        elif name == "random_uniform":
            keyed = {a.keyword.value: a.value for a in args if a.keyword}
            values = [a.value for a in args if not a.keyword]
            if "low" in keyed:
                values.insert(0, keyed.pop("low"))
            if "high" in keyed:
                values.append(keyed.pop("high"))
            if keyed or len(values) > 2:
                self._hand(original, f"{name}(...) with odd arguments")
                return updated
            if len(values) == 1:
                values.append(cst.Float("1.0"))  # ``random_uniform(a)`` was [a, 1)
            args = [cst.Arg(v) for v in values]
        if args:
            args[-1] = args[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)
        if isinstance(func, cst.Attribute):
            func = func.with_changes(attr=cst.Name(new))
        else:
            func = cst.Name(new)
        return updated.with_changes(func=func, args=args)

    def leave_ImportFrom(self, original, updated):
        """``from kiln import draw_ellipse`` -> ``ellipse``; ``deg_to_rad`` goes (``math``)."""
        module = _dotted(updated.module) if updated.module else ""
        if (
            updated.relative
            or not module.startswith("kiln")
            or isinstance(updated.names, cst.ImportStar)
        ):
            return updated
        names, seen, changed = [], set(), False
        for alias in updated.names:
            old = _dotted(alias.name)
            if old in ANGLES and not alias.asname:
                changed = True
                continue
            new = SHAPE_FUNCS.get(old)
            if new and not alias.asname:
                alias = alias.with_changes(name=cst.Name(new))
                changed = True
            key = _dotted(alias.name)
            if key in seen and not alias.asname:
                continue
            seen.add(key)
            names.append(alias)
        if not changed:
            return updated
        if not names:
            return cst.RemoveFromParent()
        names[-1] = names[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)
        return updated.with_changes(names=names)

    # --- methods -----------------------------------------------------------------------------
    def leave_Call(self, original, updated):
        func = updated.func
        name = _call_name(func)
        if name in SHAPE_FUNCS or name in ANGLES:
            if self._kiln(func):
                return self._function(original, updated, name)
            return updated
        if not isinstance(func, cst.Attribute) or name not in SHAPE_METHODS:
            return updated
        receiver = func.value
        args = list(updated.args)
        if m.matches(receiver, m.Name("self") | m.Name("cls") | m.Call(func=m.Name("super"))):
            self.notes.append(f"{self._line(original)}: self.{name}() left as is (a definition?)")
            return updated
        if any(a.star for a in args):
            self._hand(original, f"{_source(func)}(*...)")
            return updated
        statement = isinstance(self._parent(), cst.Expr)
        if name in SHAPE_GETTERS:
            if args:
                self._hand(original, f"{_source(func)}() takes no arguments")
                return updated
            return func.with_changes(attr=cst.Name(SHAPE_GETTERS[name]))
        if name in SHAPE_RENAMED:
            return updated.with_changes(func=func.with_changes(attr=cst.Name(SHAPE_RENAMED[name])))
        if name in SHAPE_DRAWS:
            return self._draw(original, updated, name)
        if name == "get_attribute_names":
            if args:
                return updated
            if self._vbo(receiver):
                return func.with_changes(attr=cst.Name("attribute_names"))
            return cst.parse_expression(f"list({_source(receiver)}.attributes)")
        if name == "has_attribute":
            if len(args) != 1 or args[0].keyword:
                self._hand(original, f"{_source(func)}(...) with odd arguments")
                return updated
            view = "attribute_names" if self._vbo(receiver) else "attributes"
            target = cst.Attribute(receiver, cst.Name(view))
            comparison = cst.Comparison(args[0].value, [cst.ComparisonTarget(cst.In(), target)])
            parent = self._parent()
            bare = isinstance(parent, BARE_COMPARISON) and not (
                isinstance(parent, cst.UnaryOperation) and not isinstance(parent.operator, cst.Not)
            )
            if not bare:
                comparison = comparison.with_changes(
                    lpar=[cst.LeftParen()], rpar=[cst.RightParen()]
                )
            return comparison
        if name in SHAPE_KEYED_GET:
            if len(args) != 1 or args[0].keyword:
                if name != "pattern":  # a Sequencer's pattern(instrument, steps) is not one
                    self._hand(original, f"{_source(func)}(...) with odd arguments")
                return updated
            view = cst.parse_expression(_source(receiver) + SHAPE_KEYED_GET[name])
            return cst.Subscript(view, [cst.SubscriptElement(cst.Index(args[0].value))])
        # setters: only as statements, which leave_Expr turns into assignments
        if not statement:
            self._hand(original, f"{_source(func)}(...) is not a statement (it is a property now)")
        return updated

    def leave_UnaryOperation(self, original, updated):
        """``not "a" in mesh.attributes`` (from ``not mesh.has_attribute("a")``) -> ``not in``."""
        inner = updated.expression
        if (
            isinstance(updated.operator, cst.Not)
            and isinstance(inner, cst.Comparison)
            and not inner.lpar
            and len(inner.comparisons) == 1
            and isinstance(inner.comparisons[0].operator, cst.In)
            and m.matches(
                original.expression, m.Call(func=m.Attribute(attr=m.Name("has_attribute")))
            )
        ):
            target = inner.comparisons[0].with_changes(operator=cst.NotIn())
            return inner.with_changes(comparisons=[target])
        return updated

    def _draw(self, original: cst.Call, updated: cst.Call, name: str):
        func = updated.func
        new, keyword, count = SHAPE_DRAWS[name]
        args = list(updated.args)
        if any(a.keyword for a in args):
            self._hand(original, f"{_source(func)}(...) with keywords")
            return updated
        if count is None:
            if args:
                self._hand(original, f"{_source(func)}() takes no arguments")
                return updated
            args = [cst.Arg(cst.Name("True"), keyword=cst.Name(keyword), equal=_EQ)]
        else:
            if len(args) <= count:
                self._hand(original, f"{_source(func)}(...) with too few arguments")
                return updated
            rest = [a.value for a in args[count:]]
            value = (
                rest[0]
                if len(rest) == 1 and keyword == "instances"
                else cst.Tuple([cst.Element(v) for v in rest])
            )
            if keyword == "source" and len(rest) not in (2, 4):
                self._hand(original, f"{_source(func)}(...) with odd arguments")
                return updated
            args = [a.with_changes(comma=cst.MaybeSentinel.DEFAULT) for a in args[:count]]
            args.append(cst.Arg(value, keyword=cst.Name(keyword), equal=_EQ))
        return updated.with_changes(func=func.with_changes(attr=cst.Name(new)), args=args)

    def leave_Expr(self, original, updated):
        call = updated.value
        if not isinstance(call, cst.Call) or not isinstance(call.func, cst.Attribute):
            return updated
        name = call.func.attr.value
        receiver = call.func.value
        if m.matches(receiver, m.Name("self") | m.Name("cls")):
            return updated
        args = list(call.args)
        if any(a.star or a.keyword for a in args) and name in (
            set(SHAPE_SETTERS) | set(SHAPE_CONSTANTS) | set(SHAPE_KEYED_SET)
        ):
            self._hand(original, f"{_source(call.func)}(...) with keywords")
            return updated
        if name in SHAPE_CONSTANTS:
            if args:
                return updated
            attr, value = SHAPE_CONSTANTS[name]
            target = cst.Attribute(receiver, cst.Name(attr))
            return cst.Assign([cst.AssignTarget(target)], cst.parse_expression(value))
        if name in SHAPE_SETTERS:
            if not args:
                return updated
            target = cst.Attribute(receiver, cst.Name(SHAPE_SETTERS[name]))
            return cst.Assign([cst.AssignTarget(target)], _value(args))
        if name in SHAPE_KEYED_SET:
            if len(args) < 2:
                self._hand(original, f"{_source(call.func)}(...) with odd arguments")
                return updated
            values = args[1:]
            if name == "set_uniform_texture" and len(values) == 2:
                self.notes.append(
                    f"{self._line(original)}: {_source(call.func)}(..., unit) -> the unit is "
                    "dropped (Kiln assigns units)"
                )
                values = values[:1]
            elif (
                name in ("set_attribute", "set_pattern", "set_uniform_texture") and len(values) != 1
            ):
                self._hand(original, f"{_source(call.func)}(...) with odd arguments")
                return updated
            view = cst.parse_expression(_source(receiver) + SHAPE_KEYED_SET[name])
            target = cst.Subscript(view, [cst.SubscriptElement(cst.Index(args[0].value))])
            return cst.Assign([cst.AssignTarget(target)], _value(values))
        return updated


_EQ = cst.AssignEqual(
    whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")
)


def _value(args: list[cst.Arg]) -> cst.BaseExpression:
    """One argument's value, or several as a tuple."""
    if len(args) == 1:
        return args[0].value
    return cst.Tuple([cst.Element(a.value) for a in args])


def fold_shapes(code: str) -> tuple[str, list[str], list[str]]:
    """Slice 2b-6's call shapes; returns (code, hand fixes, notes)."""
    if not any(n in code for n in (*SHAPE_FUNCS, *ANGLES, *SHAPE_METHODS)):
        return code, [], []
    wrapper = MetadataWrapper(cst.parse_module(code))
    binds = bindings(wrapper)
    kinds = receivers(wrapper, binds)
    context = CodemodContext()
    shapes = Shapes(context, binds, kinds)
    tree = wrapper.visit(shapes)
    tree = AddImportsVisitor(context).transform_module(tree)
    return tree.code, shapes.errors, shapes.notes


def run_keyword_notes(code: str) -> list[str]:
    """Notes each Kiln property set in an App's ``setup`` that a ``run()`` keyword could start.

    Only with ``--suggest-run-keywords``: the assignment stays (it is valid), and moving it into
    the ``run()`` call is the author's choice. Only an ``App`` subclass's ``setup``, a receiver
    bound to Kiln (``kiln.window``, ``window`` imported from kiln) and a value that does not read
    ``self`` count.
    """
    if "def setup" not in code or not any(k in code for k in RUN_KEYWORDS):
        return []
    wrapper = MetadataWrapper(cst.parse_module(code))
    positions = wrapper.resolve(PositionProvider)
    binds = bindings(wrapper)
    apps: set[str] = set()
    notes = []
    for cls in m.findall(wrapper.module, m.ClassDef()):
        if not _is_app(cls, apps, binds):
            continue
        apps.add(cls.name.value)
        for fn in cls.body.body:
            if not m.matches(fn, m.FunctionDef(name=m.Name("setup"))):
                continue
            for stmt in fn.body.body:
                if not m.matches(stmt, m.SimpleStatementLine(body=[m.Assign()])):
                    continue
                assign = stmt.body[0]
                target = _dotted(assign.targets[0].target)
                key = next((k for k in RUN_KEYWORDS if target.endswith(k)), None)
                if not key or binds.lookup(target) is None:
                    continue
                if m.findall(assign.value, m.Name("self")):
                    continue
                notes.append(
                    f"{positions[stmt].start.line}: {target} = ... in setup could be "
                    f"kiln.run(..., {RUN_KEYWORDS[key]}=...); left as is"
                )
    return notes


def rewrite_source(src: str, suggest_run: bool = False) -> Outcome:
    """Rewrites one file's source; problems come back as ``line: message`` strings."""
    try:
        wrapper = MetadataWrapper(cst.parse_module(src))
    except cst.ParserSyntaxError as e:
        return Outcome(src, [f"does not parse, skipped: {e}"], write=False)
    binds = bindings(wrapper)
    kinds = receivers(wrapper, binds)
    collisions = Collisions(binds)
    wrapper.visit(collisions)
    if collisions.found:
        return Outcome(src, [*collisions.found, "not rewritten"], write=False)
    context = CodemodContext()
    renamer = Renamer(context, keep_lines(src), binds, kinds)
    try:
        tree = wrapper.visit(renamer)
        tree = AddImportsVisitor(context).transform_module(tree)
        code = tree.code
        duplicates = Duplicates()
        MetadataWrapper(cst.parse_module(code)).visit(duplicates)
        code, unfolded, scope_notes = fold_scopes(code)
        code, colour_fixes, colour_notes = fold_colours(code)
        code, shape_fixes, shape_notes = fold_shapes(code)
        run_notes = run_keyword_notes(code) if suggest_run else []
    except Exception as e:  # noqa: BLE001  (one file's failure is reported, the run goes on)
        return Outcome(src, [f"rewrite failed, skipped: {type(e).__name__}: {e}"], write=False)
    return Outcome(
        code,
        renamer.errors + duplicates.found + unfolded + colour_fixes + shape_fixes,
        renamer.notes + scope_notes + colour_notes + shape_notes + run_notes,
    )


def rewrite(path: Path, suggest_run: bool = False) -> Outcome:
    out = rewrite_source(path.read_text(), suggest_run)
    if out.write and out.code != path.read_text():
        path.write_text(out.code)
    return out


# --- the check -----------------------------------------------------------------------------


class Finder(cst.CSTVisitor):
    """Collects every remaining use of an applied old name, as (line, name).

    ``notes`` collects what may be one but is not counted unless ``--strict``: a hinted old
    member or a ``begin``/``end``/``bind``/``unbind`` call on a receiver not known to be Kiln's.
    """

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self):
        super().__init__()
        self.found: list[tuple[int, str]] = []
        self.notes: list[tuple[int, str]] = []
        self.receivers = Receivers()
        self.targets: list[str] = []
        rs = rules()
        self.names = {r.old for r in rs if r.kind == "name"} | set(DEGREES) | DROPPED
        self.names |= set(SCOPE_FUNCS) | COLOUR_GONE | set(MODE_CALLS) | SHAPE_OLD
        self.props = {r.old for r in rs if r.kind == "property"}
        self.members = {(r.cls, r.old) for r in rs if r.kind == "member"}
        self.members |= {(NAMES.get(c, c), o) for c, o in self.members}
        self.hinted = {r.old: r for r in rs if r.kind == "hinted"}
        self.classes: list[str] = []
        self.attrs: set[int] = set()
        self.foreign: set[int] = set()  # ids of KILN_ONLY Names on another package's receiver
        self.in_all = 0
        self.name_strings: set[int] = set()
        self.keep: set[int] = set()
        self.apps: list[bool] = []
        self.app_classes: set[str] = set()
        self.binds = Bindings()
        self.built = _Built(self.binds)  # the file's Colors and receivers of its own classes
        self.filled: list[bool] = [False]  # per function: a ``fill(c)`` and no ``tint`` since

    def _add(self, node, name, notes: bool = False):
        line = self.get_metadata(PositionProvider, node).start.line
        if line in self.keep:
            return
        (self.notes if notes else self.found).append((line, name))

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
        self.targets.append(_targets(node))

    def leave_Assign(self, node):
        self.in_all -= _is_all(node)
        self.targets.pop()

    def visit_AnnAssign(self, node):
        self.targets.append(_targets(node))

    def leave_AnnAssign(self, node):
        self.targets.pop()

    def visit_List(self, node):
        self.name_strings |= _name_strings(node, self.targets)[0]

    def visit_Set(self, node):
        self.name_strings |= _name_strings(node, self.targets)[0]

    def visit_Dict(self, node):
        self.name_strings |= _name_strings(node, self.targets)[0]

    def visit_Name(self, node):
        foreign = id(node) in self.foreign or (
            id(node) not in self.attrs
            and node.value in KILN_ONLY
            and node.value in self.binds.foreign
        )
        if node.value in self.names and not foreign:
            self._add(node, node.value)
        rule = self.hinted.get(node.value)
        if rule and id(node) not in self.attrs and self.classes and self.classes[-1] == rule.cls:
            self._add(node, f"{rule.cls}.{node.value}")

    def visit_Attribute(self, node):
        self.attrs.add(id(node.attr))
        attr, value = node.attr.value, node.value
        if attr in KILN_ONLY and _foreign(node, self.binds):
            self.foreign.add(id(node.attr))  # ``skia.BlendMode``
        owner = (
            value.attr.value if isinstance(value, cst.Attribute) else getattr(value, "value", None)
        )
        if (owner, attr) in self.members and not (
            owner in KILN_ONLY and _foreign(value, self.binds)
        ):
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
        if attr in STYLE_KEYWORDS:
            self._style_attr(node, attr, value)
        rule = self.hinted.get(attr)
        if rule and (_hinted(rule, value, self.classes) or self.receivers.kind(value) == rule.cls):
            self._add(node, f"{rule.cls}.{attr}")
        elif (
            rule
            and self.receivers.kind(value) is None
            and not (
                attr == "setup"  # ``super().setup()`` in an App, ``app.setup()``: the App's own
                and (
                    _app_receiver(value)
                    or m.matches(value, m.Name("self") | m.Call(func=m.Name("super")))
                    and bool(self.apps)
                    and self.apps[-1]
                )
            )
        ):
            self._add(node, f"{_source(node)} (a {rule.cls}? the receiver is not known)", True)

    def _style_attr(self, node, attr: str, value) -> None:
        """``s.line_width``: an old Style field; counted on a known Style, else a note."""
        new = STYLE_KEYWORDS[attr]
        known = self.receivers.kind(value) == "Style" or (
            isinstance(value, cst.Call)
            and _call_name(value.func) == "current_style"
            and self._kiln_function(value.func)
        )
        if known:
            self._add(node, f"Style.{attr} (now .{new})")
        elif attr != "color" or re.fullmatch(r"(?:\w*_)?(?:style|st|s)", _last_name(value)):
            self._add(node, f"{_source(node)} (Style.{attr} is now .{new}, if a Style)", True)

    def visit_SimpleStatementLine(self, node):
        bare = _statement_call(node)
        if (
            bare is not None
            and isinstance(bare.func, cst.Attribute)
            and bare.func.attr.value in COLOR_RETURNS
            and self.binds.lookup(_dotted(bare.func.value)) is None
        ):
            what = f"{_source(bare.func)}() as a statement: Color methods return a new Color now"
            known = _chain(bare.func.value) and (
                _dotted(bare.func.value) in self.built.colors
                or self.receivers.kind(bare.func.value) == "Color"
            )
            self._add(node, what, not known)
        if bare is not None:
            self._tint(node, bare)
        call = _method_call(node)
        if call is not None:  # ``fbo.begin()``, ``texture.unbind()``
            what = f"{_source(call.func)}()"
            if _scope_call(node, self.receivers):
                self._add(node, what)
            else:
                self._add(node, f"{what} (the receiver is not known to be Kiln's)", True)
            return
        call = _statement_call(node)
        if call is not None and self._scope_function(call.func):
            name = _call_name(call.func)
            if name != "style" or not call.args:  # ``style(s)`` applies; a bare scope does not
                self._add(node, f"{_source(call)} as a statement does nothing: use `with`")

    def _tint(self, node, call: cst.Call) -> None:
        """Notes an ``X.draw()`` of unknown kind after ``fill(c)`` with no ``tint`` between."""
        func = call.func
        name = _call_name(func)
        if name in ("fill", "tint") and self._kiln_function(func):
            self.filled[-1] = (
                name == "fill"
                and bool(call.args)
                and not m.matches(call.args[0].value, m.Name("None"))
            )
            return
        if (
            self.filled[-1]
            and name == "draw"
            and isinstance(func, cst.Attribute)
            and not m.matches(func.value, m.Name("self") | m.Name("cls") | m.Call())
            and self.binds.lookup(_dotted(func.value)) is None
            and self.receivers.kind(func.value) is None
            and _source(func.value) not in self.built.user
        ):
            x = _source(func.value)
            self._add(
                node,
                f"{x}.draw() after fill(c): if {x} is an image, Fbo or mesh it needs tint(c)",
                True,
            )

    def _kiln_function(self, func: cst.BaseExpression) -> bool:
        """``kiln.fill``, ``graphics.style``, ``fill`` imported from kiln."""
        name = _call_name(func)
        if isinstance(func, cst.Attribute):
            return self.binds.lookup(_dotted(func.value)) in ("kiln", "kiln.graphics")
        return self.binds.lookup(name) in (f"kiln.{name}", f"kiln.graphics.{name}")

    def _scope_function(self, func: cst.BaseExpression) -> bool:
        """``kiln.transform``, ``shape`` imported from kiln: a new scope function."""
        name = _call_name(func)
        if name not in SCOPE_NEW:
            return False
        if isinstance(func, cst.Attribute):
            return self.binds.lookup(_dotted(func.value)) in ("kiln", "kiln.graphics")
        return self.binds.lookup(name) in (f"kiln.{name}", f"kiln.graphics.{name}")

    def leave_FunctionDef(self, node):
        self.filled.pop()

    def visit_FunctionDef(self, node):
        self.filled.append(False)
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
        func = node.func
        if name == "fill" and not node.args and self._kiln_function(func):
            self._add(node, "fill() (it takes the colour now)")
        if (
            name == "Style"
            and self._kiln_function(func)
            and any(not a.keyword and not a.star for a in node.args)
        ):
            self._add(
                node, "Style(...) with positional arguments (the fields changed: use keywords)"
            )
        if name in ("style", "Style") and self._kiln_function(func):
            for a in node.args:
                if a.keyword and a.keyword.value in STYLE_KEYWORDS:
                    self._add(a, f"style({a.keyword.value}=)")
                elif (
                    a.keyword
                    and a.keyword.value == "fill"
                    and m.matches(a.value, m.Name("True") | m.Name("False"))
                ):
                    self._add(a, "style(fill=<bool>)")
        if (
            isinstance(func, cst.Attribute)
            and func.attr.value in COLOUR_METHODS
            and not m.matches(func.value, m.Name("self") | m.Name("cls"))
        ):
            self._add(node, f"{func.attr.value}()")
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
        self._int_mode_call(node, name, func)
        if (
            name == "pattern"
            and isinstance(func, cst.Attribute)
            and len(node.args) == 1
            and not node.args[0].keyword
            and not m.matches(func.value, m.Name("self"))
        ):
            self._add(node, "GridParameter.pattern (now .patterns[track])")

    def _int_mode_call(self, node: cst.Call, name: str | None, func: cst.BaseExpression):
        """``rect_mode(1)``, ``Blend(2)``, ``int(Blend.ADD)``: an old int mode (``MODE_ENUMS``)."""
        kiln_name = name in MODE_SETTERS | MODE_ENUMS | {"style", "Style"} and (
            self._kiln_function(func)
            or (isinstance(func, cst.Name) and "kiln" in self.binds.star)
            or (
                isinstance(func, cst.Attribute)
                and name in MODE_ENUMS
                and not _foreign(func, self.binds)
            )
        )
        method = isinstance(func, cst.Attribute) and name in MODE_METHODS
        if kiln_name or method:
            for a in node.args:
                keyed = a.keyword is not None and a.keyword.value in MODE_FIELDS
                positional = a.keyword is None and name not in ("style", "Style")
                if (positional or keyed) and _int_literal(a.value):
                    self._add(a, f"{name}({_source(a.value)}) (an old int mode: use its name)")
        if (
            name == "int"
            and isinstance(func, cst.Name)
            and len(node.args) == 1
            and isinstance(node.args[0].value, cst.Attribute)
            and _dotted(node.args[0].value.value).split(".")[-1] in MODE_ENUMS
        ):
            self._add(node, f"{_source(node)} (the modes are names now, not ints)")

    def visit_Comparison(self, node):
        sides = [node.left, *(c.comparator for c in node.comparisons)]
        field = any(isinstance(x, cst.Attribute) and x.attr.value in MODE_FIELDS for x in sides)
        if field and any(_int_literal(x) for x in sides):
            self._add(node, f"{_source(node)} (a mode compared with an old int: always False)")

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


def check(paths: list[Path], strict: bool = False) -> int:
    """Prints every old name left in ``paths`` and returns 1 if there is one.

    Notes are printed too; they count only when ``strict``.
    """
    total = notes = 0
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
        finder.receivers = receivers(tree, finder.binds)
        finder.built = _Built(finder.binds)
        tree.module.visit(finder.built)
        tree.visit(finder)
        duplicates = Duplicates()
        tree.visit(duplicates)
        for line, name in finder.found:
            print(f"{_rel(path)}:{line}: {name}")
        for line, name in finder.notes:
            print(f"{_rel(path)}:{line}: note: {name}")
        for problem in duplicates.found:
            print(f"{_rel(path)}:{problem}")
        total += len(finder.found) + len(duplicates.found)
        notes += len(finder.notes)
    counted = " (counted: --strict)" if strict else ""
    print(f"{total} old names, {notes} notes{counted}")
    return 1 if total or (strict and notes) else 0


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
    # colour rows: ``set_color`` -> ``fill``, ``Color.set_hue`` -> ``Color.hue``
    out.update(COLOUR_ROWS)
    out.update({k: f"Color.{v}" for k, v in COLOR_SETTERS.items()})
    out.update({k: f"Style.{v}" for k, v in STYLE_FIELDS.items()})
    out.update({"Color.set_hsb": "Color.from_hsb", "Color.limit": ""})
    out.update(MODE_ROWS)
    out.update(SHAPE_ROWS)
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
for _key, _new in SHAPE_ROWS.items():  # a member merged away (``draw_instanced``) is dropped
    if "." in _key:
        MEMBER_NAMES[tuple(_key.split("."))] = _new.split(".")[1] if "." in _new else ""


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
                if mt.group(2).startswith(("testing.", "typing.", "agents."))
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
    parser.add_argument("--strict", action="store_true", help="with --check: notes count too")
    parser.add_argument("--rows", action="store_true", help="print the row classification")
    parser.add_argument("--no-ruff", action="store_true", help="skip ruff on rewritten files")
    parser.add_argument(
        "--suggest-run-keywords",
        action="store_true",
        help="note each setup assignment a kiln.run() keyword could replace",
    )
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
        return check(files(args.paths), args.strict) or int(stale)
    changed, errors = [], 0
    for p in files(args.paths):
        before = p.read_text()
        out = rewrite(p, args.suggest_run_keywords)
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
