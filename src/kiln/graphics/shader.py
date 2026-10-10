"""Shader: your own GLSL colour for anything Kiln draws, like oF's ofShader.

Kiln's shaders are **materials**: instead of a whole fragment shader, you
write one function,

    vec4 shade(Material m) { ... }

that turns a pixel's ``Material`` (its colour, uv, position, the time, the
window size and the mouse) into a colour. Kiln compiles it into its own
shaders for shapes, custom shapes, text and images (see "Materials" in
renderer.py), and applies the anti-aliased edge after it, so every shape
keeps its smooth outline under your material.
"""

import re
import warnings
from array import array
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from kiln import _state
from kiln.color import Color
from kiln.graphics.pipeline_cache import next_owner_key
from kiln.graphics.renderer import (
    _KIND_NAMES,
    MATERIAL_PRELUDE,
    MATERIAL_SAMPLER_BINDING,
    MESH,
    SDF,
    TEX,
)

if TYPE_CHECKING:
    from kiln.graphics.image import Image
    from kiln.graphics.texture import Texture

# GL texture units: 16 on macOS, of which Kiln's own shaders use the first two.
_MAX_TEXTURES = 16 - MATERIAL_SAMPLER_BINDING

# GLSL uniform type -> (array format, values per element).
_TYPES = {
    "float": ("f", 1),
    "vec2": ("f", 2),
    "vec3": ("f", 3),
    "vec4": ("f", 4),
    "int": ("i", 1),
    "ivec2": ("i", 2),
    "ivec3": ("i", 3),
    "ivec4": ("i", 4),
    "uint": ("I", 1),
    "uvec2": ("I", 2),
    "uvec3": ("I", 3),
    "uvec4": ("I", 4),
    "bool": ("i", 1),
    "bvec2": ("i", 2),
    "bvec3": ("i", 3),
    "bvec4": ("i", 4),
    "mat2": ("f", 4),
    "mat3": ("f", 9),
    "mat4": ("f", 16),
}
_MATRIX_SIDE = {"mat2": 2, "mat3": 3, "mat4": 4}

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_UNIFORM = re.compile(r"\buniform\s+(?:(?:lowp|mediump|highp)\s+)?(\w+)\s+([^;]+);")
_SHADE = re.compile(r"\bvec4\s+shade\s*\(\s*(?:in\s+)?Material\b")
_VERSION = re.compile(r"^[ \t]*#[ \t]*version\b", re.M)
# Driver log formats: Apple/AMD "ERROR: 1:5: msg", NVIDIA "1(5) : error C1234: msg",
# Mesa "1:5(12): error: msg". The first number is the #line source string.
_LOG_LINE = (
    re.compile(r"^ERROR: (\d+):(\d+): (.*)$"),
    re.compile(r"^(\d+)\((\d+)\) : error \w*: (.*)$"),
    re.compile(r"^(\d+):(\d+)\(\d+\): error: (.*)$"),
)
# #line source strings: 1 is the user's material, 2 Kiln's code after it.
_USER_SOURCE = 1
_AFTER_SOURCE = 2


class ShaderError(RuntimeError):
    """A material that doesn't compile. Kiln-specific (oF logs shader errors and returns false).

    The message lists each error with the line number in **your** material
    (counting its first line as 1) and that line's code, followed by the
    driver's own message.

    Attributes:
        lines: The material's line numbers the driver reported, in order.
        log: The driver's raw error log, or "" when Kiln caught the problem.
    """

    def __init__(self, message: str, lines: list[int] | None = None, log: str = "") -> None:
        super().__init__(message)
        self.lines = list(lines or [])
        self.log = log


def _strip_comments(source: str) -> str:
    """Blanks out comments, keeping line breaks so line numbers stay put."""
    return _COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), source)


class _Program:
    """A loaded material: its generated GLSL and the uniforms it declares.

    Built once per ``load_material`` and shared by the Shader's states.

    Attributes:
        source: The user's code, as given.
        include: The text Kiln includes as ``"kiln_material"``: the prelude,
            then the user's code under ``#line 1 1``.
        uniforms: Declared non-sampler uniforms, name -> (type, array length).
        samplers: Declared sampler2D uniforms, in order: sampler i binds to
            texture unit ``MATERIAL_SAMPLER_BINDING + i``.
        uniform_names: Every uniform the pipelines may set (user and Kiln's).
        active: Per batch kind, the (uniforms, sampler2Ds) its compiled program uses.
        name: Where the code came from, for messages.
    """

    def __init__(self, source: str, name: str = "Your material") -> None:
        if not isinstance(source, str):
            raise TypeError(
                f"load_material() needs GLSL source as a str, got {type(source).__name__}"
            )
        self.source = source
        self.name = name
        self.active = {}
        bare = _strip_comments(source)
        if not _SHADE.search(bare):
            raise ShaderError(
                f"{name} defines no shade() function. A material is one GLSL function,\n"
                "    vec4 shade(Material m) { return m.color; }\n"
                "with any uniforms or helper functions it needs above it."
            )
        self.uniforms = {}
        self.samplers = []
        for gltype, names in _UNIFORM.findall(bare):
            for declared in names.split(","):
                m = re.fullmatch(r"\s*(\w+)\s*(?:\[\s*(\d+)\s*\])?\s*", declared)
                if m is None:
                    continue
                uname, length = m.group(1), int(m.group(2) or 1)
                if gltype == "sampler2D":
                    self.samplers.append(uname)
                elif gltype.startswith(("sampler", "isampler", "usampler")):
                    raise ShaderError(
                        f"{name}: uniform {uname} is a {gltype}; materials take sampler2D textures"
                    )
                elif gltype in _TYPES:
                    self.uniforms[uname] = (gltype, length)
        if len(self.samplers) > _MAX_TEXTURES:
            raise ShaderError(
                f"{name} declares {len(self.samplers)} textures; at most {_MAX_TEXTURES}"
            )
        code = _VERSION.sub("// (#version is set by Kiln)", source)
        for sampler in self.samplers:
            # texture(s, uv) samples the texture's own pixels (see material.glsl).
            code = re.sub(
                rf"\btexture\s*\(\s*{sampler}\s*,",
                f"kiln_sample({sampler}, kiln_rect_{sampler},",
                code,
            )
        if self.samplers:
            # Declared on the same line as the first sampler, so line numbers stay put.
            rects = "uniform vec4 " + ", ".join(f"kiln_rect_{s}" for s in self.samplers) + ";"
            first = re.search(r"\buniform\s+(?:\w+\s+)?sampler2D\b[^;]*;", code)
            code = code[: first.end()] + " " + rects + code[first.end() :]
        self.include = (
            f"{MATERIAL_PRELUDE}\n#line 1 {_USER_SOURCE}\n{code}\n#line 1 {_AFTER_SOURCE}\n"
        )
        self._lines = source.splitlines()
        self.uniform_names = (
            "kiln_time",
            "kiln_mouse",
            *self.uniforms,
            *(f"kiln_rect_{s}" for s in self.samplers),
        )

    def _previous_code_line(self, line: int):
        """Returns ``(number, code)`` of the last non-blank, non-comment line before ``line``."""
        bare = _strip_comments(self.source).splitlines()
        for number in range(min(line - 1, len(bare)), 0, -1):
            text = bare[number - 1].strip()
            if text and not text.startswith("#"):
                return number, text
        return None

    def error(self, log: str, variant: str) -> ShaderError:
        """Turns a zengl compile or link error into a ShaderError on the user's lines.

        Args:
            log: zengl's error message (a heading, then the driver's log).
            variant: Which of Kiln's shaders the material was compiled into.
        """
        report, lines = [], []
        for raw in log.splitlines():
            text = raw.strip()
            for pattern in _LOG_LINE:
                m = pattern.match(text)
                if m is None:
                    continue
                source, line, message = int(m.group(1)), int(m.group(2)), m.group(3)
                if source == _USER_SOURCE:
                    lines.append(line)
                    code = self._lines[line - 1].rstrip() if 0 < line <= len(self._lines) else ""
                    report.append(f"  line {line}: {message}")
                    if code:
                        report.append(f"    {line:>4} | {code}")
                    previous = self._previous_code_line(line)
                    if "syntax error" in message and previous is not None:
                        # Drivers flag the token after a missing ';', so show the line before.
                        number, text = previous
                        if not text.endswith((";", "{", "}", ",", "(")):
                            code = self._lines[number - 1].rstrip()
                            report.append(f"    {number:>4} | {code}   <- missing ';' here?")
                elif source == _AFTER_SOURCE:
                    report.append(
                        f"  in Kiln's own code after your material: {message} (a name your "
                        "material defines may clash with one of Kiln's; see the Shaders tutorial)"
                    )
                else:
                    report.append(f"  in Kiln's material prelude: {message}")
                break
        if not report:
            report.append("  " + log.strip().replace("\n", "\n  "))
        where = "" if variant == _KIND_NAMES[SDF] else f" (when drawing {variant})"
        return ShaderError(
            f"{self.name} doesn't compile{where}:\n"
            + "\n".join(report)
            + f"\n\nDriver log:\n{log.strip()}",
            lines,
            log,
        )


class ShaderState:
    """One snapshot of a Shader's uniform values and textures. Kiln-specific, no oF equivalent.

    Segments keep the state current when they were opened, so each draw
    renders with the values set before it, as with oF's immediate mode.
    A Shader replaces its state (copy on write) when a uniform changes while
    the current one is in a pending segment.

    Attributes:
        program: The shader's _Program.
        values: Uniform name -> packed bytes.
        textures: Sampler name -> the bound Texture.
        slots: Per sampler, the TextureSlot the texture was in when the state
            was made (None: unbound).
    """

    __slots__ = ("_key", "program", "values", "textures", "slots")

    def __init__(self, shader_key: int, program: _Program, values: dict, textures: dict) -> None:
        self.program = program
        self.values = values
        self.textures = textures
        self.slots = tuple(getattr(textures.get(name), "_slot", None) for name in program.samplers)
        # The pipeline-cache key: the shader's, plus the images its samplers bind.
        if any(self.slots):
            self._key = (shader_key, *(s._key if s else 0 for s in self.slots))
        else:
            self._key = shader_key

    def apply(self, pipeline) -> None:
        """Writes the state's uniforms, the time and the mouse into ``pipeline``."""
        uniforms = pipeline.uniforms
        for name, data in self.values.items():
            view = uniforms.get(name)
            if view is not None:
                n = min(len(view), len(data))
                view[:n] = data[:n]
        view = uniforms.get("kiln_time")
        if view is not None:
            view.cast("f")[0] = _state.frame_start - _state.start_time
        view = uniforms.get("kiln_mouse")
        if view is not None:
            window = _state.window
            if window is not None:
                view.cast("f")[:] = array("f", (window.mouse_x, window.mouse_y))
        for name, texture in self.textures.items():
            view = uniforms.get(f"kiln_rect_{name}")
            if view is not None:
                view.cast("f")[:] = array("f", texture._uv)


class Shader:
    """Your own GLSL colour for whatever is drawn between begin and end. Equivalent to ofShader.

    Kiln shaders are *materials*: one GLSL function that receives each
    pixel's ``Material`` and returns its colour,

        struct Material {
            vec4 color;       // the shape's colour (images: texel times tint), 0-1
            vec2 uv;          // 0-1 across the shape's bounding box, or an image's pixels
            vec2 position;    // the pixel's position in window points, origin top-left
            float time;       // seconds since the app started, at this frame's start
            vec2 resolution;  // the window's size in points
            vec2 mouse;       // the mouse, in window points
        };
        vec4 shade(Material m);

    It applies to every shape, custom shape, text and image drawn between
    ``begin`` and ``end`` (or inside ``with shader:``), and Kiln applies
    their anti-aliased edges after it, so outlines stay smooth. Declare
    your own uniforms and helper functions above ``shade``; set them with
    ``shader["name"] = value`` or ``set_uniform``. A thousand shapes drawn
    with one shader are still one draw call. Changing a uniform between two
    draws gives each draw its own value, as in oF.

    Example:

        class Sketch(kiln.App):
            def setup(self):
                self.glow = kiln.Shader('''
                    uniform vec3 tint;
                    vec4 shade(Material m) {
                        return vec4(mix(m.color.rgb, tint, m.uv.y), m.color.a);
                    }
                ''')

            def draw(self):
                self.glow["tint"] = kiln.Color(255, 120, 40)
                with self.glow:
                    kiln.draw_circle(200, 150, 80)

    A whole-program shader (``ofShader::load`` with a vertex shader) is a
    separate mode, coming with GPGPU.

    Args:
        material: A material's GLSL source to load right away, like
            ``load_material(material)``.
    """

    def __init__(self, material: str | None = None) -> None:
        self._key = next_owner_key()
        self._program = None
        self._state = None
        # The renderer whose pipeline cache holds this shader's programs, if any.
        self._renderer = None
        self._warned = set()
        # Sampler name -> the oF texture unit given to set_uniform_texture, if any.
        self._units = {}
        if material is not None:
            self.load_material(material)

    # --- Loading ---------------------------------------------------------------

    def load_material(self, fragment_src: str) -> None:
        """Loads a material: GLSL code defining ``vec4 shade(Material m)``. Kiln-specific.

        The closest oF call is ofShader::setupShaderFromSource with a fragment
        shader; a material is one function, which Kiln compiles into its own
        shaders so every kind of drawing keeps its anti-aliasing. Uniforms
        (``uniform float speed;``, ``uniform sampler2D photo;``) and helper
        functions go above ``shade``. Loading again replaces the material,
        and resets its uniforms. With an App running it compiles right away;
        otherwise at the first ``begin``.

        Args:
            fragment_src: The material's GLSL, without ``#version``.

        Raises:
            ShaderError: The code doesn't compile. The message names your
                lines. The shader is left unloaded.
            TypeError: ``fragment_src`` is not a str.
        """
        self._load(_Program(fragment_src))

    def load_material_file(self, path: str | PathLike) -> None:
        """Loads a material from a GLSL file, like ``load_material``. Kiln-specific.

        The closest oF call is ofShader::load with a fragment-shader path.

        Args:
            path: A text file holding the material's GLSL.

        Raises:
            ShaderError: The code doesn't compile; the message names the
                file and your lines.
            OSError: The file can't be read.
        """
        path = Path(path)
        self._load(_Program(path.read_text(), name=str(path)))

    def _load(self, program: _Program) -> None:
        self.release()
        self._units = {}
        self._program = program
        self._state = ShaderState(self._key, program, {}, {})
        if _state.window is not None:
            self._compile(_state.renderer)

    def _compile(self, renderer) -> None:
        """Compiles the material for every kind of drawing in ``renderer`` (cached).

        Compiling every kind up front reports errors where the material is
        loaded, rather than at the first image drawn with it.
        """
        self._renderer = renderer
        try:
            for kind in (SDF, MESH, TEX):
                renderer.pipelines.template(kind, self._state)
        except ShaderError:
            renderer.pipelines.release_owner(self)
            self._renderer = None
            self._program = self._state = None
            raise

    def is_loaded(self) -> bool:
        """Returns whether a material is loaded. Equivalent to ofShader::isLoaded.

        Returns:
            True after a successful ``load_material``, until ``release``.
        """
        return self._program is not None

    def release(self) -> None:
        """Frees the shader's GPU programs and pipelines. Equivalent to ofShader::unload.

        Draws made with it earlier in the frame are kept. The shader is
        unloaded and can load another material. Shaders are also released
        when garbage collected, and with their window.
        """
        r = self._renderer
        if r is not None and r is _state.renderer:
            if r.current_shader is self:
                self.end()
            r.release_owner(self)
        self._renderer = None
        self._program = self._state = None

    def __del__(self) -> None:
        try:
            r = self._renderer
            if r is not None and r is _state.renderer:
                # No GL calls in a finaliser: the cache releases them at the next frame start.
                r.pipelines.release_later(self._key)
        except Exception:  # never raise from a finaliser (at exit, say)
            pass

    # --- Drawing with it ---------------------------------------------------------

    def begin(self) -> None:
        """Draws everything with this material until ``end``. Equivalent to ofShader::begin.

        ``with shader:`` does the same and calls ``end`` for you, even if the
        drawing code raises.

        Raises:
            RuntimeError: No material is loaded, another shader is active
                (shaders don't nest), or no App is running.
        """
        r = _state.renderer
        current = r.current_shader  # outside an App: the "need a running App" error
        if current is not None:
            which = "this shader" if current is self else "another shader"
            raise RuntimeError(
                f"Shader.begin(): {which} is already active; call its end() first "
                "(shaders don't nest)"
            )
        if self._program is None:
            raise RuntimeError("Shader.begin(): no material loaded; call load_material() first")
        if self._renderer is not r:
            self._compile(r)
        r.current_shader = self
        r.open_batch = None

    def end(self) -> None:
        """Goes back to Kiln's built-in colouring. Equivalent to ofShader::end.

        Raises:
            RuntimeError: This shader isn't active.
        """
        r = _state.renderer
        if r.current_shader is not self:
            raise RuntimeError("Shader.end(): this shader isn't active; call begin() first")
        r.current_shader = None
        r.open_batch = None

    def __enter__(self) -> "Shader":
        self.begin()
        return self

    def __exit__(self, *exc_info) -> None:
        if _state.renderer.current_shader is self:
            self.end()

    def _segment_state(self, used: set):
        """Returns the state a new segment draws with (called by Renderer2D.open_segment).

        Bound textures join ``used``, so changing or releasing one flushes
        the draws that sample it first. A texture that moved to another
        image since the state was made gets a fresh state.
        """
        state = self._state
        if state.textures:
            used.update(state.textures.values())
            if any(
                getattr(state.textures.get(name), "_slot", None) is not slot
                for name, slot in zip(state.program.samplers, state.slots, strict=True)
            ):
                state = self._state = ShaderState(
                    self._key, state.program, state.values, state.textures
                )
        return state

    def _writable_state(self) -> ShaderState:
        """The state to change: a copy when pending draws use the current one."""
        state = self._state
        r = self._renderer
        if r is not None and r is _state.renderer and self in r._used:
            state = self._state = ShaderState(
                self._key, state.program, dict(state.values), dict(state.textures)
            )
        if r is not None and r is _state.renderer and r.current_shader is self:
            r.open_batch = None  # the next draw starts a segment with the new values
        return state

    # --- Uniforms ----------------------------------------------------------------

    def set_uniform(self, name: str, *values: float | Sequence[float] | np.ndarray | Color) -> None:
        """Sets a uniform the material declares. Equivalent to ofShader::setUniform1f and the rest.

        The values must match the uniform's declared GLSL type: one number
        for ``float``/``int``/``bool``, 2-4 for vectors, 4/9/16 for
        ``mat2``/``mat3``/``mat4``, or that many times the length of an
        array. Pass them as numbers, a sequence, a numpy array or a
        ``kiln.Color`` (0-255, sent as 0-1). A 2-D numpy array is a matrix in
        maths order (``m[row, col]``), so ``M * v`` in GLSL equals ``m @ v``;
        flat values are in GLSL's column order. ``shader[name] = value``
        does the same.

        Draws made before the call keep the old value; draws after it get
        the new one (each value change between draws costs one more draw call).

        Args:
            name: The uniform's name in the material.
            *values: Its value(s).

        Raises:
            RuntimeError: No material is loaded.
            TypeError: A sampler2D (use ``set_uniform_texture``), or float
                values for an integer uniform.
            ValueError: The number of values doesn't fit the declared type.
        """
        program = self._program
        if program is None:
            raise RuntimeError(
                "Shader.set_uniform(): no material loaded; call load_material() first"
            )
        if name in program.samplers:
            raise TypeError(
                f"Shader.set_uniform(): {name} is a sampler2D; use set_uniform_texture(), "
                f"or shader[{name!r}] = texture"
            )
        declared = program.uniforms.get(name)
        if declared is None:
            if name not in self._warned:
                self._warned.add(name)
                warnings.warn(
                    f"Shader.set_uniform(): the material declares no uniform {name!r}; "
                    "ignored. (Warned once.)",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return
        data = _pack(name, declared, values)
        if self._state.values.get(name) != data:
            self._writable_state().values[name] = data

    def set_uniform_texture(
        self, name: str, texture: "Texture | Image", unit: int | None = None
    ) -> None:
        """Binds a texture to a sampler2D uniform. Equivalent to ofShader::setUniformTexture.

        ``texture(name, uv)`` in the material then samples it with uv 0-1
        across its pixels, top-left first (clamped at the edges), whatever
        Kiln stores around them. Accepts a Texture or anything with
        ``get_texture()``, such as an Image (or an Fbo). Kiln gives each
        sampler its own texture unit, so ``unit`` is optional; when given
        (oF code), it only has to differ between samplers. Changing or
        releasing the texture after drawing keeps earlier draws, as for any
        texture. ``shader[name] = texture`` does the same.

        Args:
            name: The sampler2D's name in the material.
            texture: A Texture, Image or Fbo.
            unit: oF's texture unit, 0-13; optional.

        Raises:
            RuntimeError: No material is loaded.
            TypeError: ``name`` isn't a sampler2D, or ``texture`` isn't a texture.
            ValueError: ``unit`` is out of range or another sampler's.
        """
        program = self._program
        if program is None:
            raise RuntimeError(
                "Shader.set_uniform_texture(): no material loaded; call load_material() first"
            )
        if name not in program.samplers:
            raise TypeError(
                f"Shader.set_uniform_texture(): the material declares no sampler2D {name!r}"
                + (f", {name} is a {program.uniforms[name][0]}" if name in program.uniforms else "")
            )
        tex = _as_texture(texture)
        if unit is not None:
            unit = int(unit)
            if not 0 <= unit < _MAX_TEXTURES:
                raise ValueError(
                    f"Shader.set_uniform_texture(): unit {unit} is not in 0-{_MAX_TEXTURES - 1}"
                )
            for other, other_unit in self._units.items():
                if other_unit == unit and other != name:
                    raise ValueError(
                        f"Shader.set_uniform_texture(): unit {unit} is already {other}'s"
                    )
            self._units[name] = unit
        if self._state.textures.get(name) is not tex:
            self._writable_state().textures[name] = tex

    def __setitem__(self, name: str, value) -> None:
        """``shader[name] = value``: ``set_uniform``, or ``set_uniform_texture`` for a texture."""
        if _is_texture(value):
            self.set_uniform_texture(name, value)
        elif isinstance(value, tuple):
            self.set_uniform(name, *value)
        else:
            self.set_uniform(name, value)

    def __getitem__(self, name: str):
        """``shader[name]``: the value last set, as a float, int or tuple, or a texture.

        Raises:
            KeyError: Nothing was set under ``name``.
        """
        state = self._state
        if state is not None:
            if name in state.textures:
                return state.textures[name]
            if name in state.values:
                gltype, _ = self._program.uniforms[name]
                values = array(_TYPES[gltype][0], state.values[name]).tolist()
                if gltype.startswith("b"):
                    values = [bool(v) for v in values]
                return values[0] if len(values) == 1 else tuple(values)
        raise KeyError(name)


def _is_texture(value) -> bool:
    from kiln.graphics.texture import Texture

    return isinstance(value, Texture) or hasattr(value, "get_texture")


def _as_texture(value):
    from kiln.graphics.texture import Texture

    if isinstance(value, Texture):
        return value
    get = getattr(value, "get_texture", None)
    if get is None:
        raise TypeError(
            "Shader.set_uniform_texture() needs a Texture, or an Image or Fbo "
            f"(anything with get_texture()), got {type(value).__name__}"
        )
    return _as_texture(get())


def _pack(name: str, declared: tuple, values: tuple) -> bytes:
    """Checks ``values`` against the uniform's declared type and packs them for the GPU."""
    gltype, length = declared
    fmt, items = _TYPES[gltype]
    if len(values) == 1:
        value = values[0]
        if isinstance(value, Color):
            value = [c / 255.0 for c in value][: items if items in (3, 4) else 4]
        value = np.asarray(value)
        side = _MATRIX_SIDE.get(gltype)
        if side and value.shape[-2:] == (side, side):
            value = np.swapaxes(value, -1, -2)  # maths order to GLSL's column order
    else:
        try:
            value = np.hstack([np.ravel(np.asarray(v)) for v in values])
        except (ValueError, TypeError) as error:
            raise TypeError(f"Shader.set_uniform({name!r}): {error}") from None
    flat = value.ravel()
    if flat.dtype.kind not in "biuf":
        raise TypeError(f"Shader.set_uniform({name!r}): needs numbers, got {flat.dtype} values")
    count = flat.size
    if count == 0 or count % items or count // items > length:
        need = f"{items}" if length == 1 else f"a multiple of {items}, up to {items * length}"
        what = gltype if length == 1 else f"{gltype}[{length}]"
        raise ValueError(
            f"Shader.set_uniform({name!r}): {name} is a {what}, "
            f"so it needs {need} values, got {count}"
        )
    if fmt != "f":
        if flat.dtype.kind == "f":
            if not np.all(np.isfinite(flat)) or not np.all(flat == np.round(flat)):
                raise TypeError(
                    f"Shader.set_uniform({name!r}): {name} is a {gltype}; it needs whole numbers, "
                    f"got {flat.tolist()}"
                )
        if fmt == "I" and np.any(flat < 0):
            raise ValueError(f"Shader.set_uniform({name!r}): {name} is a {gltype}; negative values")
        return flat.astype("<i4" if fmt == "i" else "<u4").tobytes()
    return flat.astype("<f4").tobytes()
