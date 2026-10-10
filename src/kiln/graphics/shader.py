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
    _SHADER_DIR,
    MATERIAL_KINDS,
    MATERIAL_SAMPLER_BINDING,
    SDF,
    SHADER_MACROS,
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
_SHADE = re.compile(r"\bvec4\s+shade\s*\(\s*((?:(?:const|in|lowp|mediump|highp)\s+)*)Material\b")
_VERSION = re.compile(r"^[ \t]*#[ \t]*version\b", re.M)
_SAMPLER2D = re.compile(r"\bsampler2D\b")
# The lookups a material may call on its own sampler2D uniforms, and what they
# become: a pooled texture's pixels sit inside a larger image (material.glsl).
_REWRITES = {
    "texture": "kiln_sample",
    "textureLod": "kiln_sample_lod",
    "texelFetch": "kiln_fetch",
    "textureSize": "kiln_texture_size",
}
# Every GLSL 3.30 texture lookup (and the pre-1.30 texture2D family). Any one
# left after the rewrite would read the pooled image, not the texture: refused.
_LOOKUP = re.compile(
    r"\b(texture|textureProj|textureLod|textureOffset|texelFetch|texelFetchOffset"
    r"|textureProjOffset|textureLodOffset|textureProjLod|textureProjLodOffset|textureGrad"
    r"|textureGradOffset|textureProjGrad|textureProjGradOffset|textureGather"
    r"|textureGatherOffset|textureGatherOffsets|textureSize|textureQueryLod|textureQueryLevels"
    r"|texture[123]D\w*)\b(\s*\(\s*(\w+))?"
)
# Driver log formats: Apple/AMD "ERROR: 1:5: msg", NVIDIA "1(5) : error C1234: msg",
# Mesa "1:5(12): error: msg". The first number is the #line source string.
_LOG_LINE = (
    re.compile(r"^ERROR: (\d+):(\d+): (.*)$"),
    re.compile(r"^(\d+)\((\d+)\) : error \w*: (.*)$"),
    re.compile(r"^(\d+):(\d+)\(\d+\): error: (.*)$"),
)
# The #line source string of the user's material; Kiln's own code is 0.
_USER_SOURCE = 1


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
    """Blanks out comments, keeping every offset, so line numbers stay put."""
    return _COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), source)


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _reserved_names() -> list[str]:
    """The names a material can't declare: those of the shaders it is compiled into.

    Read from the shaders themselves: the uniforms, inputs, outputs and
    functions of every fragment shader that runs materials (it includes
    "kiln_material") and of the prelude, and the vertex shaders' uniforms
    (a program shares one set). Kiln's macros are #undef'd for materials,
    so they are free. Names starting with ``kiln_`` are Kiln's too.
    """
    declared = re.compile(
        r"^(?:layout\s*\([^)]*\)\s*)?(?:flat\s+)?(?:uniform|in|out)\s+\w+\s+(\w+)", re.M
    )
    function = re.compile(r"^(?:struct\s+|\w+\s+)(\w+)\s*[({]", re.M)
    names = set()
    for path in sorted(_SHADER_DIR.iterdir()):
        code = _strip_comments(path.read_text())
        if path.suffix == ".vert":
            names.update(re.findall(r"^uniform\s+\w+\s+(\w+)", code, re.M))
        elif path.suffix == ".glsl" or '#include "kiln_material"' in code:
            names.update(declared.findall(code))
            names.update(function.findall(code))
    names.discard("shade")  # the material's own
    return sorted(names, key=lambda n: (n.startswith("kiln_"), n.lower()))


class _Program:
    """A loaded material: its generated GLSL and the uniforms it declares.

    Built once per ``load_material`` and shared by the Shader's states.

    Attributes:
        source: The user's code, as given.
        include: The text Kiln includes as ``"kiln_shade"``, after ``main()``:
            ``#undef`` lines for Kiln's macros, then the user's code (comments
            blanked, lookups rewritten) under ``#line 1 1``.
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
        self._lines = source.splitlines()
        self.uniforms = {}
        self.samplers = []
        declarations = []  # (start, end) of each uniform declaration in bare
        for decl in _UNIFORM.finditer(bare):
            declarations.append(decl.span())
            gltype, names = decl.groups()
            for declared in names.split(","):
                m = re.fullmatch(r"\s*(\w+)\s*(?:\[\s*(\d+)\s*\])?\s*", declared)
                if m is None:
                    continue
                uname, length = m.group(1), int(m.group(2) or 1)
                if gltype == "sampler2D":
                    if m.group(2) is not None:
                        raise self._refuse(
                            _line_of(bare, decl.start()),
                            f"sampler arrays aren't supported; declare one sampler2D per "
                            f"texture ({uname}0, {uname}1, ...)",
                        )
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
        for m in _SAMPLER2D.finditer(bare):
            if not any(a <= m.start() < b for a, b in declarations):
                raise self._refuse(
                    _line_of(bare, m.start()),
                    "a sampler2D can only be a uniform in a material, not a function "
                    "parameter or a struct field: Kiln must see which texture each lookup "
                    "reads. Sample the uniform by name, as texture(photo, uv), and pass "
                    "the uv (or the colour) to your function instead.",
                )
        # The comment-stripped code is compiled: nothing in a comment can match below.
        code = _VERSION.sub("// (#version is set by Kiln)", bare)
        # shade(const in Material m) is valid GLSL, but must match the prelude's
        # declaration, shade(Material m): blank the qualifiers (no-ops for a copy).
        code = _SHADE.sub(lambda m: m[0].replace(m[1], " " * len(m[1])), code)
        code = self._rewrite_sampling(code)
        if self.samplers:
            # Declared on the same line as the first sampler, so line numbers stay put.
            rects = (
                "uniform vec4 "
                + ", ".join(f"kiln_rect_{s}" for s in self.samplers)
                + "; uniform int "
                + ", ".join(f"kiln_premultiplied_{s}" for s in self.samplers)
                + ";"
            )
            first = re.search(r"\buniform\s+(?:\w+\s+)?sampler2D\b[^;]*;", code)
            code = code[: first.end()] + " " + rects + code[first.end() :]
        # The "kiln_shade" include, at the end of each frag: Kiln's macros are
        # undefined first, so a material may use their names.
        undefine = "".join(f"#undef {macro}\n" for macro in SHADER_MACROS)
        self.include = f"\n{undefine}#line 1 {_USER_SOURCE}\n{code}\n"
        self.uniform_names = (
            "kiln_time",
            "kiln_mouse",
            *self.uniforms,
            *(f"kiln_rect_{s}" for s in self.samplers),
            *(f"kiln_premultiplied_{s}" for s in self.samplers),
        )

    def _refuse(self, line: int, message: str) -> ShaderError:
        """A ShaderError for a problem Kiln finds itself, on the user's ``line``."""
        code = self._lines[line - 1].rstrip() if 0 < line <= len(self._lines) else ""
        return ShaderError(f"{self.name}, line {line}: {message}\n    {line:>4} | {code}", [line])

    def _rewrite_sampling(self, code: str) -> str:
        """Points the texture lookups on the material's samplers at their textures' pixels.

        ``texture``, ``textureLod``, ``texelFetch`` and ``textureSize`` with
        one of the declared sampler2Ds as first argument become material.glsl's
        ``kiln_sample``, ``kiln_sample_lod``, ``kiln_fetch`` and
        ``kiln_texture_size``, on the same line. Any other lookup would read
        the pooled image around the texture (or can't be traced to a
        sampler: a ``#define`` wrapper, another sampler), so it raises.

        Raises:
            ShaderError: An unsupported lookup, on the user's line.
        """
        if self.samplers:
            names = "|".join(sorted(map(re.escape, self.samplers), key=len, reverse=True))
            call = re.compile(rf"\b({'|'.join(_REWRITES)})(\s*\(\s*)({names})(\s*,)")
            code = call.sub(
                lambda m: (
                    f"{_REWRITES[m[1]]}{m[2]}{m[3]}, kiln_rect_{m[3]}, "
                    f"kiln_premultiplied_{m[3]}{m[4]}"
                ),
                code,
            )
        m = _LOOKUP.search(code)
        if m is None:
            return code
        line, lookup, argument = _line_of(code, m.start()), m.group(1), m.group(3)
        lines = code.splitlines()
        directive = line
        while directive > 1 and lines[directive - 2].rstrip().endswith("\\"):
            directive -= 1  # a macro's continuation line
        supported = "texture(), textureLod(), texelFetch() and textureSize()"
        if argument in self.samplers:
            message = (
                f"{lookup}() isn't supported on a material's textures; only {supported} "
                f"are. Kiln may store {argument} inside a larger image, and maps only "
                f"those to its pixels. Fold the offset or gradient into the uv instead: "
                f"texture({argument}, uv + vec2(dx, dy) / vec2(textureSize({argument}, 0)))."
            )
        elif lines[directive - 1].lstrip().startswith("#"):
            message = (
                f"{lookup} in a #define: Kiln rewrites each lookup on your sampler2D "
                f"uniforms to find its texture's pixels, which it can't do through a "
                f"macro. Write the call out in full, as texture(photo, uv)."
            )
        else:
            message = (
                f"{lookup}() has to name one of your sampler2D uniforms directly, as "
                f"texture(photo, uv): Kiln rewrites those to find each texture's pixels "
                f"({supported} are supported)."
            )
        raise self._refuse(line, message)

    def _unclosed_brace(self):
        """Returns the line of the first ``{`` that is never closed, or None."""
        opened = []
        for number, text in enumerate(_strip_comments(self.source).splitlines(), 1):
            for char in text:
                if char == "{":
                    opened.append(number)
                elif char == "}" and opened:
                    opened.pop()
        return opened[0] if opened else None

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
        unclosed = self._unclosed_brace()
        if unclosed is not None:
            # The driver reports the end of the file, often in Kiln's code: say what's wrong.
            lines.append(unclosed)
            report.append(f"  line {unclosed}: this '{{' is never closed; a '}}' is missing")
            report.append(f"    {unclosed:>4} | {self._lines[unclosed - 1].rstrip()}")
        reserved = None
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
                    if reserved is None:
                        reserved = set(_reserved_names())
                    for clash in re.findall(r"'(\w+)'", message):
                        if clash in reserved or clash.startswith("kiln_"):
                            report.append(f"    ({clash} is one of Kiln's names; rename yours)")
                            break
                    previous = self._previous_code_line(line)
                    if "syntax error" in message and previous is not None:
                        # Drivers flag the token after a missing ';', so show the line before.
                        number, text = previous
                        if not text.endswith((";", "{", "}", ",", "(")):
                            code = self._lines[number - 1].rstrip()
                            report.append(f"    {number:>4} | {code}   <- missing ';' here?")
                elif unclosed is None:
                    report.append(f"  in Kiln's own code: {message}")
                break
        if not report:
            report.append("  " + log.strip().replace("\n", "\n  "))
        where = "" if variant == MATERIAL_KINDS[SDF] else f" (when drawing {variant})"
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
            view = uniforms.get(f"kiln_premultiplied_{name}")
            if view is not None:  # an Fbo's texture: colour times alpha (material.glsl)
                view.cast("i")[0] = texture._premultiplied


class Shader:
    """Your own GLSL colour for whatever is drawn between begin and end. Equivalent to ofShader.

    Kiln shaders are *materials*: one GLSL function that receives each
    pixel's ``Material`` and returns its colour,

        struct Material {
            vec4 color;       // the shape's colour (images: texel times tint), 0-1
            vec2 uv;          // 0-1 across the shape's bounding box, or an image's pixels
            vec2 position;    // the pixel's position in window points, origin top-left
            float time;       // seconds since the app started, at this frame's start
            vec2 resolution;  // the window's size in points (an Fbo's, in its pixels)
            vec2 mouse;       // the mouse, in window points
        };
        vec4 shade(Material m);

    It applies to every shape, custom shape, text, image and mesh drawn
    between ``begin`` and ``end`` (or inside ``with shader:``), and Kiln
    applies their anti-aliased edges after it, so outlines stay smooth.
    Inside an Fbo, ``position`` and ``resolution`` are in the Fbo's pixels,
    like everything drawn there; a material may sample other Fbos (upright,
    in straight alpha, as ``Fbo.draw`` shows them) but not the one being
    drawn into, which raises ``ValueError``. Declare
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
                lines. The shader keeps the material it had, so a live-coding
                reload can fail without breaking the sketch.
            RuntimeError: The shader is active (between ``begin`` and ``end``).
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
                file and your lines. The shader keeps the material it had.
            RuntimeError: The shader is active.
            OSError: The file can't be read.
        """
        path = Path(path)
        self._load(_Program(path.read_text(), name=str(path)))

    def _load(self, program: _Program) -> None:
        r = self._renderer
        if r is not None and r is _state.renderer and r.current_shader is self:
            raise RuntimeError(
                "Shader.load_material(): the shader is active; call end() (or leave its "
                "with block) before loading another material"
            )
        # The new material compiles under a new key before it replaces the old
        # one, so a material that doesn't compile leaves the working one loaded.
        key = next_owner_key()
        state = ShaderState(key, program, {}, {})
        renderer = _state.renderer if _state.window is not None else None
        if renderer is not None:
            _compile_templates(renderer, state)
        self.release()
        self._key, self._program, self._state, self._units = key, program, state, {}
        self._renderer = renderer

    def _compile(self, renderer) -> None:
        """Compiles the loaded material in ``renderer`` (at ``begin``, in a new window).

        Raises:
            ShaderError: It doesn't compile; the shader is left unloaded.
        """
        try:
            _compile_templates(renderer, self._state)
        except ShaderError:
            self._renderer = None
            self._program = self._state = None
            raise
        self._renderer = renderer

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

    def _samples(self, slot) -> bool:
        """Returns whether a texture bound to the shader is stored in ``slot``."""
        state = self._state
        return state is not None and any(t._slot is slot for t in state.textures.values())

    def _segment_state(self, used: set):
        """Returns the state a new segment draws with (called by Renderer2D.open_segment).

        Bound textures join ``used``, so changing or releasing one flushes
        the draws that sample it first. A texture that moved to another
        image since the state was made gets a fresh state.
        """
        state = self._state
        if state.textures:
            for name, texture in state.textures.items():
                _check_window(texture, name)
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
            ValueError: The number of values doesn't fit the declared type, or
                an integer is out of its type's 32-bit range.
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
        Kiln stores around them; ``textureLod``, ``texelFetch`` (texel (0, 0)
        at the top-left, clamped) and ``textureSize`` see only its pixels too.
        Other lookups raise ShaderError at load. Accepts a Texture or anything with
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
            RuntimeError: ``texture`` belongs to a window that has closed (drawing
                with a texture bound before its window closed raises too).
            TypeError: ``name`` isn't a sampler2D, or ``texture`` isn't a texture.
            ValueError: ``unit`` is out of range or another sampler's, or
                ``texture`` is the Fbo being drawn into (a feedback loop; drawing
                into an Fbo with a shader that samples it raises too).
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
        _check_window(tex, name)
        r = _state.renderer
        target = None if r is _state.NOT_RUNNING else r.current_target
        if target is not None and tex._slot is not None and tex._slot is target._slot:
            raise ValueError(
                f"Shader.set_uniform_texture(): {name!r} would sample the Fbo being drawn "
                "into (a feedback loop); draw into a second Fbo and swap them each step "
                "(ping-pong)"
            )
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


def _compile_templates(renderer, state: ShaderState) -> None:
    """Compiles ``state``'s material for every kind in MATERIAL_KINDS (cached).

    Compiling every kind up front reports errors where the material is
    loaded, rather than at the first image drawn with it.

    Raises:
        ShaderError: It doesn't compile; nothing of it stays cached.
    """
    try:
        for kind in MATERIAL_KINDS:
            renderer.pipelines.template(kind, state)
    except ShaderError:
        renderer.pipelines.release_owner(state)
        raise


def _check_window(texture, name: str) -> None:
    """Raises if ``texture`` lives in a window that has closed, as Texture.draw does."""
    if texture._slot is not None and texture._renderer is not _state.renderer:
        raise RuntimeError(
            f"Shader: the texture bound to {name!r} belongs to a window that has closed; "
            "create textures in App.setup and bind them again"
        )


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
        low, high = (-(2**31), 2**31 - 1) if fmt == "i" else (0, 2**32 - 1)
        if np.any(flat < low) or np.any(flat > high):
            raise ValueError(
                f"Shader.set_uniform({name!r}): {name} is a {gltype}, {low} to {high}; "
                f"got {flat.tolist()}"
            )
        return flat.astype("<i4" if fmt == "i" else "<u4").tobytes()
    return flat.astype("<f4").tobytes()
