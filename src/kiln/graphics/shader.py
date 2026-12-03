# pyright: reportOptionalMemberAccess=false
# Typing debt: a Shader's compiled state is None until it is first used;
# the code reads them only once they are set.
"""Shader: your own GLSL colour for anything Kiln draws.

Kiln's shaders are **materials**: instead of a whole fragment shader, you
write one function,

    vec4 shade(Material m) { ... }

that turns a pixel's ``Material`` (its colour, uv, position, the time, the
window size and the mouse) into a colour. Kiln compiles it into its own
shaders for shapes, custom shapes, text and images (see "Materials" in
renderer.py), and applies the anti-aliased edge after it, so every shape
keeps its smooth outline under your material.

A Shader can instead hold a **raw program** (``Shader.load(vertex,
fragment)``): your whole vertex and fragment shader,
for drawing Vbos and Meshes. Kiln binds the Vbo's data to named attributes
and sets a few named uniforms (the tables are in the Shader docstring); see
"Raw programs" in renderer.py.
"""

import re
import struct
import warnings
from array import array
from collections.abc import Sequence
from functools import cached_property
from os import PathLike
from pathlib import Path

import numpy as np

from kiln import _state
from kiln.color import Color
from kiln.graphics.fbo import Fbo
from kiln.graphics.image import Image
from kiln.graphics.pipeline_cache import next_owner_key
from kiln.graphics.renderer import (
    _SHADER_DIR,
    MATERIAL_KINDS,
    MATERIAL_SAMPLER_BINDING,
    RAW,
    RAW_ATTRIBUTES,
    RAW_FIRST_NAMED_LOCATION,
    RAW_INPUT_TYPES,
    RAW_LOCATIONS,
    RAW_PRELUDE,
    RAW_UNIFORMS,
    RAW_USER_UNIFORMS,
    RAW_VERTEX_PRELUDE,
    SDF,
    SHADER_MACROS,
    VBO,
)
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
# What Shader.__setitem__ takes by the fast path, and the elements it trusts to struct.
_FAST_KINDS = (float, int, tuple, np.ndarray)
_NUMBERS = (float, int)
_F4 = np.dtype("<f4")

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_UNIFORM = re.compile(r"\buniform\s+(?:(?:lowp|mediump|highp)\s+)?(\w+)\s+([^;]+);")
# One name of a uniform declaration: `name` or `name[3]`; group 2 is the array length.
_DECLARATOR = re.compile(r"\s*(\w+)\s*(?:\[\s*(\d+)\s*\])?\s*")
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
# Kiln's macros are undefined before a material's code, so it may use their names.
_UNDEFINE = "".join(f"#undef {macro}\n" for macro in SHADER_MACROS)


class ShaderError(RuntimeError):
    """A shader that doesn't compile.

    The message lists each error with the line number in **your** material,
    or in the vertex or fragment shader of a raw program, which it names
    (counting the first line as 1), and that line's code, followed by the
    driver's own message.

    Attributes:
        lines: Your line numbers the driver reported, in order.
        log: The driver's raw error log, or "" when Kiln caught the problem.

    See also: ``Shader``, ``Shader.load_material``.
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
    (a program shares one set), and the uniforms of the other fragment shaders (the
    scene's, which never run a material). Kiln's macros are #undef'd for materials,
    so they are free. Names starting with ``kiln_`` are Kiln's too.
    """
    declared = re.compile(
        r"^(?:layout\s*\([^)]*\)\s*)?(?:flat\s+)?(?:uniform|in|out)\s+\w+\s+(\w+)", re.M
    )
    function = re.compile(r"^(?:struct\s+|\w+\s+)(\w+)\s*[({]", re.M)
    names = set()
    for path in sorted(_SHADER_DIR.iterdir()):
        code = _strip_comments(path.read_text())
        if path.suffix == ".glsl" or '#include "kiln_material"' in code:
            names.update(declared.findall(code))
            names.update(function.findall(code))
        else:
            names.update(re.findall(r"^uniform\s+\w+\s+(\w+)", code, re.M))
    names.discard("shade")  # the material's own
    return sorted(names, key=lambda n: (n.startswith("kiln_"), n.lower()))


class _Source:
    """One piece of a Shader's GLSL as the user wrote it: parsing and error reports.

    Shared by materials (``_Program``) and the two stages of a raw program
    (``_RawStage``).

    Attributes:
        source: The user's code, as given.
        name: Where the code came from, for messages.
        samplers: Its sampler2D uniforms, in order (set by the subclass).
    """

    def __init__(self, source: str, name: str, call: str) -> None:
        if not isinstance(source, str):
            raise TypeError(f"{call}() needs GLSL source as a str, got {type(source).__name__}")
        self.source = source
        self.name = name
        self.samplers = []
        self._lines = source.splitlines()

    def _parse_uniforms(self, bare: str, what: str):
        """Returns ``(uniforms, lines, samplers)`` declared in ``bare`` (comment-stripped).

        ``uniforms`` maps a non-sampler uniform's name to ``(type, array
        length)``, ``lines`` its name to the line it is declared on.

        Raises:
            ShaderError: A sampler array or a sampler of another type, or a
                sampler2D outside a uniform declaration, on the user's line.
        """
        uniforms, lines, samplers = {}, {}, []
        declarations = []  # (start, end) of each uniform declaration in bare
        for decl in _UNIFORM.finditer(bare):
            declarations.append(decl.span())
            gltype, names = decl.groups()
            for declared in names.split(","):
                m = _DECLARATOR.fullmatch(declared)
                if m is None:
                    continue
                uname, length = m.group(1), int(m.group(2) or 1)
                if what == "material" and uname.startswith(("kiln_", "gl_")):
                    # Kiln's own uniforms are kiln_ names: one of the user's would be
                    # shared with (or fail to link against) a stage's built-in one.
                    raise self._refuse(
                        _line_of(bare, decl.start()),
                        f"{uname}: uniform names starting kiln_ or gl_ are reserved; rename yours",
                    )
                if gltype == "sampler2D":
                    if m.group(2) is not None:
                        raise self._refuse(
                            _line_of(bare, decl.start()),
                            f"sampler arrays aren't supported; declare one sampler2D per "
                            f"texture ({uname}0, {uname}1, ...)",
                        )
                    samplers.append(uname)
                elif gltype.startswith(("sampler", "isampler", "usampler")):
                    raise ShaderError(
                        f"{self.name}: uniform {uname} is a {gltype}; {what}s take sampler2D "
                        "textures"
                    )
                elif gltype in _TYPES:
                    uniforms[uname] = (gltype, length)
                    lines[uname] = _line_of(bare, decl.start())
        for m in _SAMPLER2D.finditer(bare):
            if not any(a <= m.start() < b for a, b in declarations):
                raise self._refuse(
                    _line_of(bare, m.start()),
                    f"a sampler2D can only be a uniform in a {what}, not a function "
                    "parameter or a struct field: Kiln must see which texture each lookup "
                    "reads. Sample the uniform by name, as texture(photo, uv), and pass "
                    "the uv (or the colour) to your function instead.",
                )
        return uniforms, lines, samplers

    def _with_rects(self, code: str) -> str:
        """Declares ``kiln_rect_s`` and ``kiln_premultiplied_s`` for each sampler s.

        On the same line as the first sampler, so line numbers stay put.
        """
        if not self.samplers:
            return code
        rects = (
            "uniform vec4 "
            + ", ".join(f"kiln_rect_{s}" for s in self.samplers)
            + "; uniform int "
            + ", ".join(f"kiln_premultiplied_{s}" for s in self.samplers)
            + ";"
        )
        first = re.search(r"\buniform\s+(?:\w+\s+)?sampler2D\b[^;]*;", code)
        return code[: first.end()] + " " + rects + code[first.end() :]

    def _reserved(self) -> set:
        """Names of Kiln's that a compile error may be about (see ``_report``)."""
        return set()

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
                f"{lookup}() isn't supported on a shader's textures; only {supported} "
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

    def _report(self, log: str):
        """Returns ``(report lines, user line numbers)`` for a driver error ``log``."""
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
                        reserved = self._reserved()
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
        return report, lines


class _Program(_Source):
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
        raw: False: a material, not a raw program.
        kinds: The batch kinds it is compiled into when it loads (all but the
            Vbos, which compile at the first Vbo draw with the shader).
        builtins: The uniforms Kiln sets that the user may not (none for a material).
        time_name: The uniform ShaderState.apply writes the time into; mouse_name, the mouse.
        run_layout: How a run of states of this material is stored and read as one
            instanced draw (``RunLayout``), built on first use; None when the
            material can't be rewritten for it (it then draws as it always has).
            Assignable: a later failure to compile the run sets it to None.
    """

    raw = False
    # The Vbo variant is the costliest to build and the least often used: it
    # compiles at the first Vbo draw. It is vbo.vert with tmesh.frag, and the
    # textured-mesh variant, which compiles at load, is tmesh.frag too, with the
    # same vertex outputs; the vertex uniforms are kiln_ names, which a material
    # can't declare. So whatever breaks the Vbo variant breaks that one, at load.
    kinds = tuple(kind for kind in MATERIAL_KINDS if kind != VBO)
    builtins = frozenset()
    time_name = "kiln_time"
    mouse_name = "kiln_mouse"

    def __init__(self, source: str, name: str = "Your material") -> None:
        super().__init__(source, name, "load_material")
        self.active = {}
        bare = _strip_comments(source)
        if not _SHADE.search(bare):
            raise ShaderError(
                f"{name} defines no shade() function. A material is one GLSL function,\n"
                "    vec4 shade(Material m) { return m.color; }\n"
                "with any uniforms or helper functions it needs above it."
            )
        self.uniforms, _, self.samplers = self._parse_uniforms(bare, "material")
        if len(self.samplers) > _MAX_TEXTURES:
            raise ShaderError(
                f"{name} declares {len(self.samplers)} textures; at most {_MAX_TEXTURES}"
            )
        # The comment-stripped code is compiled: nothing in a comment can match below.
        code = _VERSION.sub("// (#version is set by Kiln)", bare)
        # shade(const in Material m) is valid GLSL, but must match the prelude's
        # declaration, shade(Material m): blank the qualifiers (no-ops for a copy).
        code = _SHADE.sub(lambda m: m[0].replace(m[1], " " * len(m[1])), code)
        self._sampled = self._rewrite_sampling(code)  # what RunLayout rewrites
        code = self._with_rects(self._sampled)
        # The "kiln_shade" include, at the end of each frag.
        self.include = f"\n{_UNDEFINE}#line 1 {_USER_SOURCE}\n{code}\n"
        self.uniform_names = (
            "kiln_time",
            "kiln_mouse",
            *self.uniforms,
            *(f"kiln_rect_{s}" for s in self.samplers),
            *(f"kiln_premultiplied_{s}" for s in self.samplers),
        )

    @cached_property
    def run_layout(self) -> "RunLayout | None":
        return RunLayout.of(self)

    def _reserved(self) -> set:
        return set(_reserved_names())

    def error(self, log: str, variant: str) -> ShaderError:
        """Turns a zengl compile or link error into a ShaderError on the user's lines.

        Args:
            log: zengl's error message (a heading, then the driver's log).
            variant: Which of Kiln's shaders the material was compiled into.
        """
        report, lines = self._report(log)
        where = "" if variant == MATERIAL_KINDS[SDF] else f" (when drawing {variant})"
        return ShaderError(
            f"{self.name} doesn't compile{where}:\n"
            + "\n".join(report)
            + f"\n\nDriver log:\n{log.strip()}",
            lines,
            log,
        )


# A run of states of one material drawn as one instanced call (see RunLayout): each
# state's uniform values sit in a block of texels, 4 float32 components each.
_MAX_RUN_TEXELS = 64
_DIRECTIVE = re.compile(r"^[ \t]*#(?:[^\n\\]|\\\n|\\.)*", re.M)
_DEFINE_HEAD = re.compile(r"[ \t]*#[ \t]*define[ \t]+\w+(?:\([^)\n]*\))?")
_TOKEN = re.compile(r"[A-Za-z_]\w*|\d[\w.]*|\S")
# What a file-scope initializer may name: no uniform, function or macro.
_LITERAL_WORD = re.compile(r"float|int|uint|bool|[biu]?vec[234]|mat[234](?:x[234])?|true|false")
_NOT_A_TYPE = frozenset(
    "return else do case default discard break continue if for while switch".split()
)


class _RefusedError(Exception):
    """A material the run rewrite doesn't recognise: it draws as it always has."""


def _blank(text: str) -> str:
    return re.sub(r"[^\n]", " ", text)


def _is_word(token: str) -> bool:
    return token[0].isalpha() or token[0] == "_"


def _run_width(gltype: str) -> int:
    """The components one value of ``gltype`` takes in a block.

    Floats and bools take one per component, ints and uints two (the halves), a
    matN four per column. Ints of 3 or 4 components and matrices take whole texels.
    """
    fmt, items = _TYPES[gltype]
    if gltype in _MATRIX_SIDE:
        return 4 * _MATRIX_SIDE[gltype]
    if fmt == "f" or gltype.startswith("b"):
        return items
    return 2 * items if items < 3 else 8


def _stream(gltype: str, data: bytes) -> np.ndarray:
    """``(elements, width)`` float32: the values packed in ``data`` as a block stores them."""
    fmt, items = _TYPES[gltype]
    width = _run_width(gltype)
    flat = np.frombuffer(data[: len(data) // 4 * 4], "<f4" if fmt == "f" else "<u4")
    count = flat.size // items
    flat = flat[: count * items]
    side = _MATRIX_SIDE.get(gltype)
    if side:  # one column a texel, from _pack's tight columns
        columns = np.zeros((count, side, 4), np.float32)
        columns[:, :, :side] = flat.reshape(count, side, side)
        return columns.reshape(count, width)
    if fmt == "f":
        values = flat.astype(np.float32)
    elif gltype.startswith("b"):
        values = (flat != 0).astype(np.float32)
    else:  # the 32 bits of an int or uint as two exact 16-bit halves
        values = np.stack([flat & 0xFFFF, flat >> 16], axis=-1).astype(np.float32)
    out = np.zeros((count, width), np.float32)
    values = values.reshape(count, -1)
    out[:, : values.shape[1]] = values
    return out


def _read(gltype: str, comp: int, texel) -> str:
    """GLSL reading one value of ``gltype`` from its texels; ``texel(k)`` names the k-th."""
    fmt, items = _TYPES[gltype]

    def part(k: int, first: int, count: int) -> str:
        return f"{texel(k)}.{'xyzw'[first : first + count]}"

    side = _MATRIX_SIDE.get(gltype)
    if side:
        return f"{gltype}({', '.join(part(k, 0, side) for k in range(side))})"
    if gltype.startswith("b"):
        if items == 1:
            return f"{part(0, comp, 1)} != 0.0"
        return f"notEqual({part(0, comp, items)}, vec{items}(0.0))"
    if fmt == "f":
        return part(0, comp, items)
    words = []
    for k in range(items):
        half = comp + 2 * k
        word = f"kiln_u32({part(half // 4, half % 4, 2)})"
        words.append(f"int({word})" if fmt == "i" else word)
    return words[0] if items == 1 else f"{gltype}({', '.join(words)})"


def _accessor(name: str, gltype: str, first: int, per: int) -> str:
    """GLSL for ``kiln_at_<name>(i)``: element i of a uniform array, from its block."""

    def one(k: int) -> str:  # an array element sits in a single texel
        return "t"

    if per == 4:
        body = "t[i % 4]" + (" != 0.0" if gltype == "bool" else "")
    elif per == 2:
        body = f"(i % 2 == 0) ? ({_read(gltype, 0, one)}) : ({_read(gltype, 2, one)})"
    else:
        body = _read(gltype, 0, one)
    fn = f"kiln_at_{name}"
    return (
        f"{gltype} {fn}(int i) {{ vec4 t = kiln_block({first} + i / {per}); return {body}; }}\n"
        f"{gltype} {fn}(uint i) {{ return {fn}(int(i)); }}\n"
    )


def _array_uses(text: str, uses: re.Pattern) -> str:
    """Rewrites each ``name[index]`` of ``text`` to ``kiln_at_name(index)``, nesting included."""
    out, pos = [], 0
    while (m := uses.search(text, pos)) is not None:
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += (text[i] == "[") - (text[i] == "]")
            i += 1
        if depth:
            raise _RefusedError
        inner = _array_uses(text[m.end() : i - 1], uses)
        out.append(f"{text[pos : m.start()]}kiln_at_{m[1]}{m[2]}({inner})")
        pos = i
    out.append(text[pos:])
    return "".join(out)


def _redeclares(tokens: list[str], names: frozenset) -> bool:
    """True if one of ``names`` is declared again: a local, a parameter, a field, a declarator."""
    for i, token in enumerate(tokens):
        if token not in names or i == 0:
            continue
        before = tokens[i - 1]
        if _is_word(before) and before not in _NOT_A_TYPE:  # `float fade`
            return True
        if before == ",":  # `float a, fade;` but not `f(a, fade)`
            depth, j = 0, i - 2
            while j >= 0:
                if tokens[j] in ")]":
                    depth += 1
                elif tokens[j] in "([":
                    if depth == 0:
                        break
                    depth -= 1
                elif depth == 0 and tokens[j] in ";{}":
                    break
                j -= 1
            statement, depth = tokens[j + 1 : i - 1], 0
            for a, b in zip(statement, statement[1:], strict=False):
                depth += (a in "([") - (a in ")]")
                if depth == 0 and _is_word(a) and a not in _NOT_A_TYPE and _is_word(b):
                    return True
    return False


def _reads_at_load(tokens: list[str]) -> bool:
    """True if a file-scope variable's initializer isn't a literal.

    The run's uniforms are globals, filled only when ``kiln_shade`` runs, so an
    initializer that reads one (or calls a function or a macro that might) would
    run too early. A ``const`` is left to the compiler.
    """
    depth, statement = 0, []
    for token in tokens:
        if token == "{":
            depth += 1
        elif token == "}":
            depth = max(depth - 1, 0)
            if depth == 0:
                statement = []  # a function or struct body ends
        elif depth == 0 and token != ";":
            statement.append(token)
        elif depth == 0:
            if "const" not in statement:
                pieces, level = [[]], 0
                for t in statement:
                    level += (t in "([") - (t in ")]")
                    if t == "," and level == 0:
                        pieces.append([])
                    else:
                        pieces[-1].append(t)
                for piece in pieces:
                    if "=" in piece and any(
                        _is_word(t) and not _LITERAL_WORD.fullmatch(t)
                        for t in piece[piece.index("=") + 1 :]
                    ):
                        return True
            statement = []
    return False


class RunLayout:
    """How the states of one material share a block of texels, and the GLSL that reads them.

    A run of states of a material draws as one instanced call: each state's
    uniform values are packed into a *block* of ``texels`` texels (4 float32
    components each), which the run's fragment shader reads in place of the
    uniforms. ``Layout`` below is in components, in declaration order of
    ``_Program.uniforms``: the non-array uniforms first, then the arrays.

    - float 1; vec2/3/4 2/3/4; bool, bvec2/3/4 1/2/3/4 (0.0 or 1.0).
    - int, uint 2 (the 32 bits as two exact halves, ``bits & 0xFFFF`` then
      ``bits >> 16``); ivec2, uvec2 4 (x's halves, then y's).
    - An item of up to 4 components goes at the cursor if it fits in the
      current texel, else starts the next; it never crosses a texel.
    - ivec3, uvec3, ivec4, uvec4 take 2 whole texels (x, y halves, then z, w
      halves) and matN N (one column each), starting on a fresh texel; the
      cursor goes on after them.
    - An array starts on a fresh texel: 4 floats or bools a texel, 2 of vec2,
      bvec2, int or uint, 1 of the rest it can hold (vec3, vec4, bvec3, bvec4,
      ivec2, uvec2). Arrays of ivec3, ivec4, uvec3, uvec4 and matrices are refused.

    Attributes:
        texels: P, the texels of a block (0 for a material with nothing to store).
        scalars: One ``(name, gltype, texel, component)`` per non-array uniform,
            where the value starts; a multi-texel item takes the texels after.
        arrays: One ``(name, gltype, length, first_texel, per_texel)`` per array.
        include: The run's ``"kiln_shade"`` include. The user's code keeps its
            line numbers, but each non-array uniform is a global that
            ``kiln_load_uniforms()`` (after the code) fills from the block, and
            each array use ``px[i]`` calls ``kiln_at_px(i)`` (before the code),
            which reads the block with ``kiln_block(j)`` and ``kiln_u32(h)``, two
            functions the shader that includes it defines.
    """

    __slots__ = ("texels", "scalars", "arrays", "include")

    def __init__(self, texels: int, scalars: tuple, arrays: tuple, include: str) -> None:
        self.texels = texels
        self.scalars = scalars
        self.arrays = arrays
        self.include = include

    @classmethod
    def of(cls, program: "_Program") -> "RunLayout | None":
        """The layout of ``program``, or None if a rule refuses it (never raises)."""
        try:
            return cls._build(program)
        except _RefusedError:
            return None

    @classmethod
    def _build(cls, program: "_Program") -> "RunLayout":
        code = program._sampled
        # The uniform declarations: split into plain globals, arrays dropped.
        declared, spans = {}, []  # name -> (type, length, is array); (start, end, new text)
        for m in _UNIFORM.finditer(code):
            gltype = m[1]
            matches = [_DECLARATOR.fullmatch(part) for part in m[2].split(",")]
            parts = [d for d in matches if d]
            if gltype not in _TYPES or not parts:
                continue  # a sampler, or something Kiln leaves to the driver
            if len(parts) != len(matches):
                raise _RefusedError  # `uniform float a, k = 2.0;`
            for d in parts:
                if d[1] in declared or d[1] not in program.uniforms:
                    raise _RefusedError
                declared[d[1]] = (gltype, int(d[2] or 1), d[2] is not None)
            text = " ".join(f"{gltype} {d[1]};" for d in parts if d[2] is None)
            spans.append((m.start(), m.end(), text + "\n" * m[0].count("\n")))
        if declared.keys() != program.uniforms.keys():
            raise _RefusedError
        arrays = {name for name, (_, _, is_array) in declared.items() if is_array}

        # The layout.
        cursor, scalars = 0, []
        for name, (gltype, _, is_array) in declared.items():
            if not is_array:
                width = _run_width(gltype)
                if width > 4 or cursor % 4 + width > 4:
                    cursor = (cursor + 3) // 4 * 4
                scalars.append((name, gltype, cursor // 4, cursor % 4))
                cursor += width
        texels, array_layout = (cursor + 3) // 4, []
        for name, (gltype, length, is_array) in declared.items():
            if is_array:
                width = _run_width(gltype)
                if width > 4 or length < 1:
                    raise _RefusedError
                per = 4 // width
                array_layout.append((name, gltype, length, texels, per))
                texels += -(-length // per)
        if texels > _MAX_RUN_TEXELS:
            raise _RefusedError

        # The user's code with the declarations gone, and the same with them blanked.
        rewrite = lambda text: text  # noqa: E731
        if arrays:
            alternatives = "|".join(sorted(map(re.escape, arrays), key=len, reverse=True))
            word = rf"(?<![.\w])(?:{alternatives})(?!\w)"
            uses = re.compile(rf"(?<![.\w])({alternatives})(\s*)\[")
            rewrite = lambda text: _array_uses(text, uses)  # noqa: E731
        user, blanked, pos = [], [], 0
        for start, end, text in [*spans, (len(code), len(code), "")]:
            user.append(rewrite(code[pos:start]) + text)
            blanked.append(code[pos:start] + _blank(code[start:end]))
            pos = end
        user, blanked = "".join(user), "".join(blanked)
        if arrays:
            if re.search(rf"{word}(?!\s*\[)", blanked):
                raise _RefusedError  # passed whole, `.length()`
            for d in _DIRECTIVE.finditer(blanked):
                if _DEFINE_HEAD.match(d[0]) and re.search(word, d[0]):
                    raise _RefusedError

        # Names redeclared, and file-scope initializers, on the code without directives.
        def directive(d):
            head = _DEFINE_HEAD.match(d[0])
            return _blank(head[0]) + d[0][head.end() :] if head else _blank(d[0])

        # An array's name declared again would have its uses rewritten too. A local or a
        # parameter named as a scalar uniform hides the global exactly as it hid the uniform.
        tokens = _TOKEN.findall(_strip_comments(_DIRECTIVE.sub(directive, blanked)))
        if _redeclares(tokens, frozenset(arrays)) or _reads_at_load(tokens):
            raise _RefusedError

        # The loader of the non-array uniforms, and the accessors of the arrays.
        fetched = set()

        def texel(j: int) -> str:
            fetched.add(j)
            return f"kiln_t{j}"

        assigns = [
            f"    {name} = {_read(gltype, comp, lambda k, t=t: texel(t + k))};\n"
            for name, gltype, t, comp in scalars
        ]
        fetches = [f"    vec4 kiln_t{j} = kiln_block({j});\n" for j in sorted(fetched)]
        loader = "void kiln_load_uniforms() {\n" + "".join(fetches + assigns) + "}\n"
        accessors = "".join(
            _accessor(name, gltype, first, per) for name, gltype, _, first, per in array_layout
        )
        include = (
            f"\n{_UNDEFINE}{accessors}#line 1 {_USER_SOURCE}\n{program._with_rects(user)}\n"
            f"#line 1 0\n{loader}"
        )
        return cls(texels, tuple(scalars), tuple(array_layout), include)

    def pack(self, state: "ShaderState") -> np.ndarray:
        """The block of ``state``'s values: ``texels * 4`` float32, zeros where unset."""
        block = np.zeros(self.texels * 4, np.float32)
        values = state.values
        for name, gltype, texel, comp in self.scalars:
            data = values.get(name)
            if data and len(rows := _stream(gltype, data)):
                start = texel * 4 + comp
                block[start : start + rows.shape[1]] = rows[0]
        for name, gltype, length, first, per in self.arrays:
            data = values.get(name)
            if data and len(rows := _stream(gltype, data)[:length]):
                # element e at row e, `4 // per` components apart
                grid = block[first * 4 :].reshape(-1, 4 // per)
                grid[: len(rows), : rows.shape[1]] = rows
        return block


# Raw programs: a vertex input, a fragment output, the #version line, main().
_IN = re.compile(
    r"(?:^|(?<=[;{}]))[ \t]*(layout\s*\(([^)]*)\)\s*)?in\s+(?:(?:lowp|mediump|highp)\s+)?(\w+)\s+"
    r"(\w+(?:\s*,\s*\w+)*)\s*;",
    re.M,
)
# An array vertex input, ``in float w[2];`` or ``in float[2] w;`` (which _IN doesn't match).
_IN_ARRAY = re.compile(
    r"(?:^|(?<=[;{}]))[ \t]*(?:layout\s*\([^)]*\)\s*)?in\s+(?:(?:lowp|mediump|highp)\s+)?"
    r"\w+\s*(?:\[[^\]]*\]\s*\w+|\s\w+\s*\[)[^;]*;",
    re.M,
)
_OUT = re.compile(
    r"(?:^|(?<=[;{}]))[ \t]*(?:layout\s*\([^)]*\)\s*)?out\s+(?:(?:lowp|mediump|highp)\s+)?"
    r"(\w+)\s+(\w+)\s*;",
    re.M,
)
_VERSION_NUMBER = re.compile(r"^[ \t]*#[ \t]*version[ \t]+(\d+)", re.M)
_MAIN = re.compile(r"\bvoid(\s+)main(\s*\(\s*(?:void\s*)?\))")
# The #versions a raw program may ask for (macOS: GL 4.1 core); others compile as 330.
_VERSIONS = ("330", "400", "410")


class _RawStage(_Source):
    """The vertex or fragment shader of a raw program, as Kiln compiles it.

    Attributes:
        stage: ``"vertex"`` or ``"fragment"``.
        label: How messages name it: the file, or "Your shader's vertex shader".
        uniforms: Declared non-sampler uniforms, name -> (type, array length).
        uniform_lines: Declared uniform -> its line.
        samplers: Declared sampler2D uniforms, in order.
        attributes: The vertex shader's inputs, name -> location (empty for a fragment shader).
        attribute_types: The inputs' GLSL types, by name.
        code: The user's code as compiled (comments blanked, lookups rewritten,
            attribute locations filled in), before Kiln's header.
        version: The ``#version`` number to compile with.
        old_version: The user's ``#version`` was below 330 (so Kiln replaced it).
    """

    def __init__(self, source: str, label: str, stage: str) -> None:
        super().__init__(source, label, "Shader.load")
        self.stage = stage
        self.label = label
        bare = _strip_comments(source)
        if not _MAIN.search(bare):
            raise ShaderError(
                f"{label} has no main() function: a raw program is a whole vertex and "
                "fragment shader, each with its own void main()"
            )
        self.uniforms, self.uniform_lines, self.samplers = self._parse_uniforms(bare, "shader")
        version = _VERSION_NUMBER.search(bare)
        self.version = version[1] if version and version[1] in _VERSIONS else "330"
        self.old_version = bool(version) and int(version[1]) < 330
        code = _VERSION.sub("// (#version is set by Kiln)", bare)
        self.attribute_types = {}
        self.attributes = self._attributes(bare) if stage == "vertex" else {}
        if self.attributes:
            code = _IN.sub(self._locate, code)
        self.output = self._output(bare) if stage == "fragment" else None
        self.code = self._with_rects(self._rewrite_sampling(code))

    def _attributes(self, bare: str) -> dict:
        """Returns the vertex inputs as name -> location, and fills ``attribute_types``.

        The RAW_ATTRIBUTES are at their own locations. Any other input is a
        named attribute: at its ``layout`` location (4 or above) if it gives
        one, else at the next free location from 4, in declaration order.

        Raises:
            ShaderError: A built-in input of the wrong type or location, a
                named one of a type or location Kiln can't bind, too many
                of them, an array input, or several declared on one line.
        """
        found, named = {}, []
        array = _IN_ARRAY.search(bare)
        if array:
            raise self._refuse(
                _line_of(bare, array.start()),
                f"`{array[0].strip()}`: a vertex input can't be an array in Kiln (it would take "
                "several locations); declare one input per element, or pack values into vec4s",
            )
        for m in _IN.finditer(bare):
            line = _line_of(bare, m.start())
            layout, gltype, declared = m.group(2), m.group(3), m.group(4)
            if "," in declared:
                raise self._refuse(line, "declare one vertex attribute per line")
            given = re.search(r"\blocation\s*=\s*(\d+)", layout or "")
            self.attribute_types[declared] = gltype
            if declared not in RAW_ATTRIBUTES:
                named.append((line, gltype, declared, given))
                continue
            location, types = RAW_ATTRIBUTES[declared][:2]
            if gltype not in types:
                kinds = ", ".join(types[:-1]) + " or " + types[-1] if len(types) > 1 else types[0]
                raise self._refuse(line, f"{declared} is a {kinds} in Kiln, not a {gltype}")
            if layout is not None and (given is None or int(given[1]) != location):
                raise self._refuse(
                    line,
                    f"{declared} is at location {location} in Kiln; leave the layout out "
                    "(Kiln fills it in) or make it that location",
                )
            found[declared] = location
        taken = {}
        for line, gltype, declared, given in named:
            if gltype not in RAW_INPUT_TYPES:
                raise self._refuse(
                    line,
                    f"in {gltype} {declared}: a named attribute is a float, vec2, vec3, vec4, "
                    f"int, ivec2-4, uint or uvec2-4 (one location each); split a {gltype} "
                    "into vec4s",
                )
            if declared.startswith(("gl_", "kiln_")):
                raise self._refuse(line, f"{declared}: names starting gl_ or kiln_ are reserved")
            if given is not None:
                location = int(given[1])
                if not RAW_FIRST_NAMED_LOCATION <= location < RAW_LOCATIONS:
                    raise self._refuse(
                        line,
                        f"{declared} is a named attribute: give it location "
                        f"{RAW_FIRST_NAMED_LOCATION} or above (up to {RAW_LOCATIONS - 1}), or "
                        "leave the layout out",
                    )
                if location in taken:
                    raise self._refuse(line, f"location {location} is taken by {taken[location]}")
                taken[location] = declared
                found[declared] = location
        free = (n for n in range(RAW_FIRST_NAMED_LOCATION, RAW_LOCATIONS) if n not in taken)
        for line, _, declared, given in named:
            if given is None:
                location = next(free, None)
                if location is None:
                    raise self._refuse(
                        line,
                        f"at most {RAW_LOCATIONS - RAW_FIRST_NAMED_LOCATION} named attributes "
                        f"(locations {RAW_FIRST_NAMED_LOCATION} to {RAW_LOCATIONS - 1}); pack "
                        "values into vec4s",
                    )
                found[declared] = location
        return found

    def _locate(self, m) -> str:
        """``in vec4 position;`` -> ``layout(location = 0) in vec4 position;``, on its line."""
        if m.group(1) is not None:
            return m.group(0)
        text = m.group(0)
        indent = len(text) - len(text.lstrip())
        location = self.attributes[m.group(4)]
        return f"{text[:indent]}layout(location = {location}) {text[indent:]}"

    def _output(self, bare: str) -> str:
        """Returns the fragment shader's one ``out vec4``'s name.

        Raises:
            ShaderError: None, more than one, or not a vec4.
        """
        outputs = list(_OUT.finditer(bare))
        if not outputs:
            raise ShaderError(
                f"{self.label} has no output: declare the colour it writes, as\n"
                "    out vec4 fragColor;"
            )
        if len(outputs) > 1:
            raise self._refuse(
                _line_of(bare, outputs[1].start()),
                "a raw program draws into one image: declare one output",
            )
        gltype, name = outputs[0].groups()
        if gltype != "vec4":
            raise self._refuse(
                _line_of(bare, outputs[0].start()),
                f"the output is a vec4, the colour (straight alpha, 0-1), not a {gltype}",
            )
        return name

    def compiled(self) -> str:
        """The stage's whole GLSL: Kiln's header, then the user's code under ``#line 1 1``.

        A fragment shader's ``main`` is renamed ``kiln_main`` and called from
        Kiln's own ``main``, which premultiplies the output by its alpha unless
        blending is disabled (see "Raw programs" in renderer.py).
        """
        header = f"#version {self.version} core\n"
        if self.samplers:
            header += RAW_VERTEX_PRELUDE if self.stage == "vertex" else RAW_PRELUDE
        code = self.code
        tail = ""
        if self.stage == "fragment":
            code = _MAIN.sub(r"void\1kiln_main\2", code, count=1)
            out = self.output
            tail = (
                "\n#line 1 0\n"
                "uniform int kiln_blend_disabled;\n"
                "void main() {\n"
                "    kiln_main();\n"
                "    if (kiln_blend_disabled == 0) {\n"
                f"        {out} = vec4({out}.rgb * {out}.a, {out}.a);\n"
                "    }\n"
                "}\n"
            )
        return f"{header}\n#line 1 {_USER_SOURCE}\n{code}\n{tail}"


class _RawProgram:
    """A loaded raw program (``Shader.load``): a whole vertex and fragment shader.

    Built once per ``load`` and shared by the Shader's states. It has the
    attributes ShaderState, the renderer and Shader read from a material's
    ``_Program``.

    Attributes:
        vertex: The vertex _RawStage.
        fragment: The fragment _RawStage.
        name: How messages name the program.
        uniforms: The user's non-sampler uniforms (both stages), name -> (type, length).
        builtins: The standard uniforms (RAW_UNIFORMS) it declares, which Kiln sets and the
            user may not.
        filled: The RAW_UNIFORMS it declares as Kiln's types, which Kiln sets: builtins, plus
            the Kiln-only ones (RAW_USER_UNIFORMS) until the user sets them; those
            declared with another type are the user's, in ``uniforms``.
        samplers: Its sampler2D uniforms (both stages), in order.
        attributes: The vertex inputs, name -> location.
        attribute_types: Their GLSL types, by name.
        attribute_formats: The zengl format each one is bound with, by name
            (a named attribute's from its type; the Vbo's must match).
        active_attributes: Those the compiled program uses (set when compiled).
        vertex_source: The vertex shader as compiled; fragment_source, the fragment one.
        uniform_names: Every uniform the pipelines may set.
        active: Per kind (RAW), the (uniforms, sampler2Ds) the compiled program uses.
        run_layout: None: a raw program is never part of a material run.
        raw: True.
        kinds: The batch kinds it compiles for: RAW.
    """

    raw = True
    kinds = (RAW,)
    run_layout = None
    time_name = "time"
    mouse_name = "mouse"

    def __init__(
        self, vertex: str, fragment: str, labels: tuple = (None, None), name: str = "Your shader"
    ) -> None:
        self.name = name
        self.active = {}
        self.vertex = _RawStage(vertex, labels[0] or f"{name}'s vertex shader", "vertex")
        self.fragment = _RawStage(fragment, labels[1] or f"{name}'s fragment shader", "fragment")
        self.uniforms, self.samplers, builtins, filled = {}, [], set(), set()
        for stage in (self.vertex, self.fragment):
            for uname, declared in stage.uniforms.items():
                line = stage.uniform_lines[uname]
                if uname in RAW_UNIFORMS:
                    want = RAW_UNIFORMS[uname]
                    mine = uname in RAW_USER_UNIFORMS
                    if declared != (want, 1):
                        if not mine:
                            raise stage._refuse(
                                line,
                                f"{uname} is one of Kiln's built-in uniforms, a {want}; declare "
                                f"it uniform {want} {uname}; or give yours another name",
                            )
                        # Another type (Shadertoy's vec3 resolution): the user's own uniform.
                    else:
                        filled.add(uname)
                        if not mine:
                            builtins.add(uname)
                            continue
                if self.uniforms.setdefault(uname, declared) != declared:
                    raise stage._refuse(
                        line, f"uniform {uname} is declared with another type in the vertex shader"
                    )
            self.samplers += [s for s in stage.samplers if s not in self.samplers]
        if len(self.samplers) > _MAX_TEXTURES:
            raise ShaderError(
                f"{name} declares {len(self.samplers)} textures; at most {_MAX_TEXTURES}"
            )
        self.builtins = frozenset(builtins)
        self.filled = frozenset(filled)
        if "time" not in filled:
            self.time_name = None
        if "mouse" not in filled:
            self.mouse_name = None
        self.attributes = self.vertex.attributes
        self.attribute_types = self.vertex.attribute_types
        self.attribute_formats = {
            name: RAW_ATTRIBUTES[name][3]
            if name in RAW_ATTRIBUTES
            else "{1}{0}".format(*RAW_INPUT_TYPES[self.attribute_types[name]])
            for name in self.attributes
        }
        self.active_attributes = dict(self.attributes)
        self.vertex_source = self.vertex.compiled()
        self.fragment_source = self.fragment.compiled()
        self.uniform_names = (
            "kiln_blend_disabled",
            *sorted(self.builtins),
            *self.uniforms,
            *(f"kiln_rect_{s}" for s in self.samplers),
            *(f"kiln_premultiplied_{s}" for s in self.samplers),
        )

    def error(self, log: str, variant: str = "") -> ShaderError:
        """Turns a zengl compile or link error into a ShaderError on the user's lines.

        Args:
            log: zengl's error message: a heading naming the stage, then the driver's log.
            variant: Unused (a material's batch kind).
        """
        heading = log.lstrip().split("\n", 1)[0]
        stage = {"Vertex": self.vertex, "Fragment": self.fragment}.get(heading.split(" ")[0])
        old = self.vertex.old_version or self.fragment.old_version
        hint = (
            "\n\nKiln compiles as #version 330 core, whatever #version you wrote: "
            "use `in`/`out` instead of `attribute`/`varying`, and declare your own fragment output."
            if old
            else ""
        )
        if stage is None:  # a link error: no lines to point at
            body = log.strip().split("\n", 1)[-1].strip()
            return ShaderError(
                f"{self.name} doesn't link (its vertex and fragment shaders don't fit "
                f"together):\n  {body.replace(chr(10), chr(10) + '  ')}" + hint,
                [],
                log,
            )
        report, lines = stage._report(log)
        return ShaderError(
            f"{stage.label} doesn't compile:\n"
            + "\n".join(report)
            + f"\n\nDriver log:\n{log.strip()}"
            + hint,
            lines,
            log,
        )


class ShaderState:
    """One snapshot of a Shader's uniform values and textures.

    Segments keep the state current when they were opened, so each draw
    renders with the values set before it.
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

    def __init__(
        self, shader_key: int, program: "_Program | _RawProgram", values: dict, textures: dict
    ) -> None:
        self.program = program
        self.values = values
        self.textures = textures
        self.slots = tuple(getattr(textures.get(name), "_slot", None) for name in program.samplers)
        # The pipeline-cache key: the shader's, plus the images its samplers bind.
        if any(self.slots):
            self._key = (shader_key, *(s._key if s else 0 for s in self.slots))
        else:
            self._key = shader_key

    def joins(self, other: "ShaderState") -> bool:
        """Returns whether ``other`` can follow this state in one material run.

        The same material (a layout a run can use), the same Shader, and the same
        Texture object on every sampler: only the uniform values may differ.
        """
        program = self.program
        return (
            other.program is program
            and program.run_layout is not None
            and other._key == self._key
            and all(
                self.textures.get(name) is other.textures.get(name) for name in program.samplers
            )
        )

    def apply(self, pipeline) -> None:
        """Writes the state's uniforms, the time and the mouse into ``pipeline``."""
        uniforms = pipeline.uniforms
        for name, data in self.values.items():
            view = uniforms.get(name)
            if view is not None:
                size, n = len(view), len(data)
                if n < size:  # a shorter array: the elements it leaves out are zero
                    view[:n] = data
                    view[n:] = bytes(size - n)
                else:
                    view[:] = data[:size]
        program = self.program
        view = None if program.time_name in self.values else uniforms.get(program.time_name)
        if view is not None:
            view.cast("f")[0] = _state.frame_start - _state.start_time
        view = None if program.mouse_name in self.values else uniforms.get(program.mouse_name)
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
                slot = texture._slot  # the flag the built-in shaders read too
                view.cast("i")[0] = slot is not None and slot.premultiplied


class Shader:
    """Your own GLSL colour for whatever is drawn inside ``with shader:``.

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

    It applies to every shape, custom shape, text, image and mesh drawn inside
    ``with shader:``, and Kiln applies their anti-aliased edges after it. Inside an
    Fbo, ``position`` and ``resolution`` are in the Fbo's pixels; a material may sample
    other Fbos (upright, in straight alpha) but not the one being drawn into
    (``ValueError``). Declare your own uniforms and helper functions above ``shade``
    and set them with ``shader["name"] = value``: a thousand shapes drawn with one
    shader are still one draw call, and a uniform changed between draws is per draw.

    **Samplers.** A ``uniform sampler2D`` takes an ``Image``, ``Texture`` or ``Fbo``
    and reads it over the texture's own pixels, uv (0, 0) at its top-left, through
    ``texture``, ``textureLod``, ``texelFetch`` (outside the image reads its edge) and
    ``textureSize``, which Kiln rewrites; any other lookup, a sampler passed to a
    function of your own, or a lookup hidden in a ``#define`` raises ``ShaderError`` on
    that line. A sampler with no texture reads transparent black.

    **Reserved names.** The material is compiled after Kiln's code, so its ``#define``s
    only touch its own lines. It can't declare a uniform starting with ``kiln_`` or
    ``gl_``, or redefine a function, input, output or uniform of the shaders it joins
    (``ShaderError`` names the one taken); the same name with other parameters is fine.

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
                    kiln.circle(200, 150, 80)

    **Raw programs.** ``Shader(vertex=..., fragment=...)`` (or ``load``) is the other
    mode: a whole vertex and fragment shader, each with its own ``main()``, for drawing
    ``Vbo``s and ``Mesh``es your own way. A Shader is one or the other; shapes, text and
    images drawn under a raw program raise ``RuntimeError``. Kiln compiles the code at
    ``#version 330 core`` (or the 400 or 410 you ask for), binds the Vbo's vertices,
    colours, normals and texture coordinates to ``in vec4 position``, ``in vec4 color``,
    ``in vec3 normal`` and ``in vec2 texcoord`` by name, and fills the uniforms
    ``modelViewProjectionMatrix``, ``modelViewMatrix``, ``projectionMatrix``,
    ``textureMatrix``, ``globalColor``, ``resolution``, ``pixelRatio``, ``time`` and
    ``mouse`` when a stage declares them: the first five always Kiln's (setting one
    raises), the last four yours once you set one or declare it with another type.

    Any other input is a *named attribute*: ``in float age;`` reads the Vbo's
    ``upload_attribute("age", ...)`` (or a Mesh's ``attributes["age"]``), a float, int or
    uint of 1 to 4 components matching the data, at the locations from 4 up (or the
    ``layout`` location 4-15 you write). A Vbo that lacks one, or has it in another
    shape, raises ``ValueError``; one the shader doesn't read warns once. Per-instance
    attributes are read once per instance of ``vbo.draw(instances=n)``, numbered by
    ``gl_InstanceID``, and built-in inputs the Vbo lacks read their constants in every
    instance; a ``Mesh`` is refilled into a ``Vbo`` at each draw.

    The fragment shader writes one ``out vec4``, a straight-alpha colour that Kiln
    premultiplies after your ``main()``, except under ``Blend.REPLACE`` (written
    unchanged). Textures bound with ``shader["name"] = texture`` read *as stored* (an
    Fbo's texels premultiplied, float data exact); ``kiln_unpremultiply(vec4)`` in both
    stages gives straight alpha back. ``gl_VertexID`` numbers a Vbo's vertices.

        render = kiln.Shader(vertex=VERTEX, fragment=FRAGMENT)
        with render:
            points.draw()

    Args:
        material: A material's GLSL source to load right away, like
            ``load_material(material)``.
        vertex: A raw program's vertex shader (source or file), with ``fragment``;
            loads it like ``load(vertex, fragment)``.
        fragment: Its fragment shader.

    Raises:
        TypeError: Both a material and a raw program, or only half of one.

    See also: ``Fbo``, ``Texture``, ``Vbo``.
    See the Raw shaders tutorial, and the Shaders tutorial for materials.
    """

    def __init__(
        self,
        material: str | None = None,
        *,
        vertex: "str | PathLike | None" = None,
        fragment: "str | PathLike | None" = None,
    ) -> None:
        self._key = next_owner_key()
        self._program = None
        self._state = None
        # A raw program (Shader.load) is loaded, not a material.
        self._raw = False
        # The renderer whose pipeline cache holds this shader's programs, if any.
        self._renderer = None
        self._warned = set()
        # name -> what a repeat set of that uniform reuses (see __setitem__).
        self._fast = {}
        raw = vertex is not None or fragment is not None
        if material is not None and raw:
            raise TypeError(
                "Shader(): a Shader is either a material or a raw program: give a material, "
                "or vertex= and fragment=, not both"
            )
        if material is not None:
            self.load_material(material)
        elif raw:
            if vertex is None or fragment is None:
                raise TypeError(
                    "Shader(): a raw program needs both a vertex and a fragment shader: "
                    "Shader(vertex=..., fragment=...)"
                )
            self.load(vertex, fragment)

    # --- Loading ---------------------------------------------------------------

    def load_material(self, material: "str | PathLike") -> None:
        """Loads a material: GLSL code defining ``vec4 shade(Material m)``.

        A material is one function, which Kiln compiles into its own
        shaders so every kind of drawing keeps its anti-aliasing. Uniforms
        (``uniform float speed;``, ``uniform sampler2D photo;``) and helper
        functions go above ``shade``. Loading again replaces the material,
        and resets its uniforms. With a sketch running it compiles right away;
        otherwise at the first ``with shader:``.

        The material is GLSL source or a file, by ``load``'s rule: a ``Path``,
        or a one-line ``str`` without ``{``, ``;`` or a newline, is a file.

        Args:
            material: The material's GLSL, without ``#version``, or its file.

        Raises:
            ShaderError: The code doesn't compile. The message names your
                lines. The shader keeps the material it had, so a live-coding
                reload can fail without breaking the sketch.
            RuntimeError: The shader is active (inside ``with shader:``).
            OSError: The file can't be read.
            TypeError: ``material`` is neither a str nor a path.
        """
        one_line = isinstance(material, str) and not any(c in material for c in "{;\n")
        if isinstance(material, PathLike) or (one_line and material.strip()):
            path = Path(material)
            self._load(_Program(path.read_text(), name=str(path)))
            return
        self._load(_Program(material))

    def load(self, vertex: "str | PathLike", fragment: "str | PathLike") -> None:
        """Loads a raw program: a whole vertex and fragment shader.

        The Raw shaders tutorial lists the vertex inputs and uniforms Kiln
        provides; the class docstring has the rules for named attributes.
        Each argument is GLSL source, or a file: a ``Path``, or a one-line
        ``str`` without ``{``, ``;`` or a newline
        (``load("shader.vert", "shader.frag")``).
        It replaces whatever the shader had loaded, material or program, and
        resets its uniforms. With a sketch running it compiles right away;
        otherwise at the first ``with shader:``.

        Args:
            vertex: The vertex shader.
            fragment: The fragment shader.

        Raises:
            ShaderError: The code doesn't compile, or uses an attribute or a
                built-in uniform Kiln doesn't provide; the message names the
                stage and your line. The shader keeps what it had loaded.
            ValueError: A source is empty.
            RuntimeError: The shader is active (inside ``with shader:``).
            OSError: A file can't be read (``FileNotFoundError`` for a ``str``
                that is neither GLSL with a ``main()`` nor an existing file).
            TypeError: An argument is neither a str nor a path.
        """
        sources, labels = [], []
        for given in (vertex, fragment):
            if isinstance(given, str) and not given.strip():
                raise ValueError(
                    "Shader.load(): empty shader; pass GLSL source with a main(), "
                    "or a file (a Path, or its name)"
                )
            if isinstance(given, PathLike) or (
                isinstance(given, str) and not any(c in given for c in "{;\n")
            ):
                path = Path(given)
                try:
                    sources.append(path.read_text())
                except FileNotFoundError as e:
                    if isinstance(given, PathLike):
                        raise
                    raise FileNotFoundError(
                        f"{e}. Shader.load() read {given!r} as a file name; if this is GLSL, "
                        "it needs a main(); if it's a file, pass Path(...)"
                    ) from None
                labels.append(str(path))
            else:
                sources.append(given)
                labels.append(None)
        self._load(_RawProgram(*sources, labels=tuple(labels)))

    def _load(self, program) -> None:
        r = self._renderer
        if r is not None and r is _state.renderer and r.current_shader is self:
            call = "load" if program.raw else "load_material"
            raise RuntimeError(
                f"Shader.{call}(): the shader is active; leave its `with shader:` block "
                "before loading another program"
            )
        # The new material compiles under a new key before it replaces the old
        # one, so a material that doesn't compile leaves the working one loaded.
        key = next_owner_key()
        state = ShaderState(key, program, {}, {})
        renderer = _state.renderer if _state.window is not None else None
        if renderer is not None:
            _compile_templates(renderer, state)
        self.release()
        self._key, self._program, self._state = key, program, state
        self._raw = program.raw
        self._renderer = renderer

    def _compile(self, renderer) -> None:
        """Compiles the loaded material in ``renderer`` (at ``with shader:``, in a new window).

        Raises:
            ShaderError: It doesn't compile; the shader is left unloaded.
        """
        state = self._state
        assert state is not None  # compiled only once loaded
        try:
            _compile_templates(renderer, state)
        except ShaderError:
            self._renderer = None
            self._program = self._state = None
            self._raw = False
            raise
        self._renderer = renderer

    @property
    def loaded(self) -> bool:
        """Returns whether a material or raw program is loaded.

        Returns:
            True after a successful ``load_material`` or ``load``, until ``release``.
        """
        return self._program is not None

    def release(self) -> None:
        """Frees the shader's GPU programs and pipelines.

        Draws made with it earlier in the frame are kept. The shader is
        unloaded and can load another material. Shaders are also released
        when garbage collected, and with their window.
        """
        r = self._renderer
        if r is not None and r is _state.renderer:
            if r.current_shader is self:
                r.current_shader = None
                r.open_batch = None
            r.release_owner(self)
        self._renderer = None
        self._program = self._state = None
        self._raw = False

    def __del__(self) -> None:
        try:
            r = self._renderer
            if r is not None and r is _state.renderer:
                # No GL calls in a finaliser: the cache releases them at the next frame start.
                r.pipelines.release_later(self._key)
        except Exception:  # never raise from a finaliser (at exit, say)
            pass

    # --- Drawing with it ---------------------------------------------------------

    def __enter__(self) -> "Shader":
        """Draws everything with this material until the ``with`` block ends.

        The end of the block goes back to Kiln's built-in colouring, even if
        the drawing code raises.

        Raises:
            RuntimeError: No material is loaded, another shader is active
                (shaders don't nest), or no sketch is running.
        """
        r = _state.renderer
        current = r.current_shader  # outside a sketch: the "need a running App" error
        if current is not None:
            which = "this shader" if current is self else "another shader"
            raise RuntimeError(
                f"with shader: {which} is already active; leave its `with` block first "
                "(shaders don't nest)"
            )
        if self._program is None:
            raise RuntimeError(
                "with shader: no material loaded; call load_material() (or load() for a "
                "raw program) first"
            )
        if self._renderer is not r:
            self._compile(r)
        r.current_shader = self
        r.open_batch = None
        return self

    def __exit__(self, *exc_info) -> None:
        r = _state.renderer
        if r.current_shader is self:
            r.current_shader = None
            r.open_batch = None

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
            now = _state.frame_num
            for texture in state.textures.values():
                texture._drawn = now  # the GPU may read it for a few frames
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
        assert state is not None  # its callers have just read it
        r = self._renderer
        if r is not None and r is _state.renderer and self in r._used:
            state = self._state = ShaderState(
                self._key, state.program, dict(state.values), dict(state.textures)
            )
        if r is not None and r is _state.renderer and r.current_shader is self:
            r.open_batch = None  # the next draw starts a segment with the new values
        return state

    # --- Uniforms ----------------------------------------------------------------

    def _set_uniform(
        self, name: str, *values: float | np.number | Sequence[float] | np.ndarray | Color
    ) -> None:
        """``shader[name] = value``: sets a uniform the material declares.

        The values must match the uniform's declared GLSL type: one number
        for ``float``/``int``/``bool``, 2-4 for vectors, 4/9/16 for
        ``mat2``/``mat3``/``mat4``, or that many times the length of an
        array; an array may get fewer elements, and the rest are zero. Pass
        them as numbers, a sequence, a numpy array or a ``kiln.Color`` (0-255,
        sent as 0-1). A 2-D numpy array is a matrix in
        maths order (``m[row, col]``), so ``M * v`` in GLSL equals ``m @ v``;
        flat values are in GLSL's column order.

        Draws made before the call keep the old value; draws after it get
        the new one (each value change between draws costs one more draw call).

        Args:
            name: The uniform's name in the material.
            *values: Its value(s).

        Raises:
            RuntimeError: No material is loaded.
            TypeError: A sampler2D given numbers, or float values for an
                integer uniform.
            ValueError: The number of values doesn't fit the declared type, or
                an integer is out of its type's 32-bit range.
        """
        program = self._program
        if program is None:
            raise RuntimeError(
                f"shader[{name!r}]: no material loaded; call load_material() (or load()) first"
            )
        if name in program.samplers:
            raise TypeError(
                f"shader[{name!r}]: {name} is a sampler2D; set it to a Texture, Image or Fbo"
            )
        if name in program.builtins:
            raise ValueError(
                f"shader[{name!r}]: {name} is set by Kiln for every draw (see Shader's "
                "built-in uniforms); give your own uniform another name"
            )
        declared = program.uniforms.get(name)
        if declared is None:
            if name not in self._warned:
                self._warned.add(name)
                warnings.warn(
                    f"shader[{name!r}]: the shader declares no uniform {name!r}; "
                    "ignored. (Warned once.)",
                    RuntimeWarning,
                    stacklevel=3,  # the line with shader[name] = value
                )
            return
        data = _pack(name, declared, values)
        if self._state.values.get(name) != data:
            self._writable_state().values[name] = data
        entry = self._fast.get(name)
        if entry is None or entry[0] is not program:
            fmt, items = _TYPES[declared[0]]
            self._fast[name] = [program, fmt, items, declared[1], None, None, {}]

    def _set_uniform_texture(self, name: str, texture: "Texture | Image | Fbo") -> None:
        """``shader[name] = texture``: binds a texture to a sampler2D uniform.

        ``texture(name, uv)`` in the material then samples it with uv 0-1
        across its pixels, top-left first (clamped at the edges), whatever
        Kiln stores around them; ``textureLod``, ``texelFetch`` (texel (0, 0)
        at the top-left, clamped) and ``textureSize`` see only its pixels too.
        Other lookups raise ShaderError at load. Accepts a Texture or anything with
        ``texture``, such as an Image (or an Fbo). Changing or releasing the
        texture after drawing keeps earlier draws, as for any texture.

        Args:
            name: The sampler2D's name in the material.
            texture: A Texture, Image or Fbo.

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
                f"shader[{name!r}]: no material loaded; call load_material() (or load()) first"
            )
        if name not in program.samplers:
            raise TypeError(
                f"shader[{name!r}]: the shader declares no sampler2D {name!r}"
                + (f", {name} is a {program.uniforms[name][0]}" if name in program.uniforms else "")
            )
        tex = _as_texture(texture)
        _check_window(tex, name)
        r = _state.renderer
        target = None if r is _state.NOT_RUNNING else r.current_target
        if target is not None and tex._slot is not None and tex._slot is target._slot:
            raise ValueError(
                f"shader[{name!r}]: it would sample the Fbo being drawn "
                "into (a feedback loop); draw into a second Fbo and swap them each step "
                "(ping-pong)"
            )
        if self._state.textures.get(name) is not tex:
            self._writable_state().textures[name] = tex

    def __setitem__(self, name: str, value) -> None:
        """``shader[name] = value``: sets a uniform, or binds a texture to a sampler2D.

        See ``_set_uniform`` and ``_set_uniform_texture`` for the values each takes. A
        tuple is the uniform's values (``shader["offset"] = (dx, dy)``).
        """
        kind = type(value)
        if kind in _FAST_KINDS:
            entry = self._fast.get(name)
            if entry is not None and entry[0] is self._program and self._state is not None:
                if self._set_fast(name, value, kind, entry):
                    return
            if kind is tuple:
                self._set_uniform(name, *value)
            else:
                self._set_uniform(name, value)
        elif _is_texture(value):
            self._set_uniform_texture(name, value)
        elif isinstance(value, tuple):
            self._set_uniform(name, *value)
        else:
            self._set_uniform(name, value)

    def _set_fast(self, name: str, value, kind: type, entry: list) -> bool:
        """Sets a declared uniform from numbers or a flat float32 array without ``_pack``.

        Returns False, having changed nothing, when ``_set_uniform`` has to take the
        value (a bad one among them, so it raises the same errors). A value equal to the
        one last set is not packed again. A zero is always packed, as -0.0 == 0.0.
        """
        _, fmt, items, length, raw, data, packers = entry
        values = self._state.values
        if kind is np.ndarray:
            n = value.size
            if (
                fmt != "f"
                or value.dtype != _F4
                or value.ndim != 1
                or not value.flags.c_contiguous
                or not n
                or n % items
                or n // items > length
            ):
                return False
            packed = value.tobytes()
            raw = None
        else:
            numbers = value if kind is tuple else (value,)
            n = len(numbers)
            if not n or n % items or n // items > length or type(numbers[0]) not in _NUMBERS:
                return False
            if (
                raw == value
                and type(raw) is kind
                and values.get(name) is data
                and (fmt != "f" or 0 not in numbers)
            ):
                return True
            pack = packers.get(n)
            if pack is None:
                pack = packers[n] = struct.Struct(f"<{n}{fmt}").pack
            try:
                packed = pack(*numbers)
            except (struct.error, OverflowError, TypeError):
                return False  # a float for an int, out of range, not a number: _pack says
            # Kept to compare only when it is plain numbers: a numpy scalar in a tuple can
            # change in place, and the same tuple would then compare equal.
            raw = value if all(type(x) in _NUMBERS for x in numbers) else None
        current = values.get(name)
        if current == packed:
            packed = current
        else:
            self._writable_state().values[name] = packed
        entry[4], entry[5] = raw, packed
        return True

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
    """Compiles ``state``'s program for every kind it runs in (cached).

    A material compiles for every kind in MATERIAL_KINDS but VBO (which waits
    for its first Vbo draw), a raw program for RAW. Compiling up front reports
    errors where the shader is loaded, rather than at the first image drawn with it.

    Raises:
        ShaderError: It doesn't compile; nothing of it stays cached.
    """
    try:
        for kind in state.program.kinds:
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
    return isinstance(value, Texture) or hasattr(type(value), "texture")


def _as_texture(value):
    if isinstance(value, Texture):
        return value
    if not hasattr(type(value), "texture"):
        raise TypeError(
            "shader[name] = texture needs a Texture, or an Image or Fbo "
            f"(anything with a texture property), got {type(value).__name__}"
        )
    return _as_texture(value.texture)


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
            raise TypeError(f"shader[{name!r}]: {error}") from None
    flat = value.ravel()
    if flat.dtype.kind not in "biuf":
        raise TypeError(f"shader[{name!r}]: needs numbers, got {flat.dtype} values")
    count = flat.size
    if count == 0 or count % items or count // items > length:
        need = f"{items}" if length == 1 else f"a multiple of {items}, up to {items * length}"
        what = gltype if length == 1 else f"{gltype}[{length}]"
        raise ValueError(
            f"shader[{name!r}]: {name} is a {what}, so it needs {need} values, got {count}"
        )
    if fmt != "f":
        if flat.dtype.kind == "f":
            if not np.all(np.isfinite(flat)) or not np.all(flat == np.round(flat)):
                raise TypeError(
                    f"shader[{name!r}]: {name} is a {gltype}; it needs whole numbers, "
                    f"got {flat.tolist()}"
                )
        if fmt == "I" and np.any(flat < 0):
            raise ValueError(f"shader[{name!r}]: {name} is a {gltype}; negative values")
        low, high = (-(2**31), 2**31 - 1) if fmt == "i" else (0, 2**32 - 1)
        if np.any(flat < low) or np.any(flat > high):
            raise ValueError(
                f"shader[{name!r}]: {name} is a {gltype}, {low} to {high}; got {flat.tolist()}"
            )
        return flat.astype("<i4" if fmt == "i" else "<u4").tobytes()
    return flat.astype("<f4").tobytes()
