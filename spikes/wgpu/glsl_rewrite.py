"""Rewrites Kiln's GLSL 330 (zengl) onto the GLSL 450 dialect wgpu-py's naga front end accepts.

Spike code, not a design: it exists to measure how mechanical the rewrite is. It takes the
program as Kiln builds it today (vertex and fragment source, the ``#include`` table) and
returns two ``#version 450`` sources, the layout the Python side must bind, and a report
of which lines each kind of rewrite touched, split by where the line came from: Kiln's own
shaders or the user's material.

The rewrites (each counted in lines touched):

    version      ``#version 330 core`` -> ``#version 450``
    include      ``#include "name"`` expanded from the include table (zengl did this)
    line         ``#line N F`` directives dropped (the line map below replaces them)
    uniform      loose ``uniform T name;`` removed, one std140 ``uniform`` block added
    sampler      ``sampler2D`` uniforms and parameters -> ``texture2D`` + ``sampler`` pairs,
                 lookups ``texture(s, uv)`` -> ``texture(sampler2D(s_t, s_s), uv)``
    index        ``gl_InstanceID`` / ``gl_VertexID`` -> ``int(gl_InstanceIndex)`` / ``int(gl_VertexIndex)``
    location     ``layout(location = N)`` added to varyings (matched by name)
    fragcoord    ``gl_FragCoord`` -> a macro that restores GL's bottom-left origin
    reorder      naga needs a function defined before its callers' arena slot: the prototype
                 ``vec4 shade(Material m);`` goes, the material's code moves up in front of
                 ``kiln_shade`` (the macro sandwich ``#undef`` / ``#define`` keeps it isolated)

Limits: single-name ``uniform`` declarations of scalar, vector and matrix types, no arrays,
no block comments; anything else raises.
"""

import re
import struct
from dataclasses import dataclass, field

# std140: type -> (size, alignment, struct format of the packed value)
STD140 = {
    "float": (4, 4, "f"),
    "int": (4, 4, "i"),
    "uint": (4, 4, "I"),
    "vec2": (8, 8, "2f"),
    "vec3": (12, 16, "3f"),
    "vec4": (16, 16, "4f"),
    "ivec2": (8, 8, "2i"),
    "ivec3": (12, 16, "3i"),
    "ivec4": (16, 16, "4i"),
}

# Declarations are found anywhere in a line: Kiln puts a sampler's rect uniforms on its line.
_UNIFORM = re.compile(r"\buniform\s+(?!sampler2D\b)(\w+)\s+(\w+)\s*(\[[^\]]*\])?\s*;")
_SAMPLER_DECL = re.compile(r"\buniform\s+sampler2D\s+(\w+)\s*;")
_SAMPLER_PARAM = re.compile(r"\bsampler2D\s+(\w+)\b")
_LOOKUP = re.compile(
    r"\b(texture|textureLod|textureGrad|textureOffset|textureProj|texelFetch|textureSize)"
    r"(\s*\(\s*)(\w+)\b(?=\s*[,)])"
)
_VARYING = re.compile(
    r"^(\s*)((?:flat|smooth|noperspective)\s+)?(in|out)\s+(\w+)\s+(\w+)\s*;(.*)$"
)
_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')
_LINE_DIRECTIVE = re.compile(r"^\s*#\s*line\s+(\d+)\s+(\d+)")
_VERSION = re.compile(r"^\s*#\s*version\b")
_FETCH_LIKE = ("texelFetch", "textureSize")  # take the texture alone, no sampler

KINDS = (
    "version", "include", "line", "uniform", "sampler", "index", "location", "fragcoord", "reorder"
)


@dataclass
class Line:
    """One source line, where it came from, and which rewrites touched it."""

    text: str
    origin: str  # "kiln" (a built-in shader or include), "user" (the material), "rewrite" (new)
    where: str  # file or include name
    number: int  # 1-based line in that file (0 for new lines)
    touched: set = field(default_factory=set)


@dataclass
class Layout:
    """What the Python side binds: the uniform block and the texture/sampler pairs."""

    members: dict  # name -> (glsl type, byte offset)
    size: int
    textures: dict  # name -> texture binding
    samplers: dict  # name -> sampler binding (only those a lookup uses)

    def pack(self, values: dict) -> bytes:
        """Packs ``values`` (name -> scalar or tuple) at their std140 offsets; others stay 0."""
        data = bytearray(self.size)
        for name, value in values.items():
            kind, offset = self.members[name]
            fmt = STD140[kind][2]
            args = value if isinstance(value, (tuple, list)) else (value,)
            struct.pack_into(fmt, data, offset, *args)
        return bytes(data)


@dataclass
class Translated:
    sources: dict  # "vert" / "frag" -> GLSL 450 text
    layout: Layout
    lines: dict  # "vert" / "frag" -> list[Line] in output order
    removed: list  # Lines deleted by a rewrite (counted, not in the output)

    def report(self):
        """``{kind: {"kiln": n, "user": n, "new": n}}``: lines touched, by where they came from."""
        every = [line for lines in self.lines.values() for line in lines] + self.removed
        table = {kind: {"kiln": 0, "user": 0, "new": 0} for kind in KINDS}
        for line in every:
            for kind in line.touched:
                table[kind]["new" if line.origin == "rewrite" else line.origin] += 1
        return table

    def locate(self, stage: str, offset: int) -> Line:
        """The source line a byte offset into the translated ``stage`` source falls on."""
        position = 0
        for line in self.lines[stage]:
            end = position + len(line.text.encode()) + 1
            if offset < end:
                return line
            position = end
        return self.lines[stage][-1]


def _code(text: str) -> str:
    return text.split("//", 1)[0]


def _expand(source: str, name: str, includes: dict, removed: list) -> list:
    """Splits ``source`` into Lines, expanding ``#include`` and dropping ``#line``."""
    out = []

    def walk(text, where, origin):
        origin_now, number = origin, 1
        for raw in text.split("\n"):
            m = _INCLUDE.match(raw)
            if m:
                directive = Line(raw, origin_now, where, number, {"include"})
                removed.append(directive)
                walk(includes[m[1]], m[1], "kiln")
                number += 1
                continue
            m = _LINE_DIRECTIVE.match(raw)
            if m:
                removed.append(Line(raw, origin_now, where, number, {"line"}))
                # ``#line 1 1`` starts the user's file (source string 1), as Kiln writes it.
                origin_now, number = ("user" if m[2] == "1" else "kiln"), int(m[1])
                continue
            out.append(Line(raw, origin_now, where, number))
            number += 1

    walk(source, name, "kiln")
    return out


_SHADE_PROTOTYPE = re.compile(r"^\s*vec4\s+shade\s*\(\s*Material\s+m\s*\)\s*;")
_KISS_DEF = re.compile(r"^\s*vec4\s+kiln_shade\s*\(")


def _hoist_material(stage_lines: list, includes: dict, removed: list) -> list:
    """Moves the material's code (the ``kiln_shade`` include) above ``kiln_shade`` and ``main``.

    naga's GLSL front end numbers a function when its prototype is first seen, and the
    validator then rejects a body that calls anything declared after that prototype
    (every helper of the user's material, and Kiln's own sampling functions). Kiln writes
    the prototype in material.glsl and the body after ``main()`` so that nothing the user
    defines can reach Kiln's code; here the body goes first, and the Kiln macros the user
    may have undefined are defined again behind it.
    """
    proto = next((i for i, l in enumerate(stage_lines) if _SHADE_PROTOTYPE.match(l.text)), None)
    if proto is None:
        return stage_lines
    material = [l for l in stage_lines if l.where == "kiln_shade"]
    rest = [l for l in stage_lines if l.where != "kiln_shade"]
    prototype = stage_lines[proto]
    rest.remove(prototype)
    start = next(i for i, l in enumerate(rest) if _KISS_DEF.match(l.text))
    depth, end, seen = 0, start, False
    while True:
        code = _code(rest[end].text)
        depth += code.count("{") - code.count("}")
        seen = seen or "{" in code
        if seen and depth == 0:
            break
        end += 1
    wrapper = rest[start : end + 1]
    del rest[start : end + 1]
    prototype.touched.add("reorder")
    removed.append(prototype)
    for line in material + wrapper:
        line.touched.add("reorder")
    redefine = []
    for name, value in re.findall(r"#define (\w+) (.+)", includes["kiln_kinds"]):
        for text in (f"#undef {name}", f"#define {name} {value}"):
            redefine.append(Line(text, "rewrite", "kiln_kinds", 0, {"reorder"}))
    # After the last line of the material prelude (material.glsl + sampling.glsl).
    last = max(i for i, l in enumerate(rest) if l.where == "kiln_material")
    return rest[: last + 1] + material + redefine + wrapper + rest[last + 1 :]


def _std140(uniforms: dict) -> tuple:
    members, offset = {}, 0
    for name, kind in uniforms.items():
        if kind not in STD140:
            raise NotImplementedError(f"uniform {name} has type {kind}: not in this spike")
        size, align, _ = STD140[kind]
        offset = -(-offset // align) * align
        members[name] = (kind, offset)
        offset += size
    return members, -(-offset // 16) * 16


def translate_program(vert: str, frag: str, includes: dict) -> Translated:
    removed = []
    lines = {
        "vert": _expand(vert, "vert", includes, removed),
        "frag": _expand(frag, "frag", includes, removed),
    }

    for stage in lines:
        lines[stage] = _hoist_material(lines[stage], includes, removed)

    # Program-wide declarations: the uniforms (vertex first) and the sampler2D names.
    uniforms, samplers = {}, {}
    for stage in lines.values():
        for line in stage:
            code = _code(line.text)
            for m in _UNIFORM.finditer(code):
                if m[3]:
                    raise NotImplementedError(f"uniform array {m[2]}: not in this spike")
                uniforms.setdefault(m[2], m[1])
            for m in _SAMPLER_DECL.finditer(code):
                samplers.setdefault(m[1], None)
    members, size = _std140(uniforms)
    textures = {name: 1 + 2 * i for i, name in enumerate(samplers)}
    sampler_bindings = {name: 2 + 2 * i for i, name in enumerate(samplers)}

    block = ["layout(std140, set = 0, binding = 0) uniform KilnUniforms {"]
    block += [f"    {kind} {name};" for name, (kind, _) in members.items()]
    block += ["};"]

    # Varying locations: the vertex stage's outputs, in order; the fragment stage reads them by name.
    locations = {}
    for line in lines["vert"]:
        m = _VARYING.match(_code(line.text))
        if m and m[3] == "out":
            locations.setdefault(m[5], len(locations))

    used_samplers = {}
    for stage, stage_lines in lines.items():
        declared = []  # sampler names this stage declares
        result = []
        in_count = 0
        for line in stage_lines:
            text = line.text
            if _VERSION.match(text):
                line.text = "#version 450"
                line.touched.add("version")
                result.append(line)
                continue
            code, sep, comment = text.partition("//")
            stripped = _UNIFORM.sub("", code)
            if stripped != code:
                line.touched.add("uniform")
            code2 = _SAMPLER_DECL.sub("", stripped)
            if code2 != stripped:
                line.touched.add("sampler")
                declared.extend(m[1] for m in _SAMPLER_DECL.finditer(stripped))
            if code2 != code:
                line.text = code2 + sep + comment
                if not code2.strip():  # nothing else on the line: it goes
                    removed.append(line)
                    continue
            result.append(line)

        # Words are rewritten on the code part of each line, never in a trailing comment.
        def edit(line, kind, new_code):
            code, sep, comment = line.text.partition("//")
            if new_code != code:
                line.text = new_code + sep + comment
                line.touched.add(kind)

        for line in result:
            code = _code(line.text)
            # naga types gl_InstanceIndex / gl_VertexIndex as uint (GLSL says int): cast back.
            code = code.replace("gl_InstanceID", "int(gl_InstanceIndex)").replace(
                "gl_VertexID", "int(gl_VertexIndex)"
            )
            edit(line, "index", code)
            code = _code(line.text)
            m = _VARYING.match(code)
            if m:
                indent, interp, direction, kind, name, _ = m.groups()
                if direction == "out" and stage == "vert":
                    loc = locations[name]
                elif direction == "in" and stage == "frag":
                    loc = locations[name]
                elif direction == "in":
                    loc, in_count = in_count, in_count + 1
                else:
                    raise NotImplementedError(f"fragment output {name} without a location")
                code = f"{indent}layout(location = {loc}) {interp or ''}{direction} {kind} {name};"
                edit(line, "location", code)

        # Samplers in scope: the declared uniforms everywhere, a function's sampler2D
        # parameters inside that function only (sdf.frag has a local ``s`` of its own).
        depth, fn_depth, fn_params = 0, None, set()
        for line in result:
            code = _code(line.text)
            params = {p[1] for p in _SAMPLER_PARAM.finditer(code)}
            if params:
                fn_depth, fn_params = depth, params
            scope = set(declared) | fn_params
            new = _SAMPLER_PARAM.sub(r"texture2D \1_t, sampler \1_s", code)

            def lookup(m, scope=scope):
                fn, paren, name = m.groups()
                if name not in scope:
                    return m[0]
                if fn in _FETCH_LIKE:
                    return f"{fn}{paren}{name}_t"
                return f"{fn}{paren}sampler2D({name}_t, {name}_s)"

            new = _LOOKUP.sub(lookup, new)
            for name in scope:  # a sampler passed on as an argument: both halves
                new = re.sub(rf"(?<![\w.]){name}(?!\w)", f"{name}_t, {name}_s", new)
            edit(line, "sampler", new)
            depth += code.count("{") - code.count("}")
            if fn_depth is not None and depth <= fn_depth and "}" in code:
                fn_depth, fn_params = None, set()

        text_so_far = "\n".join(line.text for line in result)
        if "gl_FragCoord" in text_so_far:
            for line in result:
                code = _code(line.text)
                edit(line, "fragcoord", code.replace("gl_FragCoord", "kiln_FragCoord"))

        # The declarations go right after #version.
        head = []
        for text in block:
            head.append(Line(text, "rewrite", stage, 0, {"uniform"}))
        for name in declared:
            head.append(
                Line(
                    f"layout(set = 0, binding = {textures[name]}) uniform texture2D {name}_t;",
                    "rewrite", stage, 0, {"sampler"},
                )
            )
            if re.search(rf"\b{name}_s\b", "\n".join(line.text for line in result)):
                used_samplers[name] = sampler_bindings[name]
                head.append(
                    Line(
                        f"layout(set = 0, binding = {sampler_bindings[name]}) uniform sampler {name}_s;",
                        "rewrite", stage, 0, {"sampler"},
                    )
                )
        if "kiln_FragCoord" in text_so_far or any("kiln_FragCoord" in x.text for x in result):
            head.append(
                Line(
                    "#define kiln_FragCoord vec4(gl_FragCoord.x, kiln_size.y * kiln_pixel_ratio"
                    " - gl_FragCoord.y, gl_FragCoord.z, gl_FragCoord.w)",
                    "rewrite", stage, 0, {"fragcoord"},
                )
            )
        lines[stage] = [result[0]] + head + result[1:]

    sources = {stage: "\n".join(line.text for line in ls) + "\n" for stage, ls in lines.items()}
    layout = Layout(members, size, textures, used_samplers)
    return Translated(sources, layout, lines, removed)


def format_report(translated: Translated) -> str:
    rows = ["rewrite    kiln-lines  user-lines  new-lines"]
    for kind, n in translated.report().items():
        if n["kiln"] or n["user"] or n["new"]:
            rows.append(f"{kind:<10} {n['kiln']:>10}  {n['user']:>10}  {n['new']:>9}")
    return "\n".join(rows)
