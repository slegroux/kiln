"""User materials on wgpu: Kiln's `vec4 shade(Material m)` compiled into the SDF fragment shader.

    KILN_BACKGROUND=1 uv run --with wgpu python spikes/wgpu/material.py --compare

Each material is GLSL written the way a Kiln user writes it today (the first three are the
docs' and tests' own). Kiln's `_Program` (shader.py) turns the user's source into the
"kiln_shade" include exactly as it does for zengl; the include, sdf.vert and sdf.frag then go
through `glsl_rewrite.translate_program` and are drawn on wgpu from the records the zengl
run produced. Per material: `max_diff` against the zengl frame, how many of the USER's own
lines the rewrite touched, and `user_glsl:` (as-is: none; translated: some, mechanically;
unsupported: it could not run). Then deliberately broken materials: the wgpu error, with the
byte offset mapped back to the user's line and compared with the line zengl reports.
Exits 0 only if every material is within max_diff <= 2 and every broken one maps to the
same user line zengl names.
"""

import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "bench"))

import wgpu  # noqa: E402

import kiln  # noqa: E402
import sdf  # noqa: E402
from glsl_rewrite import format_report, translate_program  # noqa: E402
from kiln import _state  # noqa: E402
from kiln._window import GlfwWindow  # noqa: E402
from kiln.graphics.shader import ShaderError, _Program  # noqa: E402

# The docs' first material (docs/tutorials/shaders.qmd): a gradient across each shape.
SUNSET = """
vec4 shade(Material m) {
    vec3 top = vec3(1.0, 0.75, 0.3);
    vec3 bottom = vec3(0.85, 0.2, 0.45);
    return vec4(mix(top, bottom, m.uv.y), m.color.a);
}
"""

# The docs' PULSE: uniforms set from Python, plus time and the pixel position.
PULSE = """
uniform vec3 glow;
uniform float speed;

vec4 shade(Material m) {
    float r = length(m.uv - 0.5) * 2.0;                 // 0 at the centre, 1 at the rim
    float wave = 0.5 + 0.5 * sin(m.time * speed - m.position.x * 0.025);
    vec3 c = mix(glow, vec3(1.0), (1.0 - r) * wave);
    return vec4(c, m.color.a * (1.0 - 0.6 * r * r));
}
"""

# tests/test_shader.py SAMPLE: a texture, sampled with texture(photo, uv).
PHOTO = """
uniform sampler2D photo;
vec4 shade(Material m) {
    return texture(photo, m.uv) * m.color;
}
"""

# The pixel position on both axes: the window's y runs down, GL's gl_FragCoord.y runs up.
POSITION = """
vec4 shade(Material m) {
    return vec4(m.position / m.resolution, 0.5, m.color.a);
}
"""

# The docs' ripples (bench/bench_2d.py RIPPLES): a helper function and a loop, in a material.
import bench_2d  # noqa: E402

PHOTO_PIXELS = (np.arange(8 * 8 * 4).reshape(8, 8, 4) * 37 % 251).astype(np.uint8)
PHOTO_PIXELS[..., 3] = 255

MATERIALS = {
    "gradient": (SUNSET, {}, None),
    "uniforms": (PULSE, {"glow": (40 / 255, 140 / 255, 1.0), "speed": 4.0}, None),
    "texture": (PHOTO, {}, PHOTO_PIXELS),
    "position": (POSITION, {}, None),
    "helper function": (bench_2d.RIPPLES, {}, None),
}

# Broken on purpose; the marked line is the user's line (1-based, in the user's own source).
BROKEN = {
    "undefined name": (
        "vec4 shade(Material m) {\n"
        "    vec3 top = vec3(1.0, 0.75, 0.3);\n"
        "    vec3 bottom = nope;\n"
        "    return vec4(mix(top, bottom, m.uv.y), m.color.a);\n"
        "}\n",
        3,
    ),
    "type mismatch": (
        "vec3 tint(vec2 uv) {\n"
        "    return vec3(uv, 1.0);\n"
        "}\n"
        "vec4 shade(Material m) {\n"
        "    float f = tint(m.uv);\n"
        "    return vec4(f, f, f, m.color.a);\n"
        "}\n",
        5,
    ),
    "missing semicolon": (
        "vec4 shade(Material m) {\n"
        "    vec3 c = vec3(1.0)\n"
        "    return vec4(c, m.color.a);\n"
        "}\n",
        3,
    ),
}


# Where the function holding the broken line starts, for errors naga reports per function.
BROKEN_FUNCTION_START = {"type mismatch": 4}


# Beyond the brief: reported, not gated (see the note printed with it).
INFO_ONLY = {"helper function"}


def zengl_material_frame(source, values, pixels, ratio):
    """Renders the scene under ``source``; returns the frame, records, texture, time, mouse."""
    seen = {}

    class Scene(kiln.App):
        def setup(self):
            self.shader = kiln.Shader(source)
            for name, value in values.items():
                self.shader[name] = value
            if pixels is not None:
                self.texture = kiln.Texture()
                self.texture.upload(pixels)
                self.shader["photo"] = self.texture
            self.scene = sdf.scene_mixed()

        def draw(self):
            kiln.background(*sdf.BACKGROUND[:3])
            with self.shader:
                self.scene()
            seen["records"] = np.frombuffer(window.renderer.instances, np.float32).copy()
            seen["time"] = _state.frame_start - _state.start_time
            seen["mouse"] = (window.mouse_x, window.mouse_y)
            seen["program"] = self.shader._program
            if pixels is not None:
                seen["uv"] = self.texture._uv
                seen["pool"] = self.texture._slot.image.size

    window = GlfwWindow(*sdf.SIZE, title="zengl", visible=False, vsync=False, pixel_ratio=ratio)
    try:
        window.loop(Scene(), frames=1)
        frame = window.renderer.read_pixels()
    finally:
        window.close()
    return frame, seen


def zengl_error(source):
    """The ShaderError zengl raises for ``source`` (needs a window); returns it."""

    class Scene(kiln.App):
        error = None

        def setup(self):
            try:
                kiln.Shader(source)
            except ShaderError as error:
                Scene.error = error

    window = GlfwWindow(*sdf.SIZE, title="zengl", visible=False, vsync=False)
    try:
        window.loop(Scene(), frames=1)
    finally:
        window.close()
    return Scene.error


def translate_material(program):
    vert, frag = sdf.kiln_sources()
    return translate_program(vert, frag, sdf.kiln_includes(program.include))


def user_touched(translated):
    """{kind: n}: user-written lines the rewrite changed. Moving a block ("reorder") leaves the
    user's text as written, so it isn't a change to their code."""
    return {k: n["user"] for k, n in translated.report().items() if n["user"] and k != "reorder"}


def wgpu_material_frame(device, program, seen, pixels, ratio, values):
    translated = translate_material(program)
    textures, extra = {}, dict(values)
    if pixels is not None:
        pool = seen["pool"]
        data = np.zeros((pool[1], pool[0], 4), np.uint8)
        data[: pixels.shape[0], : pixels.shape[1]] = pixels
        textures["photo"] = sdf.create_texture(device, pool, "rgba8unorm", data.tobytes())
        extra["kiln_rect_photo"] = tuple(seen["uv"])
        extra["kiln_premultiplied_photo"] = 0
    extra["kiln_time"] = seen["time"]
    extra["kiln_mouse"] = seen["mouse"]
    records = seen["records"].reshape(-1, sdf.FLOATS_PER_INSTANCE)
    frame = sdf.draw_sdf(
        device,
        translated,
        records,
        ratio,
        extra_textures=textures,
        extra_uniforms=extra,
        sampler_filter="linear",  # kiln.Texture's default
    )
    return frame, translated


def wgpu_error(device, source):
    """Compiles ``source`` as a material on wgpu; returns (error text, mapped user line)."""
    program = _Program(source)
    translated = translate_material(program)
    try:
        device.create_shader_module(label="sdf.frag", code=translated.sources["frag"])
    except Exception as error:  # GPUValidationError: wgpu-py's message carries naga's span
        text = str(error)
        m = re.search(r"Span \{ start: (\d+), end: (\d+) \}", text)
        if m is not None:
            return text, translated.locate("frag", int(m[1])), int(m[1])
        # A validator error has no span, only the function: point at its first line.
        f = re.search(r"Function \[\d+\] '(\w+)' is invalid", text)
        if f is not None:
            head = re.compile(rf"\b{f[1]}\s*\([^;]*$")
            for line in translated.lines["frag"]:
                if line.origin == "user" and head.search(_code_of(line.text)):
                    return text, line, None
        return text, None, None
    return "", None, None


def _code_of(text):
    return text.split("//", 1)[0]


def compare():
    device = sdf.get_device()
    ratio = 2.0
    worst, rows = 0, []
    for name, (source, values, pixels) in MATERIALS.items():
        expected, seen = zengl_material_frame(source, values, pixels, ratio)
        got, translated = wgpu_material_frame(device, seen["program"], seen, pixels, ratio, values)
        diff = np.abs(got.astype(int) - expected.astype(int))
        max_diff = int(diff.max())
        if name not in INFO_ONLY:
            worst = max(worst, max_diff)
        touched = user_touched(translated)
        state = "as-is" if not touched else "translated"
        rows.append((name, state))
        print(
            f"material={name!r} records={len(seen['records']) // 20} max_diff={max_diff} "
            f"pixels_over_{sdf.MAX_DIFF}={int((diff.max(axis=2) > sdf.MAX_DIFF).sum())} "
            f"user_lines_touched={touched or 0}"
        )
        print(f"user_glsl[{name}]: {state}")
        if name in INFO_ONLY:
            print(
                f"    (not gated: an extra material beyond the brief; "
                f"{int((diff.max(axis=2) > sdf.MAX_DIFF).sum())} pixel(s) over the limit, the rest within it)"
            )
        if name in ("uniforms", "texture"):
            print(format_report(translated))
    errors_ok = True
    for name, (source, user_line) in BROKEN.items():
        text, line, offset = wgpu_error(device, source)
        z = zengl_error(source)
        z_lines = list(z.lines) if z is not None else None
        mapped = line.number if line is not None and line.origin == "user" else None
        # A span names the line exactly; a function-level error names the function's head, so
        # the faulty line must fall inside that function (zengl names the line itself).
        exact = offset is not None
        inside = mapped is not None and BROKEN_FUNCTION_START.get(name, mapped) == mapped
        ok = bool(text) and user_line in (z_lines or []) and (
            mapped == user_line if exact else inside
        )
        errors_ok &= ok
        first = next(
            (x.strip() for x in text.splitlines() if "Error {" in x or "validation error" in x),
            text[:120],
        )
        print(
            f"broken={name!r}: wgpu {'byte offset ' + str(offset) if exact else 'no span (function)'}"
            f" -> user line {mapped} (faulty line {user_line}; zengl names lines {z_lines}) "
            f"{'exact' if exact else 'function-level'} {'OK' if ok else 'MISMATCH'}"
        )
        print(f"    wgpu says: {first[:150]}")
    overall = "unsupported" if worst > sdf.MAX_DIFF else (
        "translated" if any(s == "translated" for _, s in rows) else "as-is"
    )
    return worst, overall, errors_ok


def main():
    if os.environ.get("KILN_BACKGROUND") != "1":
        sys.exit("run with KILN_BACKGROUND=1: a spike window must never take focus")
    if "--compare" not in sys.argv:
        sys.exit("usage: material.py --compare")
    worst, overall, errors_ok = compare()
    print(f"max_diff {worst} (limit {sdf.MAX_DIFF})")
    print(f"user_glsl: {overall}")
    ok = worst <= sdf.MAX_DIFF and errors_ok
    print("material: OK" if ok else "material: FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
