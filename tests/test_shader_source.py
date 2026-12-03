"""Shader materials, checked before any GPU: unsupported lookups, sampler rules, names.

Kiln refuses, at load and on the user's line, anything that would silently
read the wrong pixels of a material's texture (see Shader, "texture lookups").
"""

import re
import warnings

import numpy as np
import pytest

import kiln
from kiln.graphics.renderer import SHADER_MACROS
from kiln.graphics.shader import ShaderState, _Program, _reserved_names

SAMPLER = "uniform sampler2D photo;\n"


@pytest.mark.parametrize(
    ("body", "line", "message"),
    [
        ("return textureOffset(photo, m.uv, ivec2(1));", 3, r"textureOffset\(\) isn't supported"),
        ("return textureGrad(photo, m.uv, vec2(0.0), vec2(0.0));", 3, "textureGrad"),
        ("return textureProj(photo, vec3(m.uv, 1.0));", 3, "textureProj"),
        ("return textureGather(photo, m.uv);", 3, "textureGather"),
        ("return textureLodOffset(photo, m.uv, 0.0, ivec2(1));", 3, "textureLodOffset"),
        ("return texelFetchOffset(photo, ivec2(0), 0, ivec2(1));", 3, "texelFetchOffset"),
        ("return texture2D(photo, m.uv);", 3, "texture2D"),
        ("return texture(u_texture, m.uv);", 3, "has to name one of your sampler2D uniforms"),
    ],
)
def test_unsupported_lookups_raise_on_the_users_line(body, line, message):
    source = SAMPLER + "vec4 shade(Material m) {\n    " + body + "\n}\n"
    with pytest.raises(kiln.ShaderError, match=message) as caught:
        kiln.Shader(source)
    assert caught.value.lines == [line]
    assert f"{line:>4} |     {body}" in str(caught.value)


@pytest.mark.parametrize(
    ("source", "line", "message"),
    [
        (
            SAMPLER + "vec4 f(sampler2D s, vec2 uv) { return texture(s, uv); }\n"
            "vec4 shade(Material m) { return f(photo, m.uv); }\n",
            2,
            "a sampler2D can only be a uniform in a material, not a function parameter",
        ),
        (
            SAMPLER + "#define TEX(s, uv) texture(s, uv)\n"
            "vec4 shade(Material m) { return TEX(photo, m.uv); }\n",
            2,
            "texture in a #define",
        ),
        (
            SAMPLER + "#define TEX(s, uv) \\\n    texture(s, uv)\n"
            "vec4 shade(Material m) { return TEX(photo, m.uv); }\n",
            3,
            "texture in a #define",
        ),
        (
            SAMPLER + "#define texture2D texture\n"
            "vec4 shade(Material m) { return texture2D(photo, m.uv); }\n",
            2,
            "in a #define",
        ),
        (
            "uniform sampler2D photos[2];\nvec4 shade(Material m) { return m.color; }\n",
            1,
            r"sampler arrays aren't supported; declare one sampler2D per texture \(photos0",
        ),
    ],
    ids=["function parameter", "define wrapper", "define continuation", "texture2D", "array"],
)
def test_samplers_through_functions_macros_or_arrays_raise_on_the_users_line(source, line, message):
    with pytest.raises(kiln.ShaderError, match=message) as caught:
        kiln.Shader(source)
    assert caught.value.lines == [line]


def test_lookups_in_comments_and_on_identifiers_containing_texture_are_left_alone():
    kiln.Shader(
        SAMPLER + "// textureGrad(photo, uv) and a sampler2D in a comment\n"
        "/* #define T(s) texture(s, uv) */\n"
        "vec4 mytexture(vec2 uv) { return vec4(uv, 0.0, 1.0); }\n"
        "vec4 shade(Material m) { return mytexture(m.uv) * texture(photo, m.uv); }\n"
    )


def test_the_reserved_names_come_from_kilns_shaders():
    names = _reserved_names()
    for name in ("side", "safe_normalize", "sd_circle", "seg_offset", "out_color", "main"):
        assert name in names
    for name in ("kiln_size", "kiln_pixel_ratio", "kiln_base", "kiln_texture", "kiln_atlas"):
        assert name in names
    assert "kiln_sample" in names and "Material" in names
    assert "shade" not in names  # the material's own
    assert not any(n.startswith("KIND_") for n in names)  # undefined for materials


def test_every_uniform_of_kilns_shaders_is_a_reserved_kiln_name():
    # A material's uniforms join the program of every shader it is compiled into, vertex
    # stage included: a built-in uniform a material may also declare would be shared with
    # it (or fail to link). Only kiln_ names, which a material can't declare, are safe.
    from kiln.graphics.renderer import _SHADER_DIR
    from kiln.graphics.shader import _strip_comments

    found = {}
    for path in sorted(_SHADER_DIR.iterdir()):
        code = _strip_comments(path.read_text())
        for names in re.findall(r"^\s*uniform\s+\w+\s+([^;]+);", code, re.M):
            for name in names.split(","):
                found.setdefault(name.split("[")[0].strip(), path.name)
    assert found
    assert {n: where for n, where in found.items() if not n.startswith("kiln_")} == {}
    # The post effects' shaders never join a material's program, so their names aren't reserved.
    joined = {n for n, where in found.items() if not where.startswith("post_")}
    assert joined <= set(_reserved_names())
    assert joined < set(found)  # the post shaders are still read


def test_the_vbo_variant_links_a_material_exactly_as_the_textured_mesh_one():
    # Why a material's Vbo variant may compile at the first Vbo draw: it is vbo.vert with
    # tmesh.frag, and the textured-mesh variant (tmesh.vert with tmesh.frag) compiles at
    # load. With the same fragment shader, the same outputs from the vertex stage, and
    # vertex uniforms a material can't name, whatever fails in one fails in the other.
    from kiln.graphics.renderer import _SHADER_DIR
    from kiln.graphics.shader import _strip_comments

    def outputs(name):
        code = _strip_comments((_SHADER_DIR / name).read_text())
        return set(re.findall(r"^\s*(?:flat\s+)?out\s+(\w+)\s+(\w+);", code, re.M))

    assert outputs("vbo.vert") == outputs("tmesh.vert")


def test_the_raw_vertex_prelude_drops_the_biased_lookup_and_keeps_the_helpers():
    from kiln.graphics.renderer import RAW_PRELUDE, RAW_VERTEX_PRELUDE

    assert RAW_VERTEX_PRELUDE != RAW_PRELUDE
    for name in ("kiln_texel", "kiln_unpremultiply", "kiln_sample_lod", "kiln_fetch"):
        assert name in RAW_VERTEX_PRELUDE
    assert "float bias" in RAW_PRELUDE and "float bias" not in RAW_VERTEX_PRELUDE


# ---- the run layout: how a run of states of one material shares a block of texels ----


def material(top: str = "", body: str = "return m.color;") -> _Program:
    return _Program(f"{top}\nvec4 shade(Material m) {{\n    {body}\n}}\n")


def values(program: _Program, **raw: bytes) -> ShaderState:
    return ShaderState(0, program, raw, {})


def f4(*numbers) -> bytes:
    return np.array(numbers, "<f4").tobytes()


def i4(*numbers) -> bytes:
    return np.array(numbers, "<i4").tobytes()


def u4(*numbers) -> bytes:
    return np.array(numbers, "<u4").tobytes()


def user_lines(include: str) -> list[str]:
    """The user's part of a run include: between `#line 1 1` and the loader's `#line 1 0`."""
    return include.split("#line 1 1\n")[1].split("\n#line 1 0\n")[0].split("\n")


# Each type alone: (texels, where it starts); then after `float a;` (the cursor at component 1).
@pytest.mark.parametrize(
    ("gltype", "alone", "after_float"),
    [
        ("float", (1, (0, 0)), (1, (0, 1))),
        ("vec2", (1, (0, 0)), (1, (0, 1))),
        ("vec3", (1, (0, 0)), (1, (0, 1))),
        ("vec4", (1, (0, 0)), (2, (1, 0))),  # never crosses a texel
        ("bool", (1, (0, 0)), (1, (0, 1))),
        ("bvec2", (1, (0, 0)), (1, (0, 1))),
        ("bvec3", (1, (0, 0)), (1, (0, 1))),
        ("bvec4", (1, (0, 0)), (2, (1, 0))),
        ("int", (1, (0, 0)), (1, (0, 1))),  # two halves
        ("uint", (1, (0, 0)), (1, (0, 1))),
        ("ivec2", (1, (0, 0)), (2, (1, 0))),  # four halves: a whole texel
        ("uvec2", (1, (0, 0)), (2, (1, 0))),
        ("ivec3", (2, (0, 0)), (3, (1, 0))),  # whole texels, on a fresh one
        ("uvec3", (2, (0, 0)), (3, (1, 0))),
        ("ivec4", (2, (0, 0)), (3, (1, 0))),
        ("uvec4", (2, (0, 0)), (3, (1, 0))),
        ("mat2", (2, (0, 0)), (3, (1, 0))),  # a texel a column
        ("mat3", (3, (0, 0)), (4, (1, 0))),
        ("mat4", (4, (0, 0)), (5, (1, 0))),
    ],
)
def test_every_uniform_type_has_its_texels_in_a_block(gltype, alone, after_float):
    layout = material(f"uniform {gltype} u;").run_layout
    assert (layout.texels, layout.scalars) == (alone[0], (("u", gltype, *alone[1]),))
    layout = material(f"uniform float a; uniform {gltype} u;").run_layout
    assert layout.texels == after_float[0]
    assert layout.scalars == (("a", "float", 0, 0), ("u", gltype, *after_float[1]))


def test_the_types_of_kilns_table_are_all_laid_out():
    from kiln.graphics.shader import _TYPES

    declared = "".join(f"uniform {t} u_{t};" for t in _TYPES)
    names = [s[0] for s in material(declared).run_layout.scalars]
    assert names == [f"u_{t}" for t in _TYPES]


@pytest.mark.parametrize(
    ("top", "scalars", "texels"),
    [
        ("float a; float b; vec2 c; float d;", [(0, 0), (0, 1), (0, 2), (1, 0)], 2),
        ("vec3 a; float b; vec3 c;", [(0, 0), (0, 3), (1, 0)], 2),
        ("vec3 a; int b;", [(0, 0), (1, 0)], 2),  # an int is two halves: 3 + 2 > 4
        ("vec2 a; int b; int c;", [(0, 0), (0, 2), (1, 0)], 2),
        ("float a; vec2 b; vec2 c;", [(0, 0), (0, 1), (1, 0)], 2),
        ("ivec3 a; float b;", [(0, 0), (2, 0)], 3),  # the cursor goes on after a whole item
        ("float a; mat2 b; float c;", [(0, 0), (1, 0), (3, 0)], 4),
        ("bool a; bvec3 b;", [(0, 0), (0, 1)], 1),
    ],
)
def test_an_item_never_crosses_a_texel_and_whole_texel_items_start_a_fresh_one(
    top, scalars, texels
):
    declared = [d for d in top.split(";") if d.strip()]
    layout = material("".join(f"uniform {d};" for d in declared)).run_layout
    assert [(t, c) for _, _, t, c in layout.scalars] == scalars
    assert layout.texels == texels


@pytest.mark.parametrize(
    ("gltype", "per_texel", "texels_of_5"),
    [
        ("float", 4, 2),
        ("bool", 4, 2),
        ("vec2", 2, 3),
        ("bvec2", 2, 3),
        ("int", 2, 3),
        ("uint", 2, 3),
        ("vec3", 1, 5),
        ("vec4", 1, 5),
        ("bvec3", 1, 5),
        ("bvec4", 1, 5),
        ("ivec2", 1, 5),
        ("uvec2", 1, 5),
    ],
)
def test_an_array_packs_as_many_elements_a_texel_as_fit(gltype, per_texel, texels_of_5):
    layout = material(f"uniform {gltype} px[5];").run_layout
    assert layout.arrays == (("px", gltype, 5, 0, per_texel),)
    assert (layout.texels, layout.scalars) == (texels_of_5, ())


def test_arrays_follow_the_scalars_each_on_a_fresh_texel_in_declaration_order():
    layout = material(
        "uniform float w[6]; uniform vec3 v[2]; uniform float a; uniform vec2 b;"
    ).run_layout
    assert layout.scalars == (("a", "float", 0, 0), ("b", "vec2", 0, 1))
    assert layout.arrays == (("w", "float", 6, 1, 4), ("v", "vec3", 2, 3, 1))
    assert layout.texels == 5


def test_an_array_of_one_is_still_an_array():
    layout = material("uniform float px[1];", "return vec4(px[0]);").run_layout
    assert (layout.scalars, layout.arrays) == ((), (("px", "float", 1, 0, 4),))


@pytest.mark.parametrize("gltype", ["ivec3", "ivec4", "uvec3", "uvec4", "mat2", "mat3", "mat4"])
def test_arrays_of_whole_texel_types_are_refused(gltype):
    assert material(f"uniform {gltype} px[2];").run_layout is None


def test_a_block_may_have_64_texels_and_no_more():
    assert material("uniform float px[256];").run_layout.texels == 64
    assert material("uniform float px[257];").run_layout is None
    assert material("".join(f"uniform vec4 u{i};" for i in range(64))).run_layout.texels == 64
    assert material("".join(f"uniform vec4 u{i};" for i in range(65))).run_layout is None


def test_a_material_with_no_uniform_has_a_block_of_nothing_and_a_loader_that_loads_nothing():
    program = material()
    layout = program.run_layout
    assert (layout.texels, layout.scalars, layout.arrays) == (0, (), ())
    assert layout.include.endswith("#line 1 0\nvoid kiln_load_uniforms() {\n}\n")
    block = layout.pack(values(program))
    assert block.dtype == np.float32 and block.shape == (0,)


def test_the_layout_is_built_once_and_may_be_set_to_none():
    program = material("uniform float a;")
    assert program.run_layout is program.run_layout
    program.run_layout = None
    assert program.run_layout is None


# ---- pack ----


def test_pack_puts_each_value_where_the_layout_says():
    program = material("uniform float a; uniform vec3 v; uniform vec2 w; uniform vec4 q;")
    block = program.run_layout.pack(
        values(program, a=f4(1), v=f4(2, 3, 4), w=f4(5, 6), q=f4(7, 8, 9, 10))
    )
    assert block.dtype == np.float32
    assert block.tolist() == [1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10]


def test_pack_stores_the_halves_of_an_int_and_they_recombine_to_its_bits():
    program = material("uniform int a; uniform int b; uniform int c; uniform uint d;")
    block = program.run_layout.pack(
        values(program, a=i4(-1), b=i4(-(2**31)), c=i4(2**31 - 1), d=u4(2**32 - 1))
    )
    assert block.tolist() == [65535, 65535, 0, 32768, 65535, 32767, 65535, 65535]
    lo, hi = block[0::2].astype(np.uint32), block[1::2].astype(np.uint32)
    assert (lo + hi * 65536).tolist() == [0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0xFFFFFFFF]


def test_pack_stores_a_bool_as_zero_or_one_and_any_nonzero_int_as_one():
    program = material("uniform bool a; uniform bool b; uniform bvec3 c; uniform bvec2 d;")
    block = program.run_layout.pack(values(program, a=i4(1), b=i4(0), c=i4(5, 0, -3), d=i4(0, 2)))
    # a and b share texel 0; c (3 components) and d (2) each start the next texel
    assert block.tolist() == [1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0]


def test_pack_restrides_a_matrix_by_column_a_texel_each():
    program = material("uniform mat3 big; uniform mat2 small;")
    block = program.run_layout.pack(
        values(program, big=f4(1, 2, 3, 4, 5, 6, 7, 8, 9), small=f4(10, 11, 12, 13))
    )
    assert block.tolist() == [1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 0, 0, 12, 13, 0, 0]


def test_pack_stores_the_halves_of_the_wide_int_types_in_two_texels():
    program = material("uniform ivec3 a; uniform uvec4 b; uniform ivec2 c;")
    block = program.run_layout.pack(
        values(program, a=i4(1, -1, 65537), b=u4(1, 2, 3, 2**32 - 1), c=i4(7, 65536))
    )
    assert block.tolist() == [
        *[1, 0, 65535, 65535], *[1, 1, 0, 0],  # a: x, y halves; z halves
        *[1, 0, 2, 0], *[3, 0, 65535, 65535],  # b: x, y; z, w
        *[7, 0, 0, 1],  # c: x halves, y halves
    ]  # fmt: skip


def test_pack_puts_array_elements_by_texel_and_a_short_array_is_zero_padded():
    program = material(
        "uniform float f[6]; uniform vec2 v[3]; uniform vec3 w[2]; uniform int n[3];"
        "uniform ivec2 p[2]; uniform bool b[5];"
    )
    block = program.run_layout.pack(
        values(
            program,
            f=f4(1, 2, 3),
            v=f4(1, 2, 3, 4, 5, 6),
            w=f4(1, 2, 3, 4, 5, 6),
            n=i4(1, -1, 65536),
            p=i4(1, 65536),
            b=i4(1, 0, 1, 1, 7),
        )
    )
    assert block.tolist() == [
        *[1, 2, 3, 0], *[0, 0, 0, 0],  # f: 4 a texel, the 3 given then zeros
        *[1, 2, 3, 4], *[5, 6, 0, 0],  # v: 2 a texel
        *[1, 2, 3, 0], *[4, 5, 6, 0],  # w: 1 a texel
        *[1, 0, 65535, 65535], *[0, 1, 0, 0],  # n: 2 a texel, halves
        *[1, 0, 0, 1],  # p[0]: x halves, y halves
        *[0, 0, 0, 0],  # p[1] not given
        *[1, 0, 1, 1], *[1, 0, 0, 0],  # b
    ]  # fmt: skip


def test_pack_gives_zeros_for_a_uniform_never_set_and_never_reuses_a_block():
    program = material("uniform float a; uniform int n; uniform float px[3];")
    layout = program.run_layout
    state = values(program)
    assert layout.pack(state).tolist() == [0.0] * 8
    state.values["a"] = f4(5)
    state.values["px"] = f4(1, 2)
    first = layout.pack(state)
    assert first.tolist() == [5, 0, 0, 0, 1, 2, 0, 0]
    state.values["a"] = f4(6)
    second = layout.pack(state)
    assert second.tolist() == [6, 0, 0, 0, 1, 2, 0, 0]
    assert first[0] == 5  # the earlier block is its own array


# ---- the rewritten include ----

LOADER = "#line 1 0\nvoid kiln_load_uniforms() {"


def test_the_include_of_a_material_is_what_it_always_was():
    program = material("uniform float fade;", "return m.color * fade;")
    undefine = "".join(f"#undef {macro}\n" for macro in SHADER_MACROS)
    assert program.include == (
        f"\n{undefine}#line 1 1\n"
        "uniform float fade;\n"
        "vec4 shade(Material m) {\n"
        "    return m.color * fade;\n"
        "}\n"
        "\n"
    )
    plain = program.include
    assert program.run_layout is not None
    assert program.include == plain  # building the run's include leaves this one alone


def test_the_run_include_keeps_every_line_of_the_users_code_in_place():
    source = (
        "uniform float fade;\n"  # 1
        "uniform float a, b[4], c;\n"  # 2
        "uniform lowp vec2 px[96];\n"  # 3
        "uniform float\n"  # 4
        "    multi,\n"  # 5
        "    names;\n"  # 6
        "vec4 shade(Material m) {\n"  # 7
        "    float v = px[0].x;\n"  # 8
        "    return vec4(a + c + multi, names, fade, v);\n"  # 9
        "}\n"  # 10
    )
    layout = _Program(source).run_layout
    assert user_lines(layout.include) == [
        "float fade;",
        "float a; float c;",
        "",
        "float multi; float names;",
        "",
        "",
        "vec4 shade(Material m) {",
        "    float v = kiln_at_px(0).x;",
        "    return vec4(a + c + multi, names, fade, v);",
        "}",
        "",
    ]
    assert len(user_lines(layout.include)) == len(source.split("\n"))


def test_array_uses_are_rewritten_with_nesting_and_across_lines_but_a_field_is_not():
    program = material(
        "uniform float px[8]; uniform int idx[4]; uniform float uv[2];",
        "float q[3];\n"
        "    float a = px[idx[i] + f(q[2])];\n"
        "    float b = px [\n"
        "        i + 1\n"
        "    ] + m.uv[0] + uv[1] + px[px[0] > 0.0 ? 1 : 2];\n"
        "    return m.color;",
    )
    lines = user_lines(program.run_layout.include)
    assert lines[0].strip() == "" and lines[1] == "vec4 shade(Material m) {"
    assert lines[2:] == [
        "    float q[3];",
        "    float a = kiln_at_px(kiln_at_idx(i) + f(q[2]));",
        "    float b = kiln_at_px (",
        "        i + 1",
        "    ) + m.uv[0] + kiln_at_uv(1) + kiln_at_px(kiln_at_px(0) > 0.0 ? 1 : 2);",
        "    return m.color;",
        "}",
        "",
    ]


def test_kilns_accessors_come_before_the_users_code_and_the_loader_after_it():
    include = material("uniform float px[8]; uniform float a;").run_layout.include
    accessor = include.index("float kiln_at_px(int i)")
    assert accessor < include.index("#line 1 1\n") < include.index("vec4 shade(")
    assert (
        include.index("vec4 shade(")
        < include.index("#line 1 0\n")
        < include.index("void kiln_load_uniforms()")
    )
    assert include.endswith("}\n")
    assert "kiln_at_px(uint i) { return kiln_at_px(int(i)); }" in include


def test_an_accessor_is_named_apart_from_the_names_kiln_uses():
    # A uniform array may be called size, time or color: kiln_size and its kin exist.
    include = material("uniform float size[4]; uniform float time[2];").run_layout.include
    assert "kiln_at_size(int i)" in include and "kiln_at_time(int i)" in include


@pytest.mark.parametrize(
    ("gltype", "load"),
    [
        ("float", "u = kiln_t0.x;"),
        ("vec2", "u = kiln_t0.xy;"),
        ("vec3", "u = kiln_t0.xyz;"),
        ("vec4", "u = kiln_t0.xyzw;"),
        ("bool", "u = kiln_t0.x != 0.0;"),
        ("bvec2", "u = notEqual(kiln_t0.xy, vec2(0.0));"),
        ("bvec3", "u = notEqual(kiln_t0.xyz, vec3(0.0));"),
        ("bvec4", "u = notEqual(kiln_t0.xyzw, vec4(0.0));"),
        ("int", "u = int(kiln_u32(kiln_t0.xy));"),
        ("uint", "u = kiln_u32(kiln_t0.xy);"),
        ("ivec2", "u = ivec2(int(kiln_u32(kiln_t0.xy)), int(kiln_u32(kiln_t0.zw)));"),
        ("uvec2", "u = uvec2(kiln_u32(kiln_t0.xy), kiln_u32(kiln_t0.zw));"),
        (
            "ivec3",
            "u = ivec3(int(kiln_u32(kiln_t0.xy)), int(kiln_u32(kiln_t0.zw)),"
            " int(kiln_u32(kiln_t1.xy)));",
        ),
        (
            "ivec4",
            "u = ivec4(int(kiln_u32(kiln_t0.xy)), int(kiln_u32(kiln_t0.zw)),"
            " int(kiln_u32(kiln_t1.xy)), int(kiln_u32(kiln_t1.zw)));",
        ),
        (
            "uvec3",
            "u = uvec3(kiln_u32(kiln_t0.xy), kiln_u32(kiln_t0.zw), kiln_u32(kiln_t1.xy));",
        ),
        (
            "uvec4",
            "u = uvec4(kiln_u32(kiln_t0.xy), kiln_u32(kiln_t0.zw),"
            " kiln_u32(kiln_t1.xy), kiln_u32(kiln_t1.zw));",
        ),
        ("mat2", "u = mat2(kiln_t0.xy, kiln_t1.xy);"),
        ("mat3", "u = mat3(kiln_t0.xyz, kiln_t1.xyz, kiln_t2.xyz);"),
        ("mat4", "u = mat4(kiln_t0.xyzw, kiln_t1.xyzw, kiln_t2.xyzw, kiln_t3.xyzw);"),
    ],
)
def test_the_loader_assigns_each_uniform_from_its_texels(gltype, load):
    include = material(f"uniform {gltype} u;").run_layout.include
    assert user_lines(include)[0] == f"{gltype} u;"
    loader = include.split(LOADER)[1]
    assert f"    {load}\n" in loader
    assert loader.count(" = ") == loader.count("kiln_block(") + 1  # a fetch each texel, one load


def test_the_loader_fetches_each_texel_once_and_loads_every_non_array_uniform():
    include = material(
        "uniform float a; uniform vec2 b; uniform int n; uniform float px[4];"
        "uniform vec4 c; uniform bool on;"
    ).run_layout.include
    loader = include.split(LOADER)[1]
    assert loader == (
        "\n    vec4 kiln_t0 = kiln_block(0);\n"
        "    vec4 kiln_t1 = kiln_block(1);\n"
        "    vec4 kiln_t2 = kiln_block(2);\n"
        "    vec4 kiln_t3 = kiln_block(3);\n"
        "    a = kiln_t0.x;\n"
        "    b = kiln_t0.yz;\n"
        "    n = int(kiln_u32(kiln_t1.xy));\n"
        "    c = kiln_t2.xyzw;\n"
        "    on = kiln_t3.x != 0.0;\n"
        "}\n"
    )


@pytest.mark.parametrize(
    ("gltype", "accessor"),
    [
        ("float", "float kiln_at_px(int i) { vec4 t = kiln_block(0 + i / 4); return t[i % 4]; }"),
        (
            "bool",
            "bool kiln_at_px(int i) { vec4 t = kiln_block(0 + i / 4); return t[i % 4] != 0.0; }",
        ),
        (
            "vec2",
            "vec2 kiln_at_px(int i) { vec4 t = kiln_block(0 + i / 2);"
            " return (i % 2 == 0) ? (t.xy) : (t.zw); }",
        ),
        (
            "int",
            "int kiln_at_px(int i) { vec4 t = kiln_block(0 + i / 2);"
            " return (i % 2 == 0) ? (int(kiln_u32(t.xy))) : (int(kiln_u32(t.zw))); }",
        ),
        ("vec3", "vec3 kiln_at_px(int i) { vec4 t = kiln_block(0 + i / 1); return t.xyz; }"),
        ("vec4", "vec4 kiln_at_px(int i) { vec4 t = kiln_block(0 + i / 1); return t.xyzw; }"),
        (
            "ivec2",
            "ivec2 kiln_at_px(int i) { vec4 t = kiln_block(0 + i / 1);"
            " return ivec2(int(kiln_u32(t.xy)), int(kiln_u32(t.zw))); }",
        ),
        (
            "bvec2",
            "bvec2 kiln_at_px(int i) { vec4 t = kiln_block(0 + i / 2);"
            " return (i % 2 == 0) ? (notEqual(t.xy, vec2(0.0))) : (notEqual(t.zw, vec2(0.0))); }",
        ),
    ],
)
def test_an_array_accessor_reads_its_element_from_the_block(gltype, accessor):
    include = material(f"uniform {gltype} px[4];").run_layout.include
    assert f"{accessor}\n" in include
    assert user_lines(include)[0] == ""  # the declaration is gone


def test_what_the_parser_skips_stays_a_uniform_and_is_never_rewritten():
    program = _Program(
        "uniform sampler2D photo;\n"
        "uniform float k = 2.0;\n"
        "uniform float[4] x;\n"
        "uniform float a;\n"
        "vec4 shade(Material m) { return texture(photo, m.uv) * k * a + x[1]; }\n"
    )
    lines = user_lines(program.run_layout.include)
    assert lines[0].startswith("uniform sampler2D photo;")
    assert "uniform vec4 kiln_rect_photo;" in lines[0]  # the sampler's rect still declared
    assert lines[1:4] == ["uniform float k = 2.0;", "uniform float[4] x;", "float a;"]
    assert "* k * a + x[1];" in lines[4]
    assert program.run_layout.scalars == (("a", "float", 0, 0),)


# ---- the refusal rules: a material the rewrite doesn't recognise draws as it always has ----

DECLARED = "uniform float fade; uniform float a, b, c; uniform float px[4];\n"


@pytest.mark.parametrize(
    ("top", "body"),
    [
        ("float f(float v[4]) { return v[0]; }", "return vec4(f(px));"),
        ("", "return vec4(float(px.length()));"),
        ("#define FIRST px[0]", "return vec4(FIRST);"),
        ("#define FIRST \\\n    (1.0 + \\\n    px[0])", "return vec4(FIRST);"),
        ("", "float px[2]; return m.color;"),
        ("", "float w, px[2]; return m.color;"),
        ("float g(float px[2]) { return px[0]; }", "return m.color;"),
        ("struct S { float px[2]; };", "return m.color;"),
        ("uniform float fade;", "return m.color;"),
        ("float k = fade * 2.0;", "return vec4(k);"),
        ("float k = helper();", "return vec4(k);"),
        ("float k = 1.0, j = fade;", "return vec4(k);"),
        ("#define SOME_MACRO 3.0\nfloat k = SOME_MACRO;", "return vec4(k);"),
        ("vec2 k = vec2(fade, 1.0);", "return vec4(k, 0.0, 1.0);"),
        ("uniform float p, q = 2.0;", "return m.color;"),
        ("uniform float q = 2.0, p;", "return m.color;"),
    ],
    ids=[
        "array passed whole",
        "array length()",
        "array in a define",
        "array in a define continuation",
        "array redeclared",
        "array as a later declarator",
        "array as a parameter",
        "array as a struct field",
        "second uniform declaration",
        "global initializer reads a uniform",
        "global initializer calls a function",
        "later global initializer reads a uniform",
        "global initializer reads a macro",
        "global initializer reads a uniform in a constructor",
        "mixed declaration, skipped last",
        "mixed declaration, skipped first",
    ],
)
def test_a_material_the_rewrite_doesnt_recognise_has_no_run_layout(top, body):
    program = _Program(DECLARED + top + "\nvec4 shade(Material m) {\n    " + body + "\n}\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert program.run_layout is None
    assert program.include.startswith("\n#undef")  # the plain include is still there


@pytest.mark.parametrize(
    ("top", "body"),
    [
        ("", "return vec4(fade);"),
        ("float f(float x, float y, float z) { return x + y + z; }", "return vec4(f(a, fade, b));"),
        ("", "float x = c > 0.0 ? a : fade; return vec4(x);"),
        ("", "float fade2; if (a > 0.0) return m.color; else fade2 = 1.0; return vec4(fade2);"),
        ("", "if (a > 0.0) return m.color; else fade = 1.0; return vec4(fade);"),
        ("struct S { float fade2; };", "S s; return vec4(s.fade2);"),
        ("struct S { float v; };", "S fade_s; fade_s.v = fade; return vec4(fade_s.v);"),
        ("", "return vec4(m.uv.x, m.fade, px[1], px[int(a)]);"),
        ("float seed = 0.5;", "return vec4(seed);"),
        ("vec2 o = vec2(1.0, 2.0);", "return vec4(o, 0.0, 1.0);"),
        ("float a2 = 1.0, b2 = 2.0;", "return vec4(a2 + b2);"),
        ("float w[2] = float[2](1.0, 2.0);", "return vec4(w[0]);"),
        ("bool on = true;", "return on ? m.color : vec4(0.0);"),
        ("const float K = fade_k() * 2.0;\nfloat fade_k() { return 1.0; }", "return vec4(K);"),
        ("const float K = 2.0 * 3.0;", "return vec4(K);"),
        ("#define SOME_MACRO 3.0\nconst float K = SOME_MACRO;", "return vec4(K);"),
        ("#define TWICE fade * 2.0", "return vec4(TWICE);"),
        ("float helper() { float k = fade; return k; }", "return vec4(helper());"),
        ("", "float fade = 1.0; return vec4(fade);"),
        ("", "float a, fade; return vec4(fade);"),
        ("", "float a = 1.0, fade = 2.0; return vec4(fade);"),
        ("", "const float fade = 1.0; return vec4(fade);"),
        ("", "for (float fade = 0.0; fade < 1.0; fade += 0.1) {} return m.color;"),
        ("float g(float fade) { return fade; }", "return vec4(g(1.0));"),
        ("float g(float a, in float fade) { return fade; }", "return vec4(g(1.0, 2.0));"),
        ("struct S { float fade; };", "return m.color;"),
        ("struct S { float a; vec2 fade; };", "return m.color;"),
    ],
    ids=[
        "return",
        "call argument",
        "ternary",
        "else, a name that only starts with the uniform's",
        "else assigning the uniform",
        "field of a similar name",
        "variable of a similar name",
        "field of the uniform's name, and array reads",
        "global of a literal",
        "global constructor of literals",
        "globals of literals",
        "global array of literals",
        "global bool",
        "const global with a call",
        "const global",
        "const global with a macro",
        "macro reading a scalar uniform",
        "local in a function that reads a uniform",
        "a local hides a scalar uniform",
        "a later declarator hides a scalar uniform",
        "a later declarator with initializer hides a scalar uniform",
        "a const local hides a scalar uniform",
        "a loop variable hides a scalar uniform",
        "a parameter hides a scalar uniform",
        "a later parameter hides a scalar uniform",
        "a struct field hides a scalar uniform",
        "a later struct field hides a scalar uniform",
    ],
)
def test_ordinary_uses_of_a_uniform_do_not_stop_a_material_having_a_run_layout(top, body):
    program = _Program(DECLARED + top + "\nvec4 shade(Material m) {\n    " + body + "\n}\n")
    assert program.run_layout is not None
