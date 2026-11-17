"""Shader materials, checked before any GPU: unsupported lookups, sampler rules, names.

Kiln refuses, at load and on the user's line, anything that would silently
read the wrong pixels of a material's texture (see Shader, "texture lookups").
"""

import re

import pytest

import kiln
from kiln.graphics.shader import _reserved_names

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
