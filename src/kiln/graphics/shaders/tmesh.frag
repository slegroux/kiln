#version 330 core

// texel * interpolated vertex colour, output premultiplied like the other
// shaders. No edge coverage: mesh triangles are not anti-aliased.
// BlendMode.DISABLED writes the colour as is. The colour goes through
// shade() (the material hook) first, with the mesh's texture coordinates
// as Material.uv.

uniform int kiln_blend_disabled;  // 1 for BlendMode.DISABLED
uniform sampler2D kiln_texture;   // straight alpha (or premultiplied); 1x1 white when untextured
uniform float kiln_pixel_ratio;   // target pixels per point (Material.position)
uniform vec2 kiln_size;           // logical viewport size in points (Material.position)

in vec2 v_uv;
in vec4 v_color;
flat in vec2 v_uv_max;
flat in float v_flags;  // 1: premultiplied colour, + 2: rows stored bottom first (an Fbo's)

layout (location = 0) out vec4 out_color;

// --- material hook (item 4): struct Material and kiln_shade(); shade() is at the end ---
#include "kiln_material"
// --- end material hook ---

void main() {
    // The texture's pixels may sit in the corner of a larger pooled image:
    // clamping to their edge texel centres is clamp_to_edge for them. A
    // negative v_uv_max marks an image of exactly the texture's size (wrapping
    // or mipmapped), where the sampler does the clamping or wrapping itself.
    // A select, not a branch, so the mip derivatives stay valid.
    vec2 half_texel = 0.5 / vec2(textureSize(kiln_texture, 0));
    vec2 uv = v_uv_max.x < 0.0 ? v_uv : clamp(v_uv, half_texel, v_uv_max);
    vec4 texel = texture(kiln_texture, uv);
    int flags = int(v_flags + 0.5);
    // An Fbo's premultiplied pixels back to straight alpha, as in tex.frag.
    if ((flags & 1) != 0 && kiln_blend_disabled == 0) {
        texel = texel.a > 0.0 ? vec4(texel.rgb / texel.a, texel.a) : vec4(0.0);
    }
    // Material.uv: the mesh's texture coordinates over the texture's own
    // pixels, (0, 0) at its top-left, as in tex.frag (0 when untextured).
    vec2 pixels_uv = v_uv_max.x < 0.0 ? v_uv : v_uv / (v_uv_max + half_texel);
    pixels_uv.y = (flags & 2) != 0 ? 1.0 - pixels_uv.y : pixels_uv.y;
    vec4 c = kiln_shade(texel * v_color, pixels_uv);
    if (kiln_blend_disabled != 0) {
        out_color = c;
        return;
    }
    out_color = vec4(c.rgb * c.a, c.a);
}

// --- material hook (item 4): shade(), built in or the user's. It comes after main(), so
// nothing in the material (its #defines, say) can change Kiln's code above. ---
#include "kiln_shade"
