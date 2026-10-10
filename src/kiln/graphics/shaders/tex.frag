#version 330 core

// A textured quad: the texel times the tint (the current colour) times the
// quad's edge coverage, output premultiplied like sdf.frag and mesh.frag.
// Coverage is the overlap of the pixel with the quad along each axis, so a
// quad on whole pixels covers its pixels exactly (1 inside, 0 in the fringe
// tex.vert adds) and rotated or fractional edges are anti-aliased.
// Under BlendMode.DISABLED the tinted texel is written as is wherever the
// quad covers at least half the pixel, as for the other shapes.
// The tinted texel goes through shade() (the material hook) before coverage.

uniform int kiln_blend_disabled;  // 1 for BlendMode.DISABLED
uniform int kiln_premultiplied;   // 1: kiln_texture holds premultiplied colour (an Fbo's)
uniform int kiln_bottom_up;       // 1: its rows are stored bottom first (an Fbo's); for Material.uv
uniform sampler2D kiln_texture;   // straight alpha, or premultiplied (kiln_premultiplied)
uniform float kiln_pixel_ratio;   // target pixels per point (Material.position)
uniform vec2 kiln_size;           // logical viewport size in points (Material.position)

in vec2 v_uv;
in vec2 v_offset;
flat in vec2 v_half_px;
flat in vec2 v_px;
flat in vec2 v_uv_max;
flat in vec4 v_color;

layout (location = 0) out vec4 out_color;

// --- material hook (item 4): struct Material and kiln_shade(); shade() is at the end ---
#include "kiln_material"
// --- end material hook ---

void main() {
    // Overlap of the pixel [x - 0.5, x + 0.5] with the quad [-hw, hw], per axis.
    vec2 x = abs(v_offset) * v_px;
    vec2 overlap = clamp(min(x + 0.5, v_half_px) - max(x - 0.5, -v_half_px), 0.0, 1.0);
    float coverage = overlap.x * overlap.y;
    // The texture's pixels may sit in the corner of a larger pooled image:
    // clamping to their edge texel centres is clamp_to_edge for them. A
    // negative v_uv_max marks an image of exactly the texture's size (wrapping
    // or mipmapped), where the sampler does the clamping or wrapping itself.
    vec2 half_texel = 0.5 / vec2(textureSize(kiln_texture, 0));
    vec2 uv = v_uv_max.x < 0.0 ? v_uv : clamp(v_uv, half_texel, v_uv_max);
    vec4 texel = texture(kiln_texture, uv);
    // An Fbo's pixels are premultiplied (blending stored colour times alpha):
    // back to straight alpha, so they tint and blend like an image's. DISABLED
    // copies texels as they are, so data passes read back what they wrote.
    if (kiln_premultiplied != 0 && kiln_blend_disabled == 0) {
        texel = texel.a > 0.0 ? vec4(texel.rgb / texel.a, texel.a) : vec4(0.0);
    }
    texel *= v_color;
    // Material.uv: the texture coordinates over the texture's own pixels,
    // (0, 0) at its top-left texel's corner and (1, 1) at the bottom-right's.
    // An exact image's uv already is that, upside down for an Fbo's.
    vec2 pixels_uv = v_uv_max.x < 0.0 ? v_uv : v_uv / (v_uv_max + half_texel);
    pixels_uv.y = kiln_bottom_up != 0 ? 1.0 - pixels_uv.y : pixels_uv.y;
    if (kiln_blend_disabled != 0) {
        if (coverage < 0.5) {
            discard;
        }
        out_color = kiln_shade(texel, pixels_uv);
        return;
    }
    if (coverage <= 0.0) {
        discard;
    }
    vec4 c = kiln_shade(texel, pixels_uv);
    float a = c.a * coverage;
    out_color = vec4(c.rgb * a, a);
}

// --- material hook (item 4): shade(), built in or the user's. It comes after main(), so
// nothing in the material (its #defines, say) can change Kiln's code above. ---
#include "kiln_shade"
