#version 330 core

// A textured quad: the texel times the tint (the current colour) times the
// quad's edge coverage, output premultiplied like sdf.frag and mesh.frag.
// Coverage is the overlap of the pixel with the quad along each axis, so a
// quad on whole pixels covers its pixels exactly (1 inside, 0 in the fringe
// tex.vert adds) and rotated or fractional edges are anti-aliased.
// Under BlendMode.DISABLED the tinted texel is written as is wherever the
// quad covers at least half the pixel, as for the other shapes.

uniform int u_blend_disabled;  // 1 for BlendMode.DISABLED
uniform sampler2D u_texture;   // straight alpha

in vec2 v_uv;
in vec2 v_offset;
flat in vec2 v_half_px;
flat in vec2 v_px;
flat in vec2 v_uv_max;
flat in vec4 v_color;

layout (location = 0) out vec4 out_color;

void main() {
    // Overlap of the pixel [x - 0.5, x + 0.5] with the quad [-hw, hw], per axis.
    vec2 x = abs(v_offset) * v_px;
    vec2 overlap = clamp(min(x + 0.5, v_half_px) - max(x - 0.5, -v_half_px), 0.0, 1.0);
    float coverage = overlap.x * overlap.y;
    // The texture's pixels may sit in the corner of a larger pooled image:
    // clamping to their edge texel centres is clamp_to_edge for them. A
    // negative v_uv_max marks an image of exactly the texture's size (wrapping
    // or mipmapped), where the sampler does the clamping or wrapping itself.
    vec2 uv = v_uv_max.x < 0.0
        ? v_uv
        : clamp(v_uv, 0.5 / vec2(textureSize(u_texture, 0)), v_uv_max);
    vec4 c = texture(u_texture, uv) * v_color;
    if (u_blend_disabled != 0) {
        if (coverage < 0.5) {
            discard;
        }
        out_color = c;
        return;
    }
    if (coverage <= 0.0) {
        discard;
    }
    float a = c.a * coverage;
    out_color = vec4(c.rgb * a, a);
}
