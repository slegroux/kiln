#version 330 core

// texel * interpolated vertex colour, output premultiplied like the other
// shaders. No edge coverage: mesh triangles are not anti-aliased.
// BlendMode.DISABLED writes the colour as is.

uniform int u_blend_disabled;  // 1 for BlendMode.DISABLED
uniform sampler2D u_texture;   // straight alpha; a 1x1 white image when untextured

in vec2 v_uv;
in vec4 v_color;
flat in vec2 v_uv_max;

layout (location = 0) out vec4 out_color;

void main() {
    // The texture's pixels may sit in the corner of a larger pooled image:
    // clamping to their edge texel centres is clamp_to_edge for them. A
    // negative v_uv_max marks an image of exactly the texture's size (wrapping
    // or mipmapped), where the sampler does the clamping or wrapping itself.
    // A select, not a branch, so the mip derivatives stay valid.
    vec2 uv = v_uv_max.x < 0.0
        ? v_uv
        : clamp(v_uv, 0.5 / vec2(textureSize(u_texture, 0)), v_uv_max);
    vec4 c = texture(u_texture, uv) * v_color;
    if (u_blend_disabled != 0) {
        out_color = c;
        return;
    }
    out_color = vec4(c.rgb * c.a, c.a);
}
