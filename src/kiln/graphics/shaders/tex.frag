#version 330 core

// A textured quad: the texel times the tint (the current colour), output
// premultiplied like sdf.frag and mesh.frag. The quad covers its pixels
// fully (hard edges, as in oF), so under BlendMode.DISABLED the coverage
// threshold of the other shaders always passes and the colour is written as is.

uniform int u_blend_disabled;  // 1 for BlendMode.DISABLED
uniform sampler2D u_texture;   // straight alpha

in vec2 v_uv;
flat in vec2 v_uv_max;
flat in vec4 v_color;

layout (location = 0) out vec4 out_color;

void main() {
    // The texture's pixels may sit in the corner of a larger pooled image:
    // clamping to their edge texel centres is clamp_to_edge for them.
    vec2 uv = clamp(v_uv, 0.5 / vec2(textureSize(u_texture, 0)), v_uv_max);
    vec4 c = texture(u_texture, uv) * v_color;
    if (u_blend_disabled != 0) {
        out_color = c;
        return;
    }
    out_color = vec4(c.rgb * c.a, c.a);
}
