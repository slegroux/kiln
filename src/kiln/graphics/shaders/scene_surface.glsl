// What every fragment shader of a 3D shape reads: its colour and its normal.

uniform int kiln_two_sided;       // 1: lit on whichever side faces the viewer (a plane, a mesh)
uniform int kiln_mirrored;        // 1: the model mirrors, so its triangles wind the other way
uniform int kiln_textured;        // 1: kiln_texture times the colour
uniform int kiln_premultiplied;   // 1: kiln_texture holds premultiplied colour (an Fbo's)
uniform vec4 kiln_uv;             // the texture's pixels in its pooled image: u0 v0 u1 v1
uniform vec2 kiln_uv_max;         // the last texel centre of those pixels (negative: exact image)
uniform int kiln_flat_normals;    // 1: the surface normal comes from the screen derivatives
uniform int kiln_vertex_colors;   // 1: the colour is also multiplied by the vertex's
uniform int kiln_v_up;            // 1: v runs up (the primitives'); 0: down, a mesh's v = 0 is the top
uniform sampler2D kiln_texture;

in vec3 v_normal;
in vec3 v_world;
in vec2 v_uv;
in vec4 v_vertex_color;
flat in vec4 v_color;

// The colour with straight alpha, as stored (not linear light). Call it before any discard.
vec4 kiln_surface_color() {
    vec4 base = v_color;
    if (kiln_vertex_colors != 0) {
        base *= v_vertex_color;
    }
    if (kiln_textured != 0) {
        // The primitives' v runs up and the image's rows run down; a mesh's v already runs down.
        vec2 uv = vec2(v_uv.x, kiln_v_up != 0 ? 1.0 - v_uv.y : v_uv.y)
            * (kiln_uv.zw - kiln_uv.xy) + kiln_uv.xy;
        vec2 half_texel = 0.5 / vec2(textureSize(kiln_texture, 0));
        if (kiln_uv_max.x >= 0.0) {
            uv = clamp(uv, half_texel, kiln_uv_max);
        }
        vec4 texel = texture(kiln_texture, uv);
        if (kiln_premultiplied != 0) {
            texel = texel.a > 0.0 ? vec4(texel.rgb / texel.a, texel.a) : vec4(0.0);
        }
        base *= texel;
    }
    return base;
}

// The unit normal, given the triangle's own (``cross(dFdx(v_world), dFdy(v_world))``), which
// shades a mesh without normals and always faces the viewer, so it is never flipped.
vec3 kiln_surface_normal(vec3 derived) {
    vec3 n = kiln_flat_normals != 0 ? normalize(derived) : normalize(v_normal);
    // v_normal is the model's front side. A mirrored model winds its front side clockwise,
    // so the back side is the one gl_FrontFacing reports as front.
    if (kiln_two_sided != 0 && kiln_flat_normals == 0 && gl_FrontFacing == (kiln_mirrored != 0)) {
        n = -n;
    }
    return n;
}
