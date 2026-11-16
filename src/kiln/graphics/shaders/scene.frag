#version 330 core

// A primitive's colour (or its texture times the tint) lit by the block's one directional
// light, premultiplied like every built-in fragment shader. The colours are lit as they are
// stored, in the same encoding the 2D shapes blend in, so a surface at 60 degrees to the
// light is half as bright as one facing it.
//   lit = colour * light colour * (ambient + (1 - ambient) * lambert) + highlight

#define SHININESS 32.0
#define HIGHLIGHT 0.3  // the Blinn-Phong highlight's strength: modest, white-ish

uniform int kiln_lit;             // 0: flat colour
uniform vec3 kiln_eye;            // the camera's position
uniform vec3 kiln_light_dir;      // the unit vector the light travels along
uniform vec3 kiln_light_color;
uniform float kiln_ambient;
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

layout(location = 0) out vec4 out_color;

void main() {
    // A mesh without normals is shaded flat: the triangle's own normal, from the world
    // position's derivatives. It faces the viewer, which is the side that shows.
    vec3 derived = cross(dFdx(v_world), dFdy(v_world));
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
    if (base.a <= 0.0) {
        discard;  // nothing to show, so nothing to hide what is drawn behind it later
    }
    vec3 rgb = base.rgb;
    if (kiln_lit != 0) {
        vec3 n = kiln_flat_normals != 0 ? normalize(derived) : normalize(v_normal);
        // v_normal is the model's front side. A mirrored model winds its front side clockwise,
        // so the back side is the one gl_FrontFacing reports as front.
        // A derived normal already faces the viewer: it is never flipped.
        if (kiln_two_sided != 0 && kiln_flat_normals == 0 && gl_FrontFacing == (kiln_mirrored != 0)) {
            n = -n;
        }
        vec3 to_light = -kiln_light_dir;
        float lambert = max(dot(n, to_light), 0.0);
        vec3 half_way = normalize(to_light + normalize(kiln_eye - v_world));
        float highlight = lambert > 0.0 ? pow(max(dot(n, half_way), 0.0), SHININESS) : 0.0;
        rgb = rgb * kiln_light_color * (kiln_ambient + (1.0 - kiln_ambient) * lambert)
            + kiln_light_color * (HIGHLIGHT * highlight);
    }
    out_color = vec4(rgb * base.a, base.a);
}
