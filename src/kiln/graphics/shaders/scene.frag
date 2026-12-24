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

#include "kiln_scene_surface"
#ifdef KILN_SHADOWS
#include "kiln_shadow"
#endif

layout(location = 0) out vec4 out_color;

void main() {
    vec3 derived = cross(dFdx(v_world), dFdy(v_world));
    vec4 base = kiln_surface_color();
    if (base.a <= 0.0) {
        discard;  // nothing to show, so nothing to hide what is drawn behind it later
    }
    vec3 rgb = base.rgb;
    if (kiln_lit != 0) {
        vec3 n = kiln_surface_normal(derived);
        vec3 to_light = -kiln_light_dir;
        float lambert = max(dot(n, to_light), 0.0);
        vec3 half_way = normalize(to_light + normalize(kiln_eye - v_world));
#ifdef KILN_SHADOWS
        lambert *= kiln_shadow(v_world, normalize(derived));
#endif
        float highlight = lambert > 0.0 ? pow(max(dot(n, half_way), 0.0), SHININESS) : 0.0;
#ifdef KILN_SHADOWS
        highlight *= min(lambert * 4.0, 1.0);  // no shine in the shade
#endif
        rgb = rgb * kiln_light_color * (kiln_ambient + (1.0 - kiln_ambient) * lambert)
            + kiln_light_color * (HIGHLIGHT * highlight);
    }
    out_color = vec4(rgb * base.a, base.a);
}
