#version 330 core

// How far a 3D shape is: from the light, for its shadow (see shadow.glsl), or ahead of the
// camera, for the corners the room's light doesn't reach (see realistic.frag).

uniform float kiln_solid;  // the alpha a shape needs to count
uniform int kiln_ahead;  // 1: world units ahead of the camera; 0: the depth buffer's 0 to 1

#include "kiln_scene_surface"

layout(location = 0) out float out_depth;

void main() {
    if (kiln_surface_color().a < kiln_solid) {
        discard;  // what is mostly see-through hides no light
    }
    out_depth = kiln_ahead != 0 ? 1.0 / gl_FragCoord.w : gl_FragCoord.z;
}
