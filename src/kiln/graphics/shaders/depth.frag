#version 330 core

// How far a 3D shape is from the light, for its shadow (see shadow.glsl).

#include "kiln_scene_surface"

layout(location = 0) out float out_depth;

void main() {
    if (kiln_surface_color().a < 0.5) {
        discard;  // what is mostly see-through casts no shadow
    }
    out_depth = gl_FragCoord.z;
}
