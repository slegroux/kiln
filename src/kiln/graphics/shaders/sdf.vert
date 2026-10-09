#version 330 core

// One instance of a unit quad per shape. Instance record (16 floats):
//   [m00 m01 m10 m11 tx ty | cx cy p0 p1 | r g b a | kind stroke_w]
// The 2x3 matrix maps shape-local coordinates to window points:
//   world = (m00 x + m01 y + tx, m10 x + m11 y + ty)

#include "kiln_kinds"

uniform vec2 u_size;  // logical viewport size in points; origin top-left, y down

layout (location = 0) in vec4 i_mat;
layout (location = 1) in vec2 i_translate;
layout (location = 2) in vec4 i_geom;
layout (location = 3) in vec4 i_color;
layout (location = 4) in vec2 i_kind;  // kind, stroke width (0 = fill)

out vec2 v_local;          // fragment position in shape-local units, relative to the centre
flat out vec4 v_geom;
flat out vec4 v_color;
flat out vec2 v_kind;

void main() {
    int kind = int(i_kind.x + 0.5);
    mat2 m = mat2(i_mat.x, i_mat.z, i_mat.y, i_mat.w);

    // Local-space bounding box of the shape, as a centre and half extents.
    vec2 center = i_geom.xy;
    vec2 half_ext = vec2(0.0);
    switch (kind) {
        case KIND_CIRCLE:
            half_ext = vec2(i_geom.z);
            break;
    }

    // Grow by half the stroke plus about one point of anti-aliasing margin,
    // measured along each local axis so scaled shapes keep their margin.
    vec2 margin = 1.0 / max(vec2(length(m[0]), length(m[1])), vec2(1e-6));
    half_ext += max(i_kind.y, 0.0) * 0.5 + margin;

    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    v_local = corner * half_ext;
    vec2 world = m * (center + v_local) + i_translate;
    gl_Position = vec4(world.x / u_size.x * 2.0 - 1.0, 1.0 - world.y / u_size.y * 2.0, 0.0, 1.0);

    v_geom = i_geom;
    v_color = i_color;
    v_kind = i_kind;
}
