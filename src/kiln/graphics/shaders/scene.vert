#version 330 core

// One instance of a primitive per 3D draw. The 20-float record (16 floats of
// column-major model matrix, then the straight RGBA fill) is read from
// kiln_records, 5 rgba32f texels per record, the same layout sdf.vert reads:
//   texels 0-3: the model matrix's columns    texel 4: r g b a

#include "kiln_kinds"

uniform mat4 kiln_view_projection;  // world to clip space, for the current block's camera
uniform int kiln_base;              // record index of this draw's first instance
uniform sampler2D kiln_records;     // RECORDS_PER_ROW records per row
uniform float kiln_point_size;      // a Vbo's POINTS, in pixels

layout(location = 0) in vec3 in_position;  // unit shape space
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
#ifdef KILN_VBO  // the program of a Vbo's draws, compiled with this defined
layout(location = 3) in vec4 in_color;     // unorm8x4, straight alpha
#endif

invariant gl_Position;  // the depths drawn first and the shading must agree to the bit

out vec3 v_normal;  // world space, not unit length
out vec3 v_world;   // world position, for the highlight
out vec2 v_uv;
out vec4 v_vertex_color;
flat out vec4 v_color;

void main() {
    int index = gl_InstanceID + kiln_base;
    ivec2 first = ivec2((index % RECORDS_PER_ROW) * 5, index / RECORDS_PER_ROW);
    mat4 model = mat4(
        texelFetch(kiln_records, first, 0),
        texelFetch(kiln_records, first + ivec2(1, 0), 0),
        texelFetch(kiln_records, first + ivec2(2, 0), 0),
        texelFetch(kiln_records, first + ivec2(3, 0), 0)
    );
    v_color = texelFetch(kiln_records, first + ivec2(4, 0), 0);
    // The normal matrix, the inverse transpose of the model's upper 3x3 m, is the matrix of
    // cofactors over det(m): the columns (c1 x c2, c2 x c0, c0 x c1) times 1 / det. Its
    // direction is all lighting needs, so skip the inverse and keep the sign of det (a
    // mirrored model would turn the normals inward). Correct under non-uniform scale.
    mat3 m = mat3(model);
    vec3 cofactor = cross(m[1], m[2]) * in_normal.x
        + cross(m[2], m[0]) * in_normal.y
        + cross(m[0], m[1]) * in_normal.z;
    v_normal = dot(m[0], cross(m[1], m[2])) < 0.0 ? -cofactor : cofactor;
    vec4 world = model * vec4(in_position, 1.0);
    v_world = world.xyz;
    v_uv = in_uv;
#ifdef KILN_VBO
    v_vertex_color = in_color;
#else
    v_vertex_color = vec4(1.0);
#endif
    gl_PointSize = kiln_point_size;
    gl_Position = kiln_view_projection * world;
}
