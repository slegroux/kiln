#version 330 core

// One instance of a primitive per 3D draw. The 20-float record (16 floats of
// column-major model matrix, then the straight RGBA fill) is read from
// kiln_records, 5 rgba32f texels per record, the same layout sdf.vert reads:
//   texels 0-3: the model matrix's columns    texel 4: r g b a

#include "kiln_kinds"

uniform mat4 kiln_view_projection;  // world to clip space, for the current block's camera
uniform int kiln_base;              // record index of this draw's first instance
uniform sampler2D kiln_records;     // RECORDS_PER_ROW records per row

layout(location = 0) in vec3 in_position;  // unit shape space
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

out vec3 v_normal;  // world space (the lighting item turns this into a proper normal matrix)
out vec2 v_uv;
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
    v_normal = mat3(model) * in_normal;
    v_uv = in_uv;
    gl_Position = kiln_view_projection * model * vec4(in_position, 1.0);
}
