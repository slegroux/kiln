#version 330 core

// One instance of a 4-vertex quad per textured draw. The 20-float record
// (layout in renderer.py, "Textured quads") is read from u_records, 5 rgba32f
// texels per record, like sdf.vert:
//   texel 0: m00 m01 m10 m11      texel 1: tx ty x0 y0
//   texel 2: x1 y1 u0 v0          texel 3: u1 v1 r g
//   texel 4: b a u_max v_max

#include "kiln_kinds"

uniform vec2 u_size;          // logical viewport size in points; origin top-left, y down
uniform int u_base;           // record index of this draw's first instance
uniform sampler2D u_records;  // RECORDS_PER_ROW records per row

out vec2 v_uv;
flat out vec2 v_uv_max;  // the last texel centre of the texture's pixels
flat out vec4 v_color;   // the tint, straight alpha

vec4 record_texel(ivec2 first, int i) {
    return texelFetch(u_records, first + ivec2(i, 0), 0);
}

void main() {
    int index = gl_InstanceID + u_base;
    ivec2 first = ivec2((index % RECORDS_PER_ROW) * 5, index / RECORDS_PER_ROW);
    vec4 t0 = record_texel(first, 0);
    vec4 t1 = record_texel(first, 1);
    vec4 t2 = record_texel(first, 2);
    vec4 t3 = record_texel(first, 3);
    vec4 t4 = record_texel(first, 4);

    mat2 m = mat2(t0.x, t0.z, t0.y, t0.w);  // columns (m00, m10), (m01, m11)
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);  // 0 or 1 on each axis
    vec2 local = mix(t1.zw, t2.xy, corner);
    v_uv = mix(t2.zw, t3.xy, corner);
    vec2 world = m * local + t1.xy;
    gl_Position = vec4(world.x / u_size.x * 2.0 - 1.0, 1.0 - world.y / u_size.y * 2.0, 0.0, 1.0);
    v_uv_max = t4.zw;
    v_color = vec4(t3.zw, t4.xy);
}
