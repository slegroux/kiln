#version 330 core

// One instance per 3D line segment, expanded here into a screen-space quad: it is
// kiln_pixel_scale * width pixels wide whatever the distance or transform, with flat
// ends. The 20-float record is read from kiln_records, 5 rgba32f texels per record:
//   texel 0: p1 (world) and the width in points    texel 1: p2 (world)    texel 4: r g b a
// A segment crossing the camera's near plane is cut off at it (the part behind is dropped).

#include "kiln_kinds"

uniform mat4 kiln_view_projection;  // world to clip space, for the current block's camera
uniform int kiln_base;              // record index of this draw's first instance
uniform vec2 kiln_viewport;         // the framebuffer's size in pixels
uniform float kiln_pixel_scale;     // pixels per point
uniform sampler2D kiln_records;     // RECORDS_PER_ROW records per row

const int CORNERS[6] = int[6](0, 1, 2, 2, 1, 3);

flat out vec4 v_color;

void main() {
    int index = gl_InstanceID + kiln_base;
    ivec2 first = ivec2((index % RECORDS_PER_ROW) * 5, index / RECORDS_PER_ROW);
    vec4 head = texelFetch(kiln_records, first, 0);
    vec4 a = kiln_view_projection * vec4(head.xyz, 1.0);
    vec4 b = kiln_view_projection * vec4(texelFetch(kiln_records, first + ivec2(1, 0), 0).xyz, 1.0);
    v_color = texelFetch(kiln_records, first + ivec2(4, 0), 0);

    // Clip to the near plane (z >= -w): da and db are the signed distances to it.
    float da = a.z + a.w;
    float db = b.z + b.w;
    if (da < 0.0 && db < 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // wholly behind the camera: outside the view
        return;
    }
    vec4 a_in = da < 0.0 ? mix(a, b, da / (da - db)) : a;
    vec4 b_in = db < 0.0 ? mix(b, a, db / (db - da)) : b;

    // The quad is built in pixels around the projected end points.
    vec2 half_view = 0.5 * kiln_viewport;
    vec2 sa = a_in.xy / a_in.w * half_view;
    vec2 sb = b_in.xy / b_in.w * half_view;
    vec2 along = sb - sa;
    float len = length(along);
    along = len > 1e-6 ? along / len : vec2(1.0, 0.0);
    vec2 side = vec2(-along.y, along.x) * (0.5 * head.w * kiln_pixel_scale);

    // Two triangles: corners 0 1 2 and 2 1 3, where corner / 2 picks the end, corner % 2 the side.
    int corner = CORNERS[gl_VertexID];
    vec4 end = (corner / 2 == 0) ? a_in : b_in;
    vec2 centre = (corner / 2 == 0) ? sa : sb;
    vec2 screen = centre + ((corner % 2 == 0) ? -side : side);
    gl_Position = vec4(screen / half_view * end.w, end.z, end.w);
}
