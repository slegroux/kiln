#version 330 core

// One instance of a 4-vertex quad per shape. The 20-float instance record
// (layout and per-kind geometry slots documented in renderer.py) is read from
// kiln_records, 5 rgba32f texels per record:
//   texel 0: m00 m01 m10 m11      texel 1: tx ty g0 g1
//   texel 2: g2 g3 g4 g5          texel 3: g6 g7 r g
//   texel 4: b a kind stroke_w
// The 2x3 matrix maps shape-local coordinates to window points:
//   world = (m00 x + m01 y + tx, m10 x + m11 y + ty)

#include "kiln_kinds"

uniform vec2 kiln_size;          // logical viewport size in points; origin top-left, y down
uniform float kiln_pixel_ratio;  // target pixels per point
uniform int kiln_base;           // record index of this draw's first instance
uniform sampler2D kiln_records;  // RECORDS_PER_ROW records per row

out vec2 v_local;          // fragment position in shape-local coordinates
flat out vec4 v_g0;        // g0..g3
flat out vec4 v_g1;        // g4..g7
flat out vec4 v_color;     // straight alpha
flat out vec2 v_kind;      // kind, stroke width in points (< 0: fill)

vec4 record_texel(ivec2 first, int i) {
    return texelFetch(kiln_records, first + ivec2(i, 0), 0);
}

void main() {
    int index = gl_InstanceID + kiln_base;
    ivec2 first = ivec2((index % RECORDS_PER_ROW) * 5, index / RECORDS_PER_ROW);
    vec4 t0 = record_texel(first, 0);
    vec4 t1 = record_texel(first, 1);
    vec4 t2 = record_texel(first, 2);
    vec4 t3 = record_texel(first, 3);
    vec4 t4 = record_texel(first, 4);

    mat2 m = mat2(t0.x, t0.z, t0.y, t0.w);  // columns (m00, m10), (m01, m11)
    vec2 translate = t1.xy;
    vec4 g0 = vec4(t1.zw, t2.xy);
    vec4 g1 = vec4(t2.zw, t3.xy);
    int kind = int(t4.z + 0.5);
    // Stroke width in points whatever the matrix, as in oF (< 0: fill). sdf.frag
    // measures the stroke band in screen pixels, so the matrix never stretches it.
    float stroke = t4.w;

    if (kind == KIND_LINE) {
        // A line is a stroke and nothing else, so it is built in window points:
        // its ends go through the matrix and its width and butt caps stay exact
        // under any transform, shear included.
        g0 = vec4(m * g0.xy + translate, m * g0.zw + translate);
        m = mat2(1.0);
        translate = vec2(0.0);
    }

    // Each kind's bounding box as an oriented quad in local space: a centre,
    // a unit axis_u (axis_v is its perpendicular) and half extents along them.
    vec2 center = vec2(0.0);
    vec2 axis_u = vec2(1.0, 0.0);
    vec2 half_ext = vec2(0.0);
    switch (kind) {
        case KIND_CIRCLE:
            center = g0.xy;
            half_ext = vec2(g0.z);
            break;
        case KIND_ELLIPSE:
        case KIND_RECT:
        case KIND_RECT_ROUNDED:
            center = g0.xy;
            half_ext = abs(g0.zw);
            break;
        case KIND_LINE: {
            // The quad follows the segment p1 = g0.xy, p2 = g0.zw, so a diagonal
            // line rasterises a thin oriented quad, not its bounding box.
            vec2 delta = g0.zw - g0.xy;
            float len = length(delta);
            center = 0.5 * (g0.xy + g0.zw);
            axis_u = len > 1e-9 ? delta / len : vec2(1.0, 0.0);
            half_ext = vec2(0.5 * len, 0.0);
            break;
        }
        case KIND_TRIANGLE: {
            // The box of the three vertices (a, b, c) aligned with the longest
            // edge, so a long thin sliver rasterises a thin quad, not its
            // bounding box (like the line kind).
            vec2 e = g0.zw - g0.xy;
            vec2 e1 = g1.xy - g0.zw;
            vec2 e2 = g0.xy - g1.xy;
            if (dot(e1, e1) > dot(e, e)) e = e1;
            if (dot(e2, e2) > dot(e, e)) e = e2;
            float len = length(e);
            axis_u = len > 1e-9 ? e / len : vec2(1.0, 0.0);
            mat2 to_quad = mat2(axis_u.x, -axis_u.y, axis_u.y, axis_u.x);  // rows axis_u, axis_v
            vec2 a = to_quad * g0.xy, b = to_quad * g0.zw, c = to_quad * g1.xy;
            vec2 lo = min(min(a, b), c);
            vec2 hi = max(max(a, b), c);
            center = transpose(to_quad) * (0.5 * (lo + hi));
            half_ext = 0.5 * (hi - lo);
            break;
        }
        // --- glyph kind (item 10): an 8x8 cell at (g0.x, g0.y), scaled by g0.w ---
        case KIND_GLYPH:
            half_ext = vec2(4.0 * abs(g0.w));
            center = g0.xy + half_ext;
            break;
        // --- end glyph kind ---
    }
    vec2 axis_v = vec2(-axis_u.y, axis_u.x);

    // Grow each side of the quad so that, on screen, it moves out by half the
    // stroke plus one pixel of anti-aliasing. A local step along axis_u moves a
    // point |det m| / |m axis_v| points away from the sides parallel to axis_v,
    // so this holds under rotation, non-uniform scale and shear alike.
    float grow = max(stroke, 0.0) * 0.5 + 1.0 / kiln_pixel_ratio;
    float inv_det = 1.0 / max(abs(determinant(m)), 1e-12);
    half_ext += grow * inv_det * vec2(length(m * axis_v), length(m * axis_u));

    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    v_local = center + axis_u * (corner.x * half_ext.x) + axis_v * (corner.y * half_ext.y);
    vec2 world = m * v_local + translate;
    gl_Position = vec4(world.x / kiln_size.x * 2.0 - 1.0, 1.0 - world.y / kiln_size.y * 2.0, 0.0, 1.0);

    v_g0 = g0;
    v_g1 = g1;
    v_color = vec4(t3.zw, t4.xy);
    v_kind = vec2(t4.z, stroke);
}
