#version 330 core

// A bent image: one instance of a BEND_NX x BEND_NY grid of quads per sprite, drawn
// with tex.frag. Each sprite is two records in kiln_records (layout in renderer.py,
// "Bent images"): the textured-quad record tex.vert reads (the matrix, the corners,
// the texture coordinates, the tint), then a parameter record whose first texel is
//   texel 0: phase amp kind 0
// with kind 1 for a wave, 2 for a pulse and 3 for a flap.
//
// The grid's vertices lie where tex.vert's quad has its corners, spread evenly, with
// the outer ones grown by a pixel for the anti-aliased edge; each is then moved by the
// bend. The varyings are tex.vert's and are those of the undisplaced quad, so tex.frag's
// edge coverage is measured on the straight image and the bend only moves its pixels.
//
// The bends are adapted from the motion of dreamfauna's meshes (mesh.vert), with the sign
// of the travelling terms turned so that a growing phase moves a wave from the head to the
// tail (og's moved the other way) and the rim of a pulse lags its centre. They work in the
// sprite's own frame, in units of its length (its width |x1 - x0|): x along the body
// with the head at +x (the right of the drawn quad, so a mirrored image keeps its head
// at +x), y across, the centre at the origin. At amp 0 every bend leaves a vertex where
// it was.

#include "kiln_kinds"

uniform vec2 kiln_size;          // logical viewport size in points; origin top-left, y down
uniform float kiln_pixel_ratio;  // target pixels per point
uniform int kiln_base;           // record index of this draw's first record
uniform sampler2D kiln_records;  // RECORDS_PER_ROW records per row

out vec2 v_uv;
out vec2 v_offset;
flat out vec2 v_half_px;
flat out vec2 v_px;
flat out vec2 v_uv_max;
flat out vec4 v_color;

vec4 record_texel(int index, int i) {
    ivec2 first = ivec2((index % RECORDS_PER_ROW) * 5, index / RECORDS_PER_ROW);
    return texelFetch(kiln_records, first + ivec2(i, 0), 0);
}

// A travelling wave from the head (+x) down the body to the tail, the head almost still:
// the crest of sin(phase + 3.1 x) moves toward -x as the phase grows. At amp 1 the tail
// tip (x = -0.5) is moved sideways by 0.235 of the length.
vec2 wave(vec2 p, float phase, float amp) {
    float a = phase + p.x * 3.1;
    float tail = smoothstep(-0.06, 0.52, -p.x);
    float body = smoothstep(-0.44, 0.30, -p.x);
    return vec2(cos(a) * amp * tail * 0.022, sin(a) * amp * (0.030 + body * 0.050 + tail * 0.155));
}

// A top-view pulse: the whole figure contracts toward its centre and relaxes. The scale
// at distance r from the centre is 1 - 0.25 amp (0.5 + 0.5 sin(phase - 2 r)): at amp 1 the
// deepest contraction is a quarter, and the rim reaches each stage later than the centre,
// which leads (the crest of the sin moves outward as the phase grows). The figure never
// grows past its drawn size.
vec2 pulse(vec2 p, float phase, float amp) {
    float r = length(p);
    float scale = 1.0 - 0.25 * amp * (0.5 + 0.5 * sin(phase - 2.0 * r));
    return p * (scale - 1.0);
}

// Two wings hinged along the long axis, folding toward it and opening again, the tips
// lagging the roots.
vec2 flap(vec2 p, float phase, float amp) {
    float lateral = abs(p.y);
    float side = p.y < 0.0 ? -1.0 : 1.0;
    float wing = smoothstep(0.055, 0.24, lateral);
    float tip = smoothstep(0.18, 0.55, lateral);
    float trailing = smoothstep(0.05, 0.48, abs(p.x));
    float a = phase - tip * 0.42 - trailing * 0.10;
    float curve = clamp(sin(a) * 0.82 + sin(a * 2.0 - 0.70) * 0.18, -1.0, 1.0);
    float hinge_y = side * 0.075;
    float angle = side * curve * amp * (0.50 + smoothstep(0.16, 0.58, lateral) * 0.26);
    float hinged = hinge_y + (p.y - hinge_y) * cos(angle);
    return vec2((1.0 - 0.55 * wing) * curve * amp * 0.009, mix(p.y, hinged, wing) - p.y);
}

void main() {
    int index = kiln_base + gl_InstanceID * 2;
    vec4 t0 = record_texel(index, 0);
    vec4 t1 = record_texel(index, 1);
    vec4 t2 = record_texel(index, 2);
    vec4 t3 = record_texel(index, 3);
    vec4 t4 = record_texel(index, 4);
    vec4 bend = record_texel(index + 1, 0);

    mat2 m = mat2(t0.x, t0.z, t0.y, t0.w);  // columns (m00, m10), (m01, m11)
    vec2 p0 = t1.zw;
    vec2 p1 = t2.xy;
    vec2 extent = abs(p1 - p0);

    float det = abs(determinant(m));
    v_px = kiln_pixel_ratio * det / max(vec2(length(m[1]), length(m[0])), vec2(1e-12));
    v_half_px = 0.5 * extent * v_px;
    vec2 grow = det > 0.0 && extent.x > 0.0 && extent.y > 0.0 ? 1.0 / (v_px * extent) : vec2(0.0);

    // This vertex of the grid: two triangles per cell.
    const ivec2 corners[6] = ivec2[6](
        ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 0), ivec2(1, 1), ivec2(0, 1));
    int cell = gl_VertexID / 6;
    ivec2 at = ivec2(cell % BEND_NX, cell / BEND_NX) + corners[gl_VertexID % 6];
    vec2 t = vec2(at) / vec2(BEND_NX, BEND_NY);
    vec2 edge = vec2(at.x == 0 ? -1.0 : (at.x == BEND_NX ? 1.0 : 0.0),
                     at.y == 0 ? -1.0 : (at.y == BEND_NY ? 1.0 : 0.0));
    t += edge * grow;

    vec2 local = mix(p0, p1, t);
    v_offset = local - 0.5 * (p0 + p1);
    v_uv = mix(t2.zw, t3.xy, t);

    float length_ = extent.x;
    float amp = bend.y;
    if (amp > 0.0 && length_ > 0.0) {
        vec2 q = v_offset / length_;
        vec2 d;
        if (bend.z < 1.5) {
            d = wave(q, bend.x, amp);
        } else if (bend.z < 2.5) {
            d = pulse(q, bend.x, amp);
        } else {
            d = flap(q, bend.x, amp);
        }
        local += d * length_;
    }
    vec2 world = m * local + t1.xy;
    gl_Position = vec4(world.x / kiln_size.x * 2.0 - 1.0, 1.0 - world.y / kiln_size.y * 2.0, 0.0, 1.0);
    v_uv_max = t4.zw;
    v_color = vec4(t3.zw, t4.xy);
}
