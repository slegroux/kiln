#version 330 core

// Evaluates the signed distance field of one shape instance (negative inside)
// in local coordinates. Fill covers d <= 0; a stroke of width w covers
// abs(d) <= w / 2, centred on the outline. Anti-aliasing is the exact box-filter
// coverage of that region across one pixel, from the screen-space gradient of d.
// Output is premultiplied, so coverage weights every blend mode.

#include "kiln_kinds"

uniform int u_blend_disabled;  // 1 for BlendMode.DISABLED: no partial coverage
uniform sampler2D u_atlas;     // glyph kind (item 10): 128x64 r8unorm font atlas, 16x8 glyphs

in vec2 v_local;
flat in vec4 v_g0;
flat in vec4 v_g1;
flat in vec4 v_color;
flat in vec2 v_kind;  // kind, stroke width in local units (< 0: fill)

layout (location = 0) out vec4 out_color;

float sd_circle(vec2 p, vec2 c, float r) {
    return length(p - c) - r;
}

// iq's exact ellipse distance (analytic roots of the quartic), radii ab.
float sd_ellipse(vec2 p, vec2 ab) {
    ab = max(abs(ab), vec2(1e-4));
    p = abs(p);
    if (abs(ab.x - ab.y) < 1e-4 * max(ab.x, ab.y)) {
        return length(p) - 0.5 * (ab.x + ab.y);  // the analytic form divides by ab.y^2 - ab.x^2
    }
    if (p.x > p.y) {
        p = p.yx;
        ab = ab.yx;
    }
    float l = ab.y * ab.y - ab.x * ab.x;
    float m = ab.x * p.x / l;
    float m2 = m * m;
    float n = ab.y * p.y / l;
    float n2 = n * n;
    float c = (m2 + n2 - 1.0) / 3.0;
    float c3 = c * c * c;
    float q = c3 + m2 * n2 * 2.0;
    float d = c3 + m2 * n2;
    float g = m + m * n2;
    float co;
    if (d < 0.0) {
        float h = acos(clamp(q / c3, -1.0, 1.0)) / 3.0;
        float s = cos(h);
        float t = sin(h) * sqrt(3.0);
        float rx = sqrt(max(-c * (s + t + 2.0) + m2, 0.0));
        float ry = sqrt(max(-c * (s - t + 2.0) + m2, 0.0));
        co = (ry + sign(l) * rx + abs(g) / max(rx * ry, 1e-12) - m) / 2.0;
    } else {
        float h = 2.0 * m * n * sqrt(d);
        float s = sign(q + h) * pow(abs(q + h), 1.0 / 3.0);
        float u = sign(q - h) * pow(abs(q - h), 1.0 / 3.0);
        float rx = -s - u - c * 4.0 + 2.0 * m2;
        float ry = (s - u) * sqrt(3.0);
        float rm = max(sqrt(rx * rx + ry * ry), 1e-12);
        co = (ry / max(sqrt(max(rm - rx, 0.0)), 1e-12) + 2.0 * g / rm - m) / 2.0;
    }
    co = clamp(co, -1.0, 1.0);
    vec2 r = ab * vec2(co, sqrt(1.0 - co * co));
    return length(r - p) * (p.y - r.y >= 0.0 ? 1.0 : -1.0);
}

// iq's box with half extents b. With miter, the outside distance is the
// Chebyshev one, so a stroke has sharp outer corners as with oF's rectangles.
float sd_box(vec2 p, vec2 b, bool miter) {
    vec2 q = abs(p) - b;
    float outside = miter ? max(max(q.x, q.y), 0.0) : length(max(q, 0.0));
    return min(max(q.x, q.y), 0.0) + outside;
}

// iq's rounded box; radii in window orientation (top-left, top-right,
// bottom-right, bottom-left), clamped to the half extents.
float sd_rounded_box(vec2 p, vec2 b, vec4 radii) {
    float r = p.x > 0.0 ? (p.y > 0.0 ? radii.z : radii.y) : (p.y > 0.0 ? radii.w : radii.x);
    r = min(r, min(b.x, b.y));
    vec2 q = abs(p) - b + r;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

// Distance to the closest point of segment ab, signed by which side of it p is on.
float seg_dist2(vec2 p, vec2 a, vec2 e) {
    vec2 v = p - a;
    vec2 pq = v - e * clamp(dot(v, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
    return dot(pq, pq);
}

// iq's exact triangle, either winding.
float sd_triangle(vec2 p, vec2 p0, vec2 p1, vec2 p2) {
    vec2 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
    vec2 v0 = p - p0, v1 = p - p1, v2 = p - p2;
    float s = e0.x * e2.y - e0.y * e2.x >= 0.0 ? 1.0 : -1.0;
    vec2 d = min(min(vec2(seg_dist2(p, p0, e0), s * (v0.x * e0.y - v0.y * e0.x)),
                     vec2(seg_dist2(p, p1, e1), s * (v1.x * e1.y - v1.y * e1.x))),
                 vec2(seg_dist2(p, p2, e2), s * (v2.x * e2.y - v2.y * e2.x)));
    return -sqrt(d.x) * (d.y >= 0.0 ? 1.0 : -1.0);
}

void main() {
    int kind = int(v_kind.x + 0.5);
    float d = 1e6;
    float dg = 0.0;  // when set, the signed variable whose gradient gives fw
    float stroke_w = v_kind.y;
    float glyph_coverage = 0.0;  // glyph kind (item 10)
    switch (kind) {
        case KIND_CIRCLE:
            d = sd_circle(v_local, v_g0.xy, v_g0.z);
            break;
        case KIND_ELLIPSE:
            d = sd_ellipse(v_local - v_g0.xy, v_g0.zw);
            break;
        case KIND_RECT:
            d = sd_box(v_local - v_g0.xy, abs(v_g0.zw), stroke_w >= 0.0);
            break;
        case KIND_RECT_ROUNDED:
            d = sd_rounded_box(v_local - v_g0.xy, abs(v_g0.zw), v_g1);
            break;
        case KIND_LINE: {
            // Butt caps: the stroke band |d| <= w / 2 is the rectangle along the
            // segment, d = max(|along| - half length + w / 2, |across|).
            vec2 delta = v_g0.zw - v_g0.xy;
            float len = length(delta);
            vec2 u = len > 1e-9 ? delta / len : vec2(1.0, 0.0);
            vec2 rel = v_local - 0.5 * (v_g0.xy + v_g0.zw);
            float along = dot(rel, u);
            float across = dot(rel, vec2(-u.y, u.x));
            d = max(abs(along) - 0.5 * len + 0.5 * stroke_w, abs(across));
            dg = across;  // abs(across) would cancel its own gradient on the line
            break;
        }
        case KIND_TRIANGLE:
            d = sd_triangle(v_local, v_g0.xy, v_g0.zw, v_g1.xy);
            break;
        // --- glyph kind (item 10): coverage comes from the atlas, not a distance ---
        case KIND_GLYPH: {
            // Nearest sampling: at scale 1 on an integer position every pixel
            // centre falls inside exactly one atlas texel.
            vec2 gp = floor((v_local - v_g0.xy) / v_g0.w);
            if (all(greaterThanEqual(gp, vec2(0.0))) && all(lessThan(gp, vec2(8.0)))) {
                int code = int(v_g0.z + 0.5);
                ivec2 texel = ivec2((code % 16) * 8, (code / 16) * 8) + ivec2(gp);
                glyph_coverage = texelFetch(u_atlas, texel, 0).r;
            }
            break;
        }
        // --- end glyph kind ---
    }
    // Local units per pixel, taken on d itself: the gradient of abs(d) cancels
    // across the outline, which would break thin strokes into dashes.
    float gd = kind == KIND_LINE ? dg : d;
    float fw = max(length(vec2(dFdx(gd), dFdy(gd))), 1e-6);
    float coverage;
    if (kind == KIND_GLYPH) {
        coverage = glyph_coverage;  // glyph kind (item 10)
    } else if (stroke_w >= 0.0) {
        // Overlap of the pixel [x - 0.5, x + 0.5] with the band [-hw, hw], in pixels:
        // equal to the fill formula for strokes 1 pixel or wider, fades thinner ones,
        // and is 0 for width 0.
        float x = abs(d) / fw;
        float hw = 0.5 * stroke_w / fw;
        coverage = clamp(min(x + 0.5, hw) - max(x - 0.5, -hw), 0.0, 1.0);
    } else {
        coverage = clamp(0.5 - d / fw, 0.0, 1.0);
    }
    if (u_blend_disabled != 0) {
        // Without blending, write the colour as is (glDisable(GL_BLEND) in oF)
        // wherever the shape covers at least half the pixel. A stroke thinner than
        // a pixel can't cover half, so it needs only half its own width.
        float threshold = stroke_w >= 0.0 ? min(0.5, 0.5 * stroke_w) : 0.5;
        if (coverage <= 0.0 || coverage < threshold) {
            discard;
        }
        out_color = v_color;
        return;
    }
    if (coverage <= 0.0) {
        discard;
    }
    float a = v_color.a * coverage;
    out_color = vec4(v_color.rgb * a, a);
}
