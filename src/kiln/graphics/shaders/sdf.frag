#version 330 core

// Evaluates the signed distance field of one shape instance (negative inside)
// in local coordinates. Dividing d by its screen-space gradient turns it into
// pixels on screen, whatever the transform. Fill covers d <= 0; a stroke of
// width w points covers abs(d) <= w / 2 on screen, centred on the outline, so
// it stays w points wide under any scale, rotation or shear, as in oF.
// Anti-aliasing is the exact box-filter coverage of that region across one pixel.
// Output is premultiplied, so coverage weights every blend mode.
// The colour goes through shade() (the material hook, "kiln_material") before
// coverage is applied, so a user material keeps the anti-aliased edge.

#include "kiln_kinds"

uniform int kiln_blend_disabled;  // 1 for BlendMode.DISABLED: no partial coverage
uniform float kiln_pixel_ratio;   // target pixels per point
uniform vec2 kiln_size;           // logical viewport size in points (Material.position)
uniform sampler2D kiln_atlas;     // glyph kind (item 10): 128x64 r8unorm font atlas, 16x8 glyphs

in vec2 v_local;
flat in vec4 v_g0;
flat in vec4 v_g1;
flat in vec4 v_color;
flat in vec2 v_kind;  // kind, stroke width in points (< 0: fill)

layout (location = 0) out vec4 out_color;

// --- material hook (item 4): struct Material and kiln_shade(); shade() is at the end ---
#include "kiln_material"
// --- end material hook ---

// Each sd_* returns the signed distance d in local units and, in g, the unit
// direction in which d grows fastest (its local gradient), computed
// analytically. main() maps g to the screen to measure d in pixels; a finite
// difference of d itself would break where the gradient jumps (the diagonals
// of a mitred corner, the medial axis inside a shape).

// The component-wise sign, with sign(0) = +1.
vec2 side(vec2 p) {
    return mix(vec2(-1.0), vec2(1.0), step(0.0, p));
}

vec2 safe_normalize(vec2 v, vec2 fallback) {
    float l = length(v);
    return l > 1e-12 ? v / l : fallback;
}

float sd_circle(vec2 p, vec2 c, float r, out vec2 g) {
    g = safe_normalize(p - c, vec2(1.0, 0.0));
    return length(p - c) - r;
}

// Signed distance to the ellipse with radii ab, centred on the origin. The
// closest point comes from a few iterations of the curvature (evolute) method
// of Chatfield/0xfaded, which converges for any aspect ratio in float32 and
// has no acos or cube roots to lose precision near the axes (iq's analytic
// form left holes in very flat ellipses). The sign comes from the implicit
// equation, so it is exact even where the closest point is ambiguous.
float sd_ellipse(vec2 p, vec2 ab, out vec2 g) {
    ab = max(abs(ab), vec2(1e-4));
    vec2 sp = side(p);
    p = abs(p);
    // For a circle e is 0 and the first step lands on the exact closest point.
    vec2 t = vec2(0.70710678);
    vec2 e_k = (ab.x * ab.x - ab.y * ab.y) * vec2(1.0 / ab.x, -1.0 / ab.y);
    for (int i = 0; i < 4; i++) {
        vec2 e = e_k * t * t * t;  // centre of curvature of the current point
        float r = length(ab * t - e);
        vec2 q = p - e;
        t = clamp((q * (r / max(length(q), 1e-12)) + e) / ab, 0.0, 1.0);
        float len = length(t);  // 0 only at the centre: pick the nearer vertex
        t = len > 1e-12 ? t / len : (ab.x < ab.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
    }
    g = sp * normalize(t / ab);  // the outline's normal at the closest point
    vec2 pn = p / ab;
    return length(p - ab * t) * (dot(pn, pn) - 1.0 > 0.0 ? 1.0 : -1.0);
}

// iq's box with half extents b. With miter, the outside distance is the
// Chebyshev one, so a stroke has sharp outer corners as with oF's rectangles.
float sd_box(vec2 p, vec2 b, bool miter, out vec2 g) {
    vec2 q = abs(p) - b;
    vec2 axis = q.x > q.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    g = side(p) * (miter || min(q.x, q.y) <= 0.0 ? axis : normalize(q));
    float outside = miter ? max(max(q.x, q.y), 0.0) : length(max(q, 0.0));
    return min(max(q.x, q.y), 0.0) + outside;
}

// iq's rounded box; radii in window orientation (top-left, top-right,
// bottom-right, bottom-left), clamped to [0, the shorter half extent].
float sd_rounded_box(vec2 p, vec2 b, vec4 radii, out vec2 g) {
    float r = p.x > 0.0 ? (p.y > 0.0 ? radii.z : radii.y) : (p.y > 0.0 ? radii.w : radii.x);
    r = clamp(r, 0.0, min(b.x, b.y));
    vec2 q = abs(p) - b + r;
    vec2 axis = q.x > q.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    g = side(p) * (min(q.x, q.y) <= 0.0 ? axis : normalize(q));
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

// The vector from the closest point of the segment a + [0, 1] e to p.
vec2 seg_offset(vec2 p, vec2 a, vec2 e) {
    vec2 v = p - a;
    return v - e * clamp(dot(v, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
}

// iq's exact triangle, either winding.
float sd_triangle(vec2 p, vec2 p0, vec2 p1, vec2 p2, out vec2 g) {
    vec2 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
    vec2 v0 = p - p0, v1 = p - p1, v2 = p - p2;
    float s = e0.x * e2.y - e0.y * e2.x >= 0.0 ? 1.0 : -1.0;
    // s * cross(v, e) >= 0 on the inner side of each edge.
    float inner = min(min(s * (v0.x * e0.y - v0.y * e0.x), s * (v1.x * e1.y - v1.y * e1.x)),
                      s * (v2.x * e2.y - v2.y * e2.x));
    vec2 o0 = seg_offset(p, p0, e0), o1 = seg_offset(p, p1, e1), o2 = seg_offset(p, p2, e2);
    float d0 = dot(o0, o0), d1 = dot(o1, o1), d2 = dot(o2, o2);
    vec2 o = o0, e = e0;
    float dist2 = d0;
    if (d1 < dist2) { o = o1; e = e1; dist2 = d1; }
    if (d2 < dist2) { o = o2; e = e2; dist2 = d2; }
    float sgn = inner >= 0.0 ? -1.0 : 1.0;
    // On the edge itself the offset is 0: use the edge's outward normal.
    g = safe_normalize(sgn * o, s * normalize(vec2(-e.y, e.x)));
    return sgn * sqrt(dist2);
}

void main() {
    int kind = int(v_kind.x + 0.5);
    float d = 1e6;
    vec2 box_p = v_local;  // the point uv is measured at (lines: along, across)
    vec2 g = vec2(1.0, 0.0);  // local gradient direction of d
    float stroke_w = v_kind.y;
    float glyph_coverage = 0.0;  // glyph kind (item 10)
    // Material.uv: the shape's bounding box in local coordinates, (0, 0) at its
    // top-left (before any transform) and (1, 1) at its bottom-right.
    vec2 box_min = v_g0.xy - abs(v_g0.zw);
    vec2 box_size = 2.0 * abs(v_g0.zw);
    switch (kind) {
        case KIND_CIRCLE:
            d = sd_circle(v_local, v_g0.xy, v_g0.z, g);
            box_min = v_g0.xy - v_g0.z;
            box_size = vec2(2.0 * v_g0.z);
            break;
        case KIND_ELLIPSE:
            d = sd_ellipse(v_local - v_g0.xy, v_g0.zw, g);
            break;
        case KIND_RECT:
            d = sd_box(v_local - v_g0.xy, abs(v_g0.zw), stroke_w >= 0.0, g);
            break;
        case KIND_RECT_ROUNDED:
            d = sd_rounded_box(v_local - v_g0.xy, abs(v_g0.zw), v_g1, g);
            break;
        case KIND_LINE: {
            // In window points (see sdf.vert), so g can stay any unit vector.
            // Butt caps: the stroke band |d| <= w / 2 is the rectangle along the
            // segment, d = max(|along| - half length + w / 2, |across|).
            vec2 delta = v_g0.zw - v_g0.xy;
            float len = length(delta);
            vec2 u = len > 1e-9 ? delta / len : vec2(1.0, 0.0);
            vec2 rel = v_local - 0.5 * (v_g0.xy + v_g0.zw);
            float along = dot(rel, u);
            float across = dot(rel, vec2(-u.y, u.x));
            d = max(abs(along) - 0.5 * len + 0.5 * stroke_w, abs(across));
            // uv along the line (u, start to end) and across its width (v).
            box_min = vec2(-0.5 * len, -0.5 * stroke_w);
            box_size = vec2(len, stroke_w);
            box_p = vec2(along, across);
            break;
        }
        case KIND_TRIANGLE:
            d = sd_triangle(v_local, v_g0.xy, v_g0.zw, v_g1.xy, g);
            box_min = min(min(v_g0.xy, v_g0.zw), v_g1.xy);
            box_size = max(max(v_g0.xy, v_g0.zw), v_g1.xy) - box_min;
            break;
        // --- glyph kind (item 10): coverage comes from the atlas, not a distance ---
        case KIND_GLYPH: {
            // Nearest sampling: at scale 1 on an integer position every pixel
            // centre falls inside exactly one atlas texel.
            vec2 gp = floor((v_local - v_g0.xy) / v_g0.w);
            box_min = v_g0.xy;
            box_size = vec2(8.0 * v_g0.w);
            if (all(greaterThanEqual(gp, vec2(0.0))) && all(lessThan(gp, vec2(8.0)))) {
                int code = int(v_g0.z + 0.5);
                ivec2 texel = ivec2((code % 16) * 8, (code / 16) * 8) + ivec2(gp);
                glyph_coverage = texelFetch(kiln_atlas, texel, 0).r;
            }
            break;
        }
        // --- end glyph kind ---
    }
    // fw: how much d changes per screen pixel, so d / fw is in pixels. v_local is
    // affine on screen, so its derivatives are exact and constant per shape.
    float fw = max(length(vec2(dot(g, dFdx(v_local)), dot(g, dFdy(v_local)))), 1e-6);
    float stroke_px = stroke_w * kiln_pixel_ratio;
    float coverage;
    if (kind == KIND_GLYPH) {
        coverage = glyph_coverage;  // glyph kind (item 10)
    } else if (stroke_w >= 0.0) {
        // Overlap of the pixel [x - 0.5, x + 0.5] with the band [-hw, hw], in pixels:
        // equal to the fill formula for strokes 1 pixel or wider, fades thinner ones,
        // and is 0 for width 0.
        float x = abs(d) / fw;
        float hw = 0.5 * stroke_px;
        coverage = clamp(min(x + 0.5, hw) - max(x - 0.5, -hw), 0.0, 1.0);
    } else {
        coverage = clamp(0.5 - d / fw, 0.0, 1.0);
    }
    if (kiln_blend_disabled != 0) {
        // Without blending, write the colour as is (glDisable(GL_BLEND) in oF)
        // wherever the shape covers at least half the pixel. A stroke thinner than
        // a pixel can't cover half, so it needs only half its own width; the
        // epsilon (above the rasteriser's interpolation noise) keeps a thin line
        // that straddles two pixels exactly in both.
        float threshold = stroke_w >= 0.0 ? min(0.5, 0.5 * stroke_px) - 1e-3 : 0.5;
        if (coverage <= 0.0 || coverage < threshold) {
            discard;
        }
        out_color = kiln_shade(v_color, (box_p - box_min) / max(box_size, vec2(1e-6)));
        return;
    }
    if (coverage <= 0.0) {
        discard;
    }
    vec4 c = kiln_shade(v_color, (box_p - box_min) / max(box_size, vec2(1e-6)));
    float a = c.a * coverage;
    out_color = vec4(c.rgb * a, a);
}

// --- material hook (item 4): shade(), built in or the user's. It comes after main(), so
// nothing in the material (its #defines, say) can change Kiln's code above. ---
#include "kiln_shade"
