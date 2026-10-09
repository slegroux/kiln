#version 330 core

// Evaluates the signed distance field of one shape instance (negative inside)
// in local coordinates. Fill covers d <= 0; a stroke of width w covers
// abs(d) <= w / 2, centred on the outline. Anti-aliasing is the exact box-filter
// coverage of that region across one pixel, from the screen-space gradient of d.
// Output is premultiplied, so coverage weights every blend mode.

#include "kiln_kinds"

uniform int u_blend_disabled;  // 1 for BlendMode.DISABLED: no partial coverage

in vec2 v_local;
flat in vec4 v_g0;
flat in vec4 v_g1;
flat in vec4 v_color;
flat in vec2 v_kind;  // kind, stroke width in local units (< 0: fill)

layout (location = 0) out vec4 out_color;

float sd_circle(vec2 p, vec2 c, float r) {
    return length(p - c) - r;
}

void main() {
    int kind = int(v_kind.x + 0.5);
    float d = 1e6;
    switch (kind) {
        case KIND_CIRCLE:
            d = sd_circle(v_local, v_g0.xy, v_g0.z);
            break;
    }
    // Local units per pixel, taken on d itself: the gradient of abs(d) cancels
    // across the outline, which would break thin strokes into dashes.
    float fw = max(length(vec2(dFdx(d), dFdy(d))), 1e-6);
    float coverage;
    float stroke_w = v_kind.y;
    if (stroke_w >= 0.0) {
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
        // wherever the shape covers at least half the pixel.
        if (coverage < 0.5) {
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
