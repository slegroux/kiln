#version 330 core

// Evaluates the signed distance field of one shape instance (negative inside).
// Fill covers d <= 0; a stroke of width w covers abs(d) <= w / 2, centred on
// the outline. Anti-aliasing comes from the screen-space derivative of d.

#include "kiln_kinds"

in vec2 v_local;
flat in vec4 v_geom;
flat in vec4 v_color;
flat in vec2 v_kind;

layout (location = 0) out vec4 out_color;

float sd_circle(vec2 p, float r) {
    return length(p) - r;
}

void main() {
    int kind = int(v_kind.x + 0.5);
    float d = 1e6;
    switch (kind) {
        case KIND_CIRCLE:
            d = sd_circle(v_local, v_geom.z);
            break;
    }
    float stroke_w = v_kind.y;
    if (stroke_w > 0.0) {
        d = abs(d) - 0.5 * stroke_w;
    }
    float coverage = clamp(0.5 - d / max(fwidth(d), 1e-6), 0.0, 1.0);
    if (coverage <= 0.0) {
        discard;
    }
    out_color = vec4(v_color.rgb, v_color.a * coverage);
}
