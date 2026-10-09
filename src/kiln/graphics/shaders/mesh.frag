#version 330 core

// Same output convention as sdf.frag: premultiplied colour weighted by
// coverage, and BlendMode.DISABLED writes the colour as is where coverage >= 0.5.

uniform int u_blend_disabled;  // 1 for BlendMode.DISABLED: no partial coverage

in float v_coverage;
flat in vec4 v_color;

layout (location = 0) out vec4 out_color;

void main() {
    float coverage = clamp(v_coverage, 0.0, 1.0);
    if (u_blend_disabled != 0) {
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
