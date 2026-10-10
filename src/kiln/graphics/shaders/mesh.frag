#version 330 core

// Same output convention as sdf.frag: premultiplied colour weighted by
// coverage, and BlendMode.DISABLED writes the colour as is where the shape
// covers at least half the pixel.

uniform int u_blend_disabled;  // 1 for BlendMode.DISABLED: no partial coverage

in float v_coverage;
flat in float v_stroke_px;  // stroke width in pixels, -1 for fills
flat in vec4 v_color;

layout (location = 0) out vec4 out_color;

void main() {
    float coverage = clamp(v_coverage, 0.0, 1.0);
    if (u_blend_disabled != 0) {
        // A stroke thinner than a pixel can't cover half of one, so, as in
        // sdf.frag, it needs only half its own width; the epsilon keeps
        // pixels exactly at the threshold despite interpolation rounding.
        // Same rule as sdf.frag, so SDF and mesh shapes light the same pixels.
        float threshold = v_stroke_px >= 0.0 ? min(0.5, 0.5 * v_stroke_px) - 1e-3 : 0.5;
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
