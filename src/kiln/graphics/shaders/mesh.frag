#version 330 core

// Same output convention as sdf.frag: premultiplied colour weighted by
// coverage, and BlendMode.DISABLED writes the colour as is where the shape
// covers at least half the pixel. The colour goes through shade() (the
// material hook) before coverage; mesh vertices carry no texture
// coordinates yet, so Material.uv is 0.

uniform int kiln_blend_disabled;  // 1 for BlendMode.DISABLED: no partial coverage
uniform float kiln_pixel_ratio;   // target pixels per point (Material.position)
uniform vec2 kiln_size;           // logical viewport size in points (Material.position)

in float v_coverage;
flat in float v_stroke_px;  // stroke width in pixels, -1 for fills
flat in vec4 v_color;

layout (location = 0) out vec4 out_color;

// --- material hook (item 4): struct Material and kiln_shade(); shade() is at the end ---
#include "kiln_material"
// --- end material hook ---

void main() {
    float coverage = clamp(v_coverage, 0.0, 1.0);
    if (kiln_blend_disabled != 0) {
        // A stroke thinner than a pixel can't cover half of one, so, as in
        // sdf.frag, it needs only half its own width; the epsilon keeps
        // pixels exactly at the threshold despite interpolation rounding.
        // Same rule as sdf.frag, so SDF and mesh shapes light the same pixels.
        float threshold = v_stroke_px >= 0.0 ? min(0.5, 0.5 * v_stroke_px) - 1e-3 : 0.5;
        if (coverage <= 0.0 || coverage < threshold) {
            discard;
        }
        out_color = kiln_shade(v_color, vec2(0.0));
        return;
    }
    if (coverage <= 0.0) {
        discard;
    }
    vec4 c = kiln_shade(v_color, vec2(0.0));
    float a = c.a * coverage;
    out_color = vec4(c.rgb * a, a);
}

// --- material hook (item 4): shade(), built in or the user's. It comes after main(), so
// nothing in the material (its #defines, say) can change Kiln's code above. ---
#include "kiln_shade"
