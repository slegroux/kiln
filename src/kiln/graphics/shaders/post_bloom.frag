#version 330 core

// Bloom's last pass: the frame plus kiln_strength times the blurred glow, which is
// kiln_scale times smaller than the frame and read with bilinear filtering. The glow's
// texel centres sit at (k + 0.5) * kiln_scale in frame pixels, and reads past its drawn
// corner clamp to its edge texel centres.
// The frame is premultiplied and so is the result: the glow is added as a premultiplied layer
// by the "plus" operator (colour and alpha both add, alpha capped at 1). The glow's own
// coverage is not tracked, only its colour, and a premultiplied pixel's alpha is at least its
// brightest channel, so that is the coverage taken: alpha = min(1, frame.a + max(glow)).
// Every channel of frame.rgb is at most frame.a and of glow at most max(glow), so the sum's
// colour never exceeds its alpha, and over a transparent window the glow shows as a halo of
// the glow's colour. An opaque frame (alpha 1) stays opaque, its pixels as colour + glow.

uniform sampler2D kiln_frame;
uniform sampler2D kiln_glow;
uniform vec2 kiln_glow_size;  // the drawn corner of kiln_glow, in texels
uniform float kiln_scale;
uniform float kiln_strength;

layout (location = 0) out vec4 out_color;

void main() {
    vec4 frame = texelFetch(kiln_frame, ivec2(gl_FragCoord.xy), 0);
    vec2 at = clamp(gl_FragCoord.xy / kiln_scale, vec2(0.5), kiln_glow_size - 0.5);
    vec3 glow = kiln_strength * texture(kiln_glow, at / vec2(textureSize(kiln_glow, 0))).rgb;
    out_color = vec4(
        frame.rgb + glow,
        min(1.0, frame.a + max(glow.r, max(glow.g, glow.b)))
    );
}
