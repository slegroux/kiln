#version 330 core

// Bloom's last pass: the frame plus kiln_strength times the blurred glow, which is
// kiln_scale times smaller than the frame and read with bilinear filtering. The glow's
// texel centres sit at (k + 0.5) * kiln_scale in frame pixels, and reads past its drawn
// corner clamp to its edge texel centres.
// The result is premultiplied like the frame: the glow adds coverage as well as colour, so
// colour never exceeds alpha (over a transparent window the glow shows).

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
        max(frame.a, max(glow.r, max(glow.g, glow.b)))
    );
}
