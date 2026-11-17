#version 330 core

// Bloom, first pass and each further halving: one texel of the smaller image is the mean of
// the 2x2 block of the larger one that it covers. The block's texels past the larger image's
// last row or column read that edge texel again, which is clamp_to_edge for an odd size.
// With kiln_bright on (the first pass only) each texel is thresholded before the mean, so
// one lit texel cannot flicker the result by moving across a block boundary.

uniform sampler2D kiln_src;
uniform ivec2 kiln_src_size;  // the drawn corner of kiln_src, in texels
uniform int kiln_bright;      // 1: keep only what is brighter than kiln_threshold
uniform float kiln_threshold;

layout (location = 0) out vec4 out_color;

// The part of a colour above the threshold: full colour at luminance 1, none at the threshold.
vec3 bright_part(vec3 c) {
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return c * clamp((luma - kiln_threshold) / max(1.0 - kiln_threshold, 1e-3), 0.0, 1.0);
}

void main() {
    ivec2 base = ivec2(gl_FragCoord.xy) * 2;
    ivec2 last = kiln_src_size - 1;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        ivec2 at = min(base + ivec2(i & 1, i >> 1), last);
        vec3 c = texelFetch(kiln_src, at, 0).rgb;
        sum += kiln_bright != 0 ? bright_part(c) : c;
    }
    out_color = vec4(sum * 0.25, 1.0);
}
