#version 330 core

// Bloom's Gaussian blur along one axis (kiln_axis is (1, 0) or (0, 1)): the taps within
// kiln_reach texels, weighted exp(-d^2 / 2 sigma^2) and divided by their sum, so a flat
// area keeps its value. Taps past the drawn corner read its edge texel (clamp_to_edge).

uniform sampler2D kiln_src;
uniform ivec2 kiln_src_size;  // the drawn corner of kiln_src, in texels
uniform ivec2 kiln_axis;
uniform int kiln_reach;
uniform float kiln_sigma;

layout (location = 0) out vec4 out_color;

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    ivec2 last = kiln_src_size - 1;
    float k = -0.5 / (kiln_sigma * kiln_sigma);
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int d = -kiln_reach; d <= kiln_reach; d++) {
        float w = exp(k * float(d * d));
        sum += w * texelFetch(kiln_src, clamp(at + kiln_axis * d, ivec2(0), last), 0).rgb;
        total += w;
    }
    out_color = vec4(sum / total, 1.0);
}
