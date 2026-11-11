#version 330 core

// Trails: the frame over the last output faded towards the background colour. Per channel
// (alpha included) the result is the frame or the faded history, whichever is farther from the
// background, the frame when they are as far. On black that is the brighter of the two, so
// nothing is added and light that is redrawn each frame stays as bright as it is drawn.
// The history is float, so the fade is not rounded to 8 bits and reaches the background.
// The result is clamped to valid premultiplied colour (no channel above alpha), which the
// choice per channel does not itself ensure when the background is not black or white.

uniform sampler2D kiln_frame;
uniform sampler2D kiln_history;
uniform float kiln_decay;
uniform vec4 kiln_background;

layout (location = 0) out vec4 out_color;

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    vec4 frame = texelFetch(kiln_frame, at, 0);
    vec4 faded = kiln_background + (texelFetch(kiln_history, at, 0) - kiln_background) * kiln_decay;
    vec4 keep_frame = step(abs(faded - kiln_background), abs(frame - kiln_background));
    vec4 c = mix(faded, frame, keep_frame);
    c.a = clamp(c.a, 0.0, 1.0);
    out_color = vec4(clamp(c.rgb, vec3(0.0), vec3(c.a)), c.a);
}
