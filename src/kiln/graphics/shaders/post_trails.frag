#version 330 core

// Trails: what the frame drew over the background, and the last output's, faded. Both are
// kept as the difference from the background they were drawn over (the history's is the
// background of its own frame), so the background itself is never trailed: a background that
// changes is the new one at once. Per channel (alpha included) the result is the frame's
// difference or the faded history's, whichever is larger, the frame's when they are as large,
// added to this frame's background. On black that is the brighter of the two, so nothing is
// added and light that is redrawn each frame stays as bright as it is drawn.
// The history is float, so the fade is not rounded to 8 bits and reaches the background.
// The result keeps valid premultiplied colour (no channel above the alpha, or above the
// background's own value in it, which the window stores as it is for a translucent clear), which
// the choice per channel does not itself ensure when the background is not black or white.
// A pixel the frame left as the background and the history has none of is the background itself.
// On a float target colour may exceed alpha (additive light is above 1 there, and stays so):
// only the lower bound is kept.

uniform sampler2D kiln_frame;
uniform sampler2D kiln_history;
uniform float kiln_decay;
uniform vec4 kiln_background;
uniform vec4 kiln_history_background;
uniform float kiln_float_target;

layout (location = 0) out vec4 out_color;

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    vec4 frame = texelFetch(kiln_frame, at, 0) - kiln_background;
    vec4 faded = (texelFetch(kiln_history, at, 0) - kiln_history_background) * kiln_decay;
    vec4 keep_frame = step(abs(faded), abs(frame));
    vec4 c = kiln_background + mix(faded, frame, keep_frame);
    c.a = clamp(c.a, 0.0, 1.0);
    vec3 top = max(vec3(c.a), kiln_background.rgb);
    if (kiln_float_target > 0.5) top = vec3(3.0e38);
    out_color = vec4(clamp(c.rgb, vec3(0.0), top), c.a);
}
