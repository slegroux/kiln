// The material hook (renderer.py, "Materials"). sdf.frag, mesh.frag, tex.frag
// and tmesh.frag include this as "kiln_material" before main(), after their own
// declarations (kiln_size, kiln_pixel_ratio and kiln_blend_disabled among them), and pass the colour they
// computed through kiln_shade() before applying their anti-aliasing coverage.
// shade() itself comes last, as "kiln_shade" after main(): the built-in one is
// shade() { return m.color; }, and a Shader's material replaces it with the
// user's code, so nothing the user defines reaches Kiln's code.

struct Material {
    vec4 color;       // the shape's colour (images: the texel times the tint), straight alpha, 0-1
    vec2 uv;          // 0-1 across the shape's bounding box, or across an image's pixels
    vec2 position;    // this pixel's position in window points (an Fbo's pixels), top-left origin
    float time;       // seconds since the app started, at the start of this frame
    vec2 resolution;  // the target's size: the window's in points, or an Fbo's in its pixels
    vec2 mouse;       // the mouse position in window points
};

uniform float kiln_time;
uniform vec2 kiln_mouse;

vec4 shade(Material m);

vec4 kiln_shade(vec4 color, vec2 uv) {
    // gl_FragCoord counts pixels from the bottom-left; Kiln's points start top-left.
    vec2 position = vec2(gl_FragCoord.x, kiln_size.y * kiln_pixel_ratio - gl_FragCoord.y) / kiln_pixel_ratio;
    return shade(Material(color, uv, position, kiln_time, kiln_size, kiln_mouse));
}

// A texel as straight alpha: an Fbo's premultiplied texels are divided by
// their alpha, as tex.frag does, except under BlendMode.DISABLED, which reads
// them as stored (so data passes see exactly what they wrote). The lookups
// that call it (kiln_sample and the rest) are in sampling.glsl, which
// renderer.py appends to this file; raw programs share them.
vec4 kiln_texel(vec4 t, int premultiplied) {
    if (premultiplied == 0 || kiln_blend_disabled != 0) {
        return t;
    }
    return t.a > 0.0 ? vec4(t.rgb / t.a, t.a) : vec4(0.0);
}
