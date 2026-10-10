// The material hook (renderer.py, "Materials"). sdf.frag, mesh.frag and
// tex.frag include this as "kiln_material" before main(), after their own
// declarations (u_size and u_pixel_ratio among them), and pass the colour they
// computed through kiln_shade() before applying their anti-aliasing coverage.
// The built-in material is shade() { return m.color; }; a Shader's material
// replaces it with the user's code, which follows this prelude.

struct Material {
    vec4 color;       // the shape's colour (images: the texel times the tint), straight alpha, 0-1
    vec2 uv;          // 0-1 across the shape's bounding box, or across an image's pixels
    vec2 position;    // this pixel's position in window points, origin top-left
    float time;       // seconds since the app started, at the start of this frame
    vec2 resolution;  // the window's size in points
    vec2 mouse;       // the mouse position in window points
};

uniform float kiln_time;
uniform vec2 kiln_mouse;

vec4 shade(Material m);

vec4 kiln_shade(vec4 color, vec2 uv) {
    // gl_FragCoord counts pixels from the bottom-left; Kiln's points start top-left.
    vec2 position = vec2(gl_FragCoord.x, u_size.y * u_pixel_ratio - gl_FragCoord.y) / u_pixel_ratio;
    return shade(Material(color, uv, position, kiln_time, u_size, kiln_mouse));
}

// A material's texture(s, uv) calls on its own sampler2D uniforms become
// kiln_sample(s, kiln_rect_s, uv): a texture's pixels may sit in the corner of
// a larger pooled image, and rect holds their (u0, v0, u1, v1) in it. uv 0-1
// covers the pixels, clamped to their edge texel centres (clamp_to_edge).
vec4 kiln_sample(sampler2D s, vec4 rect, vec2 uv) {
    vec2 half_texel = 0.5 / vec2(textureSize(s, 0));
    vec2 lo = min(rect.xy, rect.zw) + half_texel;
    vec2 hi = max(rect.xy, rect.zw) - half_texel;
    return texture(s, clamp(mix(rect.xy, rect.zw, uv), lo, hi));
}

vec4 kiln_sample(sampler2D s, vec4 rect, vec2 uv, float bias) {
    vec2 half_texel = 0.5 / vec2(textureSize(s, 0));
    vec2 lo = min(rect.xy, rect.zw) + half_texel;
    vec2 hi = max(rect.xy, rect.zw) - half_texel;
    return texture(s, clamp(mix(rect.xy, rect.zw, uv), lo, hi), bias);
}
