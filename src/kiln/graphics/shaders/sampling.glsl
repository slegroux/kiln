// Texture lookups on a Shader's own sampler2D uniforms (renderer.py, "Materials"
// and "Raw programs"). renderer.py appends this file to material.glsl for
// materials, and puts it before a raw program's code, each after its own
// kiln_texel(texel, premultiplied).

// A material's texture(s, uv), textureLod, texelFetch and textureSize calls on
// its own sampler2D uniforms become the kiln_* functions below, with the
// sampler's kiln_rect_s and kiln_premultiplied_s (shader.py, _rewrite_sampling):
// a texture's pixels may sit in the corner of a larger pooled image, and rect
// holds their (u0, v0, u1, v1) in it (v1 < v0 for a texture stored bottom-up);
// premultiplied is 1 for an Fbo's texture, whose pixels hold colour times alpha.

// The pooled image's uv for uv 0-1 over the texture's own pixels, clamped to
// their edge texel centres (clamp_to_edge for them). Every kiln_sample* goes
// through here. A texture that fills its whole image (wrap modes, mipmaps,
// Fbos) is not clamped, so its sampler wraps it: clamping a full image would
// be clamp_to_edge anyway.
vec2 kiln_texture_uv(sampler2D s, vec4 rect, vec2 uv) {
    vec2 mapped = mix(rect.xy, rect.zw, uv);
    vec2 half_texel = 0.5 / vec2(textureSize(s, 0));
    vec2 lo = min(rect.xy, rect.zw) + half_texel;
    vec2 hi = max(rect.xy, rect.zw) - half_texel;
    bool fills = all(equal(abs(rect.zw - rect.xy), vec2(1.0)));
    return fills ? mapped : clamp(mapped, lo, hi);
}

vec4 kiln_sample(sampler2D s, vec4 rect, int premultiplied, vec2 uv) {
    return kiln_texel(texture(s, kiln_texture_uv(s, rect, uv)), premultiplied);
}

vec4 kiln_sample(sampler2D s, vec4 rect, int premultiplied, vec2 uv, float bias) {
    return kiln_texel(texture(s, kiln_texture_uv(s, rect, uv), bias), premultiplied);
}

vec4 kiln_sample_lod(sampler2D s, vec4 rect, int premultiplied, vec2 uv, float lod) {
    return kiln_texel(textureLod(s, kiln_texture_uv(s, rect, uv), lod), premultiplied);
}

// textureSize: the texture's own size in texels at level lod.
ivec2 kiln_texture_size(sampler2D s, vec4 rect, int premultiplied, int lod) {
    vec2 image = vec2(textureSize(s, lod));
    return max(ivec2(floor(abs(rect.zw - rect.xy) * image + 0.5)), ivec2(1));
}

// texelFetch: texel p of the texture's own pixels, (0, 0) at its top-left as
// for uv, clamped to the texture (GL leaves texels outside it undefined).
vec4 kiln_fetch(sampler2D s, vec4 rect, int premultiplied, ivec2 p, int lod) {
    vec2 image = vec2(textureSize(s, lod));
    p = clamp(p, ivec2(0), kiln_texture_size(s, rect, premultiplied, lod) - 1);
    vec2 centre = rect.xy * image + sign(rect.zw - rect.xy) * (vec2(p) + 0.5);
    return kiln_texel(texelFetch(s, ivec2(floor(centre)), lod), premultiplied);
}
