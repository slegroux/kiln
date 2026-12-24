// Soft shadows of the directional light, from the depth map renderer.py draws from its side.

#define KILN_SHADOW_LOOK 16   // samples a pixel takes to find what is in the light's way
#define KILN_SHADOW_TAPS 32   // and to measure how much of the light it hides

uniform sampler2D kiln_shadow_map;  // depth from the light, 0 to 1
uniform mat4 kiln_shadow_view;      // world space to the map's clip space
uniform vec3 kiln_shadow_size;      // the map's half width and its depth, in world units, and the
                                    // light's size (the tangent of its half angle)
uniform int kiln_shadows;           // 0: nothing casts a shadow

// The samples of a disc are shared out between the four pixels of a 2 x 2 block, which then
// average their results: each pixel has four times the samples it took, with no noise.
vec2 kiln_disc(int i, int count) {
    ivec2 at = ivec2(gl_FragCoord.xy) & 1;
    float k = float(4 * i + at.x + 2 * at.y);
    float r = sqrt((k + 0.5) / float(4 * count));
    float a = k * 2.39996323;
    return r * vec2(cos(a), sin(a));
}

vec2 kiln_block_mean(vec2 v) {
    vec2 toward = 0.5 - vec2(ivec2(gl_FragCoord.xy) & 1);
    v += dFdx(v) * toward.x;
    return v + dFdy(v) * toward.y;
}

// How much of the light reaches world point p, 0 to 1, on a surface with the normal flat_normal.
// The farther what is in the way, the softer the shadow's edge, as with a real lamp.
float kiln_shadow(vec3 p, vec3 flat_normal) {
    if (kiln_shadows == 0) {
        return 1.0;
    }
    float half_width = kiln_shadow_size.x, range = kiln_shadow_size.y, spread = kiln_shadow_size.z;
    vec3 at = (kiln_shadow_view * vec4(p, 1.0)).xyz * 0.5 + 0.5;

    // The surface goes on past p: how fast its depth changes across the map. A sample is
    // compared with the surface under it, or a slope would shade itself.
    vec3 n = mat3(kiln_shadow_view) * flat_normal * vec3(half_width, half_width, 0.5 * range);
    vec2 tilt = -n.xy / (abs(n.z) < 1e-4 ? 1e-4 : n.z);
    tilt *= min(1.0, 6.0 / max(length(tilt), 1e-4)) * 2.0 * half_width / range;
    float texel = 1.0 / float(textureSize(kiln_shadow_map, 0).x);
    float slack = texel * (0.7 * (abs(tilt.x) + abs(tilt.y)) + 1.5 * half_width / range);

    float reach = clamp(spread * at.z * range / (2.0 * half_width), 2.0 * texel, 0.12);
    vec2 found = vec2(0.0);
    for (int i = 0; i < KILN_SHADOW_LOOK; i++) {
        vec2 d = kiln_disc(i, KILN_SHADOW_LOOK) * reach;
        float z = textureLod(kiln_shadow_map, at.xy + d, 0.0).r;
        if (z < at.z + dot(d, tilt) - slack) {
            found += vec2(at.z + dot(d, tilt) - z, 1.0);
        }
    }
    found = kiln_block_mean(found);
    float away = found.y > 0.0 ? found.x / found.y * range : 0.0;  // to what is in the way
    float width = clamp(spread * away / (2.0 * half_width), 1.5 * texel, reach);

    vec2 open = vec2(0.0);
    for (int i = 0; i < KILN_SHADOW_TAPS; i++) {
        vec2 d = kiln_disc(i, KILN_SHADOW_TAPS) * width;
        open.x += step(at.z + dot(d, tilt) - slack, textureLod(kiln_shadow_map, at.xy + d, 0.0).r);
    }
    float light = kiln_block_mean(open / float(KILN_SHADOW_TAPS)).x;
    vec2 edge = abs(at.xy - 0.5) * 2.0;
    float outside = smoothstep(0.94, 1.0, max(edge.x, edge.y));  // past the map nothing is known
    return clamp(mix(light, 1.0, outside), 0.0, 1.0);
}
