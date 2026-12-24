#version 330 core

// A 3D shape under an environment (see realistic.py): the light of the room around it and the
// block's directional light, on a surface that is metal or not and polished or rough. It is
// computed in linear light, then brought to the screen as film would: bright light rolls off
// softly to white. Premultiplied, like every built-in fragment shader.

#define PI 3.14159265
#define SUN 7.5          // the directional light's strength beside the room's, at colour white
#define ROOM_MATT 0.25   // how much of the room's light a matt surface keeps
#define EXPOSURE 1.15
#define CORNER_TAPS 24    // samples a pixel takes of what stands around it
#define CORNER_REACH 0.1  // how far it looks, as a share of its distance from the camera
#define CORNER_DARK 1.4   // how dark a corner gets

uniform int kiln_lit;             // 0: no directional light, only the room's
uniform vec3 kiln_eye;            // the camera's position
uniform vec3 kiln_light_dir;      // the unit vector the light travels along
uniform vec3 kiln_light_color;
uniform float kiln_metal;
uniform float kiln_rough;
uniform sampler2D kiln_rough_map; // a model's: roughness in green, metal in blue
uniform int kiln_rough_mapped;
uniform sampler2D kiln_bump_map;  // a model's small bumps, as normals
uniform float kiln_bump;          // how much they stand out (0: there are none)
uniform sampler2D kiln_room;      // every direction, in linear light
uniform sampler2D kiln_soft_room; // seven blurs of it, top to bottom (realistic.py)
uniform sampler2D kiln_ahead_map; // how far ahead of the camera the block's shapes are
uniform vec2 kiln_ahead_scale;    // the part of that image the picture fills
uniform mat4 kiln_view_projection;

#include "kiln_scene_surface"
#include "kiln_shadow"

layout(location = 0) out vec4 out_color;

const float ROUGHNESSES[6] = float[6](0.12, 0.25, 0.4, 0.6, 0.8, 1.0);

vec3 linear(vec3 c) {
    return pow(max(c, 0.0), vec3(2.2));
}

// Where the room's images hold direction d.
vec2 toward(vec3 d) {
    return vec2(atan(d.z, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
}

vec3 blur(vec2 uv, int layer) {
    float v = clamp(uv.y, 0.5 / 64.0, 63.5 / 64.0);  // never into the next layer
    return textureLod(kiln_soft_room, vec2(uv.x, (float(layer) + v) / 7.0), 0.0).rgb;
}

// The room as a surface of this roughness mirrors it.
vec3 mirrored(vec3 d, float rough) {
    vec2 uv = toward(d);
    if (rough < ROUGHNESSES[0]) {
        return mix(textureLod(kiln_room, uv, 0.0).rgb, blur(uv, 0), rough / ROUGHNESSES[0]);
    }
    for (int i = 0; i < 5; i++) {
        if (rough <= ROUGHNESSES[i + 1]) {
            float t = (rough - ROUGHNESSES[i]) / (ROUGHNESSES[i + 1] - ROUGHNESSES[i]);
            return mix(blur(uv, i), blur(uv, i + 1), t);
        }
    }
    return blur(uv, 5);
}

// How much of a mirrored room survives at this roughness and angle: a scale and an offset for
// the head-on reflectance (Karis' fit of the split-sum integral).
vec2 kept(float rough, float facing) {
    vec4 r = rough * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
    float a = min(r.x * r.x, exp2(-9.28 * facing)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a + r.zw;
}

// Film: bright light rolls off to white (Hill's fit of the ACES curve), then the screen's gamma.
vec3 film(vec3 x) {
    x = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777) * x;
    x = (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081);
    x = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602)
        * x;
    return pow(clamp(x, 0.0, 1.0), vec3(1.0 / 2.2));
}

// The normal n turned by the bump map, which lies along the texture coordinates.
vec3 bumped(vec3 n) {
    vec3 px = dFdx(v_world), py = dFdy(v_world);
    vec2 ux = dFdx(v_uv), uy = dFdy(v_uv);
    vec3 a = cross(py, n), b = cross(n, px);
    vec3 along = a * ux.x + b * uy.x;  // where u grows
    vec3 down = a * ux.y + b * uy.y;   // where v grows: down the picture
    float size = max(dot(along, along), dot(down, down));
    vec3 bump = texture(kiln_bump_map, v_uv).xyz * 2.0 - 1.0;
    if (kiln_bump == 0.0 || size <= 0.0) {
        return n;
    }
    bump.xy *= kiln_bump;
    float even = inversesqrt(size);
    return normalize(along * even * bump.x - down * even * bump.y + n * bump.z);
}

// Sample i of a disc. Its samples are shared out between the four pixels of a 2 x 2 block, which
// then average their results: each pixel has four times the samples it took, with no noise.
vec2 shared_disc(int i, int count) {
    ivec2 at = ivec2(gl_FragCoord.xy) & 1;
    return kiln_disc(4 * i + at.x + 2 * at.y, 4 * count);
}

float block_mean(float v) {
    vec2 toward = 0.5 - vec2(ivec2(gl_FragCoord.xy) & 1);
    v += dFdx(v) * toward.x;
    return v + dFdy(v) * toward.y;
}

// How much of the room the point p sees past the shapes around it, 0 to 1: corners and
// contacts get less of its light.
float open_air(vec3 p, vec3 n) {
    float ahead = 1.0 / gl_FragCoord.w;
    float reach = CORNER_REACH * ahead;
    float slack = 0.02 * reach + abs(dFdx(ahead)) + abs(dFdy(ahead));  // a pixel's own slope
    vec3 side = normalize(abs(n.y) < 0.9 ? cross(n, vec3(0, 1, 0)) : cross(n, vec3(1, 0, 0)));
    vec3 up = cross(n, side);
    ivec2 at = ivec2(gl_FragCoord.xy) & 1;
    float hidden = 0.0;
    for (int i = 0; i < CORNER_TAPS; i++) {
        vec2 d = shared_disc(i, CORNER_TAPS);  // over the hemisphere, more of them near n
        float far = fract(float(4 * i + at.x + 2 * at.y) * 0.61803399);
        far = reach * mix(0.05, 1.0, far * far);
        vec3 toward_it = side * d.x + up * d.y + n * sqrt(max(1.0 - dot(d, d), 0.0));
        vec4 clip = kiln_view_projection * vec4(p + n * slack + toward_it * far, 1.0);
        vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
        if (clip.w <= 0.0 || uv != clamp(uv, 0.0, 1.0)) {
            continue;  // out of the picture nothing is known
        }
        float closer = clip.w - textureLod(kiln_ahead_map, uv * kiln_ahead_scale, 0.0).r;
        if (closer > slack) {  // something is in front, near enough to matter
            hidden += smoothstep(2.0 * reach, 0.5 * reach, closer);
        }
    }
    float open = 1.0 - block_mean(hidden) / float(CORNER_TAPS);
    return pow(clamp(open, 0.0, 1.0), CORNER_DARK);
}

void main() {
    vec3 derived = cross(dFdx(v_world), dFdy(v_world));
    vec4 base = kiln_surface_color();
    if (base.a <= 0.0) {
        discard;  // nothing to show, so nothing to hide what is drawn behind it later
    }
    vec3 color = linear(base.rgb);
    float metal = kiln_metal;
    float rough = kiln_rough;
    if (kiln_rough_mapped != 0) {
        vec4 varied = texture(kiln_rough_map, v_uv);
        rough *= varied.g;
        metal *= varied.b;
    }
    rough = clamp(rough, 0.03, 1.0);
    vec3 smooth_n = kiln_surface_normal(derived);
    float air = open_air(v_world, smooth_n);
    vec3 n = bumped(smooth_n);
    vec3 view = normalize(kiln_eye - v_world);
    float facing = clamp(dot(n, view), 0.001, 1.0);
    vec3 f0 = mix(vec3(0.04), color, metal);  // reflectance head on
    vec3 matt = color * (1.0 - metal);

    vec2 e = kept(rough, facing);
    // A polished surface mirrors one direction, so what is around it hides less of that.
    float gloss = clamp(pow(facing + air, exp2(-16.0 * rough - 1.0)) - 1.0 + air, 0.0, 1.0);
    vec3 light = matt * blur(toward(n), 6) * ROOM_MATT * air
        + mirrored(reflect(-view, n), rough) * (f0 * e.x + e.y) * gloss;
    if (kiln_lit != 0) {  // the directional light: Lambert and GGX
        vec3 to_light = -kiln_light_dir;
        vec3 h = normalize(view + to_light);
        float nl = max(dot(n, to_light), 0.0);
        float nh = max(dot(n, h), 0.0);
        float a = max(rough * rough, 0.006);
        float d = nh * nh * (a * a - 1.0) + 1.0;
        float k = a * 0.5;
        float spread = a * a / (PI * d * d);
        float hidden = 0.25 / ((nl * (1.0 - k) + k) * (facing * (1.0 - k) + k));
        vec3 f = f0 + (1.0 - f0) * pow(1.0 - max(dot(view, h), 0.0), 5.0);
        nl *= kiln_shadow(v_world, normalize(derived));
        light += (matt * (1.0 - f) / PI + min(spread * hidden, 40.0) * f)
            * linear(kiln_light_color) * SUN * nl;
    }
    out_color = vec4(film(light * EXPOSURE) * base.a, base.a);
}
