"""Stoke-hole: a quarter of a million sparks lift off a bed of coals and cool to ash.

Reworks openFrameworks' gpuParticleSystemExample (MIT):
https://github.com/openframeworks/openFrameworks/tree/master/examples/gl/gpuParticleSystemExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original keeps particles in two float textures, one for position and one for
velocity, steps both with a ping-pong of Fbos and draws each particle as a sprite.
This version keeps that mechanism and fires it. 262,144 sparks ride a curl-noise
draught above a bed of coals; hot ones rise faster, and each one glows on the
pyrometric ramp by its temperature, which its speed keeps up and the air slowly
takes away: white heat when blown, then yellow, orange, cherry, dull red, and at
last a grey flake of ash that drifts until it is drawn back into the fire. Each
spark is a streak stretched along its velocity (one point per spark, read from
the state textures), added into a float canvas that fades rather than clears, then
tone-mapped over the clay ground.

Mouse   move to work the bellows: the draught blows the sparks and heats them,
        and the coals under it flare up; click for a burst of white heat
Keys    space pause   h caption   esc quit

Run: uv run python examples/remix_sparks.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, caption, heat

import kiln
from kiln import BlendMode, PrimitiveMode, TextureFormat

W, H = 1280, 800
SIDE = 512  # the state textures are SIDE x SIDE: 262,144 sparks
N = SIDE * SIDE
SS = 2  # the canvas is drawn at twice the window's resolution
FADE = 52  # how much of the canvas fades each frame, 0-255
DRAUGHT_GRID = (256, 160)  # the curl-noise flow is worked out on this grid


def _vec3(rgb) -> str:
    """A 0-255 colour as a GLSL vec3 literal, 0-1."""
    r, g, b = (float(c) / 255 for c in rgb)
    return f"vec3({r:.4f}, {g:.4f}, {b:.4f})"


# The pyrometric ramp of _kiln_touch, sampled into GLSL so the GPU glows in the same colours.
_RAMP = heat(np.linspace(0, 1, 17))
HEAT_GLSL = (
    "const vec3 HEAT[17] = vec3[17]("
    + ", ".join(_vec3(c) for c in _RAMP)
    + """);
vec3 heat_ramp(float t) {
    float f = clamp(t, 0.0, 1.0) * 16.0;
    int i = min(int(f), 15);
    return mix(HEAT[i], HEAT[i + 1], f - float(i));
}
"""
)

NOISE_GLSL = """
vec2 hash2(vec2 p) {
    p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return fract(sin(p) * 43758.5453) * 2.0 - 1.0;
}
float gnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
    return mix(mix(dot(hash2(i), f), dot(hash2(i + vec2(1, 0)), f - vec2(1, 0)), u.x),
               mix(dot(hash2(i + vec2(0, 1)), f - vec2(0, 1)),
                   dot(hash2(i + vec2(1, 1)), f - vec2(1, 1)), u.x), u.y);
}
float random(vec2 id, float salt) {
    return fract(sin(dot(id + salt, vec2(12.9898, 78.233))) * 43758.5453);
}
"""

# The draught: curl noise, a flow that swirls and never piles up, worked out once per frame
# on a coarse grid that the sparks then sample, rather than once per spark.
DRAUGHT = (
    NOISE_GLSL
    + """
uniform vec2 canvas;
uniform float frame;
float potential(vec2 p, float t) {
    return gnoise(p + vec2(0.0, t)) + 0.5 * gnoise(p * 2.1 - vec2(t * 0.7, 0.0));
}
vec2 curl(vec2 p, float t) {
    const float e = 0.01;
    float dx = potential(p + vec2(e, 0.0), t) - potential(p - vec2(e, 0.0), t);
    float dy = potential(p + vec2(0.0, e), t) - potential(p - vec2(0.0, e), t);
    return vec2(dy, -dx) / (2.0 * e);
}
vec4 shade(Material m) {
    vec2 p = m.position / m.resolution * canvas;          // this grid cell, in points
    return vec4(curl(p * 2.6 / canvas.y, frame * 0.0035), 0.0, 1.0);
}
"""
)

# Shared by both steps: the inputs and the rule for when a spark is reborn.
STEP_GLSL = (
    NOISE_GLSL
    + """
uniform sampler2D pos;      // x, y, temperature, seconds left
uniform sampler2D vel;      // vx, vy (points per frame), unused, unused
uniform sampler2D draught;  // the curl-noise flow over the window
uniform vec2 canvas;        // the window, in points
uniform float frame;
uniform vec4 bellows;       // the mouse and how far it moved this frame
uniform float blow;         // how hard the bellows work, 0-1, smoothed
uniform vec3 flare;         // x, y, strength of a click's burst

bool reborn(vec4 p) {
    return p.w < 0.0 || p.x < -40.0 || p.x > canvas.x + 40.0 || p.y < -60.0
        || p.y > canvas.y + 30.0;
}
bool brand(vec2 id) {           // one spark in 110 is a firebrand: hotter, longer-lived
    return random(id, 0.0) < 0.009;
}
float near(vec2 p, vec2 at, float r) {
    vec2 d = p - at;
    return exp(-dot(d, d) / (r * r));
}
"""
)

VEL_STEP = (
    STEP_GLSL
    + """
vec4 shade(Material m) {
    vec2 id = floor(m.position);
    vec4 p = texelFetch(pos, ivec2(id), 0);
    vec4 v = texelFetch(vel, ivec2(id), 0);
    if (reborn(p)) {                                     // a new spark leaves the coals
        float a = (random(id, frame + 3.0) - 0.5) * 0.9;
        float s = 1.2 + 3.8 * pow(random(id, frame + 4.0), 2.0) * (1.0 + blow);
        s *= brand(id) ? 1.8 : 1.0;
        return vec4(s * sin(a), -s * cos(a), 0.0, 0.0);
    }
    vec2 flow = texture(draught, p.xy / canvas).xy * 1.3;
    flow.y -= 0.35 + 2.1 * p.z * p.z;                    // hot air rises
    v.xy = mix(v.xy, flow, 0.045);
    v.xy += bellows.zw * near(p.xy, bellows.xy, 150.0) * 0.08;
    vec2 away = p.xy - flare.xy;
    v.xy += away / (length(away) + 1.0) * flare.z * near(p.xy, flare.xy, 170.0) * 3.5;
    return v;
}
"""
)

POS_STEP = (
    STEP_GLSL
    + """
vec4 shade(Material m) {
    vec2 id = floor(m.position);
    vec4 p = texelFetch(pos, ivec2(id), 0);
    vec2 v = texelFetch(vel, ivec2(id), 0).xy;           // already this frame's velocity
    if (reborn(p)) {
        float x = random(id, frame + 1.0) * canvas.x;
        if (random(id, frame + 5.0) < 0.6 * blow) {      // the bellows fan the coals below them
            x = bellows.x + (random(id, frame + 6.0) - 0.5) * 300.0;
        }
        float y = canvas.y - 6.0 - 26.0 * random(id, frame + 2.0);
        float t = 0.25 + 0.6 * pow(random(id, frame + 7.0), 2.5);
        float life = 1.5 + 6.0 * random(id, frame + 8.0);
        return brand(id) ? vec4(x, y, 0.9 + 0.1 * t, life * 1.6) : vec4(x, y, t, life);
    }
    p.xy += v;
    float speed = length(v);
    float t = p.z * (brand(id) ? 0.9975 : 0.991) - 0.0004;  // the air takes the heat away...
    t = max(t, 0.92 * smoothstep(3.0, 19.0, speed));     // ...and speed gives it back
    t += near(p.xy, bellows.xy, 130.0) * length(bellows.zw) * 0.001;
    t = max(t, flare.z * near(p.xy, flare.xy, 150.0));
    p.z = clamp(t, 0.0, 1.0);
    p.w -= 1.0 / 60.0;
    return p;
}
"""
)

SPARK_VERTEX = (
    HEAT_GLSL
    + """
uniform sampler2D pos;
uniform sampler2D vel;
uniform mat4 modelViewProjectionMatrix;
uniform float zoom;                     // canvas pixels per point
out vec4 v_glow;
out vec4 v_shape;                       // the streak in the point: direction, length, width
float random(vec2 id, float salt) {
    return fract(sin(dot(id + salt, vec2(12.9898, 78.233))) * 43758.5453);
}
void main() {
    ivec2 size = textureSize(pos, 0);
    ivec2 ij = ivec2(gl_VertexID % size.x, gl_VertexID / size.x);
    vec4 p = texelFetch(pos, ij, 0);
    vec2 v = texelFetch(vel, ij, 0).xy;
    float speed = length(v);
    vec2 dir = speed > 0.001 ? v / speed : vec2(0.0, -1.0);
    float t = p.z;
    float len = 0.6 + speed * 1.1;      // half-length, in points: a motion streak
    float wide = 0.4 + 0.6 * t;
    float hot = smoothstep(0.06, 0.22, t);
    vec3 ash = """
    + _vec3(ASH)
    + """ * 0.22;
    vec3 rgb = mix(ash, heat_ramp(t), hot);
    float a = mix(0.08, 0.04 + 0.26 * t * t, hot);
    if (random(vec2(ij), 0.0) < 0.009) {              // a firebrand: bigger and brighter
        a = min(1.0, a * 2.5 + 0.08);
        wide *= 1.5;
    }
    a *= smoothstep(0.0, 0.4, p.w);     // a reborn spark eases in
    float half_size = max(len, wide);
    v_glow = vec4(rgb, a);
    v_shape = vec4(dir, len / half_size, wide / half_size);
    gl_PointSize = a < 0.012 ? 0.0 : 2.0 * half_size * zoom;  // too faint: no pixels
    gl_Position = modelViewProjectionMatrix * vec4(p.xy - dir * len * 0.7, 0.0, 1.0);
}
"""
)

# Each spark is one point; its pixels keep only the streak along its velocity.
SPARK_FRAGMENT = """
in vec4 v_glow;
in vec4 v_shape;
out vec4 fragColor;
void main() {
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float u = dot(q, v_shape.xy) / v_shape.z;                   // along, -1..1
    float w = dot(q, vec2(-v_shape.y, v_shape.x)) / v_shape.w;  // across, -1..1
    if (abs(u) > 1.0 || abs(w) > 1.0) {
        discard;
    }
    float along = smoothstep(-1.0, 0.5, u) * (1.0 - smoothstep(0.75, 1.0, u));
    fragColor = vec4(v_glow.rgb, v_glow.a * (1.0 - w * w) * along);
}
"""

# The canvas is light; this puts it over the clay ground with the coal bed underneath.
FIRESIDE = (
    HEAT_GLSL
    + NOISE_GLSL
    + """
uniform float blow;
uniform vec2 bellows_at;
uniform vec3 flare;
uniform float clock;
vec4 shade(Material m) {
    vec2 q = m.position / m.resolution;
    vec3 ground = """
    + _vec3(CLAY)
    + """ * (1.15 - 0.55 * length(q - vec2(0.5, 0.62)));
    // The firebox mouth: a warm glow on the bottom of the frame.
    float mouth = exp(-(1.0 - q.y) * 7.0);
    ground += heat_ramp(0.26) * mouth * (0.22 + 0.25 * blow);
    // The coals: ridged noise along the bottom edge, breathing, and brighter under the bellows.
    float x = m.position.x;
    float depth = m.resolution.y - m.position.y;
    float n = 1.0 - abs(gnoise(vec2(x * 0.018, clock * 0.25)));
    n = n * n * n * (0.55 + 0.45 * gnoise(vec2(x * 0.045, clock * 0.6 + 9.0)));
    n = max(n, 0.0);
    float under = exp(-pow((x - bellows_at.x) / 220.0, 2.0)) * blow;
    under = max(under, flare.z * exp(-pow((x - flare.x) / 200.0, 2.0)));
    float bed = 1.0 - smoothstep(3.0, 16.0 + 40.0 * n, depth);
    vec3 coals = heat_ramp(0.12 + 0.6 * n + 0.35 * under) * bed;
    vec3 light = 1.0 - exp(-1.05 * m.color.rgb);
    vec3 c = ground + coals;
    c = c + light * (1.0 - c);                            // screen the sparks over it
    return vec4(c, 1.0);
}
"""
)


def seed_state(rng: np.random.Generator, w: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Sparks already in the air, so the first frame looks like the hundredth.

    Returns:
        The position state (x, y, temperature, seconds left) and the velocity state
        (vx, vy, 0, 0), each a (SIDE, SIDE, 4) float32 array.
    """
    pos = np.zeros((N, 4), np.float32)
    height = rng.uniform(0, 1, N) ** 0.7  # denser near the coals
    pos[:, 0] = rng.uniform(0, w, N)
    pos[:, 1] = h * (1 - height)
    pos[:, 2] = rng.uniform(0, 0.75, N) * (1 - height) ** 2
    pos[:, 3] = rng.uniform(0.5, 8, N)
    vel = np.zeros((N, 4), np.float32)
    vel[:, 1] = -rng.uniform(0.3, 2.0, N)
    return pos.reshape(SIDE, SIDE, 4), vel.reshape(SIDE, SIDE, 4)


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Stoke-hole")
        kiln.set_frame_rate(60)
        self.w, self.h = kiln.get_width(), kiln.get_height()
        self.paused = False
        self.caption = True
        self.frame = 0
        self.blow = 0.0
        self.bellows = np.zeros(4)
        self.flare = np.zeros(3)
        self.last_mouse = None

        f32 = TextureFormat.RGBA32F
        pos, vel = seed_state(np.random.default_rng(1300), self.w, self.h)
        self.pos = [kiln.Fbo(SIDE, SIDE, f32), kiln.Fbo(SIDE, SIDE, f32)]
        self.vel = [kiln.Fbo(SIDE, SIDE, f32), kiln.Fbo(SIDE, SIDE, f32)]
        self.pos[0].get_texture().load_data(pos)
        self.vel[0].get_texture().load_data(vel)
        self.draught = kiln.Fbo(*DRAUGHT_GRID, TextureFormat.RGBA16F)
        self.draught_step = kiln.Shader(DRAUGHT)
        self.draught_step["canvas"] = (self.w, self.h)
        self.vel_step = kiln.Shader(VEL_STEP)
        self.pos_step = kiln.Shader(POS_STEP)
        for step in (self.vel_step, self.pos_step):
            step["canvas"] = (self.w, self.h)

        self.points = kiln.Vbo(vertices=np.zeros((N, 2), np.float32), mode=PrimitiveMode.POINTS)
        self.sparks = kiln.Shader(vertex=SPARK_VERTEX, fragment=SPARK_FRAGMENT)
        self.sparks["zoom"] = float(SS)
        self.canvas = kiln.Fbo(self.w * SS, self.h * SS, TextureFormat.RGBA16F)
        self.canvas.clear(0, 0, 0, 255)
        self.fireside = kiln.Shader(FIRESIDE)
        for _ in range(60):  # let the draught shape the plumes first
            self.advance()

    def advance(self):
        """One step of the simulation, then the sparks added into the fading canvas."""
        for step in (self.vel_step, self.pos_step):
            step["frame"] = float(self.frame)
            step["bellows"] = tuple(self.bellows)
            step["blow"] = self.blow
            step["flare"] = tuple(self.flare)

        self.draught_step["frame"] = float(self.frame)
        with self.draught, self.draught_step:
            kiln.enable_blend_mode(BlendMode.DISABLED)
            kiln.draw_rectangle(0, 0, *DRAUGHT_GRID)
        # Velocities first, from the old positions...
        self.vel_step["pos"], self.vel_step["vel"] = self.pos[0], self.vel[0]
        self.vel_step["draught"] = self.draught
        with self.vel[1], self.vel_step:
            kiln.enable_blend_mode(BlendMode.DISABLED)
            kiln.draw_rectangle(0, 0, SIDE, SIDE)
        self.vel.reverse()
        # ...then positions and temperatures, from the new velocities.
        self.pos_step["pos"], self.pos_step["vel"] = self.pos[0], self.vel[0]
        with self.pos[1], self.pos_step:
            kiln.enable_blend_mode(BlendMode.DISABLED)
            kiln.draw_rectangle(0, 0, SIDE, SIDE)
        self.pos.reverse()
        self.frame += 1

        with self.canvas:
            kiln.enable_alpha_blending()
            kiln.set_color(0, 0, 0, FADE)
            kiln.draw_rectangle(0, 0, self.w * SS, self.h * SS)
            kiln.enable_blend_mode(BlendMode.ADD)
            kiln.scale(SS)
            self.sparks["pos"], self.sparks["vel"] = self.pos[0], self.vel[0]
            with self.sparks:
                self.points.draw()

    def update(self):
        if self.paused:
            return
        x, y = self.mouse_x, self.mouse_y
        inside = 0 <= x < self.w and 0 <= y < self.h
        if inside and self.last_mouse is not None:
            d = np.array([x - self.last_mouse[0], y - self.last_mouse[1]])
            d *= min(1.0, 40.0 / (np.hypot(*d) + 1e-9))
            self.bellows = np.array([x, y, *d])
        else:
            self.bellows[2:] = 0.0
        self.last_mouse = (x, y) if inside else None
        push = min(1.0, float(np.hypot(*self.bellows[2:])) / 14.0)
        self.blow += (push - self.blow) * (0.08 if push > self.blow else 0.02)
        self.advance()
        self.flare[2] *= 0.86

    def draw(self):
        self.fireside["blow"] = self.blow
        self.fireside["bellows_at"] = tuple(self.bellows[:2])
        self.fireside["flare"] = tuple(self.flare)
        self.fireside["clock"] = self.frame / 60.0
        kiln.set_color(255)
        with self.fireside:
            self.canvas.draw(0, 0, self.w, self.h)
        if self.caption:
            caption(
                "Stoke-hole",
                "262,144 sparks on a curl-noise draught, coloured by their heat",
                "after openFrameworks' gpuParticleSystemExample",
                y=28,
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption

    def mouse_pressed(self, x, y, button):
        self.flare = np.array([x, y, 1.0])


if __name__ == "__main__":
    run_example(Remix(), W, H, "Stoke-hole")
