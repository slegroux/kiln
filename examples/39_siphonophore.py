"""Siphonophore: a colony from Haeckel's plate, cut out, pulsing and glowing in deep water.

``kiln.cutout`` cuts the figures off plate 59 of Ernst Haeckel's *Kunstformen der Natur*
(see NOTICE); the largest is a whole colony, a swimming bell with a long trailing stem. The
colony is split where the bell ends, into two images drawn as one body: the bell takes
``bend="pulse"``, contracting and relaxing, and the stem ``bend="wave"``, a wave that runs
from the bell to the tip a little after each contraction. The stem starts under the bell, so
the join never opens as the bell contracts. Every colony's stem is drawn in one call, then
every bell.

The light is a material, ``GLOW``, run once over the whole frame: the colonies are drawn into
an ``Fbo``, and the Fbo is drawn through the material, which spreads a soft teal halo from
every body into the water and lights the red gonophores from within. The material is the
app's ``glow`` attribute, so a live window takes a new one with ``h.material("glow", ...)``.

Keys    space pause   h caption   esc quit

Run: uv run python examples/39_siphonophore.py [--frames N]
"""

import math
import warnings
from pathlib import Path

import numpy as np
from _common import run_example

import kiln

W, H = 1280, 800
N = 7  # colonies
PLATE = Path(__file__).resolve().parent.parent / "docs/assets/images/haeckel-siphonophorae-59.jpg"
COLONY = 3  # the whole colony of the plate's figure 1, on the contact sheet of its cut-outs
SPLIT = 530  # where the bell ends, in pixels along the cut-out (its narrowest point)
UNDER = 400  # where the stem starts, under the bell
WATER = (6, 10, 22)
CREDIT = "Ernst Haeckel, Siphonophorae, Kunstformen der Natur plate 59 (1899-1904); public domain"

GLOW = """
uniform sampler2D scene;
uniform float glow;
uniform float spread;
uniform vec3 tint;

// What a pixel of the scene gives off: a soft teal from any body, warm light from the red parts.
vec3 emit(vec2 uv) {
    vec4 c = texture(scene, uv);
    float body = smoothstep(0.08, 0.3, max(c.r, max(c.g, c.b)));
    float red = smoothstep(0.05, 0.3, c.r - max(c.g, c.b));
    return body * tint * 0.5 + vec3(1.0, 0.45, 0.35) * red * 1.6;
}

vec4 shade(Material m) {
    vec2 px = spread / vec2(textureSize(scene, 0));
    vec3 halo = vec3(0.0);
    for (int i = 0; i < 12; i++) {
        float a = 6.2831853 * (float(i) + 0.5) / 12.0;
        vec2 d = vec2(cos(a), sin(a));
        halo += emit(m.uv + d * px * 0.5) + emit(m.uv + d * px) * 0.7
              + emit(m.uv + d * px * 2.0) * 0.4;
    }
    halo /= 12.0 * 2.1;
    float inside = smoothstep(0.08, 0.3, max(m.color.r, max(m.color.g, m.color.b)));
    float red = smoothstep(0.05, 0.3, m.color.r - max(m.color.g, m.color.b));
    // the water takes the whole halo and the body a little of it, so its watercolour stays
    vec3 light = halo * mix(1.0, 0.25, inside) + vec3(1.0, 0.45, 0.35) * red * 0.35;
    return vec4(m.color.rgb + glow * light, 1.0);
}
"""


def cut_colony():
    """The colony, cut off the plate and split into its bell and its stem: (length, bell, stem)."""
    with warnings.catch_warnings():  # the plate's scan edge, which cutout drops, as it should
        warnings.filterwarnings(
            "ignore", message=r"cutout\(\): dropped a region", category=RuntimeWarning
        )
        colony = kiln.cutout(PLATE)[COLONY]
    pixels = np.asarray(colony.pixels)
    bell = kiln.Image.from_pixels(pixels[:, :SPLIT].copy())
    stem = kiln.Image.from_pixels(pixels[:, UNDER:].copy())
    return colony.width, bell, stem


def draw_colonies(parts, pos, heading, length, phase, amp, lit):
    """Draws colonies as bell and stem, each array one row per colony.

    The cut-out's bell is at its left, so both halves are mirrored (a negative width), which
    puts the bell, the head, at +x along ``heading``. ``phase`` is the bell's, in radians;
    the stem's wave runs 1.2 radians behind it, so a contraction travels down the stem.
    """
    width, bell, stem = parts
    scale = length / width  # points per pixel of the cut-out
    ahead = np.column_stack([np.cos(heading), np.sin(heading)])
    bell_at = pos + ahead * ((width - SPLIT) / 2 * scale)[:, None]  # centres, from the body's
    stem_at = pos - ahead * (UNDER / 2 * scale)[:, None]
    tint = np.repeat(lit[:, None], 3, axis=1)
    kiln.images(
        stem,
        stem_at,
        -(width - UNDER) * scale,
        heading,
        tint,
        bend="wave",
        phase=phase - 1.2,
        amp=np.clip(amp * 1.3, 0, 1),
    )
    kiln.images(bell, bell_at, -SPLIT * scale, heading, tint, bend="pulse", phase=phase, amp=amp)


class Siphonophores(kiln.App):
    def setup(self):
        kiln.window.title = "Siphonophore"
        kiln.clock.target_fps = 60
        self.parts = cut_colony()
        self.gui = kiln.Gui("Colony", x=16, y=16, width=280)
        self.rate = self.gui.slider("rate", 0.6, 0.1, 2.0, format="{:.2f} /s")  # pulses a second
        self.pulse = self.gui.slider("pulse", 0.45, 0.0, 1.0)  # how deep a contraction is
        self.glow_level = self.gui.slider("glow", 0.4, 0.0, 1.0)
        self.glow = kiln.Shader(GLOW)
        self.glow["spread"] = 18.0
        self.glow["tint"] = (0.25, 0.8, 1.0)
        self.scene = None  # the Fbo the colonies are drawn into, made at the first frame
        rng = np.random.default_rng(1899)
        self.pos = rng.uniform((W * 0.15, H * 0.15), (W * 0.85, H * 0.85), (N, 2))
        self.heading = rng.uniform(-math.pi, math.pi, N)
        self.length = rng.uniform(220.0, 360.0, N)
        self.offset = rng.uniform(0, math.tau, N)  # each colony pulses in its own time
        self.speed = rng.uniform(0.8, 1.2, N)
        self.phase = self.offset.copy()
        self.paused = False
        self.caption = True

    def update(self):
        if self.paused:
            return
        dt = kiln.clock.dt
        self.phase += math.tau * self.rate.value * self.speed * dt
        # A slow drift, bell first; the colonies swim for real once they are agents.
        drift = 12.0 * dt * np.column_stack([np.cos(self.heading), np.sin(self.heading)])
        self.pos = (self.pos + drift) % (W, H)

    def draw(self):
        w, h = kiln.window.size
        if self.scene is None or self.scene.width != w or self.scene.height != h:
            self.scene = kiln.Fbo(w, h)
            self.glow["scene"] = self.scene.texture
        beat = 0.5 + 0.5 * np.sin(self.phase)
        with self.scene:
            kiln.background(*WATER)
            draw_colonies(
                self.parts,
                self.pos,
                self.heading,
                self.length,
                self.phase,
                self.pulse.value,
                205 + 50 * beat,
            )  # brighter as it contracts
        self.glow["glow"] = self.glow_level.value
        with self.glow:
            self.scene.draw(0, 0, w, h)
        if self.caption:
            kiln.fill(200, 220, 230, 160)
            kiln.text(CREDIT, 16, h - 20)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Siphonophores(), W, H, "Siphonophore")
