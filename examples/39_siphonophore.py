"""Siphonophore: a colony from Haeckel's plate, cut out, pulsing and glowing in deep water.

``kiln.cutout`` cuts the figures off plate 59 of Ernst Haeckel's *Kunstformen der Natur*
(see NOTICE); the largest is a whole colony, a swimming bell with a long trailing stem. The
colony is split where the bell ends, into two images drawn as one body: the bell takes
``bend="pulse"``, contracting and relaxing, and the stem ``bend="wave"``, a wave that runs
from the bell to the tip a little after each contraction. The stem starts under the bell, so
the join never opens as the bell contracts. Every colony's stem is drawn in one call, then
every bell.

Each colony is an agent (``agents.Agent``) and swims the way a siphonophore does: the bell
jets the colony forward while it contracts, and drag slows it until the next contraction. The
bell's cycle is an ``agents.Rhythm``, one phase per colony; the drawing reads it, and the step
is handed it each frame (the ``cycle`` field), so the jet comes with the contraction you see.
A colony below cruising speed pulses faster and deeper to catch up, so how hard it works shows
in its beat. A slow current carries every colony, and they keep their distance.

The same rhythm is heard. ``agents.Voices`` gives the three colonies working hardest a low,
soft voice each, and ``bind(amp=beat, cutoff=(beat, low, high))`` swells each voice's loudness
and opens its filter as its bell contracts, per sample, so a pulse is heard when it is seen.
The ``bright`` slider is the top of that filter sweep; moving it binds the voices again.

The light is a material, ``GLOW``, run once over the whole frame: the colonies are drawn into
an ``Fbo``, and the Fbo is drawn through the material, which spreads a soft teal halo from
every body into the water and lights the red gonophores from within. The material is the
app's ``glow`` attribute, so a live window takes a new one with ``h.material("glow", ...)``.
The tank is ``W`` x ``H`` points whatever the window: ``draw`` scales it into an Fbo of every
pixel of the window (twice the points on Retina), and the halo's reach with it.

Keys    space pause the swimming   h caption   esc quit

Run: uv run python examples/39_siphonophore.py [--frames N]
"""

import math
import warnings
from pathlib import Path

import numpy as np
from _common import run_example

import kiln
from kiln import agents

W, H = 1280, 800
N = 7  # colonies
PLATE = Path(__file__).resolve().parent.parent / "docs/assets/images/haeckel-siphonophorae-59.jpg"
COLONY = 3  # the whole colony of the plate's figure 1, on the contact sheet of its cut-outs
SPLIT = 530  # where the bell ends, in pixels along the cut-out (its narrowest point)
UNDER = 400  # where the stem starts, under the bell
WATER = (6, 10, 22)
JET = 90.0  # thrust while the bell contracts, points per second squared
DRAG = 0.9  # per second
CRUISE = 40.0  # points per second; below it a colony pulses faster
CURRENT = 10.0  # the slow current, points per second squared
SPACE = 170.0  # how close two colonies come before they push apart, in points
TURN = 1.2  # how fast a colony turns its bell toward where it is going, per second
MARGIN = 200.0  # the tank runs this far past each edge, so a colony wraps out of sight
VOICED = 3  # how many colonies are heard at once: the ones working hardest
# D minor, low: the notes the colonies sing, in Hz, one per colony.
NOTES = 73.42 * 2.0 ** (np.array([0, 3, 7, 10, 12, 15, 19]) / 12)
SPREAD = 18.0  # how far the halo reaches, in points of the tank
CREDIT = "Ernst Haeckel, Siphonophorae, Kunstformen der Natur plate 59 (1899-1904); public domain"

GLOW = """
uniform sampler2D scene;
uniform float strength;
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
    return vec4(m.color.rgb + strength * light, 1.0);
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


def voice():
    """One colony's voice: a soft, slow Synth (its controls are attributes)."""
    synth = kiln.Synth()
    synth.osc2_wave = "triangle"
    synth.detune = 6.0
    synth.attack = 0.4
    synth.release = 1.2
    synth.volume = 0.35
    return synth


class Colony(agents.Agent):
    heading: float = 0.0  # where the bell points, radians
    cycle: float = 0.0  # where the bell is in its pulse, in cycles (from the rhythm)
    beat_rate: float = 0.6  # pulses a second, which the rhythm reads
    vigour: float = 1.0  # this colony's own pace, around 1
    effort: float = 1.0  # how hard it is working: 0.6 coasting to 1.6 catching up
    pitch: float = 110.0  # its voice's note, Hz
    pan: float = 0.0  # where it is heard, -1 left to 1 right

    def step(self, dt, rate):
        # The jet: the bell squeezes while sin(phase) rises, that is while cos(phase) > 0;
        # then it pushes the colony bell first.
        jet = JET * max(0.0, math.cos(math.tau * self.cycle))
        ahead_x, ahead_y = math.cos(self.heading), math.sin(self.heading)
        sx, sy = agents.separate(self, SPACE)
        wx, wy = agents.wander(self, 6.0)
        current_x = CURRENT * math.sin(self.pos[1] * 0.004)  # a slow, banded current
        current_y = 0.4 * CURRENT * math.cos(self.pos[0] * 0.003)
        self.vel[0] += (jet * ahead_x + 1.5 * sx + wx + current_x - DRAG * self.vel[0]) * dt
        self.vel[1] += (jet * ahead_y + 1.5 * sy + wy + current_y - DRAG * self.vel[1]) * dt
        # Wrap around a tank a margin larger than the view, so the jump is never seen.
        self.pos[0] = (self.pos[0] + self.vel[0] * dt + MARGIN) % (W + 2 * MARGIN) - MARGIN
        self.pos[1] = (self.pos[1] + self.vel[1] * dt + MARGIN) % (H + 2 * MARGIN) - MARGIN
        # The bell turns, slowly, toward where the colony is going.
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > 1.0:
            turn = math.atan2(self.vel[1], self.vel[0]) - self.heading
            turn = (turn + math.pi) % math.tau - math.pi  # the short way round
            self.heading += turn * min(1.0, TURN * dt)
        # Slower than cruising: work harder. The rate is what the rhythm, and the eye, follow.
        self.effort = min(max(2.0 - speed / CRUISE, 0.6), 1.6)  # 1 at cruising speed
        self.beat_rate = rate * self.vigour * self.effort
        self.cycle += self.beat_rate * dt


class Siphonophores(kiln.App):
    def setup(self):
        kiln.window.title = "Siphonophore"
        kiln.clock.target_fps = 60
        self.parts = cut_colony()
        self.gui = kiln.Gui("Colony", x=16, y=16, width=280)
        self.rate = self.gui.slider("rate", 0.6, 0.1, 2.0, format="{:.2f} /s")  # pulses a second
        self.pulse = self.gui.slider("pulse", 0.45, 0.0, 1.0)  # how deep a contraction is
        self.strength = self.gui.slider("strength", 0.4, 0.0, 1.0)  # how bright the halo is
        self.bright = self.gui.slider("bright", 1800.0, 300.0, 6000.0, format="{:.0f} Hz")
        self.glow = kiln.Shader(GLOW)
        self.glow["tint"] = (0.25, 0.8, 1.0)
        self.scene = kiln.Fbo()  # the colonies are drawn into it; sized at each frame
        rng = self.rng = np.random.default_rng(1899)
        heading = rng.uniform(-math.pi, math.pi, N)
        self.pop = Colony.population(
            N,
            pos=rng.uniform((0, 0), (W, H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
            heading=heading,
            vigour=rng.uniform(0.8, 1.2, N),
            pitch=NOTES[np.arange(N) % len(NOTES)],
        )
        # Each in its own time; depth 0.6 swings a voice's loudness from 0.4 to 1.6.
        self.beat = agents.Rhythm(self.pop, rate="beat_rate", depth=0.6, rng=rng)
        # Only the voiced few sound (no partial bank, no crowd). A colony keeps its voice at
        # least 3 s, and a challenger must work 10 % harder to take it, so voices settle.
        self.voices = agents.Voices(
            self.pop, voice=voice, foreground=VOICED, bank=0, crowd=False, hold=3.0, margin=0.1
        )
        self.bind_voices(self.bright.value)
        self.bright.on_change(self.bind_voices)
        self.length = rng.uniform(220.0, 360.0, N)
        self.salience = self.pop.beat_rate.copy()
        self.paused = False
        self.caption = True

    def bind_voices(self, bright):
        """What each voice plays: the beat swells it and opens its filter up to ``bright`` Hz."""
        self.voices.bind(amp=self.beat, cutoff=(self.beat, 160.0, bright), pitch="pitch", pan="pan")

    def update(self):
        if self.paused:
            return
        pop = self.pop
        # Where each bell is now, for the steps; within the frame a step advances it itself,
        # so the jet runs at most a step or two ahead of the pulse drawn.
        pop.cycle[:] = self.beat.phase()
        for dt in kiln.clock.fixed_steps(60):
            pop.sense(SPACE)
            Colony.run(pop, dt, self.rate.value, rng=self.rng)
        pop.pan[:] = np.clip(2 * pop.pos[:, 0] / W - 1, -1, 1) * 0.7  # heard where it is
        # The hardest workers are heard: effort eased over about two seconds, since it swings
        # within every stroke, and a ranking that swings would hand the voices round.
        self.salience += (pop.beat_rate - self.salience) * min(1.0, kiln.clock.dt / 2.0)
        self.voices.update(salience=self.salience)

    def draw(self):
        w, h = kiln.window.size
        pw, ph = kiln.window.pixel_size
        if (self.scene.width, self.scene.height) != (pw, ph):
            self.scene.allocate(pw, ph)  # a new size only when the window's changes
        zoom = max(pw / W, ph / H)  # the tank's points to the Fbo's pixels, covering it
        pop = self.pop
        phase = math.tau * self.beat.phase()  # radians, read once for this frame
        lit = 205 + 50 * (0.5 + 0.5 * np.sin(phase))  # brighter as the bell contracts
        amp = np.clip(self.pulse.value * pop.effort, 0, 1)  # working harder, deeper strokes
        with self.scene, kiln.transform():
            kiln.background(*WATER)
            kiln.translate((pw - W * zoom) / 2, (ph - H * zoom) / 2)  # centred
            kiln.scale(zoom)
            draw_colonies(self.parts, pop.pos, pop.heading, self.length, phase, amp, lit)
        self.glow["scene"] = self.scene.texture
        self.glow["spread"] = SPREAD * zoom
        self.glow["strength"] = self.strength.value
        with self.glow:
            self.scene.draw(0, 0, w, h)
        if self.caption and w >= 8 * len(CREDIT) + 32:  # the bitmap font: 8 points a character
            kiln.fill(200, 220, 230, 160)
            kiln.text(CREDIT, 16, h - 20)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Siphonophores(), W, H, "Siphonophore")
