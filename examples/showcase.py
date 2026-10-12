"""Every Kiln feature in one live window: twenty panels and a sound row you can poke at.

Each panel exercises one part of the API and reacts to the mouse while it is
over it. The header, the status bar and the pointer layer cover the app,
window, time and input functions. This is Kiln's own feature map rather than
a port: when a feature lands, it gets a place here too, and the grid makes
room for it. Panels 12 to 15 are the GPU objects: images and textures, an Fbo,
a Shader material, and a Mesh against a Vbo. Then come TrueType text and a
kiln.Gui of its own, pinned inside its panel; instancing (thousands of arrows in
one draw); GPGPU particles stepped in float Fbos; and kiln.agents, a flock and
its predator deciding with one behaviour tree, the flock grazing a moss Field,
breeding and dying. The wide panel along the bottom is sound: silent until you
click it (it needs the sound extra, kiln-gl[sound]). The
Rose Gui is pinned: it snaps back if its header is dragged, and Tab never hides it
(a Tab mid-drag ends the drag). In a window too small for it to fit beside the rose
it starts folded, and its chevron unfolds it.

Mouse   hover a panel to steer it, click for ripples, drag to paint,
        scroll to grow the tree, click the style panel to change style,
        hover the text panel to wrap and wave its type, work the rose's
        controls (slider, choice, button) in the GUI panel, hover the
        particles to stir them and the agents to see their behaviour tree,
        click the sound panel to play a note (x sets the pitch) and a bar of drums,
        drop a file on the window
Keys    space pause   t trails   c clear trails   b background colour
        1 / 2 / 3 / 0  30 / 60 / 120 fps / uncapped   v vsync
        n texture filter   e texture wrap   s save a screenshot
        f fullscreen   w windowed   r reset clock   esc or q quit
        tab shows the control panel (a kiln.Gui): a slider sets the animation speed, a button
        resets the clock (r), and a label reads the frame rate

Run: uv run python examples/showcase.py [--frames N]
"""

import importlib.util
import math
import tempfile
from pathlib import Path

import numpy as np
from _common import run_example

import kiln
from kiln import (
    BlendMode,
    BufferUsage,
    Color,
    Key,
    MouseButton,
    PolyWindingMode,
    PrimitiveMode,
    RectMode,
    TextureFilter,
    TextureFormat,
    TextureWrap,
    agents,
)

# The panels in grid order, as (title, the Showcase method that draws it). A new
# feature's panel goes on the end; the grid and the window grow to fit it.
PANELS = [
    ("primitives", "p_primitives"),
    ("color", "p_color"),
    ("blend modes", "p_blend"),
    ("transforms", "p_transforms"),
    ("style stack", "p_style"),
    ("shapes & winding", "p_winding"),
    ("curves", "p_curves"),
    ("bulk numpy draws", "p_bulk"),
    ("noise & random", "p_noise"),
    ("math helpers", "p_math"),
    ("input & events", "p_input"),
    ("images & textures", "p_images"),
    ("offscreen Fbo", "p_fbo"),
    ("shader material", "p_shader"),
    ("Mesh & Vbo", "p_mesh"),
    ("TrueType text", "p_text"),
    ("kiln.Gui", "p_gui"),
    ("instancing", "p_instancing"),
    ("GPGPU particles", "p_gpgpu"),
    ("agents", "p_agents"),
    ("sound", "p_sound"),  # wide: it spans the window under the grid
]

# The design canvas, derived from the panel count: a near-square grid that
# grows a column before it grows a row, since screens are wide (16 panels: 4 x 4;
# 17 to 20: 5 x 4). A smaller, bigger or fullscreen window scales it to fit. Keep the
# grid full: tests/test_showcase_coverage.py fails while a row has empty cells (20 now).
HEADER, FOOTER, GAP = 48, 40, 8
PW, PH = 310, 250
SOUND = len(PANELS) - 1  # the index of the wide sound panel under the grid
SOUND_H = 150
COLS = math.ceil(math.sqrt(SOUND))
ROWS = math.ceil(SOUND / COLS)
W = GAP + COLS * (PW + GAP)  # 1598 for 5 columns
H = HEADER + FOOTER + GAP + ROWS * (PH + GAP) + SOUND_H + GAP  # 1286 for 4 rows
LOW_NOTE, NOTES = 48, 25  # the sound panel's x runs over two octaves of MIDI notes, C3 to C5
# A click also plays one bar of drums: a row of 16 steps each (X is an accent), then a bar
# of rest, during which the groove stops. The grid of steps is drawn, with its playhead.
GROOVE = [("kick", "X...x...X...x..."), ("snare", "....x.......x..x"), ("hat", "x.x.x.x.x.x.x.xX")]
GROOVE_BPM = 122
STEP_X, STEP_W = 56, 8.5  # the step grid's left edge and step width, in the sound panel
SPECTRUM_X = 210  # the spectrum's left edge, right of the step grid
BANDS = 64

BG = (18, 16, 20)
PANEL = (30, 27, 34)
INK = (244, 236, 226)
DIM = (150, 140, 152)
EMBER = (255, 107, 82)
GOLD = (255, 196, 92)
TEAL = (64, 200, 190)
JAR = Path(__file__).resolve().parent.parent / "docs/assets/images/ming-jar-dragon.jpg"
SHOT = Path(tempfile.gettempdir()) / "kiln-showcase.png"
FILTERS = [TextureFilter.NEAREST, TextureFilter.LINEAR]
WRAPS = [TextureWrap.CLAMP_TO_EDGE, TextureWrap.REPEAT, TextureWrap.MIRRORED_REPEAT]
FBO_SIZE = (290, 190)
BACKGROUNDS = [BG, (12, 22, 30), (34, 14, 20), (44, 44, 48)]
FPS = {ord("1"): 30, ord("2"): 60, ord("3"): 120, ord("0"): 0}
# Anti-aliased type for the header; a font needs no window, so it can be made here.
TITLE_FONT = kiln.TrueTypeFont("Inter SemiBold", 15)
# The text panel's type: one big word, the three bundled weights, a paragraph, a wave.
WORD = kiln.TrueTypeFont("Inter SemiBold", 46)
FACES = [
    ("Regular 12", kiln.TrueTypeFont("Inter", 12)),
    ("Medium 16", kiln.TrueTypeFont("Inter Medium", 16)),
    ("SemiBold 21", kiln.TrueTypeFont("Inter SemiBold", 21)),
]
BODY = kiln.TrueTypeFont("Inter", 12)
BODY.line_height = 15
WAVE = kiln.TrueTypeFont("Inter Medium", 14)
PARAGRAPH = (
    "Inter ships with Kiln in three weights. Each glyph is drawn for the "
    "screen's pixel density, kerned in pairs, and all the text in a row "
    "costs one draw call."
)
WAVE_TEXT = "text on a path, one glyph at a time"
INKS = {"ember": EMBER, "teal": TEAL, "gold": GOLD}
TUNER = (8, 30)  # the rose's kiln.Gui, from the GUI panel's corner; the rose goes beside it
ROSE_R = 54  # the rose's radius at rest, when there is room for it
ROSE_MIN = 36  # the least radius the rose keeps beside the unfolded Gui, or the Gui folds
# The GUI panel's two lines of text (bitmap baselines), and how far their ink rises above.
READOUT_Y, CAPTION_Y, TEXT_TOP = 222, 244, 14
# Tab with any of these held is not the library's Tab (kiln.Gui ignores it too).
TAB_MODIFIERS = Key.SHIFT | Key.CONTROL | Key.ALT | Key.SUPER

# Every form set_color takes, plus set_hex_color, as (label, setter).
COLOR_FORMS = [
    ("g", lambda: kiln.set_color(200)),
    ("ga", lambda: kiln.set_color(200, 90)),
    ("rgb", lambda: kiln.set_color(255, 107, 82)),
    ("rgba", lambda: kiln.set_color(255, 107, 82, 110)),
    ("Col", lambda: kiln.set_color(Color.SKY_BLUE)),
    ("hex", lambda: kiln.set_hex_color(0xFFC45C, 160)),
]
NAMED = [
    "RED",
    "ORANGE",
    "GOLD",
    "LIME",
    "TEAL",
    "SKY_BLUE",
    "INDIGO",
    "PURPLE",
    "PINK",
    "CHOCOLATE",
    "SILVER",
    "WHITE",
]
WINDING = [
    ("ODD", "ODD"),
    ("NONZERO", "NONZ"),
    ("POSITIVE", "POS"),
    ("NEGATIVE", "NEG"),
    ("ABS_GEQ_TWO", ">=2"),
]


# A material: Kiln calls shade() for every pixel of what is drawn under it.
MATERIAL = """
uniform float speed;
vec4 shade(Material m) {
    float r = length(m.uv - 0.5) * 2.0;
    float wave = 0.5 + 0.5 * sin(m.time * speed - m.position.x * 0.04);
    vec3 c = mix(vec3(1.0, 0.42, 0.32), vec3(0.25, 0.8, 0.75), m.uv.y);
    return vec4(mix(c, vec3(1.0), (1.0 - r) * wave), m.color.a);
}
"""
# A typo (speeed), to show that a bad source raises ShaderError rather than drawing nothing.
BROKEN = MATERIAL.replace("m.time * speed", "m.time * speeed")

# Instancing: one arrow, drawn once per row of its per-instance attributes, in one call.
RINGS, PER_RING = 8, 256  # the instancing panel's arrows: 2,048 on 8 orbits
ARROW = np.array([(1.0, 0.0), (-0.7, 0.65), (-0.25, 0.0), (1.0, 0.0), (-0.25, 0.0), (-0.7, -0.65)])
ARROW_VERTEX = """
in vec4 position;
in vec2 center;  // per instance from here on
in float angle;
in float size;
in vec4 tint;
uniform mat4 modelViewProjectionMatrix;
out vec4 v_color;
void main() {
    float c = cos(angle), s = sin(angle);
    vec2 p = mat2(c, s, -s, c) * position.xy * size + center;
    v_color = tint;
    gl_Position = modelViewProjectionMatrix * vec4(p, 0.0, 1.0);
}
"""
ARROW_FRAGMENT = """
in vec4 v_color;
out vec4 fragColor;
void main() { fragColor = v_color; }
"""

# GPGPU: the particles live in a float texture, one pixel each (x, y, vx, vy), and a
# material steps them all at once into a second Fbo; then the two swap (ping-pong).
FIELD = (290, 198)  # the particles' box in the GPGPU panel, in points
STATE = (128, 64)  # the state texture: 8,192 particles
CURL = """
vec2 hash2(vec2 p) {
    p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return fract(sin(p) * 43758.5453) * 2.0 - 1.0;
}
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
    return mix(mix(dot(hash2(i), f), dot(hash2(i + vec2(1, 0)), f - vec2(1, 0)), u.x),
               mix(dot(hash2(i + vec2(0, 1)), f - vec2(0, 1)),
                   dot(hash2(i + vec2(1, 1)), f - vec2(1, 1)), u.x), u.y);
}
float potential(vec2 p, float t) {
    return noise(p + vec2(0.0, t)) + 0.5 * noise(p * 2.3 - vec2(t, 0.0));
}
vec2 curl(vec2 p, float t) {
    const float e = 0.01;
    float dx = potential(p + vec2(e, 0.0), t) - potential(p - vec2(e, 0.0), t);
    float dy = potential(p + vec2(0.0, e), t) - potential(p - vec2(0.0, e), t);
    return vec2(dy, -dx) / (2.0 * e);
}
"""
FLOW = (
    CURL
    + """
uniform sampler2D state;
uniform vec2 field;
uniform float frame;
uniform vec3 stir;  // the mouse in the field, and 1 while it is there
float random(vec2 id, float salt) {
    return fract(sin(dot(id + salt, vec2(12.9898, 78.233))) * 43758.5453);
}
vec4 shade(Material m) {
    vec2 id = floor(m.position);
    vec4 s = texelFetch(state, ivec2(id), 0);
    vec2 v = mix(s.zw, 0.8 * curl(s.xy / field.y * 2.4, frame * 0.004), 0.08);
    vec2 d = s.xy - stir.xy;
    float near = stir.z * exp(-dot(d, d) / 900.0);  // about 30 points round the mouse
    v += near * (vec2(-d.y, d.x) * 0.08 + d * 0.03);  // a swirl, and outwards
    vec2 x = s.xy + v;
    bool outside = any(lessThan(x, vec2(0.0))) || any(greaterThan(x, field));
    if (outside || random(id, frame) < 0.002) {  // respawn somewhere new
        x = vec2(random(id, frame + 1.0), random(id, frame + 2.0)) * field;
        v = vec2(0.0);
    }
    return vec4(x, v);
}
"""
)
# A raw shader draws the particles: point gl_VertexID reads its own pixel of the state.
GLOW_VERTEX = """
uniform sampler2D state;
uniform mat4 modelViewProjectionMatrix;
uniform float pixelRatio;
out vec3 v_color;
void main() {
    ivec2 size = textureSize(state, 0);
    vec4 s = texelFetch(state, ivec2(gl_VertexID % size.x, gl_VertexID / size.x), 0);
    float speed = length(s.zw);
    v_color = mix(vec3(0.25, 0.78, 0.75), vec3(1.0, 0.42, 0.32), smoothstep(0.2, 1.2, speed));
    v_color += vec3(1.0, 0.8, 0.4) * smoothstep(1.2, 2.2, speed);
    gl_Position = modelViewProjectionMatrix * vec4(s.xy, 0.0, 1.0);
    gl_PointSize = 1.6 * pixelRatio;
}
"""
GLOW_FRAGMENT = """
in vec3 v_color;
out vec4 fragColor;
void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    fragColor = vec4(v_color, 0.55 * max(1.0 - d * d, 0.0));
}
"""


# Agents: a flock and its predator in one kiln.agents Population, and one behaviour tree
# that decides for all of them each step. The flock grazes a moss Field and lives off it:
# it pays for living, has children with energy to spare and dies hungry or caught.
WORLD = (298, 198)  # the agents' box in their panel, in points; it wraps round
FLOCK_N = 199  # prey; one predator makes 200
ROOM = FLOCK_N + 1  # the most the panel holds: children fill the places of the dead
PREY = 0  # the index of "prey" in the population's kinds
FLOCK, BOLT, CHASE, PROWL = range(4)  # what an agent is doing: the tree sets it
SPEEDS = np.array([42.0, 80.0, 70.0, 34.0])  # top speed in each mode, points a second
SIGHT, FEAR = 60.0, 38.0  # how far the agents see, and how close the predator scares
MOSS_CELLS = (50, 33)  # the moss Field's grid over WORLD: about 6 points a cell
REGROW = 0.12  # how fast the moss grows back, per second
BITE = 0.6  # moss a prey eats a second, from the cell under it (a full cell holds 1)
LIVE = 0.25  # energy a prey burns a second
BREED = 1.2  # energy a prey needs to have a child, which takes half
REMAINS = 0.3  # moss a prey that starves leaves
CATCH = 4.0  # how close the predator comes to catch the prey it hunts
MOSS = (78, 128, 80, 96)  # faint: the flock reads over it


@agents.condition
def predator_near(pop, idx):
    return (pop.kind[idx] == PREY) & (pop.senses.nearest_of("predator")[1][idx] < FEAR)


@agents.condition
def prey_in_sight(pop, idx):
    senses: agents.Senses = pop.senses  # this step's neighbours, found once by pop.sense
    return np.isfinite(senses.nearest_of("prey")[1][idx])


def set_mode(mode):
    """A leaf that puts every agent reaching it in ``mode``, named after the mode."""

    def act(pop, idx):
        pop.mode[idx] = mode
        return agents.Status.RUNNING

    act.__name__ = ("flock", "bolt", "hunt", "prowl")[mode]
    return agents.leaf(act)


BRAIN = agents.Selector(
    agents.Sequence(predator_near, set_mode(BOLT), name="scared: bolt"),
    agents.Sequence(
        agents.is_kind("prey", name="is prey"), set_mode(FLOCK), name="prey: flock, graze"
    ),
    agents.Sequence(prey_in_sight, set_mode(CHASE), name="sees prey: hunt"),
    set_mode(PROWL),
    name="flock and predator",
)
TREE_SCALE = 0.72  # the tree's panel, shrunk to fit inside the agents panel


def origin(i):
    """Top-left corner of panel ``i`` on the canvas."""
    if i == SOUND:
        return GAP, HEADER + GAP + ROWS * (PH + GAP)
    return GAP + (i % COLS) * (PW + GAP), HEADER + GAP + (i // COLS) * (PH + GAP)


def panel_size(i):
    """Width and height of panel ``i``."""
    return (W - 2 * GAP, SOUND_H) if i == SOUND else (PW, PH)


def slot(name):
    """The grid index of the panel the Showcase method ``name`` draws: ``origin(slot(...))``."""
    return [method for _, method in PANELS].index(name)


def panel_at(x, y):
    """The panel under canvas point (x, y), or None."""
    for i in range(len(PANELS)):
        px, py = origin(i)
        w, h = panel_size(i)
        if px <= x < px + w and py <= y < py + h:
            return i
    return None


def rose_room(w, h):
    """The rose's centre and radius in the GUI panel, beside a w x h Gui (canvas units) at TUNER.

    The rose goes right of the Gui or under it, wherever it can be bigger, and keeps
    clear of the panel's text: of the readout line too, unless the Gui reaches past it.
    """
    gx, gy = TUNER
    floor = (READOUT_Y if gy + h <= READOUT_Y - TEXT_TOP else CAPTION_Y) - TEXT_TOP
    best = None
    for x0, y0 in ((gx + w + 8, gy), (8, gy + h + 8)):  # right of the Gui, then under it
        x1, y1 = PW - 8, floor
        r = min(ROSE_R, (x1 - x0) / 2, (y1 - y0) / 2)
        if best is None or r > best[2]:
            best = ((x0 + x1) / 2, (y0 + y1) / 2, r)
    return best


def text(s, x, y, color=DIM):
    kiln.set_color(*color)
    kiln.draw_bitmap_string(s, x, y)


def ring(cx, cy, r, n=28, reverse=False):
    """Points of a circle as an (n, 2) array: clockwise on screen (y down), or reversed."""
    a = np.linspace(0.0, math.tau, n, endpoint=False)
    pts = np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])
    return pts[::-1] if reverse else pts


def key_name(code):
    try:
        return Key(code).name
    except ValueError:
        return chr(code) if 32 < code < 127 else str(code)


class Showcase(kiln.App):
    # --- lifecycle ---------------------------------------------------------

    def setup(self):
        kiln.set_window_title("kiln showcase")
        kiln.set_escape_quits_app(False)  # ESC reaches key_pressed; we quit ourselves
        kiln.set_frame_rate(60)
        kiln.set_vertical_sync(True)
        kiln.set_circle_resolution(64)  # oF parity only: circles are SDFs, always smooth
        kiln.seed_random(7)
        kiln.set_background_color(*BG)
        kiln.background(*BG)

        self.fps_target = 60
        self.vsync = True
        self.bg_index = 0
        self.paused = False
        self.wipe = False
        self.t = 0.0  # animation clock, frozen while paused
        self.canvas = (1.0, 0.0, 0.0)  # scale, offset x, offset y
        self.cx = self.cy = -1.0  # the mouse on the canvas
        self.hover = None  # panel under the mouse
        self.mods = 0
        self.last_key = None
        self.last_released = None
        self.last_button = None
        self.scroll = 0.0
        self.depth = 8
        self.in_window = False
        self.dropped = "drop a file on the window"
        self.resized = None
        self.ripples = []  # [x, y, age, color]
        self.trail = []  # [x, y, age]
        self.hist = np.zeros(31)
        self.style_index = 0
        self.styles = [
            ("ink", kiln.Style(color=(*GOLD, 255), fill=False, line_width=3)),
            ("wash", kiln.Style(color=(*TEAL, 150), rect_mode=RectMode.CENTER)),
            ("glow", kiln.Style(color=(*EMBER, 200), blend_mode=BlendMode.ADD)),
        ]
        # Sound stays off until the first click: no audio device, and Numba is not even imported.
        self.sound_missing = importlib.util.find_spec("numba") is None
        self.sound_on = False
        self.synth = self.pluck = None
        self.groove = None  # the Sequencer, made on the first click
        self.note = None  # the last note played, as a MIDI number
        self.panels = [(title, getattr(self, name)) for title, name in PANELS]
        n = 420
        self.phyllo_colors = np.array(
            [list(Color.from_hsb(i * 255 / n, 190, 255, 230)) for i in range(n)]
        )
        gx, gy = np.meshgrid(np.arange(14), np.arange(9))
        self.grid = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
        self.setup_gpu_objects()
        self.setup_agents()
        # A control panel, drawn by Kiln on top of everything; Tab shows it.
        self.gui = kiln.Gui("Showcase", x=W - 276, y=HEADER + GAP)
        self.gui.visible = False
        self.speed: kiln.Parameter = self.gui.slider("animation speed", 1.0, 0.0, 3.0)
        self.gui.button("reset clock", kiln.reset_elapsed_time_counter, tip="the r key")
        self.fps: kiln.Parameter = self.gui.label("frame rate")
        self.gui.graph("fps", kiln.get_frame_rate, 0, 120, tip="the last two seconds")
        self.controls_shown = False
        self.wrap = 200.0  # the text panel's column width
        self.rose_angle = 0.0
        self.burst = 0.0
        # A second Gui, always shown, pinned inside the GUI panel: it tunes the rose.
        self.tuner = kiln.Gui("Rose", width=176)
        self.petals: kiln.Parameter = self.tuner.slider("petals", 6, 3, 12, tip="an int slider")
        self.spin: kiln.Parameter = self.tuner.slider("spin", 0.6, -2.0, 2.0)
        self.ink: kiln.Parameter = self.tuner.choice("ink", list(INKS))
        self.tuner.button("burst", self.burst_rose, tip="a ripple from the rose")
        self.tuner_height = self.tuner.height  # unfolded, in points
        self.tuner_fits = None  # whether the unfolded Gui fits beside the rose, at this scale
        self.pin_tuner()  # sets self.rose (its centre and radius in the panel) and self.readout

    def setup_agents(self):
        """The agents panel's flock and predator, their moss, and the tree that decides."""
        self.agent_rng = np.random.default_rng(11)
        n = FLOCK_N + 1
        heading = self.agent_rng.uniform(0, math.tau, n)
        self.flock = agents.Population(
            n,
            kinds=("prey", "predator"),
            kind=[PREY] * FLOCK_N + [1],
            pos=self.agent_rng.uniform((0, 0), WORLD, (n, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * SPEEDS[FLOCK],
            mode=np.zeros(n, np.int8),
            energy=self.agent_rng.uniform(0.4, 1.0, n),
        )
        self.brain = agents.Tree(self.flock, BRAIN)
        # Moss grows back toward a patchy cap, thick in some places and thin in others.
        cx, cy = np.meshgrid(*(np.arange(c) * 0.12 for c in MOSS_CELLS), indexing="ij")
        patches = np.clip(1.6 * kiln.noise(cx, cy) - 0.35, 0.05, 1.0)
        self.moss = agents.Field(
            MOSS_CELLS, WORLD, regrow=REGROW, cap=patches, edge=agents.FieldEdge.WRAP
        )  # the moss wraps round, as the world does
        self.moss.values[:] = patches
        for _ in range(240):  # let the flock form before the first frame
            self.step_agents(1 / 60)

    def step_agents(self, dt):
        """Sense, decide, steer, move, eat, live: one step of the flock and its predator."""
        pop, rng, moss = self.flock, self.agent_rng, self.moss
        pop.sense(SIGHT)  # once per step: the tree and the forces read it
        self.brain.tick()  # every agent picks its mode
        hunter = pop.senses.nearest_of("predator")[0]
        quarry = pop.senses.nearest_of("prey")[0]
        # Flocking prey graze: a hungry one heads up the moss's slope, toward thicker moss.
        hungry = np.clip(1 - pop.energy / BREED, 0, 1) * (pop.mode == FLOCK)
        slope = np.zeros_like(pop.pos)
        slope[hungry > 0] = moss.gradient(pop.pos[hungry > 0])
        hungry *= np.abs(slope).max(axis=1) > 1e-4  # on even moss, just flock
        forces = np.select(
            [pop.mode[:, None] == mode for mode in (FLOCK, BOLT, CHASE)],
            [
                2.5 * agents.separate(pop, 8)
                + 1.2 * agents.align(pop, 30)
                + 0.8 * agents.cohere(pop, 30)
                + agents.wander(pop, 40, rng)
                + hungry[:, None] * agents.seek(pop, pop.pos + slope, SPEEDS[FLOCK]),
                3.0 * agents.evade(pop, pop.pos[hunter], pop.vel[hunter], SPEEDS[BOLT]),
                2.0 * agents.pursue(pop, pop.pos[quarry], pop.vel[quarry], SPEEDS[CHASE]),
            ],
            agents.wander(pop, 60, rng) + agents.arrive(pop, np.divide(WORLD, 2), 34, 80),
        )
        pop.vel += forces * dt
        pop.step(dt, SPEEDS[pop.mode])
        pop.pos %= WORLD
        # Eat, pay for living, die hungry or caught, and fill the room the dead leave.
        prey = pop.kind == PREY
        pop.energy[prey] += moss.take(pop.pos[prey], BITE * dt)
        moss.step(dt)
        agents.metabolize(pop, dt, LIVE * prey)  # the predator lives on: it never tires
        caught = np.zeros(len(pop), bool)
        chaser = np.flatnonzero(~prey & (pop.mode == CHASE) & (quarry >= 0))
        near = np.linalg.norm(pop.pos[quarry[chaser]] - pop.pos[chaser], axis=1) < CATCH
        caught[quarry[chaser][near]] = True
        dead = caught | (prey & (pop.energy <= 0))
        agents.die(pop, dead, leave=moss, amount=np.where(caught, 0.0, REMAINS))
        ready = np.flatnonzero((pop.kind == PREY) & (pop.energy > BREED))
        agents.reproduce(pop, ready[: max(ROOM - len(pop), 0)], rng=rng, spread=2.0)

    def setup_gpu_objects(self):
        """Builds what panels 12 to 15 draw with: Image, Texture, Fbo, Shaders, Mesh and Vbos."""
        self.jar = kiln.Image(JAR)
        self.filter_index = self.wrap_index = 0
        self.shot = "s saves a screenshot"
        self.save_shot = False
        # An 8 x 8 checker texture; its filter and wrap are the 'n' and 'e' keys.
        check = np.indices((8, 8)).sum(axis=0) % 2
        pixels = np.where(check[..., None], (255, 196, 92, 255), (64, 200, 190, 255))
        self.tile = kiln.Texture(8, 8, TextureFormat.RGBA8)
        self.tile.load_data(pixels.astype(np.uint8))
        self.tile.set_texture_min_mag_filter(FILTERS[0])

        # A float Fbo keeps the faint end of a trail that an 8-bit one rounds away.
        self.fbo = kiln.Fbo(*FBO_SIZE, TextureFormat.RGBA16F)
        with self.fbo:
            kiln.clear(0, 0, 0, 255)

        self.material = kiln.Shader(MATERIAL)
        self.material["speed"] = 4.0
        self.shader_error = "no error raised"
        try:
            kiln.Shader(BROKEN)
        except kiln.ShaderError as error:
            # The first line Kiln locates ("line N: ..."), else the first non-empty one.
            lines = [line.strip() for line in str(error).splitlines() if line.strip()]
            located = [line for line in lines if line.startswith("line ")]
            self.shader_error = (located or lines or ["ShaderError"])[0][:37]

        # A Mesh is sent to the GPU at every draw; a Vbo once. TRIANGLE_FAN: a wheel.
        a = np.linspace(0.0, math.tau, 13)
        rim = np.column_stack([np.cos(a), np.sin(a)]) * 52
        hues = [list(Color.from_hsb(i * 255 / 13, 200, 255)) for i in range(13)]
        self.fan = kiln.Mesh(
            vertices=np.vstack([[0, 0], rim]),
            colors=[[255, 255, 255, 255], *hues],
            mode=PrimitiveMode.TRIANGLE_FAN,
        )
        # A TRIANGLE_STRIP ribbon, kept on the GPU in a STATIC Vbo, drawn eight times.
        y = np.linspace(0, -52, 10)
        ribbon = np.column_stack([np.tile([-5.0, 5.0], 10), np.repeat(y, 2)])
        shade = np.repeat(np.linspace(90, 255, 10), 2)
        self.ribbon = kiln.Vbo(
            vertices=ribbon,
            colors=np.column_stack([shade, shade * 0.6, np.full(20, 80), np.full(20, 255)]),
            mode=PrimitiveMode.TRIANGLE_STRIP,
            usage=BufferUsage.STATIC,
        )
        # A LINE_STRIP wave whose vertices change every frame, so usage STREAM.
        self.wave_x = np.linspace(12, PW - 12, 90)
        self.wave = kiln.Vbo(
            vertices=np.column_stack([self.wave_x, np.zeros(90)]),
            mode=PrimitiveMode.LINE_STRIP,
            usage=BufferUsage.STREAM,
        )
        self.setup_gpgpu()
        self.setup_instancing()

    def setup_instancing(self):
        """The instancing panel: one arrow in a Vbo, and a row of attributes per copy."""
        ring = np.repeat(np.arange(RINGS), PER_RING)
        n = len(ring)
        self.orbit = 14 + 10.5 * ring  # each arrow's orbit, and its own speed round it
        along = np.tile(np.arange(PER_RING), RINGS) * math.tau / PER_RING
        self.orbit_start = along + ring * 0.4
        self.orbit_speed = (0.3 + 0.04 * ring) * np.where(ring % 2, -1.0, 1.0)
        hue = (200 + 10 * ring + 22 * np.sin(along)) % 255  # its own colour
        tint = [list(Color.from_hsb(h, 170, 255, 230)) for h in hue]
        self.arrow_shader = kiln.Shader(vertex=ARROW_VERTEX, fragment=ARROW_FRAGMENT)
        self.arrows = kiln.Vbo(
            vertices=ARROW,
            instance_attributes={
                "center": np.zeros((n, 2)),
                "angle": np.zeros(n),
                "size": np.full(n, 3.4),
                "tint": np.array(tint) / 255,
            },
        )

    def setup_gpgpu(self):
        """The GPGPU panel's two RGBA32F state Fbos, its step material and its point shader."""
        rng = np.random.default_rng(5)
        state = np.zeros((STATE[1], STATE[0], 4), np.float32)
        state[..., :2] = rng.uniform((0, 0), FIELD, (STATE[1], STATE[0], 2))
        f32 = TextureFormat.RGBA32F
        self.state = [kiln.Fbo(*STATE, f32), kiln.Fbo(*STATE, f32)]
        self.state[0].get_texture().load_data(state)
        self.flow = kiln.Shader(FLOW)
        self.flow["field"] = FIELD
        self.flow["stir"] = (0.0, 0.0, 0.0)
        self.particles = kiln.Vbo(
            vertices=np.zeros((STATE[0] * STATE[1], 2)), mode=PrimitiveMode.POINTS
        )
        self.glow = kiln.Shader(vertex=GLOW_VERTEX, fragment=GLOW_FRAGMENT)
        self.flow_frame = 0
        for _ in range(60):  # let the streams form before the first frame
            self.step_gpgpu()

    def step_gpgpu(self):
        """One step of every particle: read one state Fbo, write the other, swap them."""
        src, dst = self.state
        self.flow["state"] = src
        self.flow["frame"] = self.flow_frame
        with dst, self.flow:
            kiln.enable_blend_mode(BlendMode.DISABLED)  # written as is: these are not colours
            kiln.draw_rectangle(0, 0, *STATE)
        self.state.reverse()
        self.flow_frame += 1

    def update(self):
        dt = min(kiln.get_last_frame_time(), 0.1)
        if self.gui.visible:
            self.fps.value = f"{kiln.get_frame_rate():.0f}"
        if not self.paused:
            self.t += dt * self.speed.value
            for _ in kiln.fixed_steps(60):  # 60 steps a second at any frame rate
                for _ in range(60):
                    b = round(kiln.random_gaussian(15, 5))
                    if 0 <= b < len(self.hist):
                        self.hist[b] += 1
            if self.hist.max() > 400:
                self.hist *= 0.5

        self.refit()
        self.update_fbo()
        self.update_gpgpu()
        if self.groove is not None and self.groove.playing and self.groove.bar >= 1:
            self.groove.stop()  # one bar: the rest bar is playing, so nothing is cut short
        if not self.paused:
            for step in kiln.fixed_steps(60):  # not dt: the timers below use the frame's
                self.step_agents(step)
        if not self.paused:
            self.rose_angle += dt * self.spin.value
        self.burst = max(0.0, self.burst - dt * 1.5)
        self.tuner.accent = INKS[self.ink.value]

        for r in self.ripples:
            r[2] += dt
        self.ripples = [r for r in self.ripples if r[2] < 1.2]
        for p in self.trail:
            p[2] += dt
        self.trail = [p for p in self.trail if p[2] < 1.5]

    def update_fbo(self):
        """Fades the Fbo a little, then draws a comet and a dot at the mouse into it."""
        fbo = slot("p_fbo")
        px, py = origin(fbo)
        mx, my = self.cx - px - 10, self.cy - py - 36
        inside = self.hover == fbo and 0 <= mx < FBO_SIZE[0] and 0 <= my < FBO_SIZE[1]
        with self.fbo:
            kiln.fill()
            kiln.set_color(0, 0, 0, 22)
            kiln.draw_rectangle(0, 0, *FBO_SIZE)
            a = self.t * 2.2
            kiln.set_color(Color.from_hsb((self.t * 40) % 255, 190, 255))
            kiln.draw_circle(
                FBO_SIZE[0] / 2 + 100 * math.cos(a),
                FBO_SIZE[1] / 2 + 60 * math.sin(a * 1.3),
                7,
            )
            if inside:
                kiln.set_color(*GOLD)
                kiln.draw_circle(mx, my, 5)

    def update_gpgpu(self):
        """Steps the GPGPU panel's particles 60 times a second; the mouse stirs them."""
        gp = slot("p_gpgpu")
        px, py = origin(gp)
        mx, my = self.cx - px - 10, self.cy - py - 32
        self.flow["stir"] = (mx, my, 1.0 if self.hover == gp else 0.0)
        if not self.paused:
            for _ in kiln.fixed_steps(60):
                self.step_gpgpu()

    def draw(self):
        auto = kiln.get_background_auto()
        if not auto:
            # Trails: nothing is cleared, so fade the last frame a little instead.
            if self.wipe:
                kiln.clear(kiln.get_background_color())
                self.wipe = False
            kiln.set_color(*kiln.get_background_color()[:3], 40)
            kiln.draw_rectangle(0, 0, *kiln.get_window_size())
        self.panel_alpha = 255 if auto else 70

        s, ox, oy = self.canvas
        kiln.push_matrix()
        kiln.translate(ox, oy)
        kiln.scale(s)
        self.draw_header()
        for i, (title, body) in enumerate(self.panels):
            self.draw_panel(i, title, body)
        self.draw_footer()
        self.draw_pointer()
        kiln.pop_matrix()
        # The DISABLED blend cell writes translucent pixels; make the frame opaque.
        kiln.clear_alpha()
        if self.save_shot:
            self.save_shot = False
            ok = kiln.save_screen(SHOT)
            self.shot = f"saved {SHOT.name}" if ok else "save failed"

    def exit(self):
        print(f"showcase: {kiln.get_frame_num()} frames in {kiln.get_elapsed_time():.1f} s")

    # --- frame furniture ---------------------------------------------------

    def refit(self):
        """Fits the canvas to the window, re-reads the mouse through it, re-pins the rose's Gui."""
        w, h = kiln.get_window_size()
        s = min(w / W, h / H)
        self.canvas = (s, (w - W * s) / 2, (h - H * s) / 2)
        self.cx, self.cy = self.to_canvas(self.mouse_x, self.mouse_y)
        self.hover = panel_at(self.cx, self.cy) if self.in_window else None
        self.pin_tuner()

    def pin_tuner(self):
        """Puts the rose's Gui in the GUI panel, and lays the rose out beside it.

        A Gui is placed and sized in window points, not canvas units: when the window
        shrinks, the canvas does and the Gui does not, so it takes more of its panel.
        Once the unfolded Gui would leave the rose too little room (or reach the
        caption), it folds to its header, and it unfolds when the window grows back.
        """
        s, ox, oy = self.canvas
        px, py = origin(slot("p_gui"))
        self.tuner.x, self.tuner.y = ox + (px + TUNER[0]) * s, oy + (py + TUNER[1]) * s
        w, h = self.tuner.width / s, self.tuner_height / s  # unfolded, in canvas units
        fits = (
            TUNER[0] + w <= PW - TUNER[0]
            and TUNER[1] + h <= CAPTION_Y - TEXT_TOP
            and rose_room(w, h)[2] >= ROSE_MIN
        )
        if fits != self.tuner_fits:  # only as the scale crosses over: the chevron still works
            self.tuner_fits = fits
            self.tuner.collapsed = not fits
        h = self.tuner.height / s  # as it is now, folded or not
        self.readout = TUNER[1] + h <= READOUT_Y - TEXT_TOP
        self.rose = rose_room(w, h)

    def burst_rose(self):
        self.burst = 1.0
        px, py = origin(slot("p_gui"))
        cx, cy, _ = self.rose
        self.ripples.append([px + cx, py + cy, 0.0, INKS[self.ink.value]])

    def to_canvas(self, x, y):
        s, ox, oy = self.canvas
        return (x - ox) / s, (y - oy) / s

    def draw_header(self):
        kiln.set_color(*EMBER)
        kiln.draw_bitmap_string("KILN", 16, 38, 3)
        # TrueType text on a pill sized from its ink box (a kiln.Rectangle).
        title = f"v{kiln.__version__}  ·  every feature, one window"
        ink = TITLE_FONT.string_bounding_box(title, 128, 36)
        pill = kiln.Rectangle(ink.x - 10, ink.y - 6, ink.width + 20, ink.height + 12)
        kiln.set_color(*PANEL)
        kiln.draw_rect_rounded(pill.x, pill.y, pill.width, pill.height, pill.height / 2)
        kiln.set_color(*INK)
        TITLE_FONT.draw_string(title, 128, 36)
        keys = (
            "spc pause t trails c clear b bg 1-3/0 fps v vsync f/w full r clock "
            "n filter e wrap s shot tab panel q quit"
        )
        kiln.draw_bitmap_string_highlight(keys, W - 8 * len(keys) - 24, 34, PANEL, INK)

    def draw_footer(self):
        w, h = kiln.get_window_size()
        fps = f"{self.fps_target}" if self.fps_target else "max"
        stats = (
            f"fps {kiln.get_frame_rate():5.1f}/{fps}   frame {kiln.get_frame_num()}   "
            f"clock {kiln.get_elapsed_time():6.1f}s ({kiln.get_elapsed_time_millis()} ms)   "
            f"dt {kiln.get_last_frame_time() * 1000:4.1f} ms   "
            f"window {kiln.get_width()}x{kiln.get_height()} ({w}x{h})   "
            f"bg #{kiln.get_background_color().get_hex():06X}   "
            f"auto bg {kiln.get_background_auto()}   vsync {self.vsync}"
        )
        text(stats, 16, H - 16)
        if self.paused:
            kiln.draw_bitmap_string_highlight("PAUSED", W - 70, H - 16, EMBER, BG)

    def draw_panel(self, i, title, body):
        x, y = origin(i)
        mx, my = self.cx - x, self.cy - y
        hover = self.hover == i
        w, h = panel_size(i)
        kiln.push_matrix()
        kiln.translate(x, y)
        kiln.push_style()
        kiln.fill()
        kiln.set_color(*PANEL, self.panel_alpha)
        kiln.draw_rect_rounded(0, 0, w, h, 10)
        if hover:
            kiln.no_fill()
            kiln.set_line_width(1.5)
            kiln.set_color(*EMBER, 170)
            kiln.draw_rect_rounded(0, 0, w, h, 10)
            kiln.fill()
        text(f"{i + 1:02d}", 12, 22, EMBER)
        text(title, 40, 22, INK)
        body(mx, my, hover)
        kiln.pop_style()
        kiln.pop_matrix()

    def draw_pointer(self):
        """Click ripples and the drag trail, added on top, plus a raw-window crosshair."""
        kiln.push_style()
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.no_fill()
        kiln.set_line_width(2)
        for x, y, age, color in self.ripples:
            kiln.set_color(*color, 255 * (1 - age / 1.2))
            kiln.draw_circle(x, y, 6 + age * 70)
        if len(self.trail) > 1:
            pts = np.array([(x, y) for x, y, _ in self.trail])
            fade = np.array([max(0.0, 1 - age / 1.5) for _, _, age in self.trail[1:]])
            colors = np.column_stack(
                [
                    np.full_like(fade, GOLD[0]),
                    np.full_like(fade, GOLD[1]),
                    np.full_like(fade, GOLD[2]),
                    255 * fade,
                ]
            )
            kiln.set_line_width(4)
            kiln.draw_lines(pts[:-1], pts[1:], colors)
        kiln.pop_style()

        # load_identity_matrix drops the canvas scaling: these coordinates are
        # the window's own, so the crosshair sits on the real cursor.
        saved = kiln.get_current_matrix()
        kiln.load_identity_matrix()
        if self.in_window:
            kiln.set_color(*INK, 120)
            mx, my = kiln.get_mouse_x(), kiln.get_mouse_y()
            kiln.draw_line(mx - 10, my, mx - 4, my)
            kiln.draw_line(mx + 4, my, mx + 10, my)
            kiln.draw_line(mx, my - 10, mx, my - 4)
            kiln.draw_line(mx, my + 4, mx, my + 10)
        kiln.load_matrix(saved)

    # --- 01 primitives -----------------------------------------------------

    def p_primitives(self, mx, my, hover):
        t = self.t
        k = kiln.clamp(mx / PW, 0, 1) if hover else 0.5 + 0.5 * math.sin(t)
        for row, filled in ((0, True), (1, False)):
            y = 75 + row * 62
            kiln.fill() if filled else kiln.no_fill()
            kiln.set_line_width(1 + 4 * k)
            if filled:
                kiln.set_stroke_color(*INK)  # filled and outlined, in two colours
            kiln.set_color(*EMBER)
            kiln.draw_circle(36, y, 18 + 4 * math.sin(t * 2))
            kiln.set_color(*GOLD)
            kiln.draw_ellipse(100, y, 60, 30 + 10 * math.cos(t * 1.3))
            kiln.set_color(*TEAL)
            kiln.draw_rectangle(140, y - 20, 40, 40)
            kiln.set_color(200, 120, 255)
            if filled:
                kiln.draw_rect_rounded(192, y - 20, 40, 40, 2 + 18 * k)
            else:
                kiln.draw_rect_rounded_corners(192, y - 20, 40, 40, 20 * k, 2, 20 * (1 - k), 10)
            kiln.set_color(120, 200, 255)
            kiln.draw_triangle(250, y + 20, 270 + 10 * math.sin(t), y - 20, 292, y + 20)
            kiln.no_stroke()
        for j in range(9):
            kiln.set_line_width(0.5 + j * 0.7)
            kiln.set_color(*INK, 120 + j * 15)
            x = 14 + j * 19
            kiln.draw_line(x, 228, x + 10 + 6 * math.sin(t + j), 176)
        text("fill, stroke, widths", 12, 244)

        # Rect modes: one anchor (the mouse, there), a CORNER and a CENTER rectangle. The
        # anchor stays where both fit: right of the strokes, inside the panel, above the labels.
        ax, ay = (mx, my) if hover and mx > 196 and 168 < my < 232 else (246, 198)
        ax, ay = kiln.clamp(ax, 206, PW - 50), kiln.clamp(ay, 181, 204)
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.set_color(*GOLD)
        kiln.draw_rectangle(ax, ay, 44, 26)
        kiln.set_rect_mode(RectMode.CENTER)
        kiln.set_color(*TEAL)
        kiln.draw_rectangle(ax, ay, 44, 26)
        kiln.set_color(*EMBER)
        kiln.draw_line(ax - 6, ay, ax + 6, ay)
        kiln.draw_line(ax, ay - 6, ax, ay + 6)
        text(RectMode.CORNER.name, 196, 244, GOLD)
        text(kiln.get_rect_mode().name, 252, 244, TEAL)

    # --- 02 color ----------------------------------------------------------

    def p_color(self, mx, my, hover):
        shift = (mx / PW * 255) if hover else self.t * 20
        amt = kiln.clamp(my / PH, 0, 1) if hover else 0.5 + 0.5 * math.sin(self.t)

        # An HSB wheel, its hue turned by the mouse.
        for i in range(24):
            a = i / 24 * math.tau
            kiln.set_color(Color.from_hsb((i * 255 / 24 + shift) % 255, 210, 255))
            kiln.draw_circle(62 + 42 * math.cos(a), 105 + 42 * math.sin(a), 9)
        base = Color.from_hex(0xFF6B52)
        base.set_hue(shift % 255)
        kiln.set_color(base)
        kiln.draw_circle(62, 105, 22)
        text(f"#{base.get_hex():06X}", 30, 176, INK)
        text(f"h{base.get_hue():.0f} s{base.get_saturation():.0f}", 22, 192)
        text(f"b{base.get_brightness():.0f}", 46, 206)

        # get_lerped across a bar; the marker follows the mouse's y.
        a, b = Color.CORAL, Color.TEAL
        for i in range(16):
            kiln.set_color(a.get_lerped(b, i / 15))
            kiln.draw_rectangle(130 + i * 10, 40, 10, 18)
        marker = Color()
        marker.set_hsb(shift % 255, 60, 255)
        kiln.set_color(marker)
        mark = 130 + amt * 160
        kiln.draw_triangle(mark - 5, 68, mark + 5, 68, mark, 60)

        # In-place and copying operations, one swatch each.
        # The in-place forms (lerp, invert, clamp) change and return the colour;
        # the get_ forms return a new one.
        mixed = Color.GOLD.lerp(Color.MAGENTA, amt)
        sb = Color.SKY_BLUE
        sb.set_saturation(255 * amt)
        sb.set_brightness(120 + 135 * amt)
        swatches = [
            ("lerp", mixed),
            ("inv", mixed.get_inverted()),
            ("s/b", sb),
            ("clamp", Color(400, 120, -50).clamp()),
        ]
        for i, (name, c) in enumerate(swatches):
            kiln.set_color(c)
            kiln.draw_rect_rounded(130 + i * 42, 78, 34, 30, 4)
            text(name, 130 + i * 42, 124)
        # A ring round the centre swatch in its complement: invert a copy in place.
        kiln.no_fill()
        kiln.set_line_width(3)
        kiln.set_color(Color(*base).invert())
        kiln.draw_circle(62, 105, 25)
        kiln.fill()

        for i, name in enumerate(NAMED):
            kiln.set_color(getattr(Color, name))
            kiln.draw_rectangle(130 + i * 14, 134, 13, 16)

        for i, (_label, setter) in enumerate(COLOR_FORMS):
            setter()
            kiln.draw_rect_rounded(130 + i * 28, 160, 24, 24, 3)
        text("g ga rgb rgba Col hex", 130, 200)
        text(
            f"limit {Color.limit():g}   named x{len(NAMED)}",
            130,
            220,
            Color(300, 280, 260).get_clamped(),
        )
        text("hover: x hue  y lerp", 12, 244)

    # --- 03 blend modes ----------------------------------------------------

    def p_blend(self, mx, my, hover):
        # When the mouse is over a cell, the red disc follows it in every cell.
        follow = None
        if hover:
            for j in range(6):
                x0, y0 = 8 + (j % 3) * 98, 32 + (j // 3) * 106
                if x0 <= mx < x0 + 98 and y0 <= my < y0 + 106:
                    follow = (mx - x0 - 49, my - y0 - 44)
        for j, mode in enumerate(BlendMode):
            x0, y0 = 8 + (j % 3) * 98, 32 + (j // 3) * 106
            kiln.enable_alpha_blending()
            kiln.set_color(64, 60, 70)
            kiln.draw_rectangle(x0 + 2, y0, 94, 44)
            kiln.set_color(200, 194, 188)
            kiln.draw_rectangle(x0 + 2, y0 + 44, 94, 44)
            if mode == BlendMode.DISABLED:
                kiln.disable_alpha_blending()  # the same as enable_blend_mode(DISABLED)
            else:
                kiln.enable_blend_mode(mode)
            for k, col in enumerate([(255, 60, 60, 190), (60, 255, 90, 190), (70, 110, 255, 190)]):
                a = self.t * 0.8 + k * math.tau / 3
                dx, dy = 14 * math.cos(a), 14 * math.sin(a)
                if k == 0 and follow:
                    dx, dy = follow
                kiln.set_color(*col)
                kiln.draw_circle(x0 + 49 + dx, y0 + 44 + dy, 20)
            kiln.disable_blend_mode()  # back to DISABLED, the oF meaning
            kiln.enable_alpha_blending()
            text(mode.name, x0 + 4, y0 + 102)

    # --- 04 transforms -----------------------------------------------------

    def branch(self, length, depth, spread):
        kiln.set_line_width(max(depth * 0.45, 0.5))
        kiln.set_color(Color.from_hsb(10 + depth * 9, 170, 255))
        kiln.draw_line(0, 0, 0, -length)
        if depth == 0:
            return
        kiln.translate(0, -length)
        for side in (-1, 1):
            kiln.push_matrix()
            kiln.rotate_deg(side * spread + 5 * math.sin(self.t + depth))
            kiln.scale(0.72)
            self.branch(length, depth - 1, spread)
            kiln.pop_matrix()

    def p_transforms(self, mx, my, hover):
        spread = kiln.map(mx, 0, PW, 8, 55, clamp=True) if hover else 26 + 10 * math.sin(self.t)
        kiln.push_matrix()
        kiln.translate(85, 240)
        self.branch(40, self.depth, spread)
        kiln.pop_matrix()

        # A sun, a planet (rotate_rad) and a moon (rotate_z_deg), nested.
        kiln.push_matrix()
        kiln.translate(235, 85)
        kiln.push_matrix()
        kiln.rotate_z_rad(-self.t * 0.5)
        kiln.set_color(*DIM)
        for _ in range(12):
            kiln.rotate_z_deg(30)
            kiln.draw_line(40, 0, 46, 0)
        kiln.pop_matrix()
        kiln.set_color(*GOLD)
        kiln.draw_circle(0, 0, 10)
        kiln.rotate_rad(self.t)
        kiln.translate(43, 0)
        kiln.set_color(*TEAL)
        kiln.draw_circle(0, 0, 6)
        kiln.rotate_z_deg(self.t * 240)
        kiln.translate(13, 0)
        kiln.set_color(*INK)
        kiln.draw_circle(0, 0, 3)
        kiln.pop_matrix()

        # mult_matrix with a shear: rotate/translate/scale cannot make this one.
        kiln.push_matrix()
        kiln.translate(195, 160)
        kiln.mult_matrix([[1, 0.6 * math.sin(self.t), 0], [0, 1, 0], [0, 0, 1]])
        kiln.set_color(*EMBER, 200)
        kiln.draw_rectangle(0, 0, 70, 34)
        kiln.set_color(*BG)
        kiln.draw_bitmap_string("shear", 14, 22)
        m = kiln.get_current_matrix()
        kiln.pop_matrix()
        text(f"[{m[0, 0]:.2f} {m[0, 1]:+.2f} {m[0, 2]:.0f}]", 168, 220)
        text(f"depth {self.depth} (scroll)", 168, 240)

    # --- 05 style stack ----------------------------------------------------

    def nest(self, level):
        kiln.push_style()
        kiln.set_color(Color.from_hsb((level * 40 + self.t * 30) % 255, 180, 255, 220))
        if level % 2:
            kiln.no_fill()
            kiln.set_line_width(level + 1)
        else:
            kiln.fill()
        inset = level * 15
        kiln.draw_rect_rounded(14 + inset, 36 + inset, 150 - 2 * inset, 150 - 2 * inset, 10)
        if level < 4:
            self.nest(level + 1)
        kiln.pop_style()

    def p_style(self, mx, my, hover):
        self.nest(0)  # each level pushes, changes, draws, recurses and pops
        for k, (name, style) in enumerate(self.styles):
            y = 50 + k * 46
            kiln.push_style()
            kiln.set_style(style)
            kiln.draw_rectangle(232, y, 36, 26)
            kiln.draw_circle(284, y + 13, 12)
            kiln.pop_style()
            text(name, 176, y + 17, INK if k == self.style_index else DIM)
            if k == self.style_index:
                text(">", 168, y + 17, EMBER)
        kiln.push_style()
        kiln.set_style(self.styles[self.style_index][1])
        s = kiln.get_style()
        kiln.pop_style()
        text(
            f"color {tuple(int(c) for c in s.color)}\n"
            f"fill {s.fill}  width {s.line_width:g}  {s.rect_mode.name}\n"
            f"blend {s.blend_mode.name}  poly {s.poly_mode.name}",
            12,
            204,
        )
        text("click: set_style", 168, 186)

    # --- 06 shapes & winding -----------------------------------------------

    def p_winding(self, mx, my, hover):
        # Three overlapping contours; the third runs the other way, so NEGATIVE
        # has something to fill.
        for j, (mode_name, short) in enumerate(WINDING):
            x0 = 10 + j * 58
            cx, cy = x0 + 29, 82
            kiln.set_poly_mode(PolyWindingMode[mode_name])
            kiln.set_color(Color.from_hsb(j * 40 + 10, 170, 255))
            kiln.begin_shape()
            for k in range(3):
                a = self.t * 0.6 + k * math.tau / 3
                px, py = cx + 12 * math.cos(a), cy + 12 * math.sin(a)
                if k == 2 and hover and x0 <= mx < x0 + 58 and 40 <= my < 125:
                    px, py = mx, my
                kiln.vertices(ring(px, py, 15, reverse=k == 2))
                kiln.next_contour(True)
            kiln.end_shape(True)
            text(short, x0 + 29 - len(short) * 4, 136)

        # A hole: an outer star, then an inner circle with next_contour.
        kiln.set_poly_mode(PolyWindingMode.ODD)
        kiln.set_color(*EMBER)
        kiln.begin_shape()
        for i in range(16):
            r = 42 if i % 2 == 0 else 28
            a = i / 16 * math.tau + self.t * 0.3
            kiln.vertex(55 + r * math.cos(a), 192 + r * math.sin(a))
        kiln.next_contour(True)
        kiln.vertices(ring(55, 192, 14 + 6 * math.sin(self.t * 2)))
        kiln.end_shape(True)

        # Outlines: NONZERO outlines the union of overlapping contours.
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.set_poly_mode(PolyWindingMode.NONZERO)
        kiln.set_color(*TEAL)
        kiln.begin_shape()
        kiln.vertices(ring(140, 192, 24))
        kiln.next_contour(True)
        kiln.vertices(ring(165 + 8 * math.sin(self.t), 192, 24))
        kiln.end_shape(True)

        # An open polyline, then the same one closed.
        kiln.set_poly_mode(PolyWindingMode.ODD)
        for close, dy, col in ((False, -18, GOLD), (True, 18, INK)):
            kiln.set_color(*col)
            kiln.begin_shape()
            for i in range(5):
                kiln.vertex(222 + i * 18, 192 + dy + (8 if i % 2 else -8))
            kiln.end_shape(close)
        text("hole   union    open/closed", 20, 244)

    # --- 07 curves ---------------------------------------------------------

    def p_curves(self, mx, my, hover):
        res = int(kiln.map(mx, 0, PW, 1, 24, clamp=True)) if hover else 20
        kiln.set_curve_resolution(res)
        text(f"res {res}", 240, 22, GOLD)

        # A closed Catmull-Rom blob: repeat the ends so the curve wraps round.
        n = 7
        pts = []
        for i in range(n):
            r = 30 + 22 * kiln.noise(i * 0.7, self.t * 0.5)
            a = i / n * math.tau
            pts.append((80 + r * math.cos(a), 100 + r * math.sin(a)))
        kiln.set_color(*TEAL, 190)
        kiln.begin_shape()
        kiln.curve_vertex(*pts[-1])
        for p in pts:
            kiln.curve_vertex(*p)
        kiln.curve_vertex(*pts[0])
        kiln.curve_vertex(*pts[1])
        kiln.end_shape(True)
        kiln.set_color(*INK)
        for p in pts:
            kiln.draw_circle(*p, 2)

        # A petal from two bezier_vertex calls.
        w = 20 * math.sin(self.t * 1.5)
        kiln.set_color(*EMBER, 220)
        kiln.begin_shape()
        kiln.vertex(180, 120)
        kiln.bezier_vertex(190, 50 + w, 280, 60, 295, 105)
        kiln.bezier_vertex(265, 140, 215, 150 - w, 180, 120)
        kiln.end_shape(True)

        # draw_bezier and draw_curve follow no_fill; the second handle follows the mouse.
        c2 = (mx, my) if hover else (220, 215 + 25 * math.sin(self.t))
        c1 = (90, 150)
        kiln.no_fill()
        kiln.set_line_width(1)
        kiln.set_color(*DIM)
        kiln.draw_line(20, 190, *c1)
        kiln.draw_line(290, 190, *c2)
        kiln.draw_circle(*c1, 3)
        kiln.draw_circle(*c2, 3)
        kiln.set_line_width(3)
        kiln.set_color(*GOLD)
        kiln.draw_bezier(20, 190, *c1, *c2, 290, 190)
        kiln.set_line_width(2)
        kiln.set_color(200, 120, 255)
        kiln.draw_curve(0, 150, 20, 222, 290, 222, 310, 160 + 50 * math.sin(self.t))
        text("hover x: curve resolution", 12, 244)

    # --- 08 bulk numpy draws -----------------------------------------------

    def p_bulk(self, mx, my, hover):
        # draw_circles: a phyllotaxis spiral that shies away from the mouse.
        n = len(self.phyllo_colors)
        i = np.arange(n)
        ang = i * 2.39996 + self.t * 0.3
        rad = 4.0 * np.sqrt(i)
        xy = np.column_stack([92 + rad * np.cos(ang), 135 + rad * np.sin(ang)])
        if hover:
            d = xy - (mx, my)
            dist = np.hypot(d[:, 0], d[:, 1]) + 1e-6
            push = np.clip(40 - dist, 0, None) / 40 * 22
            xy += d / dist[:, None] * push[:, None]
        shift = kiln.get_frame_num() % n
        kiln.draw_circles(xy, 1.2 + 2.4 * i / n, np.roll(self.phyllo_colors, shift, axis=0))

        # draw_lines: a burst whose rays breathe with noise.
        m = 48
        a = np.linspace(0, math.tau, m, endpoint=False)
        length = 14 + 26 * kiln.noise(a * 2, np.full(m, self.t))
        centre = np.tile((245.0, 76.0), (m, 1))
        tips = centre + np.column_stack([np.cos(a), np.sin(a)]) * length[:, None]
        burst = np.column_stack([np.full(m, 255), 120 + 120 * a / math.tau, np.full(m, 90)])
        kiln.set_line_width(1.5)
        kiln.draw_lines(centre, tips, burst)

        # draw_ellipses: a row, each its own size.
        k = 8
        ex = np.column_stack([188 + np.arange(k) * 15, np.full(k, 140)])
        sizes = np.column_stack(
            [np.full(k, 12), 6 + 14 * (0.5 + 0.5 * np.sin(self.t * 3 + np.arange(k)))]
        )
        kiln.draw_ellipses(ex, sizes, (*TEAL, 220))

        # draw_rectangles: a bar meter on noise, coloured by height.
        b = 16
        heights = 6 + 54 * kiln.noise(np.arange(b) * 0.4, np.full(b, self.t * 1.2))
        corners = np.column_stack([180 + np.arange(b) * 7.5, 226 - heights])
        bars = np.column_stack([np.full(b, 6), heights])
        colors = np.column_stack(
            [150 + 100 * heights / 60, 200 - 100 * heights / 60, np.full(b, 255)]
        )
        kiln.draw_rectangles(corners, bars, colors)
        text(f"{n + m + k + b} shapes in 4 calls", 12, 244)

    # --- 09 noise & random -------------------------------------------------

    def p_noise(self, mx, my, hover):
        # 3D noise over a whole grid at once (numpy arrays in, array out).
        freq = kiln.map(mx, 0, PW, 0.03, 0.4, clamp=True) if hover else 0.15
        v = kiln.noise(self.grid[:, 0] * freq, self.grid[:, 1] * freq, self.t * 0.4)
        colors = np.outer(1 - v, (40, 30, 60)) + np.outer(v, EMBER)
        kiln.draw_rectangles(self.grid * 10 + (12, 32), 9, colors)
        text(f"noise f{freq:.2f}", 12, 140)

        # random_gaussian, accumulated into a histogram; random_uniform sparkles.
        top = self.hist.max() or 1
        hx = 170 + np.arange(len(self.hist)) * 4
        hh = self.hist / top * 80
        bars = np.column_stack([np.full_like(hh, 3), hh])
        kiln.draw_rectangles(np.column_stack([hx, 126 - hh]), bars, (*TEAL, 230))
        kiln.set_color(*INK)
        for _ in range(12):
            kiln.draw_circle(kiln.random_uniform(170, 294), kiln.random(40, 120), 1)
        text("gaussian", 170, 140)

        # 1D noise and signed_noise as polylines.
        xs = np.arange(12, 298, 3.0)
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.set_color(*GOLD)
        kiln.begin_shape()
        kiln.vertices(np.column_stack([xs, 200 - 44 * kiln.noise(xs * 0.02 + self.t)]))
        kiln.end_shape()
        kiln.set_color(*TEAL)
        kiln.begin_shape()
        kiln.vertices(np.column_stack([xs, 220 - 16 * kiln.signed_noise(xs * 0.05 - self.t)]))
        kiln.end_shape()
        text("noise / signed_noise   seed 7", 12, 244)

    # --- 10 math helpers ---------------------------------------------------

    def p_math(self, mx, my, hover):
        x0, x1 = 92, 296
        v = kiln.map(mx, 0, PW, -1.5, 1.5) if hover else 1.5 * math.sin(self.t)
        xm = kiln.map(v, -1.5, 1.5, x0, x1)
        rows = [
            ("map", xm),
            ("clamp", kiln.clamp(kiln.map(v * 1.8, -1.5, 1.5, x0, x1), x0, x1)),
            ("lerp", kiln.lerp(x0, x1, kiln.normalize(v, -1.5, 1.5) ** 2)),
            ("wrap", kiln.wrap(x0 + self.t * 80 + v * 40, x0, x1)),
            ("normalize", None),
            ("in_range", xm),
            ("sign", None),
        ]
        for j, (name, x) in enumerate(rows):
            y = 46 + j * 22
            text(name, 12, y + 4)
            kiln.set_color(*DIM, 90)
            kiln.draw_line(x0, y, x1, y)
            if name == "normalize":
                kiln.set_color(*TEAL)
                kiln.draw_rectangle(x0, y - 4, kiln.normalize(xm, x0, x1) * (x1 - x0), 8)
                continue
            if name == "sign":
                s = kiln.sign(v)
                kiln.set_color(*GOLD)
                c = (x0 + x1) / 2
                kiln.draw_triangle(c + 14 * s, y, c - 6 * s, y - 7, c - 6 * s, y + 7)
                text(f"{s:+d}", x1 - 20, y + 4, INK)
                continue
            if name == "in_range":
                kiln.set_color(*TEAL, 50)
                kiln.draw_rectangle(160, y - 6, 70, 12)
                inside = kiln.in_range(x, 160, 230)
                kiln.set_color(*(TEAL if inside else EMBER))
            else:
                kiln.set_color(*GOLD)
            kiln.draw_circle(x, y, 5)

        d = kiln.dist(PW / 2, PH / 2, mx, my) if hover else 0.0
        d2 = kiln.dist_squared(PW / 2, PH / 2, mx, my) if hover else 0.0
        deg = (self.t * 40) % 360
        n = int(self.t * 4) % 300 + 1
        text(f"dist {d:.0f}  dist_squared {d2:.0f}", 12, 208, INK)
        text(
            f"{deg:3.0f}deg = {kiln.deg_to_rad(deg):.2f} rad"
            f" = {kiln.rad_to_deg(kiln.deg_to_rad(deg)):.0f}",
            12,
            226,
        )
        pow2 = "yes" if kiln.is_power_of_two(n) else "no"
        text(f"n {n:3d}  next_pow2 {kiln.next_pow2(n):3d}  pow2 {pow2}", 12, 244)

    # --- 11 input & events -------------------------------------------------

    def p_input(self, mx, my, hover):
        text(f"mouse_x/y      {self.mouse_x:6.1f} {self.mouse_y:6.1f}", 12, 44, INK)
        text(f"get_mouse_x/y  {kiln.get_mouse_x():6.1f} {kiln.get_mouse_y():6.1f}", 12, 58)
        text(
            f"previous       {kiln.get_previous_mouse_x():6.1f} {kiln.get_previous_mouse_y():6.1f}",
            12,
            72,
        )

        def lamp(label, on, x, y, w=40):
            kiln.set_color(*(EMBER if on else PANEL))
            kiln.draw_rect_rounded(x, y, w, 16, 4)
            kiln.no_fill()
            kiln.set_line_width(1)
            kiln.set_color(*DIM)
            kiln.draw_rect_rounded(x, y, w, 16, 4)
            kiln.fill()
            text(label, x + (w - 8 * len(label)) / 2, y + 12, INK if on else DIM)

        for j, (name, button) in enumerate(
            (("L", MouseButton.LEFT), ("M", MouseButton.MIDDLE), ("R", MouseButton.RIGHT))
        ):
            lamp(name, kiln.get_mouse_pressed(button), 12 + j * 30, 84, 26)
        lamp("any key", kiln.get_key_pressed(), 110, 84, 72)
        lamp("space", kiln.get_key_pressed(Key.SPACE), 190, 84, 56)
        for j, (name, bit, keys) in enumerate(
            (
                ("SHFT", Key.SHIFT, (Key.LEFT_SHIFT, Key.RIGHT_SHIFT)),
                ("CTRL", Key.CONTROL, (Key.LEFT_CONTROL, Key.RIGHT_CONTROL)),
                ("ALT", Key.ALT, (Key.LEFT_ALT, Key.RIGHT_ALT)),
                ("CMD", Key.COMMAND, (Key.LEFT_COMMAND, Key.RIGHT_COMMAND)),
            )
        ):
            held = any(kiln.get_key_pressed(k) for k in keys)
            lamp(name, held or bool(self.mods & bit), 12 + j * 50, 108, 44)

        key = key_name(self.last_key.key) if self.last_key else "-"
        code = self.last_key.keycode if self.last_key else 0
        released = key_name(self.last_released) if self.last_released is not None else "-"
        button = self.last_button if self.last_button is not None else "-"
        text(f"key {key}  up {released}", 12, 142, INK)
        text(f"keycode {code}  button {button}", 12, 156)
        where = ("in window", TEAL) if self.in_window else ("outside", EMBER)
        text(where[0], 12, 170, where[1])
        size = f"{self.resized[0]}x{self.resized[1]}" if self.resized else "-"
        text(f"resized {size}", 120, 170)
        name = self.dropped if len(self.dropped) <= 36 else self.dropped[:33] + "..."
        text(name, 12, 186, GOLD)

        # A scroll dial.
        kiln.push_matrix()
        kiln.translate(268, 214)
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.set_color(*DIM)
        kiln.draw_circle(0, 0, 22)
        kiln.rotate_rad(self.scroll * 0.3)
        kiln.set_color(*GOLD)
        kiln.draw_line(0, 0, 0, -18)
        kiln.pop_matrix()
        kiln.fill()
        text(f"scroll {self.scroll:+.1f}", 12, 214)
        text("click / drag / scroll / drop", 12, 244)

    # --- events ------------------------------------------------------------

    # --- 12 images & textures ----------------------------------------------

    def p_images(self, mx, my, hover):
        # The jar as an Image, with a loupe (draw_subsection) that follows the mouse.
        pw, ph = 100, 143
        kiln.set_color(255)
        self.jar.draw(12, 36, pw, ph)
        u = kiln.clamp(mx - 12, 0, pw) / pw if hover else 0.5 + 0.3 * math.sin(self.t * 0.7)
        v = kiln.clamp(my - 36, 0, ph) / ph if hover else 0.4
        look = 40
        sx = kiln.clamp(u * self.jar.width - look / 2, 0, self.jar.width - look)
        sy = kiln.clamp(v * self.jar.height - look / 2, 0, self.jar.height - look)
        self.jar.draw_subsection(124, 36, 100, 100, sx, sy, look, look)
        kiln.no_fill()
        kiln.set_color(*EMBER)
        kiln.draw_rectangle(
            12 + sx * pw / self.jar.width,
            36 + sy * ph / self.jar.height,
            look * pw / self.jar.width,
            look * ph / self.jar.height,
        )
        kiln.fill()

        # An 8 x 8 Texture, tiled by its wrap mode and sampled by its filter.
        filt, wrap = FILTERS[self.filter_index], WRAPS[self.wrap_index]
        self.tile.set_texture_min_mag_filter(filt)
        self.tile.set_texture_wrap(wrap)
        kiln.set_color(255)
        self.tile.draw_subsection(236, 36, 62, 62, -4, -4, 16, 16)
        self.tile.draw(236, 108, 62, 28)
        text(f"{self.jar.width}x{self.jar.height} px", 12, 196)
        text("loupe", 124, 152)
        text(f"{filt.name}", 236, 152, GOLD)
        text(f"{wrap.name}", 124, 166, TEAL)
        text(f"{TextureFormat.RGBA8.name}", 236, 180)
        text(self.shot, 12, 244)
        text("n filter  e wrap", 12, 228)

    # --- 13 offscreen Fbo --------------------------------------------------

    def p_fbo(self, mx, my, hover):
        kiln.set_color(255)
        self.fbo.draw(10, 36)
        text(f"{TextureFormat.RGBA16F.name} Fbo trails", 12, 244)

    # --- 14 shader material ------------------------------------------------

    def p_shader(self, mx, my, hover):
        self.material["speed"] = 4.0 + (10 * mx / PW if hover else 0)
        kiln.set_color(255)
        with self.material:
            kiln.draw_circle(62, 100, 44)
            kiln.draw_rect_rounded(124, 56, 80, 88, 18)
            kiln.draw_triangle(216, 144, 256, 56, 296, 144)
        text("one Shader, every pixel", 12, 180)
        text("a bad source raises ShaderError:", 12, 208)
        text(self.shader_error, 12, 224, EMBER)
        text("hover: x speed", 12, 244)

    # --- 15 mesh & vbo -----------------------------------------------------

    def p_mesh(self, mx, my, hover):
        spin = self.t * (1 + 3 * kiln.clamp(mx / PW, 0, 1) if hover else 1)
        kiln.set_color(255)
        kiln.push_matrix()
        kiln.translate(72, 100)
        kiln.rotate_deg(spin * 30)
        self.fan.draw()
        kiln.pop_matrix()
        kiln.push_matrix()
        kiln.translate(215, 100)
        for i in range(8):
            kiln.push_matrix()
            kiln.rotate_deg(i * 45 + spin * 20)
            self.ribbon.draw()
            kiln.pop_matrix()
        kiln.pop_matrix()
        ys = 200 + 14 * np.sin(self.wave_x * 0.06 + self.t * 3)
        self.wave.set_vertex_data(np.column_stack([self.wave_x, ys]))
        kiln.set_color(*GOLD)
        self.wave.draw()
        text(f"{self.fan.mode.name}", 12, 168)
        text(f"{self.ribbon.mode.name}", 140, 168)
        text(f"{self.ribbon.usage.name}", 140, 182)
        text(f"{self.wave.mode.name}, {self.wave.usage.name}", 12, 244)

    # --- 16 TrueType text --------------------------------------------------

    def p_text(self, mx, my, hover):
        # One big word, with its ink box (string_bounding_box), baseline and
        # the font's ascender and descender lines.
        x, y = 14, 88
        box = WORD.string_bounding_box("Kiln", x, y)
        right = x + WORD.string_width("Kiln")
        kiln.set_line_width(1)
        for h, color in ((WORD.ascender_height, DIM), (0, EMBER), (WORD.descender_height, DIM)):
            kiln.set_color(*color, 200)
            kiln.draw_line(x - 6, y - h, right + 6, y - h)
        kiln.no_fill()
        kiln.set_color(*TEAL)
        kiln.draw_rectangle(box.x, box.y, box.width, box.height)
        kiln.fill()
        kiln.set_color(*INK)
        WORD.draw_string("Kiln", x, y)
        text("ink box", 14, 118, TEAL)
        text("baseline", 90, 118, EMBER)

        # The three bundled weights, at three sizes.
        for j, (name, font) in enumerate(FACES):
            kiln.set_color(*(GOLD if j == 2 else INK))
            font.draw_string(name, 152, 52 + j * 24 + j * j * 2)

        # A paragraph wrapped to a column by measuring words: hover x sets the width.
        if hover:
            self.wrap = kiln.clamp(mx - 12, 110, PW - 24)
        words, lines = PARAGRAPH.split(), [""]
        for word in words:
            trial = f"{lines[-1]} {word}".strip()
            if lines[-1] and BODY.string_width(trial) > self.wrap:
                lines.append(word)
            else:
                lines[-1] = trial
        if len(lines) > 4:  # four lines at most: trim the last until it fits with its "…"
            last = lines[3]
            while last and BODY.string_width(last + "…") > self.wrap:
                last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
            lines = [*lines[:3], last + "…"]
        kiln.set_color(*DIM, 120)
        kiln.draw_line(12 + self.wrap, 126, 12 + self.wrap, 186)
        kiln.set_color(*INK)
        BODY.draw_string("\n".join(lines), 12, 140)

        # Text along a wave, one glyph at a time: turn each to the slope. Hover y: height.
        amp = kiln.map(my, 0, PH, 2, 9, clamp=True) if hover else 6
        pen = (PW - WAVE.string_width(WAVE_TEXT)) / 2
        for k, ch in enumerate(WAVE_TEXT):
            w = WAVE.string_width(ch)
            cx = pen + w / 2
            phase = cx * 0.045 - self.t * 2.5
            kiln.push_matrix()
            kiln.translate(cx, 220 + amp * math.sin(phase))
            kiln.rotate_rad(math.atan(amp * 0.045 * math.cos(phase)))
            kiln.set_color(Color.from_hsb((10 + k * 3) % 255, 170, 255))
            WAVE.draw_string(ch, -w / 2, 0)
            kiln.pop_matrix()
            pen += w
        text("hover: x wraps  y waves", 12, 244)

    # --- 17 kiln.Gui -------------------------------------------------------

    def p_gui(self, mx, my, hover):
        # The panel's own Gui (self.tuner, drawn by Kiln on top) tunes this rose.
        cx, cy, rest = self.rose
        n = int(self.petals)
        ink = INKS[self.ink.value]
        reach = kiln.dist(cx, cy, mx, my) if hover else 200
        r = kiln.map(reach, 0, 120, rest, 0.75 * rest, clamp=True) * (1 + 0.35 * self.burst)
        a = np.linspace(0.0, math.tau, 180, endpoint=False)
        rr = r * (0.55 + 0.45 * np.cos(n * (a - self.rose_angle)))
        pts = np.column_stack([cx + rr * np.cos(a), cy + rr * np.sin(a)])
        kiln.set_color(*ink, 70 + 120 * self.burst)
        kiln.begin_shape()
        kiln.vertices(pts)
        kiln.end_shape(True)
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.set_color(*ink)
        kiln.begin_shape()
        kiln.vertices(pts)
        kiln.end_shape(True)
        kiln.fill()
        kiln.set_color(*INK)
        kiln.draw_circle(cx, cy, 4 + 3 * self.burst)
        if self.readout:
            text(f"petals {n}  spin {self.spin.value:+.1f}  {self.ink.value}", 12, READOUT_Y, INK)
        caption = (
            "a kiln.Gui pinned to its panel"
            if self.tuner_fits
            else "folded to fit; its chevron opens it"
        )
        text(caption, 12, CAPTION_Y)

    # --- 18 instancing ----------------------------------------------------

    def p_instancing(self, mx, my, hover):
        # Each arrow orbits at its own speed, pointing the way it goes; near the mouse
        # they turn to it and grow. New rows go to the Vbo with set_attribute.
        a = self.orbit_start + self.t * self.orbit_speed
        r, way = self.orbit, np.sign(self.orbit_speed)
        at = np.column_stack([155 + 1.45 * r * np.cos(a), 131 + 0.98 * r * np.sin(a)])
        angle = np.arctan2(way * 0.98 * np.cos(a), -way * 1.45 * np.sin(a))
        size = np.full(len(a), 3.4)
        if hover:
            d = at - (mx, my)
            near = np.exp(-(d**2).sum(axis=1) / 1600)  # about 40 points round the mouse
            turn = (np.arctan2(-d[:, 1], -d[:, 0]) - angle + math.pi) % math.tau - math.pi
            angle = angle + near * turn
            size += 2.4 * near
        self.arrows.set_attribute("center", at, divisor=1)
        self.arrows.set_attribute("angle", angle, divisor=1)
        self.arrows.set_attribute("size", size, divisor=1)
        n = self.arrows.get_num_instances()
        with self.arrow_shader:  # one draw call for every arrow
            self.arrows.draw_instanced(PrimitiveMode.TRIANGLES, 0, len(ARROW), n)
        text(f"{n:,}", 254, 22, GOLD)
        text("1 draw: per-instance orbit, colour", 12, 244)

    # --- 19 GPGPU particles -----------------------------------------------

    def p_gpgpu(self, mx, my, hover):
        kiln.push_matrix()
        kiln.translate(10, 32)
        kiln.enable_blend_mode(BlendMode.ADD)
        self.glow["state"] = self.state[0]
        with self.glow:
            self.particles.draw()  # 8,192 points, placed by the shader
        kiln.pop_matrix()
        kiln.enable_alpha_blending()
        text(f"{STATE[0] * STATE[1]:,}", 254, 22, GOLD)
        text("hover: stir   RGBA32F ping-pong", 12, 244)

    # --- 20 agents --------------------------------------------------------

    def p_agents(self, mx, my, hover):
        pop = self.flock
        prey = pop.kind == PREY
        kiln.push_matrix()
        kiln.translate(6, 32)
        kiln.set_color(*MOSS)
        self.moss.draw(0, 0, scale=1.0)  # one texture: thick moss green, grazed moss dark
        bolting = (pop.mode == BOLT)[:, None]
        colours = np.where(bolting, (*GOLD, 255), (*TEAL, 230))[prey]
        kiln.set_line_width(1.2)
        kiln.draw_lines(
            pop.pos[prey] - pop.vel[prey] * 0.16, pop.pos[prey], colours * (1, 1, 1, 0.6)
        )
        kiln.draw_circles(pop.pos[prey], 1.8, colours)
        hunter = pop.pos[~prey][0]
        kiln.no_fill()
        kiln.set_line_width(1)
        kiln.set_color(*EMBER, 70)
        kiln.draw_circle(*hunter, FEAR)  # how close it scares the flock
        kiln.fill()
        kiln.set_color(*EMBER)
        kiln.draw_circle(*hunter, 4.5)
        kiln.pop_matrix()
        if hover:  # the tree that decided, with how many agents took each branch
            kiln.set_color(*PANEL, 150)
            kiln.draw_rectangle(4, 30, PW - 8, 206)
            kiln.push_matrix()
            kiln.translate(10, 34)
            kiln.scale(TREE_SCALE)
            self.brain.draw(0, 0)
            kiln.pop_matrix()
        text(f"{len(pop)}", 270, 22, GOLD)
        text("hover: the behaviour tree", 12, 244)

    # --- 21 sound ----------------------------------------------------------

    def note_at(self, x):
        """The MIDI note under panel x: C3 at the left edge to C5 at the right."""
        return LOW_NOTE + int(kiln.clamp(x / (W - 2 * GAP), 0, 0.9999) * NOTES)

    def play_note(self, note):
        """Plays ``note`` on a Synth (held until the button is released) and a Pluck an octave up.

        The first call starts the sound.
        """
        if self.sound_missing:
            return
        if self.synth is None:
            try:
                self.synth = kiln.sound.Synth()
                self.pluck = kiln.sound.Pluck()
            except ImportError:  # the sound extra is not installed
                self.sound_missing = True
                return
            self.synth.volume = 0.8
            self.groove = self.make_groove()
        self.sound_on = True
        self.note = note
        self.synth.note_off()  # one held note at a time
        self.synth.note_on(kiln.sound.note_to_freq(note))
        self.pluck.note_on(kiln.sound.note_to_freq(note + 12))
        self.groove.stop()
        self.groove.start()  # from the first step, at every click

    def make_groove(self):
        """A Kick, a Snare and a HiHat in a Sequencer, and a plate Reverb on the master."""
        groove = kiln.Sequencer(bpm=GROOVE_BPM)
        drums = {"kick": kiln.Kick(), "snare": kiln.Snare(), "hat": kiln.HiHat()}
        drums["hat"].volume = 0.5
        for name, steps in GROOVE:
            groove.pattern(drums[name], steps + "." * 16)  # one bar, then a bar of rest
        # kiln.master.fx becomes this one Reverb, replacing any master effects; it stays on.
        kiln.master.fx = [kiln.Reverb(size=0.5, decay=1.2, mix=0.18)]
        return groove

    def groove_step(self):
        """The step of the groove being heard, 0 to 15, or None when it is not playing."""
        if self.groove is None or not self.groove.playing or self.groove.beat >= 4:
            return None
        return int(self.groove.beat * self.groove.steps_per_beat)

    def p_sound(self, mx, my, hover):
        pw, base = W - 2 * GAP, 122
        if self.sound_missing:
            text('install "kiln-gl[sound]" to hear this panel', 140, 22, EMBER)
        else:
            text("click: a Synth note (x is the pitch), a Pluck above it and a groove", 140, 22)
        # The keys: two octaves, the black ones darker, the played note lit.
        for k in range(NOTES):
            black = (LOW_NOTE + k) % 12 in (1, 3, 6, 8, 10)
            lit = (LOW_NOTE + k) == self.note
            colour = EMBER if lit else (60, 54, 66) if black else (96, 88, 100)
            kiln.set_color(*colour)
            kiln.draw_rect_rounded(10 + k * (pw - 20) / NOTES, 34, (pw - 20) / NOTES - 2, 18, 3)
        if hover and not self.sound_missing:
            note = self.note_at(mx)
            kiln.set_color(*GOLD)
            x = 10 + (note - LOW_NOTE + 0.5) * (pw - 20) / NOTES
            kiln.draw_triangle(x - 5, 62, x + 5, 62, x, 54)
        # The groove's steps, a row per drum, and the playhead on the step being heard.
        step = self.groove_step()
        if step is not None:
            kiln.set_color(*INK, 40)
            kiln.draw_rect_rounded(STEP_X + step * STEP_W - 1.5, 66, STEP_W + 1, 58, 2)
        for row, ((name, steps), ink) in enumerate(zip(GROOVE, (EMBER, GOLD, TEAL), strict=True)):
            y = 70 + row * 18
            text(name, 12, y + 11, INK if step is not None else DIM)
            for k, hit in enumerate(steps):
                on = hit != "."
                alpha = 255 if on and k == step else 150 if hit == "X" else 110 if on else 255
                kiln.set_color(*(ink if on else (54, 50, 60)), alpha)
                kiln.draw_rect_rounded(STEP_X + k * STEP_W, y, STEP_W - 1.5, 14, 2)
        # The spectrum and the level: live once something has played, flat before.
        bands = kiln.get_spectrum(BANDS) if self.sound_on else np.zeros(BANDS)
        level = kiln.get_level() if self.sound_on else 0.0
        bw = (pw - 120 - SPECTRUM_X) / BANDS
        heights = 2 + bands * 54
        kiln.set_color(*TEAL)
        kiln.draw_rectangles(
            np.column_stack([SPECTRUM_X + np.arange(BANDS) * bw, base - heights]),
            np.column_stack([np.full(BANDS, bw - 1.5), heights]),
            np.column_stack([100 + 155 * bands, 200 - 60 * bands, 190 - 100 * bands]),
        )
        mx0 = pw - 90
        kiln.set_color(*DIM, 90)
        kiln.draw_rectangle(mx0, 70, 24, 52)
        kiln.set_color(*GOLD)
        meter = kiln.clamp(level * 2, 0, 1) * 52
        kiln.draw_rectangle(mx0, 122 - meter, 24, meter)
        text(f"{level:.2f}", mx0 - 4, 140, INK if self.sound_on else DIM)
        text("Sequencer + Reverb", 12, 140)
        text("get_spectrum", SPECTRUM_X + 2, 140)
        text("get_level", mx0 - 100, 140)

    def key_pressed_event(self, event: kiln.KeyEvent):
        self.last_key = event
        self.mods = event.modifiers
        if event.key == Key.TAB and not event.modifiers & TAB_MODIFIERS:
            # Tab alone has just hidden or shown every Gui; the rose's stays, the
            # control panel flips. Shift-Tab and the like are not the library's Tab.
            self.controls_shown = not self.controls_shown
            self.gui.visible = self.controls_shown
            self.tuner.visible = True
        super().key_pressed_event(event)  # then key_pressed(event.key)

    def key_pressed(self, key):
        if key in (Key.ESC, ord("q")):
            kiln.exit()
        elif key == Key.SPACE:
            self.paused = not self.paused
        elif key == ord("t"):
            kiln.set_background_auto(not kiln.get_background_auto())
        elif key == ord("c"):
            self.wipe = True
        elif key == ord("b"):
            self.bg_index = (self.bg_index + 1) % len(BACKGROUNDS)
            kiln.set_background_color(*BACKGROUNDS[self.bg_index])
        elif key in FPS:
            self.fps_target = FPS[key]
            kiln.set_frame_rate(self.fps_target)
        elif key == ord("v"):
            self.vsync = not self.vsync
            kiln.set_vertical_sync(self.vsync)
        elif key == ord("f"):
            kiln.toggle_fullscreen()
        elif key == ord("w"):
            kiln.set_fullscreen(False)
        elif key == ord("r"):
            kiln.call_soon(kiln.reset_elapsed_time_counter)  # at the top of the next frame
        elif key == ord("n"):
            self.filter_index = (self.filter_index + 1) % len(FILTERS)
        elif key == ord("e"):
            self.wrap_index = (self.wrap_index + 1) % len(WRAPS)
        elif key == ord("s"):
            self.save_shot = True

    def key_released(self, key):
        self.last_released = key

    def mouse_moved(self, x, y):
        self.hover = panel_at(*self.to_canvas(x, y))

    def mouse_pressed_event(self, event: kiln.MouseEvent):
        self.mods = event.modifiers
        super().mouse_pressed_event(event)  # then mouse_pressed(x, y, button)

    def mouse_pressed(self, x, y, button):
        self.last_button = MouseButton(button).name
        cx, cy = self.to_canvas(x, y)
        self.ripples.append([cx, cy, 0.0, EMBER])
        if panel_at(cx, cy) == slot("p_style"):
            self.style_index = (self.style_index + 1) % len(self.styles)
        elif panel_at(cx, cy) == SOUND:
            self.play_note(self.note_at(cx - GAP))

    def mouse_dragged(self, x, y, button):
        self.hover = panel_at(*self.to_canvas(x, y))
        self.trail.append([*self.to_canvas(x, y), 0.0])
        del self.trail[:-160]

    def mouse_released(self, x, y, button):
        self.ripples.append([*self.to_canvas(x, y), 0.4, TEAL])
        if self.synth is not None:
            self.synth.note_off()

    def mouse_scrolled(self, x, y, scroll_x, scroll_y):
        self.scroll = kiln.clamp(self.scroll + scroll_y, -15, 6)
        self.depth = int(kiln.clamp(8 + self.scroll / 3, 3, 10))

    def mouse_entered(self, x, y):
        self.in_window = True

    def mouse_exited(self, x, y):
        self.in_window = False
        self.hover = None

    def window_resized(self, w, h):
        self.resized = (w, h)
        self.refit()

    def drag_event(self, info: kiln.DragInfo):
        if info.files:
            self.dropped = Path(info.files[0]).name
        self.ripples.append([*self.to_canvas(*info.position), 0.0, GOLD])


if __name__ == "__main__":
    run_example(Showcase(), W, H, "kiln showcase")
