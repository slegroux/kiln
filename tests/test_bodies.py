"""kiln.images(bend=): bent bodies match a CPU reference of the displaced geometry."""

import math

import numpy as np
import pytest
from _sketch import render_app

import kiln
from kiln import _state
from kiln.graphics.renderer import BEND, TEX

pytestmark = pytest.mark.gpu

SIZE = (360, 300)
BEND_NAMES = ("wave", "pulse", "flap")


# --- The reference: the bends in numpy, from dreamfauna's mesh.vert ---------------------


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def displacement(bend, x, y, phase, amp):
    """(dx, dy) in units of the sprite's length, at (x, y) in the same units."""
    if bend == "wave":
        a = phase + x * 3.1
        tail = smoothstep(-0.06, 0.52, -x)
        body = smoothstep(-0.44, 0.30, -x)
        return np.cos(a) * amp * tail * 0.022, np.sin(a) * amp * (
            0.030 + body * 0.050 + tail * 0.155
        )
    if bend == "pulse":
        scale = 1.0 - 0.25 * amp * (0.5 + 0.5 * np.sin(phase - 2.0 * np.hypot(x, y)))
        return x * (scale - 1.0), y * (scale - 1.0)
    lateral = np.abs(y)
    side = np.where(y < 0, -1.0, 1.0)
    wing = smoothstep(0.055, 0.24, lateral)
    tip = smoothstep(0.18, 0.55, lateral)
    trailing = smoothstep(0.05, 0.48, np.abs(x))
    a = phase - tip * 0.42 - trailing * 0.10
    curve = np.clip(np.sin(a) * 0.82 + np.sin(a * 2.0 - 0.70) * 0.18, -1.0, 1.0)
    hinge = side * 0.075
    angle = side * curve * amp * (0.50 + smoothstep(0.16, 0.58, lateral) * 0.26)
    hinged = hinge + (y - hinge) * np.cos(angle)
    return (1.0 - 0.55 * wing) * curve * amp * 0.009, wing * (hinged - y)


def coded_image(width=256, height=256):
    """Pixels whose red is the horizontal and green the vertical texture coordinate (float)."""
    x = (np.arange(width) + 0.5) / width
    y = (np.arange(height) + 0.5) / height
    pixels = np.ones((height, width, 4), np.float32)
    pixels[..., 0] = x[None, :]
    pixels[..., 1] = y[:, None]
    pixels[..., 2] = 0.0
    return pixels


def sample_grid():
    """Interior (s, t) sample points of a sprite, 0 to 1 across and down."""
    s, t = np.meshgrid(np.linspace(0.08, 0.92, 15), np.linspace(0.12, 0.88, 7))
    return s.ravel(), t.ravel()


def predicted(bend, centre, width, height, angle, phase, amp, matrix=None):
    """Where each (s, t) sample of a sprite lands on screen, with the colour it should have."""
    s, t = sample_grid()
    mirrored = width < 0
    w, h = abs(width), abs(height)
    # The drawn quad runs from (-width/2, -height/2) to (width/2, height/2): a negative
    # width puts the texture's left at +x. Local x and y are measured from the centre.
    lx = (0.5 - s) * w if mirrored else (s - 0.5) * w
    ly = (0.5 - t) * h if height < 0 else (t - 0.5) * h
    dx, dy = displacement(bend, lx / w, ly / w, phase, amp) if bend else (0.0, 0.0)
    lx, ly = lx + dx * w, ly + dy * w
    c, sn = math.cos(angle), math.sin(angle)
    px = c * lx - sn * ly
    py = sn * lx + c * ly
    if matrix is not None:
        m00, m01, m10, m11, tx, ty = matrix
        px, py = (
            m00 * (px + centre[0]) + m01 * (py + centre[1]) + tx,
            (m10 * (px + centre[0]) + m11 * (py + centre[1]) + ty),
        )
    else:
        px, py = px + centre[0], py + centre[1]
    return px, py, s, t


def check_against_reference(pixels, bend, **sprite):
    px, py, s, t = predicted(bend, **sprite)
    ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
    got = pixels[iy, ix, :2].astype(float) / 255.0
    # Quantised to 8 bits across 240 px, and sampled at the pixel's centre rather than the
    # point's: a couple of levels.
    want = np.stack([s, t], axis=1)
    return np.abs(got - want)


def render_sprites(draw, size=SIZE, setup=None, **kwargs):
    def make(app):
        app.coded = kiln.Image.from_pixels(coded_image())
        if setup:
            setup(app)

    pixels, app = render_app(draw, setup=make, size=size, **kwargs)
    return pixels, app


# --- Each bend against its reference ---------------------------------------------------


@pytest.mark.parametrize("bend", BEND_NAMES)
@pytest.mark.parametrize("phase", [0.7, 2.4, 4.0])
def test_each_bend_lands_the_picture_where_the_reference_says(bend, phase):
    def draw(app):
        kiln.images(app.coded, [(180, 150)], 240, None, None, bend, phase, 0.9)

    pixels, _ = render_sprites(draw)
    error = check_against_reference(
        pixels, bend, centre=(180, 150), width=240, height=240, angle=0.0, phase=phase, amp=0.9
    )
    # The floor is the 8-bit read-back: a bit over one level, 1 px of 240. A 12 x 6 grid,
    # a quarter of the cells, is off by 5 px for the pulse.
    assert error.max() <= 0.008


@pytest.mark.parametrize("bend", BEND_NAMES)
def test_a_bend_actually_moves_something(bend):
    """A guard for the test above: the reference is not the straight image."""
    px, py, s, t = predicted(
        bend, centre=(180, 150), width=240, height=240, angle=0.0, phase=1.7, amp=0.9
    )
    px0, py0, _, _ = predicted(
        None, centre=(180, 150), width=240, height=240, angle=0.0, phase=1.7, amp=0.9
    )
    assert np.hypot(px - px0, py - py0).max() > 8


@pytest.mark.parametrize("bend", BEND_NAMES)
def test_amp_zero_is_exactly_the_flat_image(bend):
    xy = np.array([(90.0, 70.0), (250.0, 160.0)])

    def flat(app):
        kiln.images(
            app.coded, xy, [200, 150], [0.4, -0.7], [(255, 200, 100, 255), (90, 250, 255, 200)]
        )

    def bent(app):
        kiln.images(
            app.coded,
            xy,
            [200, 150],
            [0.4, -0.7],
            [(255, 200, 100, 255), (90, 250, 255, 200)],
            bend,
            [1.3, 2.9],
            0.0,
        )

    a, _ = render_sprites(flat)
    b, _ = render_sprites(bent)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


@pytest.mark.parametrize("bend", BEND_NAMES)
def test_phase_and_amp_are_per_sprite(bend):
    centres = [(90.0, 70.0), (270.0, 70.0), (90.0, 210.0), (270.0, 210.0)]
    phases = [0.3, 2.0, 3.5, 5.0]
    amps = [1.0, 0.5, 0.0, 0.8]

    def draw(app):
        kiln.images(app.coded, centres, 90, None, None, bend, phases, amps)

    pixels, _ = render_sprites(draw)
    for centre, phase, amp in zip(centres, phases, amps, strict=True):
        error = check_against_reference(
            pixels, bend, centre=centre, width=90, height=90, angle=0.0, phase=phase, amp=amp
        )
        assert error.max() <= 0.012


@pytest.mark.parametrize("bend", BEND_NAMES)
def test_a_turned_sprite_under_a_transform_follows_the_reference(bend):
    matrix = (1.0, 0.0, 0.0, 1.0, 20.0, 15.0)

    def draw(app):
        kiln.translate(20, 15)
        kiln.images(app.coded, [(170, 160)], 220, [0.5], None, bend, 1.7, 0.8)

    pixels, _ = render_sprites(draw)
    error = check_against_reference(
        pixels,
        bend,
        centre=(170, 160),
        width=220,
        height=220,
        angle=0.5,
        phase=1.7,
        amp=0.8,
        matrix=matrix,
    )
    assert error.max() <= 0.01


@pytest.mark.parametrize("bend", BEND_NAMES)
def test_a_mirrored_sprite_keeps_its_head_still_at_plus_x(bend):
    """A negative width puts the picture's left at +x, and the bend follows the head."""

    def draw(app):
        kiln.images(app.coded, [(180, 150)], -240, None, None, bend, 0.3, 1.0)

    pixels, _ = render_sprites(draw)
    error = check_against_reference(
        pixels, bend, centre=(180, 150), width=-240, height=240, angle=0.0, phase=0.3, amp=1.0
    )
    assert error.max() <= 0.008
    if bend == "wave":
        # The head end (+x) barely moves, the tail end (-x) does.
        px, py, s, t = predicted(
            bend, centre=(180, 150), width=-240, height=240, angle=0.0, phase=0.3, amp=1.0
        )
        px0, py0, _, _ = predicted(
            None, centre=(180, 150), width=-240, height=240, angle=0.0, phase=0.3, amp=1.0
        )
        move = np.hypot(px - px0, py - py0)
        head, tail = s < 0.2, s > 0.8  # the picture's left is +x for a mirrored sprite
        assert move[head].max() < 0.2 * move[tail].max()


def test_a_bent_sprite_keeps_the_tint_the_blend_and_the_pixel_ratio_of_a_flat_one():
    def flat(app):
        kiln.blend(kiln.Blend.ADD)
        kiln.images(app.coded, [(120, 100), (200, 100)], 100, None, [(255, 90, 90), (90, 255, 90)])

    def bent(app):
        kiln.blend(kiln.Blend.ADD)
        kiln.images(
            app.coded,
            [(120, 100), (200, 100)],
            100,
            None,
            [(255, 90, 90), (90, 255, 90)],
            "wave",
            1.0,
            0.0,
        )

    for ratio in (1, 2):
        a, _ = render_sprites(flat, pixel_ratio=ratio)
        b, _ = render_sprites(bent, pixel_ratio=ratio)
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_the_edge_of_a_bent_sprite_is_anti_aliased():
    """A solid white sprite on black: the boundary has partial coverage, as the flat edge does."""

    def setup(app):
        app.solid = kiln.Image.from_pixels(np.full((64, 64, 4), 255, np.uint8))

    def bent(app):
        kiln.images(app.solid, [(180.3, 150.6)], 200, None, None, "wave", 1.0, 0.7)

    def flat(app):
        kiln.images(app.solid, [(180.3, 150.6)], 200, [0.3])

    def partial(draw):
        pixels, _ = render_sprites(draw, setup=setup)
        level = pixels[..., 0].astype(int)
        return ((level > 15) & (level < 240)).sum(), (level >= 240).sum()

    edge, body = partial(bent)
    flat_edge, _ = partial(flat)
    assert edge >= 0.5 * flat_edge and edge > 300  # a boundary's worth of partial pixels
    assert body > 5000


# --- One draw, the segment, the stamp --------------------------------------------------


def test_a_bent_call_is_one_segment_that_batches_with_the_same_texture():
    seen = {}

    def draw(app):
        kiln.images(app.coded, np.zeros((300, 2)) + 100, 40, None, None, "pulse", 0.5, 1.0)
        kiln.images(app.coded, [(50, 50)], 40, None, None, "wave", 0.0, 1.0)
        seen["segments"] = [tuple(s[:4]) for s in _state.renderer.segments]
        seen["records"] = _state.renderer._sdf_len()
        kiln.images(app.coded, [(60, 60)], 40)  # a flat one starts a TEX segment
        seen["after"] = [s[0] for s in _state.renderer.segments]

    render_sprites(draw)
    assert len(seen["segments"]) == 1
    assert seen["segments"][0][0] == BEND
    assert seen["records"] == 2 * 301  # two records per sprite
    assert seen["after"] == [BEND, TEX]


def test_a_bent_call_draws_once():
    def draw(app):
        kiln.images(app.coded, np.full((500, 2), 120.0), 30, None, None, "flap", 0.3, 0.5)

    _, app = render_sprites(draw)
    assert app.renderer is not None and app.renderer.draw_calls == 1


def test_a_streamed_image_drawn_bent_is_stamped_and_rotates():
    held = []

    def draw(app):
        app.stream.upload(np.full((8, 8, 4), 255, np.uint8))
        kiln.images(app.stream, [(40, 40)], 30, None, None, "wave", 1.0, 1.0)
        held.append(1 + len(app.stream._spares))

    def setup(app):
        app.stream = kiln.Texture()

    render_app(draw, setup=setup, frames=8, size=(80, 80))
    assert held[-1] == 3  # it took turns between images, as Texture.draw's draws do


# --- Arguments --------------------------------------------------------------------------


def test_a_bad_bend_name_and_a_stray_phase_or_amp_raise():
    def run(call):
        render_sprites(lambda app: call(app))

    with pytest.raises(ValueError, match=r'bend must be None, "wave", "pulse", "flap"'):
        run(lambda app: kiln.images(app.coded, [(10, 10)], 20, bend="fin"))
    with pytest.raises(ValueError, match="need bend"):
        run(lambda app: kiln.images(app.coded, [(10, 10)], 20, phase=1.0))
    with pytest.raises(ValueError, match="need bend"):
        run(lambda app: kiln.images(app.coded, [(10, 10)], 20, amp=0.5))


@pytest.mark.parametrize("argument", ["phase", "amp"])
def test_phase_and_amp_shapes_are_checked(argument):
    def call(app):
        kiln.images(app.coded, np.zeros((3, 2)), 20, bend="wave", **{argument: np.ones(2)})

    with pytest.raises(ValueError, match=argument):
        render_sprites(call)


def test_amp_outside_zero_to_one_is_clipped_and_amp_defaults_to_half():
    def clipped(app):
        kiln.images(app.coded, [(180, 150)], 200, None, None, "wave", 0.0, 3.0)

    def one(app):
        kiln.images(app.coded, [(180, 150)], 200, None, None, "wave", 0.0, 1.0)

    def defaults(app):
        kiln.images(app.coded, [(180, 150)], 200, bend="wave")

    def half(app):
        kiln.images(app.coded, [(180, 150)], 200, None, None, "wave", 0.0, 0.5)

    a, _ = render_sprites(clipped)
    b, _ = render_sprites(one)
    c, _ = render_sprites(defaults)
    d, _ = render_sprites(half)
    assert np.array_equal(a, b)
    assert np.array_equal(c, d)  # amp defaults to 0.5
    assert not np.array_equal(c, b)


def test_a_bend_under_a_material_raises():
    def setup(app):
        app.shader = kiln.Shader("vec4 shade(Material m) { return m.color; }")

    def draw(app):
        with app.shader:
            kiln.images(app.coded, [(10, 10)], 20, bend="wave")

    with pytest.raises(ValueError, match="material"):
        render_sprites(draw, setup=setup)


def test_no_bend_draws_exactly_as_before():
    """Without bend the call still makes TEX records only."""
    seen = {}

    def draw(app):
        kiln.images(app.coded, [(40, 40), (80, 80)], 30)
        seen["kinds"] = [s[0] for s in _state.renderer.segments]

    render_sprites(draw)
    assert seen["kinds"] == [TEX]


# --- Direction, the hinge, large phases ---------------------------------------------------


def centre_row_profile(pixels, row_fraction=0.5, centre=(180, 150), width=240):
    """For each sprite column, where the colour says the sprite's centre row landed.

    Returns (s, y): the texture's horizontal coordinate at each column, and the screen y at
    which the green (vertical coordinate) is row_fraction there.
    """
    left = centre[0] - width // 2
    out_s, out_y = [], []
    for col in range(left + 4, left + width - 4):
        g = pixels[:, col, 1].astype(float) / 255.0
        rows = np.nonzero(np.abs(g - row_fraction) < 0.012)[0]
        rows = rows[(pixels[rows, col, 0] > 0)]
        if len(rows):
            out_s.append(pixels[rows, col, 0].mean() / 255.0)
            out_y.append(rows.mean())
    return np.array(out_s), np.array(out_y)


def wave_node(phase):
    """Where along the body (in lengths, +x is the head) the wave crosses the body's axis.

    The first crossing from the head side, in the tail half where the envelope is large.
    """

    def draw(app):
        kiln.images(app.coded, [(180, 150)], 240, None, None, "wave", phase, 1.0)

    pixels, _ = render_sprites(draw)
    s, y = centre_row_profile(pixels)
    x = s - 0.5
    inside = (x > -0.45) & (x < 0.0)
    x, side = x[inside][::-1], y[inside][::-1] - 150  # from the head side to the tail
    flip = np.nonzero(np.sign(side[1:]) != np.sign(side[:-1]))[0]
    return x[flip[0]]


def test_the_wave_travels_from_the_head_to_the_tail_as_the_phase_grows():
    """The wave's nodes move toward -x (the tail) as the phase increases."""
    nodes = [wave_node(0.4 + 0.15 * i) for i in range(5)]
    assert nodes[-1] < nodes[0] - 0.12  # about 0.15 * 4 / 3.1 = 0.19 lengths
    assert all(b < a for a, b in zip(nodes, nodes[1:], strict=False))


def centre_row_landing(pixels, s_wanted, centre_x=180, width=240):
    """The screen x, in lengths from the centre, where the texture's coordinate s landed."""
    left = centre_x - width // 2
    row = pixels[150, left + 2 : left + width - 2, 0].astype(float) / 255.0
    column = int(np.argmin(np.abs(row - s_wanted)))
    return (left + 2 + column + 0.5 - centre_x) / width


@pytest.mark.slow
def test_the_pulse_runs_from_the_centre_out_the_rim_lags():
    """Each point contracts most when sin(phase - 2 r) peaks: a larger r, later."""
    steps = 48
    peak = {}
    for r in (0.1, 0.4):
        inward = []
        for phase in np.linspace(0, 2 * np.pi, steps, endpoint=False):

            def draw(app, phase=phase):
                kiln.images(app.coded, [(180, 150)], 240, None, None, "pulse", phase, 1.0)

            pixels, _ = render_sprites(draw)
            inward.append(r - centre_row_landing(pixels, 0.5 + r))
        peak[r] = int(np.argmax(inward))
    # The rim at r = 0.4 peaks 2 * (0.4 - 0.1) = 0.6 rad after r = 0.1: 4.6 of 48 steps.
    lag = (peak[0.4] - peak[0.1]) % steps
    assert 2 <= lag <= 8


def test_the_flap_hinge_puts_a_line_across_the_wing_where_the_reference_says():
    side = 400
    stripes = np.full((side, side, 4), 255, np.uint8)
    stripes[378:383, :, :3] = 0  # a dark line 0.95 of the way down: y = +0.45 length
    stripes[17:22, :, :3] = 0  # and its twin: y = -0.45

    def setup(app):
        app.line = kiln.Image.from_pixels(stripes)

    phase = math.pi / 2 + 0.42  # the tips at full angle

    def draw(app):
        kiln.images(app.line, [(220, 220)], side, None, None, "flap", phase, 1.0)

    pixels, _ = render_sprites(draw, size=(440, 440), setup=setup, bg=(128, 128, 128))
    column = pixels[:, 220, :3].astype(int).sum(axis=1)
    dark = np.nonzero(column < 60)[0]
    lower, upper = dark[dark > 220].mean(), dark[dark < 220].mean()
    for found, y in ((lower, 0.45), (upper, -0.45)):
        moved = displacement("flap", np.array([0.0]), np.array([y]), phase, 1.0)[1][0]
        assert abs(found - (220 + (y + moved) * side)) <= 2
    # The line really moved by the hinge, about 30 pixels, or the check above is empty.
    assert abs(lower - (220 + 0.45 * side)) > 15


def test_a_huge_phase_draws_like_the_same_phase_in_one_turn():
    for bend in BEND_NAMES:

        def draw_bend(phase, bend=bend):
            def draw(app):
                kiln.images(app.coded, [(180, 150)], 240, None, None, bend, phase, 1.0)

            return render_sprites(draw)[0].astype(int)

        assert np.abs(draw_bend(0.7) - draw_bend(0.7 + 2 * math.pi * 1e5)).max() <= 1


# --- A Rhythm as the phase ----------------------------------------------------------------


@pytest.mark.usefixtures("pinned_clock")
def test_a_rhythm_as_the_phase_draws_what_its_phase_in_radians_draws():
    from kiln import agents

    holder = {}

    def setup(app):
        holder["pop"] = agents.Population(3, beat_rate=np.array([0.8, 1.7, 3.1]))
        holder["beat"] = agents.Rhythm(
            holder["pop"], rate="beat_rate", rng=np.random.default_rng(3)
        )

    seen = []

    def radians(app):
        seen.append(holder["beat"].phase())
        return seen[-1] * 2 * np.pi

    left, right, _ = two_halves_with(setup, lambda app: holder["beat"], radians)
    assert left.any() and np.abs(left - right).max() <= 1
    # The phases differ and have moved, so the picture is not trivially equal.
    assert np.ptp(seen[-1]) > 0.05 and not np.allclose(seen[-1], seen[0])


def two_halves_with(setup, phase_left, phase_right):
    centres = np.array([(60.0, 60.0), (60.0, 150.0), (60.0, 240.0)])

    def make(app):
        setup(app)

    def draw(app):
        kiln.images(app.coded, centres, 80, None, None, "wave", phase_left(app), 0.9)
        kiln.images(app.coded, centres + (180, 0), 80, None, None, "wave", phase_right(app), 0.9)

    pixels, app = render_sprites(draw, size=(320, 300), setup=make, frames=40)
    # Each sprite is 80 wide, wave-bent by up to 19 pixels: take 120 columns around each.
    return pixels[:, :120].astype(int), pixels[:, 180:300].astype(int), app


@pytest.mark.usefixtures("pinned_clock")
def test_a_rhythm_of_the_wrong_size_raises():
    from kiln import agents

    def setup(app):
        app.pop = agents.Population(5)
        app.beat = agents.Rhythm(app.pop, rate=1.0)

    def draw(app):
        kiln.images(app.coded, np.zeros((3, 2)) + 50, 30, None, None, "wave", app.beat)

    with pytest.raises(ValueError, match="Rhythm of 5 agents but there are 3 images"):
        render_sprites(draw, setup=setup)


def test_drawing_without_a_rhythm_does_not_import_the_agents():
    import subprocess
    import sys

    code = (
        "import sys, numpy as np, kiln\n"
        "assert 'kiln.agents.rhythm' not in sys.modules\n"
        "import kiln.graphics.bulk\n"
        "assert 'kiln.agents.rhythm' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_the_phase_rate_follows_the_speed_the_sketch_sets():
    """beat_rate = 0.12 * speed, set in the agents' step over fixed steps: the phase advances
    in proportion to each agent's speed, and a resting agent keeps its phase."""
    from kiln import agents

    class Swimmer(agents.Agent):
        beat_rate: float = 0.0

        def step(self, dt):
            vx, vy = self.vel[0], self.vel[1]  # pyright: ignore[reportAttributeAccessIssue]
            self.beat_rate = 0.12 * math.sqrt(vx * vx + vy * vy)

    speeds = np.array([0.0, 6.0, 12.0, 25.0, 50.0])
    pop = Swimmer.population(5, vel=np.column_stack([speeds, np.zeros(5)]))
    beat = agents.Rhythm(pop, rate="beat_rate", rng=np.random.default_rng(5))
    dt = 1 / 60
    for i in range(60):
        Swimmer.run(pop, dt)
        beat.anchor(time=i * dt)
    # The rate has been the same since the first step: read the phase over a stretch short
    # enough that the fastest agent (6 cycles a second) has not come round.
    gain = (beat.phase(time=2.0) - beat.phase(time=1.9)) % 1.0
    assert gain[0] == 0.0  # a resting agent keeps its phase
    per_speed = gain[1:] / speeds[1:]
    assert per_speed.max() / per_speed.min() - 1 < 0.01  # proportional to speed, within 1%
    assert per_speed.mean() == pytest.approx(0.12 * 0.1, rel=0.01)  # cycles: 0.12 per point


def test_a_rhythm_on_the_heard_clock_draws_with_the_phase_voices_plays():
    from kiln import agents
    from kiln.sound import offline

    def setup(app):
        app.pop = agents.Population(3, beat_rate=np.array([0.8, 1.7, 3.1]))
        app.beat = agents.Rhythm(app.pop, rate="beat_rate", rng=np.random.default_rng(3))
        app.voices = agents.Voices(app.pop, foreground=1, bank=0, crowd=False)
        app.voices.bind(amp=app.beat)

    clocks = []

    def phases(app):
        clocks.append(app.beat._clock)
        return app.beat

    def radians(app):
        return app.beat.phase() * 2 * np.pi

    with offline.rendering():
        left, right, app = two_halves_with(setup, phases, radians)
        for synth in app.voices.instruments:  # pyright: ignore[reportAttributeAccessIssue]
            synth.note_off()
    assert set(clocks) == {"sound"}  # the rhythm runs on the heard clock, as the voices do
    assert np.abs(left - right).max() <= 1


def test_a_rhythm_from_a_reloaded_module_is_named_in_the_error():
    class Rhythm:  # what a reload of kiln.agents.rhythm leaves behind
        __module__ = "kiln.agents.rhythm"

    def draw(app):
        kiln.images(app.coded, [(10, 10)], 20, None, None, "wave", Rhythm())

    with pytest.raises(TypeError, match="reloaded"):
        render_sprites(draw)
