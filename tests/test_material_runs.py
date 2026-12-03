"""Material runs: states of one material drawn in a row join one segment (drawn one by one still).

Joining changes how segments are recorded, not what they draw: every test draws the same frame with
``KILN_BATCHING`` on and off and requires the same pixels and the same ``draw_calls``. The draws a
joined run would take as groups are ``run_draws``; the numbers below are worked out by hand.
"""

import numpy as np
import pytest
from _sketch import render_app

import kiln
from kiln import _state
from kiln.graphics import renderer as renderer_module
from kiln.graphics.renderer import _MAX_REPEAT, MaterialRun

# The colour is a uniform, so each set before a draw is a new state of the one material.
COLOR = "uniform vec3 c; vec4 shade(Material m) { return vec4(c, m.color.a); }"

RED, GREEN, BLUE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)

# A material that draws the same but is refused a run layout: an array passed whole to a function.
NO_LAYOUT = """
uniform float px[4];
float first(float v[4]) { return v[0]; }
vec4 shade(Material m) { return vec4(first(px), 0.0, 0.0, m.color.a); }
"""

SAMPLE = """
uniform sampler2D photo;
uniform vec3 c;
vec4 shade(Material m) { return vec4(texture(photo, m.uv).rgb * c, 1.0); }
"""


def shader_setup(source=COLOR):
    def setup(app):
        app.shader = kiln.Shader(source)

    return setup


def both(monkeypatch, draw, setup, size=(64, 16)):
    """Renders the frame with batching on and off: ``{flag: (pixels, draw_calls, run_draws)}``."""
    out = {}
    for flag in (True, False):
        monkeypatch.setattr(renderer_module, "_BATCHING", flag)
        pixels, app = render_app(draw, setup, size=size)
        out[flag] = (pixels, app.renderer.draw_calls, app.renderer.run_draws)
    return out


def check(out, draws, joined):
    """Same pixels and ``draws`` draw calls both ways; ``joined`` run draws on, ``draws`` off."""
    (on, on_calls, on_runs), (off, off_calls, off_runs) = out[True], out[False]
    assert np.array_equal(on, off)
    assert on_calls == off_calls == draws
    assert on_runs == joined
    assert off_runs == draws


def segments_now():
    """The open frame's segments, closed, as ``(batch, records, [counts of a run])``."""
    r = _state.renderer
    r._close_segment()
    return [
        (seg[0], seg[3], seg[6].counts if type(seg[6]) is MaterialRun else None)
        for seg in r.segments
    ]


# --- MaterialRun.groups, no GPU ----------------------------------------------------


def make_run(counts):
    run = MaterialRun("s0", 0, counts[0])
    start = counts[0]
    for i, n in enumerate(counts[1:], 1):
        run.add(f"s{i}", start)
        run.counts[-1] = n
        start += n
    return run


def test_equal_counts_make_one_group_with_that_count_per_block():
    assert list(make_run([3, 3, 3]).groups()) == [(0, 9, 3, ["s0", "s1", "s2"])]


def test_mixed_counts_make_one_group_per_block_one():
    assert list(make_run([1, 2]).groups()) == [(0, 3, 1, ["s0", "s1"])]
    assert list(make_run([2, 1, 3]).groups()) == [(0, 6, 1, ["s0", "s1", "s2"])]


def test_a_state_over_the_cap_in_the_middle_is_a_group_of_its_own():
    assert _MAX_REPEAT == 16
    assert list(make_run([2, 100, 3]).groups()) == [
        (0, 2, 2, ["s0"]),
        (2, 100, 100, ["s1"]),
        (102, 3, 3, ["s2"]),
    ]
    assert list(make_run([1, 2, 100, 3, 3, 4]).groups()) == [
        (0, 3, 1, ["s0", "s1"]),
        (3, 100, 100, ["s2"]),
        (103, 10, 1, ["s3", "s4", "s5"]),
    ]
    assert list(make_run([3, 3, 100, 5, 5]).groups()) == [
        (0, 6, 3, ["s0", "s1"]),
        (6, 100, 100, ["s2"]),
        (106, 10, 5, ["s3", "s4"]),
    ]


def test_big_states_at_the_ends_and_at_the_cap():
    assert list(make_run([100, 2, 2]).groups()) == [
        (0, 100, 100, ["s0"]),
        (100, 4, 2, ["s1", "s2"]),
    ]
    assert list(make_run([2, 2, 100]).groups()) == [
        (0, 4, 2, ["s0", "s1"]),
        (4, 100, 100, ["s2"]),
    ]
    # 16 is not over the cap; 17 is.
    assert list(make_run([16, 16, 1]).groups()) == [(0, 33, 1, ["s0", "s1", "s2"])]
    assert list(make_run([17, 1]).groups()) == [(0, 17, 17, ["s0"]), (17, 1, 1, ["s1"])]


def test_two_big_states_with_equal_counts_are_one_group_and_with_different_counts_two():
    assert list(make_run([40, 40]).groups()) == [(0, 80, 40, ["s0", "s1"])]
    assert list(make_run([40, 50]).groups()) == [(0, 40, 40, ["s0"]), (40, 50, 50, ["s1"])]


# --- Joining -----------------------------------------------------------------------


@pytest.mark.gpu
def test_rects_under_one_material_with_a_set_before_each_join_one_run(monkeypatch):
    colors = [RED, GREEN, BLUE, RED, GREEN, BLUE]

    def draw(app):
        with app.shader:
            for i, color in enumerate(colors):
                app.shader["c"] = color
                kiln.rect(i * 8, 0, 8, 8)

    out = both(monkeypatch, draw, shader_setup(), size=(48, 8))
    check(out, 6, 1)
    pixels = out[True][0]
    for i, color in enumerate(colors):
        assert tuple(pixels[4, i * 8 + 4, :3]) == tuple(int(v * 255) for v in color)


@pytest.mark.gpu
def test_the_segment_holds_a_run_with_each_states_records_only_when_batching(monkeypatch):
    seen = {}

    def draw(app):
        with app.shader:
            for i in range(3):
                app.shader["c"] = (i / 2, 0.0, 0.0)
                for _ in range(i + 1):
                    kiln.rect(0, 0, 4, 4)
        seen[renderer_module._BATCHING] = segments_now()

    both(monkeypatch, draw, shader_setup())
    assert seen[True] == [(1, 6, [1, 2, 3])]
    assert seen[False] == [(1, 1, None), (1, 2, None), (1, 3, None)]


@pytest.mark.gpu
def test_a_one_then_two_pattern_is_one_group(monkeypatch):
    def draw(app):
        with app.shader:
            app.shader["c"] = RED
            kiln.rect(0, 0, 8, 8)
            app.shader["c"] = GREEN
            kiln.rect(8, 0, 8, 8)
            kiln.rect(16, 0, 8, 8)

    check(both(monkeypatch, draw, shader_setup(), size=(24, 8)), 2, 1)


@pytest.mark.gpu
def test_overlapping_translucent_rects_across_states_keep_painters_order(monkeypatch):
    def draw(app):
        kiln.fill(255, 255, 255, 128)
        with app.shader:
            for i, color in enumerate((RED, GREEN, BLUE)):
                app.shader["c"] = color
                kiln.rect(i * 4, 0, 16, 16)

    out = both(monkeypatch, draw, shader_setup(), size=(24, 16))
    check(out, 3, 1)
    pixels = out[True][0]
    # Where all three overlap, blue is over green over red: the last drawn is the strongest.
    assert pixels[8, 10, 2] > pixels[8, 10, 1] > pixels[8, 10, 0]


# --- Where a run ends: each draws as today, and joins only what stays the same -------


@pytest.mark.gpu
def test_a_blend_change_ends_the_run(monkeypatch):
    def draw(app):
        with app.shader:
            for i, color in enumerate((RED, GREEN)):
                app.shader["c"] = color
                kiln.rect(i * 8, 0, 8, 8)
            kiln.blend(kiln.Blend.ADD)
            for i, color in enumerate((BLUE, RED), 2):
                app.shader["c"] = color
                kiln.rect(i * 8, 0, 8, 8)

    check(both(monkeypatch, draw, shader_setup(), size=(32, 8)), 4, 2)


@pytest.mark.gpu
def test_a_target_change_ends_the_run(monkeypatch):
    def setup(app):
        app.shader = kiln.Shader(COLOR)
        app.fbo = kiln.Fbo(16, 8)

    def draw(app):
        with app.shader:
            for i, color in enumerate((RED, GREEN)):
                app.shader["c"] = color
                kiln.rect(i * 8, 8, 8, 8)
            with app.fbo:
                for i, color in enumerate((BLUE, RED)):
                    app.shader["c"] = color
                    kiln.rect(i * 8, 0, 8, 8)
        kiln.tint(255)
        app.fbo.draw(0, 0, 16, 8)

    # The window's two states, the Fbo's two, then the Fbo drawn: 5 draws, 3 after joining.
    check(both(monkeypatch, draw, setup, size=(16, 16)), 5, 3)


@pytest.mark.gpu
def test_a_texture_bound_to_a_sampler_again_ends_the_run(monkeypatch):
    def setup(app):
        app.shader = kiln.Shader(SAMPLE)
        app.first, app.second = kiln.Texture(), kiln.Texture()
        app.first.upload(np.full((4, 4, 4), (255, 128, 64, 255), np.uint8))
        app.second.upload(np.full((4, 4, 4), (64, 128, 255, 255), np.uint8))

    def draw(app):
        with app.shader:
            for i, (texture, color) in enumerate(
                [(app.first, RED), (app.first, GREEN), (app.second, RED), (app.second, GREEN)]
            ):
                app.shader["photo"] = texture
                app.shader["c"] = (1.0, 1.0, 1.0) if color == RED else (0.5, 0.5, 0.5)
                kiln.rect(i * 8, 0, 8, 8)

    # The first two share a texture and join; the third binds another and starts a run.
    check(both(monkeypatch, draw, setup, size=(32, 8)), 4, 2)


@pytest.mark.gpu
def test_another_shader_in_between_ends_the_run(monkeypatch):
    def setup(app):
        app.shader = kiln.Shader(COLOR)
        app.other = kiln.Shader(COLOR)

    def draw(app):
        for shader, colors, x in (
            (app.shader, (RED, GREEN), 0),
            (app.other, (BLUE,), 16),
            (app.shader, (RED, BLUE), 24),
        ):
            with shader:
                for i, color in enumerate(colors):
                    shader["c"] = color
                    kiln.rect(x + i * 8, 0, 8, 8)

    check(both(monkeypatch, draw, setup, size=(40, 8)), 5, 3)


@pytest.mark.gpu
def test_an_unshaded_draw_in_between_ends_the_run(monkeypatch):
    def draw(app):
        for x in (0, 24):
            with app.shader:
                for i, color in enumerate((RED, GREEN)):
                    app.shader["c"] = color
                    kiln.rect(x + i * 8, 0, 8, 8)
            if x == 0:
                kiln.rect(16, 0, 8, 8)

    check(both(monkeypatch, draw, shader_setup(), size=(40, 8)), 5, 3)


@pytest.mark.gpu
def test_a_clear_inside_an_fbo_ends_the_run(monkeypatch):
    def setup(app):
        app.shader = kiln.Shader(COLOR)
        app.fbo = kiln.Fbo(16, 8)

    def draw(app):
        with app.fbo, app.shader:
            for i, color in enumerate((RED, GREEN)):
                app.shader["c"] = color
                kiln.rect(i * 8, 0, 8, 8)
            kiln.clear(0)
            for i, color in enumerate((BLUE, RED)):
                app.shader["c"] = color
                kiln.rect(i * 8, 0, 8, 8)
        kiln.tint(255)
        app.fbo.draw(0, 0, 16, 8)

    # Two states, the clear (not a draw), two states, then the Fbo drawn.
    out = both(monkeypatch, draw, setup, size=(16, 8))
    check(out, 5, 3)
    assert tuple(out[True][0][4, 4, :3]) == (0, 0, 255)  # what the clear left is the last two


@pytest.mark.gpu
def test_a_mid_frame_flush_ends_the_run(monkeypatch):
    def draw(app):
        with app.shader:
            for i, color in enumerate((RED, GREEN, BLUE, RED)):
                app.shader["c"] = color
                kiln.rect(i * 8, 0, 8, 8)
                if i == 1:
                    _state.renderer.flush()

    check(both(monkeypatch, draw, shader_setup(), size=(32, 8)), 4, 2)


@pytest.mark.gpu
def test_empty_text_between_two_sets_leaves_no_state_and_keeps_the_run(monkeypatch):
    seen = {}

    def draw(app):
        with app.shader:
            app.shader["c"] = RED
            kiln.rect(0, 0, 8, 8)
            app.shader["c"] = GREEN
            kiln.text("", 8, 8)  # draws no record
            app.shader["c"] = BLUE
            kiln.rect(8, 0, 8, 8)
        seen[renderer_module._BATCHING] = segments_now()

    check(both(monkeypatch, draw, shader_setup(), size=(16, 8)), 2, 1)
    assert seen[True] == [(1, 2, [1, 1])]  # two states: the empty one is gone
    assert seen[False] == [(1, 1, None), (1, 1, None)]


@pytest.mark.gpu
def test_leaving_and_entering_the_shader_again_without_a_set_adds_no_state(monkeypatch):
    seen = {}

    def draw(app):
        with app.shader:
            app.shader["c"] = RED
            kiln.rect(0, 0, 8, 8)
            app.shader["c"] = GREEN
            kiln.rect(8, 0, 8, 8)
        with app.shader:  # the last state again: its draws go on in the same segment
            kiln.rect(16, 0, 8, 8)
        seen[renderer_module._BATCHING] = segments_now()

    check(both(monkeypatch, draw, shader_setup(), size=(24, 8)), 2, 1)
    assert seen[True] == [(1, 3, [1, 2])]
    assert seen[False] == [(1, 1, None), (1, 2, None)]


@pytest.mark.gpu
def test_leaving_and_entering_the_shader_again_with_a_set_joins(monkeypatch):
    seen = {}

    def draw(app):
        with app.shader:
            app.shader["c"] = RED
            kiln.rect(0, 0, 8, 8)
            app.shader["c"] = GREEN
            kiln.rect(8, 0, 8, 8)
        with app.shader:
            app.shader["c"] = BLUE
            kiln.rect(16, 0, 8, 8)
        seen[renderer_module._BATCHING] = segments_now()

    check(both(monkeypatch, draw, shader_setup(), size=(24, 8)), 3, 1)
    assert seen[True] == [(1, 3, [1, 1, 1])]


@pytest.mark.gpu
def test_one_state_entered_again_stays_a_plain_segment(monkeypatch):
    seen = {}

    def draw(app):
        with app.shader:
            app.shader["c"] = RED
            kiln.rect(0, 0, 8, 8)
        with app.shader:
            kiln.rect(8, 0, 8, 8)
        seen[renderer_module._BATCHING] = segments_now()

    check(both(monkeypatch, draw, shader_setup(), size=(16, 8)), 1, 1)
    assert seen[True] == seen[False] == [(1, 2, None)]


@pytest.mark.gpu
def test_a_material_with_no_run_layout_never_joins(monkeypatch):
    def draw(app):
        with app.shader:
            for i in range(3):
                app.shader["px"] = (0.25 * (i + 1), 0.0, 0.0, 0.0)
                kiln.rect(i * 8, 0, 8, 8)

    out = both(monkeypatch, draw, shader_setup(NO_LAYOUT), size=(24, 8))
    check(out, 3, 3)
    assert out[True][1] == out[True][2]
    assert out[True][0][4, 4, 0] < out[True][0][4, 12, 0] < out[True][0][4, 20, 0]
