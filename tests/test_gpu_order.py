"""Draw order across targets: screen draws, Fbo draws, Fbo clears and Fbo samples in one frame."""

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.graphics.renderer import CLEAR, TEX
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

RED = (255, 0, 0, 255)
GREEN = (0, 255, 0, 255)
BLUE = (0, 0, 255, 255)
WHITE = (255, 255, 255, 255)


class Sketch(kiln.App):
    def __init__(self, fn, setup_fn):
        self.fn = fn
        self.setup_fn = setup_fn

    def setup(self):
        self.setup_fn(self)

    def draw(self):
        kiln.background(0)
        self.fn(self)


def render(fn, setup, size=(96, 32), frames=1):
    app = Sketch(fn, setup)
    return render_frames(app, frames=frames, size=size), app


def two_fbos(app):
    app.a = kiln.Fbo(16, 16)
    app.b = kiln.Fbo(16, 16)


def test_screen_draws_before_and_after_an_fbo_pass_keep_their_order():
    def draw(app):
        kiln.set_color(255, 0, 0)
        kiln.draw_rectangle(0, 0, 40, 32)  # under
        with app.a:
            kiln.clear(0, 255, 0)
        kiln.set_color(255)
        app.a.draw(8, 8)  # over the red
        kiln.set_color(0, 0, 255)
        kiln.draw_rectangle(16, 0, 8, 32)  # over the Fbo

    pixels, _ = render(draw, two_fbos)
    assert tuple(pixels[2, 2]) == RED
    assert tuple(pixels[10, 10]) == GREEN
    assert tuple(pixels[10, 20]) == BLUE
    assert tuple(pixels[2, 20]) == BLUE


def test_an_fbo_drawn_before_and_after_a_mid_frame_clear_shows_each_state():
    def draw(app):
        with app.a:
            kiln.clear(255, 0, 0)
        kiln.set_color(255)
        app.a.draw(0, 0)  # red
        with app.a:
            kiln.clear(0, 0, 255)  # an ordered clear: the draw above keeps red
            kiln.set_color(0, 255, 0)
            kiln.draw_rectangle(4, 4, 8, 8)
        kiln.set_color(255)
        app.a.draw(32, 0)  # blue with a green square
        app.segments = [seg[0] for seg in _state.renderer.segments]

    pixels, app = render(draw, two_fbos)
    assert (pixels[:16, :16] == RED).all()
    assert tuple(pixels[1, 33]) == BLUE and tuple(pixels[8, 40]) == GREEN
    assert app.segments.count(CLEAR) == 2


def test_a_clear_between_draws_into_an_fbo_erases_only_what_came_before():
    def draw(app):
        with app.a:
            kiln.set_color(255, 0, 0)
            kiln.draw_rectangle(0, 0, 16, 16)
            kiln.clear(0, 0, 0, 255)
            kiln.set_color(0, 255, 0)
            kiln.draw_rectangle(0, 0, 8, 8)
        app.read = app.a.read_to_pixels()

    _, app = render(draw, two_fbos)
    assert tuple(app.read[2, 2]) == GREEN
    assert tuple(app.read[12, 12]) == (0, 0, 0, 255)


def test_a_window_clear_after_fbo_draws_keeps_them():
    def draw(app):
        with app.a:
            kiln.clear(0, 255, 0)
        kiln.set_color(255, 0, 0)
        kiln.draw_rectangle(0, 0, 96, 32)  # erased by the background below
        kiln.background(0, 0, 255)
        kiln.set_color(255)
        app.a.draw(0, 0)

    pixels, _ = render(draw, two_fbos)
    assert tuple(pixels[8, 8]) == GREEN
    assert tuple(pixels[8, 60]) == BLUE


def test_a_window_clear_with_no_fbo_draws_pending_still_drops_the_erased_draws():
    def draw(app):
        kiln.set_color(255, 0, 0)
        kiln.draw_rectangle(0, 0, 96, 32)
        kiln.background(0, 0, 255)
        app.segments = list(_state.renderer.segments)

    pixels, app = render(draw, two_fbos)
    assert app.segments == []  # nothing left to render
    assert tuple(pixels[8, 8]) == BLUE


def test_interleaved_fbos_each_get_their_own_draws_in_order():
    def draw(app):
        with app.a:
            kiln.clear(255, 0, 0)
        with app.b:
            kiln.clear(0, 0, 255)
            kiln.set_color(255)
            app.a.draw(0, 0, 8, 16)  # b's left half is a's red
        with app.a:
            kiln.set_color(0, 255, 0)
            kiln.draw_rectangle(0, 0, 16, 8)  # after b sampled it: b keeps red
        with app.b:
            kiln.set_color(255)
            app.a.draw(8, 0, 8, 16)  # b's right half: a's new state
        kiln.set_color(255)
        app.a.draw(0, 0)
        app.b.draw(32, 0)
        app.ra, app.rb = app.a.read_to_pixels(), app.b.read_to_pixels()

    pixels, app = render(draw, two_fbos)
    assert tuple(app.ra[2, 2]) == GREEN and tuple(app.ra[12, 2]) == RED
    assert tuple(app.rb[2, 2]) == RED and tuple(app.rb[12, 2]) == RED
    assert tuple(app.rb[2, 12]) == GREEN and tuple(app.rb[12, 12]) == RED
    assert np.array_equal(pixels[:16, :16], app.ra)
    assert np.array_equal(pixels[:16, 32:48], app.rb)


def test_many_draws_of_one_fbo_into_another_are_one_segment():
    def draw(app):
        app.a.clear(255, 255, 255)
        with app.b:
            kiln.set_color(255)
            for i in range(100):
                app.a.draw(i % 16, 0, 1, 1)
        app.renderer = _state.renderer
        app.tex = [seg[0] for seg in app.renderer.segments if seg[0] == TEX]

    _, app = render(draw, two_fbos)
    assert app.tex == [TEX]
    assert app.renderer.draw_calls == 1  # Fbo.clear is an image clear, not a draw


def test_fbo_ping_pong_trails_accumulate_over_frames():
    """Each frame draws the previous Fbo faded into the next one, then a new dot."""

    def setup(app):
        app.a = kiln.Fbo(64, 16)
        app.b = kiln.Fbo(64, 16)

    def draw(app):
        with app.b:
            kiln.clear(0, 0, 0, 255)
            kiln.set_color(128)  # half as bright each frame
            app.a.draw(0, 0)
            kiln.set_color(255)
            kiln.draw_circle(8 + 16 * kiln.get_frame_num(), 8, 4)
        app.a, app.b = app.b, app.a
        kiln.set_color(255)
        app.a.draw(0, 0)

    pixels, _ = render(draw, setup, size=(64, 16), frames=4)
    values = [int(pixels[8, 8 + 16 * i, 0]) for i in range(4)]
    assert values[3] >= 250
    # Each older dot is about half as bright as the next.
    for older, newer in zip(values, values[1:], strict=False):
        assert abs(older - newer * 128 / 255) <= 2
