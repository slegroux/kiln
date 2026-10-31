"""kiln.Color: channels, HSB, hex, lerp, named colours, and use with set_color/background."""

import numpy as np
import pytest

import kiln
from kiln import Color
from kiln.testing import render_frames


def test_defaults_and_gray():
    assert tuple(Color()) == (255, 255, 255, 255)
    assert tuple(Color(10, 20, 30)) == (10, 20, 30, 255)
    assert tuple(Color(1, 2, 3, 4)) == (1, 2, 3, 4)
    assert tuple(Color(100)) == (100, 100, 100, 255)
    assert tuple(Color(100, 50)) == (100, 100, 100, 50)


def test_equality_iteration_and_array():
    assert Color(1, 2, 3) == Color(1, 2, 3, 255)
    assert Color(1, 2, 3) != Color(1, 2, 4)
    r, g, b, a = Color(1, 2, 3, 4)
    assert (r, g, b, a) == (1, 2, 3, 4)
    arr = np.asarray(Color(1, 2, 3, 4))
    assert arr.tolist() == [1, 2, 3, 4]
    assert np.array(Color(1, 2, 3), dtype=np.uint8).dtype == np.uint8


@pytest.mark.parametrize(
    "rgb", [(255, 0, 0), (0, 255, 0), (0, 0, 255), (12, 200, 99), (200, 200, 200), (0, 0, 0)]
)
def test_hsb_round_trip(rgb):
    c = Color(*rgb)
    back = Color.from_hsb(c.hue, c.saturation, c.brightness)
    assert (back.r, back.g, back.b) == pytest.approx(rgb, abs=1e-6)


def test_hsb_values_follow_of():
    assert Color(255, 0, 0).hue == 0
    assert Color(0, 255, 0).hue == pytest.approx(85)
    assert Color(0, 0, 255).hue == pytest.approx(170)
    assert Color(255, 128, 0).saturation == 255
    assert Color(100, 50, 50).brightness == 100
    c = Color.from_hsb(85, 255, 255, 40)
    assert (c.r, c.g, c.b, c.a) == pytest.approx((0, 255, 0, 40), abs=1e-6)


def test_hue_saturation_brightness_are_settable_properties():
    c = Color(255, 0, 0)
    c.hue = 85
    assert (c.r, c.g, c.b) == pytest.approx((0, 255, 0), abs=1e-6)
    c.saturation = 0
    assert (c.r, c.g, c.b) == pytest.approx((255, 255, 255), abs=1e-6)
    c.brightness = 51
    assert (c.r, c.g, c.b) == pytest.approx((51, 51, 51), abs=1e-6)
    c = Color.from_hsb(170, 255, 255, 9)
    assert (c.r, c.g, c.b, c.a) == pytest.approx((0, 0, 255, 9), abs=1e-6)
    assert not hasattr(c, "set_hsb") and not hasattr(Color, "limit")


@pytest.mark.parametrize("value", [0x000000, 0xFFFFFF, 0x1A2B3C, 0xFF8000])
def test_hex_round_trip(value):
    assert Color.from_hex(value).hex == value
    assert Color.from_hex(0x102030, 77).a == 77


def test_lerp_is_pure():
    a, b = Color(0, 0, 0, 0), Color(100, 200, 50, 255)
    pure = a.lerp(b, 0.5)
    assert tuple(pure) == (50, 100, 25, 127.5)
    assert tuple(a) == (0, 0, 0, 0) and tuple(b) == (100, 200, 50, 255)
    assert a.lerp(b, 0) == a and a.lerp(b, 1) == b
    assert a.lerp(b, 0.5) is not a


def test_invert_and_clamp():
    c = Color(10, 200, 255, 30)
    assert tuple(c.invert()) == (245, 55, 0, 30)
    assert tuple(c) == (10, 200, 255, 30)
    assert c.invert() is not c
    wild = Color(300, -20, 100, 999)
    assert tuple(wild.clamp()) == (255, 0, 100, 255)
    assert tuple(wild) == (300, -20, 100, 999)
    assert wild.clamp() is not wild


def test_named_colors():
    names = [n for n in dir(Color) if n.isupper()]
    assert len(names) >= 20
    assert Color.WHITE == Color(255, 255, 255)
    assert Color.RED == Color(255, 0, 0)
    assert Color.ORANGE == Color(255, 165, 0)
    assert all(isinstance(getattr(Color, n), Color) for n in names)


class _CircleApp(kiln.App):
    def __init__(self, bg, fg):
        self.bg, self.fg = bg, fg

    def draw(self):
        kiln.background(self.bg)
        kiln.fill(self.fg)
        kiln.circle(32, 32, 20)


@pytest.mark.gpu
def test_color_object_reaches_the_screen():
    pixels = render_frames(_CircleApp(Color(0, 0, 255), Color(255, 128, 0)), size=(64, 64))
    assert tuple(pixels[32, 32]) == (255, 128, 0, 255)
    assert tuple(pixels[2, 2]) == (0, 0, 255, 255)


@pytest.mark.gpu
def test_hex_color_reaches_the_screen():
    class HexApp(kiln.App):
        def draw(self):
            kiln.background(0)
            kiln.fill("#40a0e0")
            kiln.circle(32, 32, 20)

    pixels = render_frames(HexApp(), size=(64, 64))
    assert tuple(pixels[32, 32]) == (0x40, 0xA0, 0xE0, 255)


# Reference values: CSS fraction * 255, truncated.
_OF_NAMED = {
    "WHITE": (255, 255, 255), "BLACK": (0, 0, 0), "GRAY": (127, 127, 127),
    "SILVER": (191, 191, 191), "RED": (255, 0, 0), "GREEN": (0, 255, 0),
    "BLUE": (0, 0, 255), "CYAN": (0, 255, 255), "MAGENTA": (255, 0, 255),
    "YELLOW": (255, 255, 0), "ORANGE": (255, 165, 0), "PINK": (255, 191, 202),
    "PURPLE": (128, 0, 128), "GOLD": (255, 214, 0), "BROWN": (165, 42, 42),
    "IVORY": (255, 255, 239), "NAVY": (0, 0, 128), "MAROON": (128, 0, 0),
    "OLIVE": (128, 128, 0), "TEAL": (0, 128, 128), "LIME": (0, 255, 0),
    "CORAL": (255, 126, 80), "SALMON": (249, 128, 114), "CRIMSON": (219, 20, 59),
    "INDIGO": (75, 0, 130), "TURQUOISE": (63, 223, 207), "SKY_BLUE": (135, 205, 235),
    "TOMATO": (255, 98, 70), "CHOCOLATE": (209, 105, 29), "FOREST_GREEN": (33, 138, 33),
}  # fmt: skip


def test_named_colors_match_of_exactly():
    assert {n for n in dir(Color) if n.isupper()} == set(_OF_NAMED)
    for name, rgb in _OF_NAMED.items():
        assert tuple(getattr(Color, name))[:3] == rgb, name


def test_named_colors_cannot_be_corrupted_by_mutation():
    red = Color.RED
    red.hue = 100
    red.r = 3
    assert Color.RED == Color(255, 0, 0)
    assert Color.RED is not Color.RED


def test_from_hsb_alpha_types_and_subclass():
    c = Color.from_hsb(85, 255, 255, 40)
    assert (type(c), c.a, c.g) == (Color, 40.0, 255.0)
    assert type(c.a) is float
    assert tuple(Color.from_hsb(0, 0, 200)) == (200, 200, 200, 255)

    class Tagged(Color):
        pass

    assert type(Tagged.from_hsb(170, 255, 255)) is Tagged
    with pytest.raises(ValueError):
        Color.from_hsb(float("nan"), 255, 255)


def test_to_rgba255_takes_a_color_with_or_without_alpha():
    from kiln.color import to_rgba255

    class Tagged(Color):
        pass

    assert to_rgba255(Color(1, 2, 3, 4)) == (1, 2, 3, 4)
    assert to_rgba255(Color(1, 2, 3, 4), 9) == (1, 2, 3, 9)
    assert to_rgba255(Color(1, 2, 3, 4), None, None, 7) == (1, 2, 3, 7)
    assert to_rgba255(Tagged(1, 2, 3, 4), 9) == (1, 2, 3, 9)
    assert to_rgba255((1, 2, 3)) == (1, 2, 3, 255)
    with pytest.raises(ValueError, match="3 or 4 channels"):
        to_rgba255((1, 2))
