"""Modes are StrEnums (principle 6) and run() keywords start the live properties (principle 7)."""

from typing import get_args

import pytest

import kiln
from kiln.graphics._style import BlendName, RectModeName, WindingName
from kiln.graphics.mesh import PrimitiveModeName
from kiln.graphics.texture import TextureFilterName, TextureFormatName, TextureWrapName
from kiln.graphics.vbo import BufferUsageName

MODES = [
    (kiln.Blend, BlendName),
    (kiln.RectMode, RectModeName),
    (kiln.Winding, WindingName),
    (kiln.TextureFormat, TextureFormatName),
    (kiln.TextureFilter, TextureFilterName),
    (kiln.TextureWrap, TextureWrapName),
    (kiln.PrimitiveMode, PrimitiveModeName),
    (kiln.BufferUsage, BufferUsageName),
]
IDS = [enum.__name__ for enum, _ in MODES]


@pytest.mark.parametrize(("enum", "literal"), MODES, ids=IDS)
def test_the_literal_names_match_the_enum_values(enum, literal):
    assert list(get_args(literal)) == [m.value for m in enum]


@pytest.mark.parametrize(("enum", "literal"), MODES, ids=IDS)
def test_each_mode_is_its_lower_case_name_and_takes_it(enum, literal):
    for member in enum:
        assert member == member.name.lower() == member.value
        assert enum(member.value) is member
        assert enum(member.name) is member  # the lookup ignores case
        assert isinstance(member, str)


@pytest.mark.parametrize(("enum", "literal"), MODES, ids=IDS)
def test_an_unknown_name_raises_listing_the_valid_ones(enum, literal):
    valid = ", ".join(repr(m.value) for m in enum)
    with pytest.raises(ValueError, match=f"'nope' is not an? {enum.__name__}: use one of ") as e:
        enum("nope")
    assert str(e.value).endswith(valid)


def test_ints_are_not_modes_any_more():
    with pytest.raises(ValueError):
        kiln.Blend(2)
    with pytest.raises(ValueError):
        kiln.TextureFilter(0x2600)


def test_the_modes_are_documented_as_kiln_names():
    assert kiln.Blend.__module__ == kiln.Winding.__module__ == kiln.RectMode.__module__ == "kiln"
    assert [m.name for m in kiln.Blend] == [
        "REPLACE",
        "ALPHA",
        "ADD",
        "SUBTRACT",
        "MULTIPLY",
        "SCREEN",
    ]


def test_the_old_names_are_gone():
    for old in (
        "BlendMode",  # rename_api: keep
        "PolyWindingMode",  # rename_api: keep
        "enable_blend_mode",  # rename_api: keep
        "disable_blend_mode",  # rename_api: keep
        "enable_alpha_blending",  # rename_api: keep
        "disable_alpha_blending",  # rename_api: keep
        "get_rect_mode",  # rename_api: keep
    ):
        assert not hasattr(kiln, old), old


# --- with a window ------------------------------------------------------------------------


@pytest.mark.gpu
def test_the_setters_take_members_strings_and_none():
    from kiln.testing import render_frames

    seen = {}

    class Sketch(kiln.App):
        def draw(self):
            kiln.blend("add")
            seen["add"] = kiln.current_style().blend
            kiln.blend(kiln.Blend.SCREEN)
            seen["screen"] = kiln.current_style().blend
            kiln.blend(None)
            seen["none"] = kiln.current_style().blend
            kiln.winding("nonzero")
            kiln.rect_mode("CENTER")
            st = kiln.current_style()
            seen["winding"], seen["rect"] = st.winding, st.rect_mode
            with kiln.style(blend=None):
                seen["style_none"] = kiln.current_style().blend
            with pytest.raises(ValueError, match="'ad' is not a Blend: use one of 'replace'"):
                kiln.blend("ad")
            with pytest.raises(ValueError, match="is not a Winding"):
                kiln.winding("even")
            with pytest.raises(ValueError, match="is not a RectMode"):
                kiln.rect_mode(1)
            kiln.blend(kiln.Blend.ALPHA)

    render_frames(Sketch(), frames=1, size=(8, 8))
    assert seen == {
        "add": kiln.Blend.ADD,
        "screen": kiln.Blend.SCREEN,
        "none": kiln.Blend.REPLACE,
        "winding": kiln.Winding.NONZERO,
        "rect": kiln.RectMode.CENTER,
        "style_none": kiln.Blend.REPLACE,
    }
    assert type(seen["add"]) is kiln.Blend


@pytest.mark.gpu
def test_run_keywords_start_the_window_and_clock_properties():
    seen = {}

    class Sketch(kiln.App):
        def setup(self):
            w = kiln.window
            seen["setup"] = (
                w.title,
                w.vsync,
                kiln.clock.target_fps,
                tuple(w.background),
                w.auto_clear,
                w.exit_on_escape,
            )

    try:
        kiln.run(
            Sketch(),
            32,
            24,
            title="keywords",
            vsync=False,
            fps=30,
            frames=1,
            background="tomato",
            auto_clear=False,
            exit_on_escape=False,
        )
        title, vsync, fps, background, auto_clear, exit_on_escape = seen["setup"]
        assert (title, vsync, fps, auto_clear, exit_on_escape) == (
            "keywords",
            False,
            30,
            False,
            False,
        )
        assert background == pytest.approx((255, 99, 71, 255), abs=1.5)  # "tomato"
    finally:
        kiln.clock.target_fps = 0
        kiln.window.exit_on_escape = True


@pytest.mark.gpu
def test_run_keeps_what_was_set_before_it_by_default():
    seen = {}

    class Sketch(kiln.App):
        def setup(self):
            seen["setup"] = (
                kiln.clock.target_fps,
                kiln.window.exit_on_escape,
                kiln.window.auto_clear,
                tuple(kiln.window.background),
            )

    kiln.clock.target_fps = 24
    kiln.window.exit_on_escape = False
    try:
        kiln.run(Sketch(), 32, 24, frames=1)
        assert seen["setup"][:3] == (24.0, False, True)
        assert seen["setup"][3] == pytest.approx((60, 60, 60, 255), abs=1.5)
    finally:
        kiln.clock.target_fps = 0
        kiln.window.exit_on_escape = True
