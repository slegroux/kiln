"""The one directional light: Lambert ratios, the normal matrix, flat colour, textured primitives.

Pixel expectations come from a numpy lighting formula and projection written here, never from
Kiln's own output. The light is in world space; ``to_light`` below is the unit vector from the
surface toward the light, the negative of the direction ``kiln.light`` takes. The colours are
lit as stored (the encoding 2D shapes blend in), so the formula is applied to 0-255 values.
"""

import math
from functools import partial

import numpy as np
import pytest
from _sketch import DrawSketch, render, render_app

import kiln
from kiln import _state
from kiln.graphics import _style
from kiln.graphics import matrix3d as m3
from kiln.graphics.primitives3d import BOX, PLANE, cylinder_kind, sphere_kind

pytestmark = pytest.mark.gpu

W, H = 160, 120
FOV = 60.0
EYE = np.array([0.0, 0.0, 600.0])
SHININESS, HIGHLIGHT = 32.0, 0.3  # the highlight: modest and white-ish
render = partial(render, size=(W, H), sketch=DrawSketch)


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def lit(
    base, normal, to_light, point=(0.0, 0.0, 0.0), ambient=0.15, color=(1.0, 1.0, 1.0), eye=EYE
):
    """The 0-255 colour of a surface with ``normal`` at ``point``, seen from ``eye``."""
    n, light = unit(normal), unit(to_light)
    view = unit(np.asarray(eye, np.float64) - np.asarray(point, np.float64))
    lambert = max(float(n @ light), 0.0)
    half = unit(light + view)
    highlight = max(float(n @ half), 0.0) ** SHININESS if lambert > 0 else 0.0
    rgb = np.asarray(base, np.float64) / 255 * color * (ambient + (1 - ambient) * lambert)
    rgb = rgb + np.asarray(color) * HIGHLIGHT * highlight
    return np.clip(rgb, 0, 1) * 255


def project(point):
    """The (column, row) of a world point on screen, row 0 at the top, by the pinhole formula."""
    x, y, z = np.asarray(point, np.float64) - EYE
    t = math.tan(math.radians(FOV) / 2)
    return ((x / (-z * t * W / H) + 1) / 2 * W, (1 - y / (-z * t)) / 2 * H)


def unproject(col, row, z=0.0):
    """The world point on the plane at height ``z`` behind pixel (col, row)'s centre."""
    depth, t = EYE[2] - z, math.tan(math.radians(FOV) / 2)
    return np.array(
        [
            ((col + 0.5) / W * 2 - 1) * depth * t * W / H,
            (1 - (row + 0.5) / H * 2) * depth * t,
            z,
        ]
    )


def pixel(pixels, point):
    """The (r, g, b) of the pixel that world ``point`` projects into."""
    col, row = project(point)
    return pixels[int(row), int(col), :3].astype(np.float64)


def model(position=(0.0, 0.0, 0.0), turn=None, stretch=None, size=(1.0, 1.0, 1.0)):
    """A model matrix: stretch (world axes) after turn after the shape's own size."""
    m = m3.IDENTITY4
    if stretch is not None:
        m = m3.then_scale(m, *stretch)
    m = m3.then_translate(m, *position)
    if turn is not None:
        m = m3.then_rotate(m, *turn)
    return m3.then_scale(m, *size)


def draw_shape(kind, m, rgba, texture=None):
    _state.renderer.scene_draw(kind, m, rgba, texture)


def white_plane_pixel(light_args, turn=None, stretch=None, base=(128, 128, 128), **kwargs):
    """The centre pixel of a 100-wide plane at the origin lit by ``kiln.light(*light_args)``."""

    def draw():
        kiln.light(*light_args, **kwargs)
        with kiln.Camera():
            draw_shape(
                PLANE,
                model(turn=turn, stretch=stretch, size=(100, 100, 1)),
                (*np.array(base) / 255, 1.0),
            )

    return render(draw)[H // 2, W // 2, :3].astype(np.float64)


def normal_of(m, normal=(0.0, 0.0, 1.0)):
    """The world normal of ``normal`` under the model matrix ``m``, by numpy's inverse transpose."""
    upper = np.array(m, np.float64).reshape(4, 4).T[:3, :3]
    return unit(np.linalg.inv(upper).T @ normal)


TO_LIGHT = unit((1.0, 0.0, 1.0))  # 45 degrees from the view axis, so the highlight is small
LIGHT_ARGS = tuple(-TO_LIGHT)  # kiln.light takes the direction the light travels


def test_a_plane_at_60_degrees_to_the_light_is_cos_60_as_bright_as_one_facing_it():
    ambient = 0.0
    # normals at 0 and 60 degrees from the light, in the xz plane, both visible to the camera
    facing = white_plane_pixel(LIGHT_ARGS, turn=(math.radians(45), (0, 1, 0)), ambient=ambient)
    tilted = white_plane_pixel(LIGHT_ARGS, turn=(math.radians(-15), (0, 1, 0)), ambient=ambient)
    for got, angle in ((facing, 45), (tilted, -15)):
        normal = (math.sin(math.radians(angle)), 0.0, math.cos(math.radians(angle)))
        assert np.abs(got - lit((128,) * 3, normal, TO_LIGHT, ambient=ambient)).max() <= 2

    # the Lambert part alone: the two differ by cos 60 = 0.5 (the highlight is the rest)
    def lambert(angle):
        normal = unit((math.sin(math.radians(angle)), 0.0, math.cos(math.radians(angle))))
        return max(float(normal @ TO_LIGHT), 0.0)

    assert lambert(-15) / lambert(45) == pytest.approx(0.5, abs=1e-6)
    assert tilted[0] < facing[0]


def test_the_default_light_is_on_inside_a_camera_from_the_upper_front_left():
    base = (200, 150, 100)
    angle = math.radians(30)  # tips the box's top toward the camera, so top and front both show
    c, s = math.cos(angle), math.sin(angle)
    top_normal, front_normal = (0.0, c, s), (0.0, -s, c)

    def draw():
        with kiln.Camera():  # no light() call: the default light
            draw_shape(
                BOX,
                model(turn=(angle, (1, 0, 0)), size=(100, 100, 100)),
                (*np.array(base) / 255, 1.0),
            )

    pixels = render(draw)
    to_light = unit((-0.4, 0.8, 0.6))  # the default light travels along (0.4, -0.8, -0.6)
    seen = {}
    for name, normal in (("top", top_normal), ("front", front_normal)):
        centre = 50 * np.array(normal)
        want = lit(base, normal, to_light, point=centre)
        seen[name] = pixel(pixels, centre)
        assert np.abs(seen[name] - want).max() <= 2, name
    assert seen["top"][0] > seen["front"][0] + 15  # the faces are told apart


def test_with_ambient_a_surface_facing_away_from_the_light_shows_ambient_of_its_colour():
    got = white_plane_pixel((0.0, 0.0, 1.0), base=(200, 100, 50), ambient=0.5)  # shines along +z
    assert np.abs(got - np.array([100, 50, 25])).max() <= 1


def test_the_light_colour_tints_and_ambient_is_clamped():
    got = white_plane_pixel(LIGHT_ARGS, color=(255, 128, 0), ambient=0.0)
    want = lit((128,) * 3, (0, 0, 1), TO_LIGHT, ambient=0.0, color=(1.0, 128 / 255, 0.0))
    assert np.abs(got - want).max() <= 2
    assert got[2] == 0
    flat = white_plane_pixel(LIGHT_ARGS, ambient=7.0)  # clamped to 1: no shading, bar the highlight
    assert np.abs(flat - lit((128,) * 3, (0, 0, 1), TO_LIGHT, ambient=1.0)).max() <= 2


def test_non_uniform_scale_keeps_normals_correct():
    ambient = 0.0
    # a plane tilted 40 degrees about y, then stretched 3x along world x: its normal turns
    # to the inverse transpose's, not to the stretched one
    m = model(turn=(math.radians(40), (0, 1, 0)), stretch=(3, 1, 1), size=(100, 100, 1))
    true_normal = normal_of(m)
    naive = unit(np.array(m, np.float64).reshape(4, 4).T[:3, :3] @ (0, 0, 1))
    to_light = unit((0.6, 0.0, 0.8))
    want = lit((128,) * 3, true_normal, to_light, ambient=ambient)
    wrong = lit((128,) * 3, naive, to_light, ambient=ambient)
    assert abs(want[0] - wrong[0]) > 20  # the check tells the two apart

    def draw():
        kiln.light(*(-to_light), ambient=ambient)
        with kiln.Camera():
            draw_shape(PLANE, m, (128 / 255,) * 3 + (1.0,))

    got = render(draw)[H // 2, W // 2, :3].astype(np.float64)
    assert np.abs(got - want).max() <= 2


def test_a_stretched_sphere_matches_the_numpy_lambert_value_of_the_ellipsoid():
    ambient = 0.0
    to_light = unit((0.5, 0.5, 1.0))
    semi_axes = np.array([100.0, 50.0, 50.0])  # a sphere of radius 50 stretched 2x along x
    m = model(stretch=(2, 1, 1), size=(100, 100, 100))

    def draw():
        kiln.light(*(-to_light), ambient=ambient)
        with kiln.Camera():
            draw_shape(sphere_kind(128), m, (0.5, 0.5, 0.5, 1.0))

    pixels = render(draw)
    for target in ((0, 0, 50), (60, 0, 40), (-70, 20, 30), (30, 25, 40)):
        col, row = (int(c) for c in project(target))
        # where the pixel's ray meets the ellipsoid: |(eye + t d) / semi_axes| = 1
        d = unit(unproject(col, row) - EYE)
        a = np.sum((d / semi_axes) ** 2)
        b = 2 * np.sum(EYE * d / semi_axes**2)
        c = np.sum((EYE / semi_axes) ** 2) - 1
        hit = EYE + d * (-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)
        want = lit((127.5,) * 3, hit / semi_axes**2, to_light, point=hit, ambient=ambient)
        assert np.abs(pixels[row, col, :3] - want).max() <= 3, target


def test_light_none_draws_the_flat_fill_colour_and_the_default_light_does_not():
    def draw(light_off):
        def go():
            if light_off:
                kiln.light(None)
            kiln.fill(200, 100, 50)
            with kiln.Camera():
                draw_shape(
                    PLANE,
                    model(turn=(math.radians(50), (0, 1, 0)), size=(100, 100, 1)),
                    (200 / 255, 100 / 255, 50 / 255, 1.0),
                )
                kiln.sphere(30)

        return go

    flat = render(draw(True))
    assert tuple(flat[H // 2, W // 2, :3]) == (200, 100, 50)
    assert tuple(flat[H // 2 - 5, W // 2, :3]) == (200, 100, 50)  # the sphere is flat too
    shaded = render(draw(False))
    assert shaded[H // 2, W // 2, 0] < 200


def test_a_light_call_applies_to_the_draws_after_it_and_the_style_scope_restores_it():
    to_light = unit((0.8, 0.0, 0.6))
    left, right, after = (-60.0, 0.0, 0.0), (60.0, 0.0, 0.0), (0.0, 40.0, 0.0)

    def draw():
        kiln.fill(255, 255, 255)
        with kiln.Camera():
            kiln.light(*(-to_light), ambient=0.2)
            draw_shape(PLANE, model(left, size=(40, 40, 1)), (1.0, 1.0, 1.0, 1.0))
            with kiln.style():
                kiln.light(None)
                draw_shape(PLANE, model(right, size=(40, 40, 1)), (1.0, 1.0, 1.0, 1.0))
            draw_shape(PLANE, model(after, size=(40, 40, 1)), (1.0, 1.0, 1.0, 1.0))

    pixels = render(draw)
    for point, flat in ((left, False), (right, True), (after, False)):
        want = (
            np.full(3, 255.0) if flat else lit((255,) * 3, (0, 0, 1), to_light, point, ambient=0.2)
        )
        assert np.abs(pixel(pixels, point) - want).max() <= 2, point


def test_light_validates_its_arguments_and_is_part_of_the_style():
    def draw():
        for bad in ((0, 0, 0), (math.inf, 0, 0), (math.nan, 0, 1)):
            with pytest.raises(ValueError, match="direction"):
                kiln.light(*bad)
        with pytest.raises(ValueError, match="direction"):
            kiln.light(1, 2)
        with pytest.raises(ValueError, match="ambient"):
            kiln.light(0, -1, 0, ambient=math.nan)
        kiln.light(0, -2, 0, "red", 0.3)
        assert kiln.current_style().light == _style.Light((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), 0.3)
        saved = kiln.current_style()
        kiln.light(None)
        assert kiln.current_style().light is None
        kiln.style(saved)
        assert kiln.current_style().light == saved.light
        with kiln.style(light=None):
            assert kiln.current_style().light is None
        assert kiln.current_style().light == saved.light

    render(draw)
    assert _style.Style().light is _style.DEFAULT_LIGHT
    assert _style.Style(light=None).copy().light is None
    assert np.isclose(np.linalg.norm(_style.DEFAULT_LIGHT.direction), 1.0)


def checker():
    """A 4x4 RGBA image whose texel (column i, row j) is (60 i + 20, 60 j + 20, 100, 255)."""
    pixels = np.zeros((4, 4, 4), np.uint8)
    for j in range(4):
        for i in range(4):
            pixels[j, i] = (60 * i + 20, 60 * j + 20, 100, 255)
    return pixels


def textured_plane(light_off, tint=None):
    def draw():
        if light_off:
            kiln.light(None)
        texture = kiln.Texture()
        texture.filter = kiln.TextureFilter.NEAREST
        texture.upload(checker())
        if tint is not None:
            kiln.tint(*tint)
        with texture, kiln.Camera():
            kiln.plane(400)

    return render(draw)


def test_a_textured_plane_shows_the_texels_at_the_projected_uv_positions():
    pixels = textured_plane(light_off=True)
    for i in range(4):
        for j in range(4):
            # u runs right, v runs up, image row 0 is the top: row j is at v = 1 - (j + .5) / 4
            point = (((i + 0.5) / 4 - 0.5) * 400, (0.5 - (j + 0.5) / 4) * 400, 0.0)
            assert tuple(pixel(pixels, point)) == (60 * i + 20, 60 * j + 20, 100), (i, j)


def test_a_textured_plane_is_tinted_and_lit_like_a_flat_one():
    pixels = textured_plane(light_off=True, tint=(255, 128, 255))
    point = (-150.0, 150.0, 0.0)  # texel (0, 0): (20, 20, 100)
    got = pixel(pixels, point)
    assert np.abs(got - np.array([20, 20 * 128 / 255, 100])).max() <= 1.5
    lit_pixels = textured_plane(light_off=False)
    point = (150.0, -150.0, 0.0)  # texel (3, 3): (200, 200, 100)
    to_light = unit((-0.4, 0.8, 0.6))
    want = lit((200, 200, 100), (0, 0, 1), to_light, point)
    assert np.abs(pixel(lit_pixels, point) - want).max() <= 3


def test_textured_spheres_and_cylinders_wrap_the_texture_around_them():
    halves = np.zeros((2, 2, 4), np.uint8)
    halves[:, 0] = (255, 0, 0, 255)  # u < 0.5: red
    halves[:, 1] = (0, 0, 255, 255)  # u > 0.5: blue; the viewer sees u = 0.75 at the centre

    def draw():
        kiln.light(None)
        texture = kiln.Texture()
        texture.filter = kiln.TextureFilter.NEAREST
        texture.upload(halves)
        with texture, kiln.Camera():
            draw_shape(
                sphere_kind(24),
                model((-60, 0, 0), size=(100, 100, 100)),
                (1.0, 1.0, 1.0, 1.0),
                texture,
            )
            draw_shape(
                cylinder_kind(24),
                model((60, 0, 0), size=(100, 100, 100)),
                (1.0, 1.0, 1.0, 1.0),
                texture,
            )

    pixels = render(draw)
    assert tuple(pixel(pixels, (-60, 0, 50))) == (0, 0, 255)
    assert tuple(pixel(pixels, (60, 0, 50))) == (0, 0, 255)


def test_an_fbo_texture_is_upright_on_a_plane():
    def draw():
        kiln.light(None)
        fbo = kiln.Fbo(64, 64)
        with fbo:
            kiln.background(0, 0, 255)
            kiln.fill(255, 0, 0)
            kiln.rect(0, 0, 32, 32)  # the top-left quarter
        with fbo.texture, kiln.Camera():
            kiln.plane(400)

    pixels = render(draw)
    assert tuple(pixel(pixels, (-100, 100, 0))) == (255, 0, 0)
    assert tuple(pixel(pixels, (100, 100, 0))) == (0, 0, 255)
    assert tuple(pixel(pixels, (-100, -100, 0))) == (0, 0, 255)


def test_planes_of_different_textures_draw_in_separate_groups():
    def draw():
        kiln.light(None)
        red, green = kiln.Texture(), kiln.Texture()
        red.filter = green.filter = kiln.TextureFilter.NEAREST
        red.upload(np.full((2, 2, 4), (255, 0, 0, 255), np.uint8))
        green.upload(np.full((2, 2, 4), (0, 255, 0, 255), np.uint8))
        with kiln.Camera():
            with red:
                draw_shape(PLANE, model((-50, 0, 0), size=(60, 60, 1)), (1.0,) * 4, red)
            with green:
                draw_shape(PLANE, model((50, 0, 0), size=(60, 60, 1)), (1.0,) * 4, green)
            draw_shape(PLANE, model((0, 50, 0), size=(30, 30, 1)), (0.0, 0.0, 1.0, 1.0))

    pixels = render(draw)
    assert tuple(pixel(pixels, (-50, 0, 0))) == (255, 0, 0)
    assert tuple(pixel(pixels, (50, 0, 0))) == (0, 255, 0)
    assert tuple(pixel(pixels, (0, 50, 0))) == (0, 0, 255)


def test_no_texture_binding_or_light_state_leaves_a_2d_sketch_unchanged():
    def background():
        kiln.fill(200, 100, 50)
        kiln.rect(10, 10, 80, 60)

    def with_light_calls():
        kiln.light(1, 1, 1)
        kiln.light(None)
        background()

    assert np.array_equal(render(background), render(with_light_calls))


def test_the_same_light_call_before_each_shape_costs_no_extra_draw_calls():
    def boxes(repeat_light):
        def draw():
            with kiln.Camera():
                for _ in range(50):
                    if repeat_light:
                        kiln.light(0.4, -0.8, -0.6)
                    kiln.translate(2, 0, 0)
                    kiln.box(10)

        return draw

    plain, repeated = (render_app(boxes(flag), size=(W, H), sketch=DrawSketch) for flag in (0, 1))
    assert np.array_equal(plain[0], repeated[0])
    assert repeated[1].renderer.draw_calls == plain[1].renderer.draw_calls


def test_a_mirrored_box_is_lit_on_its_outside_by_the_numpy_lambert_value():
    base = (200, 150, 100)
    angle = math.radians(30)  # tips the box's top toward the camera, so top and front both show
    c, s = math.cos(angle), math.sin(angle)
    m = model(turn=(angle, (1, 0, 0)), stretch=(-1, 1, 1), size=(100, 100, 100))
    to_light = unit((-0.4, 0.8, 0.6))  # the default light travels along (0.4, -0.8, -0.6)

    def draw():
        with kiln.Camera():
            draw_shape(BOX, m, (*np.array(base) / 255, 1.0))

    pixels = render(draw)
    for name, local, world in (
        ("top", (0.0, 1.0, 0.0), (0.0, c, s)),
        ("front", (0.0, 0.0, 1.0), (0.0, -s, c)),
    ):
        centre = 50 * np.array(world)
        normal = normal_of(m, local)  # outward, by numpy's inverse transpose
        assert np.abs(normal - world).max() < 1e-9, name
        want = lit(base, normal, to_light, point=centre)
        assert np.abs(pixel(pixels, centre) - want).max() <= 2, name
        assert want[0] > lit(base, -normal, to_light, point=centre)[0] + 15, name  # not inward


def look_at_pixel(point, eye, target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0)):
    """The (column, row) of a world point for a camera at ``eye`` looking at ``target``."""
    forward = unit(np.asarray(target, np.float64) - eye)
    right = unit(np.cross(forward, up))
    true_up = np.cross(right, forward)
    rel = np.asarray(point, np.float64) - eye
    depth, t = rel @ forward, math.tan(math.radians(FOV) / 2)
    return (
        ((rel @ right) / (depth * t * W / H) + 1) / 2 * W,
        (1 - (rel @ true_up) / (depth * t)) / 2 * H,
    )


def test_the_highlight_follows_the_camera_when_it_is_not_at_the_default_position():
    eye = np.array([400.0, 100.0, 400.0])
    normal = unit((0.3, 0.2, 0.9))
    point = 100 * normal
    view = unit(eye - point)
    to_light = 2 * (normal @ view) * normal - view  # mirrors the view about the normal
    base = (100, 100, 100)

    def draw():
        kiln.light(*(-to_light), ambient=0.15)
        with kiln.Camera(position=tuple(eye)):
            kiln.fill(*base)
            kiln.sphere(100, 128)

    col, row = (int(c) for c in look_at_pixel(point, eye))
    got = render(draw)[row, col, :3].astype(np.float64)
    want = lit(base, normal, to_light, point=point, eye=eye)
    default_eye = lit(base, normal, to_light, point=point)
    assert np.abs(got - want).max() <= 4
    assert np.abs(default_eye - want).max() > 20  # a wrong eye is told apart


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("from_behind", [False, True])
def test_a_plane_is_seen_and_lit_from_both_sides(from_behind, mirrored):
    eye = np.array([0.0, 0.0, -600.0 if from_behind else 600.0])
    visible = np.array([0.0, 0.0, -1.0 if from_behind else 1.0])  # the side that faces the viewer
    to_light = unit((0.4, 0.3, visible[2]))
    base = (128, 128, 128)
    m = model(stretch=(-1 if mirrored else 1, 1, 1), size=(100, 100, 1))

    def draw():
        kiln.light(*(-to_light), ambient=0.15)
        with kiln.Camera(position=tuple(eye)):
            draw_shape(PLANE, m, (*np.array(base) / 255, 1.0))

    got = render(draw, bg=(0, 0, 0))[H // 2, W // 2, :3].astype(np.float64)
    want = lit(base, visible, to_light, eye=eye)
    assert np.abs(got - want).max() <= 2
    assert want[0] > lit(base, -visible, to_light, eye=eye)[0] + 20  # the other side is dim
