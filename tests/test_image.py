"""Image and Texture: loading, drawing, tint, alpha, batching and GPU resource lifetime."""

import gc
import math
import random
import resource
import sys
import tracemalloc
import warnings

import numpy as np
import pytest
from _sketch import render_app as render
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln.graphics import renderer as renderer_module
from kiln.graphics.image import _pixels_from_pil
from kiln.graphics.renderer import MESH, SDF, TEX, _size_class
from kiln.testing import render_frames

# A 4x4 checker of four distinct colours (RGBA), top row first.
CHECKER = np.array(
    [
        [(255, 0, 0, 255), (0, 0, 255, 255)] * 2,
        [(255, 255, 0, 255), (0, 255, 0, 255)] * 2,
    ]
    * 2,
    dtype=np.uint8,
)


def save_png(tmp_path, pixels, name="image.png", mode=None):
    path = tmp_path / name
    PILImage.fromarray(pixels, mode).save(path)
    return path


def solid(color, size=(8, 8)):
    return np.full((*size, len(color)), color, np.uint8)


# --- Loading and drawing -------------------------------------------------------


@pytest.mark.gpu
def test_a_checker_png_round_trips_pixel_exact_at_its_own_size(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    pixels, app = render(lambda app: app.image.draw(10, 20), setup)
    assert app.image.width == 4 and app.image.height == 4
    assert np.array_equal(pixels[20:24, 10:14], CHECKER)
    assert pixels[19, 10:14, :3].max() == 0 and pixels[24, 10:14, :3].max() == 0
    assert pixels[20:24, 9, :3].max() == 0 and pixels[20:24, 14, :3].max() == 0


@pytest.mark.gpu
def test_an_image_loaded_before_the_window_uploads_on_its_first_draw_in_each_window(tmp_path):
    image = kiln.Image(save_png(tmp_path, CHECKER))
    assert image.allocated and image.width == 4
    for _ in range(2):  # a new window (and zengl context) each time
        pixels, _ = render(lambda app: image.draw(0, 0))
        assert np.array_equal(pixels[:4, :4], CHECKER)


@pytest.mark.gpu
def test_drawing_with_a_size_scales_the_image(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    pixels, _ = render(lambda app: app.image.draw(8, 8, 16, 16), setup)
    lit = pixels[..., :3].max(axis=2) > 0
    assert lit[8:24, 8:24].all() and not lit[7].any() and not lit[24].any()
    assert not lit[:, 7].any() and not lit[:, 24].any()
    # Each texel covers a 4x4 block. Sampling is bilinear: the four
    # pixels around a block's centre sit 1/8 texel off it on each axis, so
    # they are at least (7/8)^2 = 49/64 their own texel (within 61 of 255).
    for ty in range(4):
        for tx in range(4):
            for dy in (1, 2):
                for dx in (1, 2):
                    got = pixels[8 + 4 * ty + dy, 8 + 4 * tx + dx].astype(int)
                    assert np.abs(got - CHECKER[ty, tx]).max() <= 61


@pytest.mark.gpu
def test_the_current_transform_applies(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.translate(30, 10)
        kiln.scale(2)
        app.image.draw(0, 0)

    pixels, _ = render(draw, setup)
    assert tuple(pixels[10, 30]) == tuple(CHECKER[0, 0])
    assert tuple(pixels[17, 37]) == tuple(CHECKER[3, 3])
    assert pixels[18, 38, :3].max() == 0


@pytest.mark.gpu
def test_a_quarter_turn_moves_every_texel_where_the_matrix_says(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.translate(20, 4)
        kiln.rotate(math.radians(90))  # local (x, y) -> window (20 - y, 4 + x)
        app.image.draw(0, 0)

    pixels, _ = render(draw, setup)
    for ty in range(4):
        for tx in range(4):
            assert tuple(pixels[4 + tx, 19 - ty]) == tuple(CHECKER[ty, tx])


@pytest.mark.gpu
def test_a_rotated_and_stretched_texture_covers_what_the_same_rectangle_does():
    def setup(app):
        app.white = kiln.Texture()
        app.white.upload(solid((255, 255, 255, 255), (2, 2)))

    def transform():
        kiln.translate(32, 32)
        kiln.rotate(math.radians(30))
        kiln.scale(2, 1)  # anisotropic, so the matrix's off-diagonal order matters

    def textured(app):
        transform()
        app.white.draw(-8, -8, 16, 16)

    def rectangle(app):
        transform()
        kiln.rect(-8, -8, 16, 16)

    a = render(textured, setup)[0][..., 0].astype(int)
    b = render(rectangle, setup)[0][..., 0].astype(int)
    assert ((a > 127) ^ (b > 127)).sum() == 0 and (b > 127).sum() > 300
    # Both edges are anti-aliased the same way, within a few levels.
    assert np.abs(a - b).max() <= 32
    assert ((a > 0) & (a < 255)).sum() > 40


@pytest.mark.gpu
def test_rotated_texture_edges_are_anti_aliased_but_whole_pixel_draws_are_exact():
    def setup(app):
        app.white = kiln.Texture()
        app.white.upload(solid((255, 255, 255, 255), (2, 2)))

    def draw(app):
        app.white.draw(2, 2, 20, 20)  # whole pixels: no partial coverage
        kiln.translate(44, 44)
        kiln.rotate(math.radians(20))
        app.white.draw(-10, -10, 20, 20)

    pixels, _ = render(draw, setup)
    red = pixels[..., 0].astype(int)
    straight, turned = red[:32, :32], red[30:, 30:]
    assert set(np.unique(straight)) == {0, 255}
    assert straight[2:22, 2:22].min() == 255 and straight[22, 2:22].max() == 0
    assert ((turned > 0) & (turned < 255)).sum() > 40


@pytest.mark.gpu
def test_disabled_blending_writes_whole_pixels_on_rotated_edges():
    def setup(app):
        app.white = kiln.Texture()
        app.white.upload(solid((255, 255, 255, 255), (2, 2)))

    def turned(app, draw_shape):
        kiln.blend(kiln.Blend.REPLACE)
        kiln.translate(32, 32)
        kiln.rotate(math.radians(20))
        draw_shape(app)

    texture, _ = render(lambda app: turned(app, lambda a: a.white.draw(-10, -10, 20, 20)), setup)
    shape, _ = render(lambda app: turned(app, lambda a: kiln.rect(-10, -10, 20, 20)))
    assert set(np.unique(texture[..., 0])) == {0, 255}
    # The same coverage >= 0.5 rule as a DISABLED rectangle lights the same
    # area: a looser threshold would fatten the edge by about a pixel all round.
    lit_texture, lit_shape = (texture[..., 0] == 255).sum(), (shape[..., 0] == 255).sum()
    assert lit_shape > 300 and abs(int(lit_texture) - int(lit_shape)) <= 4


@pytest.mark.gpu
def test_at_pixel_ratio_2_a_point_sized_draw_is_magnified_and_a_half_size_draw_is_exact():
    # One texel per point is 2x2 pixels on a 2x display: linear filtering blends
    # neighbouring texels, so it is not a nearest-neighbour 2x upscale.
    def setup(app):
        app.checker = kiln.Texture()
        app.checker.upload(CHECKER)

    def draw(app):
        app.checker.draw(4, 4)  # 4x4 points: pixels 8..16
        app.checker.draw(20, 4, 2, 2)  # 2x2 points: pixels 40..44, one texel each

    pixels, _ = render(draw, setup, size=(32, 16), pixel_ratio=2)
    nearest = np.repeat(np.repeat(CHECKER, 2, 0), 2, 1)
    magnified = pixels[8:16, 8:16].astype(int)
    assert not np.array_equal(magnified, nearest)
    assert np.abs(magnified - nearest).max() >= 64
    # The corner pixel of each texel's 2x2 block that faces outward is exact.
    assert tuple(pixels[8, 8]) == tuple(CHECKER[0, 0])
    assert np.array_equal(pixels[8:12, 40:44], CHECKER)


@pytest.mark.gpu
def test_rect_mode_center_and_the_anchor_move_the_drawn_quad(tmp_path):
    path = save_png(tmp_path, solid((255, 255, 255, 255)))

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.rect_mode(kiln.RectMode.CENTER)
        app.image.draw(16, 16)  # covers 12..20
        kiln.rect_mode(kiln.RectMode.CORNER)
        app.image.anchor = (1.0, 1.0)
        app.image.draw(48, 48)  # covers 40..48
        app.image.anchor_point = (2, 3)
        app.image.draw(10, 50)  # covers x 8..16, y 47..55
        app.image.anchor = None

    pixels, _ = render(draw, setup)
    lit = pixels[..., 0] > 128
    assert lit[12:20, 12:20].all() and not lit[11, 12:20].any() and not lit[12:20, 20].any()
    assert lit[40:48, 40:48].all() and not lit[48, 40:48].any() and not lit[40:48, 39].any()
    assert lit[47:55, 8:16].all() and not lit[46, 8:16].any() and not lit[47:55, 16].any()


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mode", "pixels", "expected"),
    [
        ("L", np.full((4, 4), 200, np.uint8), (200, 200, 200)),
        ("RGB", solid((10, 20, 30), (4, 4)), (10, 20, 30)),
        ("LA", solid((90, 255), (4, 4)), (90, 90, 90)),
    ],
)
def test_gray_rgb_and_gray_alpha_files_load(tmp_path, mode, pixels, expected):
    image = kiln.Image()
    assert image.load(save_png(tmp_path, pixels, mode=mode))
    out, _ = render(lambda app: image.draw(0, 0))
    assert tuple(out[1, 1, :3]) == expected


@pytest.mark.gpu
def test_a_palette_png_with_transparency_loads_as_rgba(tmp_path):
    picture = PILImage.new("P", (4, 4), 0)
    picture.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
    picture.putpixel((3, 3), 1)
    path = tmp_path / "palette.png"
    picture.save(path, transparency=1)
    image = kiln.Image(path)
    out, _ = render(lambda app: image.draw(0, 0))
    assert tuple(out[0, 0, :3]) == (255, 0, 0)
    assert tuple(out[3, 3, :3]) == (0, 0, 0)  # transparent: the background shows


def test_loading_a_missing_file_warns_and_returns_false(tmp_path):
    image = kiln.Image()
    with pytest.warns(RuntimeWarning, match="couldn't read"):
        assert image.load(tmp_path / "nope.png") is False
    assert not image.allocated and image.width == 0


@pytest.mark.gpu
def test_drawing_an_image_that_is_not_loaded_warns_and_draws_nothing():
    image = kiln.Image()
    with pytest.warns(RuntimeWarning, match="not loaded"):
        pixels, _ = render(lambda app: image.draw(0, 0))
    assert pixels[..., :3].max() == 0


@pytest.mark.gpu
def test_binding_an_image_that_is_not_loaded_warns_naming_the_image():
    image = kiln.Image()

    def draw(app):
        with pytest.warns(RuntimeWarning, match=r"^with image: the image is not loaded"), image:
            assert _state.renderer.bound_texture is None

    render(draw)


@pytest.mark.gpu
def test_release_empties_an_image_keeps_earlier_draws_and_it_loads_again():
    def setup(app):
        app.image = kiln.Image.from_pixels(solid((255, 0, 0, 255), (8, 8)))

    def draw(app):
        app.image.draw(0, 0)
        app.image.release()  # right after drawing: the draw is kept
        app.after = (app.image.width, app.image.height, app.image.allocated)
        app.empty = app.image.pixels.shape
        app.texture = app.image.texture.allocated
        with pytest.warns(RuntimeWarning, match="not loaded"):
            app.image.draw(8, 0)
        app.image.release()  # twice is fine
        app.image.pixels = solid((0, 255, 0, 255), (8, 8))
        app.image.draw(16, 0)

    pixels, app = render(draw, setup, size=(24, 8))
    assert app.after == (0, 0, False) and app.empty == (0, 0, 4) and not app.texture
    assert tuple(pixels[4, 4, :3]) == (255, 0, 0)
    assert pixels[4, 12, :3].max() == 0
    assert tuple(pixels[4, 20, :3]) == (0, 255, 0)


@pytest.mark.gpu
def test_drawing_an_unallocated_texture_warns_and_draws_nothing():
    texture = kiln.Texture()
    with pytest.warns(RuntimeWarning, match="not allocated"):
        pixels, _ = render(lambda app: texture.draw(0, 0, 10, 10))
    assert pixels[..., :3].max() == 0


@pytest.mark.gpu
def test_a_texture_from_a_closed_window_raises_when_drawn():
    def setup(app):
        app.texture = kiln.Texture(4, 4)

    _, app = render(lambda app: None, setup)
    with pytest.raises(RuntimeError, match="window that has closed"):
        render(lambda _: app.texture.draw(0, 0))


def test_texture_needs_a_running_app():
    with pytest.raises(RuntimeError, match="need a running App"):
        kiln.Texture(4, 4)


# --- Tint, alpha and blending --------------------------------------------------


@pytest.mark.gpu
def test_the_current_colour_tints_the_image(tmp_path):
    path = save_png(tmp_path, solid((255, 255, 255, 255)))

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.tint(128)
        app.image.draw(0, 0)
        kiln.tint(255, 0, 0)
        app.image.draw(10, 0)
        kiln.tint(255)
        app.image.draw(20, 0)

    pixels, _ = render(draw, setup)
    assert all(abs(int(c) - 128) <= 1 for c in pixels[4, 4, :3])
    assert tuple(pixels[4, 14, :3]) == (255, 0, 0)
    assert tuple(pixels[4, 24, :3]) == (255, 255, 255)


@pytest.mark.gpu
def test_alpha_pngs_blend_over_what_is_drawn(tmp_path):
    rgba = solid((255, 0, 0, 128))
    rgba[:, 4:, 3] = 0  # the right half is fully transparent
    path = save_png(tmp_path, rgba)

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.background(0, 0, 255)
        app.image.draw(0, 0)
        kiln.tint(255, 128)  # the tint's alpha multiplies the image's
        app.image.draw(10, 0)

    pixels, _ = render(draw, setup)
    r, g, b, a = (int(c) for c in pixels[2, 2])
    assert abs(r - 128) <= 1 and g == 0 and abs(b - 127) <= 1 and a == 255
    assert tuple(pixels[2, 6, :3]) == (0, 0, 255)
    r, g, b, _ = (int(c) for c in pixels[2, 12])
    assert abs(r - 64) <= 1 and abs(b - 191) <= 1


@pytest.mark.gpu
def test_blend_mode_disabled_writes_the_tinted_texel_as_is(tmp_path):
    path = save_png(tmp_path, solid((200, 100, 50, 100)))

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.background(0, 0, 255)
        kiln.blend(kiln.Blend.REPLACE)
        app.image.draw(0, 0)

    pixels, _ = render(draw, setup)
    assert tuple(pixels[2, 2]) == (200, 100, 50, 100)


@pytest.mark.gpu
def test_add_blending_adds_the_image(tmp_path):
    path = save_png(tmp_path, solid((100, 0, 0, 255)))

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.background(50, 0, 0)
        kiln.blend(kiln.Blend.ADD)
        app.image.draw(0, 0)

    pixels, _ = render(draw, setup)
    assert abs(int(pixels[2, 2, 0]) - 150) <= 1


# --- Texture -------------------------------------------------------------------


@pytest.mark.gpu
def test_texture_load_data_takes_gray_rgb_rgba_and_float_pixels():
    out = {}

    def draw(app):
        for i, data in enumerate(
            [
                np.full((4, 4), 77, np.uint8),
                solid((1, 2, 3), (4, 4)),
                solid((4, 5, 6, 255), (4, 4)),
                np.full((4, 4, 3), 0.5, np.float32),
            ]
        ):
            texture = kiln.Texture()
            texture.upload(data)
            texture.draw(8 * i, 0)
            out[i] = (texture.width, texture.height, texture.format)

    pixels, _ = render(draw)
    assert tuple(pixels[1, 1, :3]) == (77, 77, 77)
    assert tuple(pixels[1, 9, :3]) == (1, 2, 3)
    assert tuple(pixels[1, 17, :3]) == (4, 5, 6)
    assert tuple(pixels[1, 25, :3]) == (128, 128, 128)
    assert out[0] == (4, 4, kiln.TextureFormat.RGBA8)


@pytest.mark.gpu
def test_texture_load_data_rejects_bad_shapes_and_dtypes():
    errors = []

    def draw(app):
        texture = kiln.Texture()
        for bad, kind, match in [
            (np.zeros((4, 4, 5), np.uint8), ValueError, "needs"),
            (np.zeros(4, np.uint8), ValueError, r"needs \(h, w\)"),  # 1-D: a clear message
            (np.zeros((0, 4, 3), np.uint8), ValueError, "needs"),
            (np.zeros((4, 4, 4), np.int32), TypeError, "uint8 or float"),
        ]:
            with pytest.raises(kind, match=match):
                texture.upload(bad)
            errors.append(kind)
        with pytest.raises(ValueError):
            texture.allocate(0, 4)

    render(draw)
    assert len(errors) == 4


@pytest.mark.gpu
def test_rejected_pixels_leave_the_texture_as_it_was():
    def draw(app):
        with pytest.raises(ValueError):
            app.red.upload(np.zeros((3, 3, 5), np.uint8))
        app.size = (app.red.width, app.red.height)
        app.red.draw(0, 0, 4, 4)

    pixels, app = render(draw, two_textures)
    assert app.size == (2, 2)
    assert tuple(pixels[1, 1, :3]) == (255, 0, 0)


def test_drawing_an_unallocated_texture_outside_an_app_raises():
    texture = kiln.Texture()
    with pytest.raises(RuntimeError, match="need a running App"):
        texture.draw(0, 0)


@pytest.mark.gpu
def test_loading_new_pixels_mid_frame_keeps_the_earlier_draws():
    def draw(app):
        app.red.draw(0, 0, 4, 4)
        app.red.upload(solid((0, 255, 0, 255), (2, 2)))  # same size: rewritten in place
        app.red.draw(8, 0, 4, 4)

    pixels, _ = render(draw, two_textures)
    assert tuple(pixels[1, 1, :3]) == (255, 0, 0)
    assert tuple(pixels[1, 9, :3]) == (0, 255, 0)


def test_texture_format_values_are_their_lower_case_names():
    assert kiln.TextureFormat.RGBA8 == "rgba8"
    assert kiln.TextureFormat.RGBA16F == "rgba16f"
    assert kiln.TextureFormat.RGBA32F == "rgba32f"


@pytest.mark.gpu
@pytest.mark.parametrize("fmt", [kiln.TextureFormat.RGBA16F, kiln.TextureFormat.RGBA32F])
def test_float_textures_draw_uniformly_and_read_back_their_values(fmt):
    # zengl 2.7.3's rgba16float moves 16 bytes per pixel for 8 declared, so its
    # uploads were garbage and reads overflowed; RGBA16F is stored as 32-bit floats.
    data = np.zeros((64, 64, 4), np.float32)
    data[..., 0] = 0.5
    data[..., 3] = 1.0

    def setup(app):
        app.texture = kiln.Texture(format=fmt)
        app.texture.upload(data)
        slot = app.texture._slot
        raw = slot.image.read(size=(64, 64), offset=(0, 0))
        app.read = np.frombuffer(raw, np.float32).reshape(64, 64, 4).copy()

    pixels, app = render(lambda app: app.texture.draw(0, 0), setup)
    assert app.texture.format == fmt
    assert np.array_equal(app.read, data)
    values = np.unique(pixels.reshape(-1, 4), axis=0)
    assert values.tolist() == [[128, 0, 0, 255]]


@pytest.mark.gpu
def test_16_bit_and_float_gray_files_are_scaled_not_clipped(tmp_path):
    ramp16 = np.array([[0, 20000], [40000, 60000]], np.uint16)
    path16 = tmp_path / "depth.png"
    PILImage.fromarray(ramp16).save(path16)
    with PILImage.open(path16) as picture:
        assert picture.mode == "I;16"
        assert _pixels_from_pil(picture)[..., 0].tolist() == [[0, 78], [156, 234]]  # >> 8
    path_i = tmp_path / "int.tif"
    PILImage.fromarray(ramp16.astype(np.int32)).save(path_i)
    with PILImage.open(path_i) as picture:
        assert picture.mode == "I"
        assert _pixels_from_pil(picture)[..., 0].tolist() == [[0, 78], [156, 234]]
    path_f = tmp_path / "unit.tif"
    PILImage.fromarray(np.array([[0, 0.25], [0.5, 1]], np.float32)).save(path_f)
    with PILImage.open(path_f) as picture:
        assert picture.mode == "F"
        assert _pixels_from_pil(picture)[..., 0].tolist() == [[0, 64], [128, 255]]
    path_hdr = tmp_path / "hdr.tif"
    PILImage.fromarray(np.array([[-2, 0], [2, 6]], np.float32)).save(path_hdr)
    with PILImage.open(path_hdr) as picture:
        assert _pixels_from_pil(picture)[..., 0].tolist() == [[0, 64], [128, 255]]  # min-max
    image = kiln.Image(path16)
    pixels, _ = render(lambda app: image.draw(0, 0))
    assert pixels[1, 1, 0] == 234 and pixels[0, 1, 0] == 78


# --- Segments and draw calls ---------------------------------------------------


def two_textures(app):
    app.red = kiln.Texture()
    app.red.upload(solid((255, 0, 0, 255), (2, 2)))
    app.blue = kiln.Texture()
    app.blue.upload(solid((0, 0, 255, 255), (2, 2)))


@pytest.mark.gpu
def test_a_thousand_draws_of_one_texture_make_one_draw_call(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        for i in range(1000):
            app.image.draw(i % 60, (i // 60) * 3)
        app.segments = [tuple(s[:3]) for s in _state.renderer.segments]

    pixels, app = render(draw, setup, frames=2)
    assert app.renderer.draw_calls == 1
    assert app.segments == [(TEX, kiln.Blend.ALPHA, 0)]
    assert np.array_equal(pixels[48:52, 39:43], CHECKER)  # the last draw, i = 999


@pytest.mark.gpu
def test_alternating_two_textures_takes_one_draw_call_per_switch():
    def draw(app):
        for i in range(20):
            (app.red if i % 2 else app.blue).draw(2 * i, 0)
        app.segments = len(_state.renderer.segments)

    pixels, app = render(draw, two_textures)
    assert app.segments == 20 and app.renderer.draw_calls == 20
    assert tuple(pixels[0, 0, :3]) == (0, 0, 255) and tuple(pixels[0, 2, :3]) == (255, 0, 0)
    # The pipelines are cached per (texture, blend), not per draw.
    assert len([k for k in app.renderer.pipelines.keys() if k[0] == TEX]) == 2


@pytest.mark.gpu
def test_many_sprites_beyond_one_records_row_still_draw_in_one_call(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.circle(5, 5, 3)
        for i in range(5000):  # 2.4 rows of records: the records image grows
            app.image.draw(i % 60, 20)
        kiln.circle(60, 60, 3)

    pixels, app = render(draw, setup)
    assert app.renderer.draw_calls == 3
    assert np.array_equal(pixels[20:24, 19:23], CHECKER)  # the last draw, i = 4999
    assert pixels[60, 60, 0] > 250 and pixels[5, 5, 0] > 250


@pytest.mark.gpu
def test_images_circles_and_meshes_keep_their_draw_order():
    def draw(app):
        kiln.tint(255)
        app.red.draw(10, 10, 20, 20)  # 10..30
        kiln.fill(0, 255, 0)
        kiln.circle(20, 20, 4)  # over the image
        kiln.tint(255)
        app.blue.draw(18, 18, 4, 4)  # over the circle
        kiln.fill(255, 255, 0)
        with kiln.shape(close=True):  # a mesh over all of them
            kiln.vertex(24, 10)
            kiln.vertex(30, 10)
            kiln.vertex(30, 16)
        kiln.tint(255)
        app.red.draw(27, 11, 2, 2)  # over the mesh
        app.batches = [s[0] for s in _state.renderer.segments]

    pixels, app = render(draw, two_textures)
    assert app.batches == [TEX, SDF, TEX, MESH, TEX]
    assert tuple(pixels[12, 12, :3]) == (255, 0, 0)  # the image
    assert tuple(pixels[17, 20, :3]) == (0, 255, 0)  # the circle
    assert tuple(pixels[19, 19, :3]) == (0, 0, 255)  # the blue image
    assert tuple(pixels[11, 29, :3]) == (255, 255, 0)  # the mesh
    assert tuple(pixels[12, 28, :3]) == (255, 0, 0)  # the last image


@pytest.mark.gpu
def test_blend_changes_split_texture_segments_and_toggling_back_merges():
    def draw(app):
        app.red.draw(0, 0)
        kiln.blend(kiln.Blend.REPLACE)
        kiln.blend(kiln.Blend.ALPHA)
        app.red.draw(4, 0)  # same key as before: same segment
        kiln.blend(kiln.Blend.ADD)
        app.red.draw(8, 0)
        app.keys = [(s[0], s[1], s[2]) for s in _state.renderer.segments]

    _, app = render(draw, two_textures)
    assert app.keys == [(TEX, kiln.Blend.ALPHA, 0), (TEX, kiln.Blend.ADD, 2)]
    assert app.renderer.draw_calls == 2


@pytest.mark.gpu
def test_clear_alpha_flushes_texture_draws_and_counts_its_draw():
    def draw(app):
        app.red.draw(0, 0, 8, 8)
        kiln.clear_alpha()
        app.blue.draw(4, 4, 8, 8)

    pixels, app = render(draw, two_textures)
    assert app.renderer.draw_calls == 3
    assert tuple(pixels[1, 1, :3]) == (255, 0, 0) and tuple(pixels[6, 6, :3]) == (0, 0, 255)


@pytest.mark.gpu
def test_flush_if_used_only_flushes_for_textures_drawn_this_frame():
    def draw(app):
        r = _state.renderer
        app.red.draw(0, 0)
        r.flush_if_used(app.blue)  # not drawn: nothing to flush
        app.before = r.draw_calls
        r.flush_if_used(app.red)
        app.after = r.draw_calls

    _, app = render(draw, two_textures)
    assert (app.before, app.after) == (0, 1)


@pytest.mark.gpu
def test_mid_frame_flushes_append_records_and_vertices_at_the_watermark():
    def triangle(x):
        with kiln.shape(close=True):
            for p in [(x, 40), (x + 6, 40), (x + 3, 46)]:
                kiln.vertex(*p)

    class WriteSpy:
        """Records the offsets of the writes to the records image."""

        def __init__(self, image):
            self.image, self.offsets = image, []

        def write(self, data, size=None, offset=None, **kwargs):
            self.offsets.append((offset, size))
            return self.image.write(data, size=size, offset=offset, **kwargs)

        def __getattr__(self, name):
            return getattr(self.image, name)

    def draw(app):
        r = _state.renderer
        if kiln.clock.frame == 1:  # frame 0 built the pipelines, which hold the real image
            app.spy = r._records = WriteSpy(r._records)
        app.firsts = []
        for i in range(20):  # 20 edit-then-draw rounds in one frame
            app.red.draw(2 * i, 0)
            kiln.circle(2 * i + 1, 20, 1)
            triangle(3 * i)
            app.firsts.append([(s[0], s[2]) for s in r.segments])
            app.red.upload(solid((255, 0, 0, 255), (2, 2)))  # flushes the draws so far
        app.uploaded = (r._records_uploaded, r._mesh_uploaded, len(r.instances) // 20)

    pixels, app = render(draw, two_textures, frames=2)
    # Each flush's segments start where the previous upload ended: records and
    # vertices already drawn this frame are never rewritten.
    per_shape = app.firsts[1][2][1]  # vertices per triangle (fill and outline)
    assert per_shape > 0
    for i, segments in enumerate(app.firsts):
        assert segments == [(TEX, 2 * i), (SDF, 2 * i + 1), (MESH, per_shape * i)]
    assert app.uploaded == (40, 20 * per_shape, 40)
    # Each flush writes its new records right after the previous ones (5 texels
    # per record, all in row 0): an upload from offset 0 would rewrite rows
    # that earlier draws already read.
    assert app.spy.offsets == [((10 * i, 0), (10, 1)) for i in range(20)]
    assert all(tuple(pixels[0, 2 * i, :3]) == (255, 0, 0) for i in range(20))
    assert all(pixels[20, 2 * i + 1, 0] > 200 for i in range(20))
    assert all(pixels[42, 3 * i + 3, 0] > 200 for i in range(20))


@pytest.mark.gpu
def test_records_that_outgrow_the_records_image_mid_frame_still_draw():
    def draw(app):
        for k in range(3):
            for i in range(1500):  # 4,500 records: past two rows of 2,048
                kiln.circle(i % 60 + 2, 10 + 20 * k, 1)
            app.red.draw(0, 20 * k + 2, 2, 2)
            app.red.upload(solid((255, 0, 0, 255), (2, 2)))  # a mid-frame flush

    pixels, app = render(draw, two_textures)
    for k in range(3):
        assert pixels[10 + 20 * k, 30, 0] > 200
        assert tuple(pixels[20 * k + 2, 0, :3]) == (255, 0, 0)


# --- GPU resource lifetime -----------------------------------------------------


@pytest.mark.gpu
def test_pipelines_and_zengl_objects_stay_flat_over_300_frames(tmp_path):
    path = save_png(tmp_path, CHECKER)
    counts = []

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        app.image.draw(0, 0)
        kiln.circle(20, 20, 5)
        with kiln.shape(close=True):
            for p in [(30, 30), (40, 30), (35, 40)]:
                kiln.vertex(*p)
        app.image.draw(40, 40)
        r = _state.renderer
        if kiln.clock.frame in (2, 299):
            counts.append((len(r.pipelines), r.pipelines.builds, len(r.ctx.gc())))

    render(draw, setup, frames=300)
    assert counts[0] == counts[1]
    assert counts[0][0] == 3  # SDF, MESH and TEX, alpha blending


def _gpu_counts():
    r = _state.renderer
    return (
        len(r.pipelines),
        r.pipelines.builds,
        r.pipelines.source_builds,
        r.textures.created,
        len(r.ctx.gc()),
    )


@pytest.mark.gpu
def test_textures_created_and_released_every_frame_reuse_one_image_and_pipeline():
    counts = []

    def draw(app):
        texture = kiln.Texture()
        texture.upload(solid((255, 0, 0, 255), (4, 4)))
        texture.draw(0, 0)
        texture.release()  # right after drawing: the draw is kept
        if kiln.clock.frame in (5, 199):
            counts.append(_gpu_counts())
        app.released = not texture.allocated and texture.width == 0

    pixels, app = render(draw, frames=200)
    # No pipeline built, program compiled, image created or zengl object
    # leaked after the first frame: the pooled image and its pipeline are reused.
    assert counts[0] == counts[1]
    assert counts[0][1:4] == (1, 1, 1)  # one TEX pipeline, one TEX program, one image
    assert app.released
    assert tuple(pixels[1, 1, :3]) == (255, 0, 0)


# Each frame collects the garbage (a full collection, 0.6 s in a long session's heap): 12 frames
# show a leak, one more image a frame, and the long form's 200 are for --all.
@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.gpu_heavy
@pytest.mark.parametrize(
    "frames", [12, pytest.param(200, marks=pytest.mark.long)], ids=["short", "long"]
)
def test_textures_dropped_without_release_are_reused_once_collected(frames):
    counts = []

    def draw(app):
        texture = kiln.Texture()
        texture.upload(solid((0, 255, 0, 255), (4, 4)))
        texture.draw(0, 0)
        del texture  # the frame keeps it until its draws are rendered
        gc.collect()
        if kiln.clock.frame in (5, frames - 1):
            counts.append(_gpu_counts())

    pixels, _ = render(draw, frames=frames)
    assert counts[0] == counts[1]
    assert counts[0][3] <= 2  # the image collected last frame comes back next frame
    assert tuple(pixels[1, 1, :3]) == (0, 255, 0)


@pytest.mark.gpu
def test_a_persistent_texture_updated_every_frame_settles_on_its_rotation():
    # Uploaded every frame, it rotates through 1 + _SPARES images, each with its own
    # pipeline from one shader source; once they exist, nothing more is built.
    from kiln.graphics.texture import _SPARES

    counts = []

    def setup(app):
        app.texture = kiln.Texture()

    def draw(app):
        value = kiln.clock.frame % 256
        app.texture.upload(solid((value, 0, 0, 255), (16, 16)))
        app.texture.draw(0, 0)
        if kiln.clock.frame in (5, 199):
            counts.append(_gpu_counts())

    pixels, _ = render(draw, setup, frames=200)
    assert counts[0] == counts[1] and counts[0][1:4] == (1 + _SPARES, 1, 1 + _SPARES)
    assert pixels[1, 1, 0] == 199


@pytest.mark.gpu
def test_texture_sizes_within_a_size_class_share_one_image():
    sizes = [(10, 10), (12, 9), (16, 16), (11, 14)]
    counts = []

    def draw(app):
        w, h = sizes[kiln.clock.frame % len(sizes)]
        texture = kiln.Texture()
        texture.upload(solid((0, 0, 255, 255), (h, w)))
        texture.draw(0, 0)
        app.drawn = (w, h)
        texture.release()
        if kiln.clock.frame in (4, 99):
            counts.append(_gpu_counts())

    pixels, app = render(draw, frames=100)
    assert counts[0] == counts[1] and counts[0][3] == 1
    w, h = app.drawn
    lit = pixels[..., 2] > 128
    assert lit[:h, :w].all() and not lit[h, :w].any() and not lit[:h, w].any()


@pytest.mark.gpu
def test_a_reused_image_clamps_sampling_to_the_textures_own_pixels():
    # A white 16x16 texture is released, so its pooled image still holds white
    # outside the 5x3 red texture that reuses it. Magnified 8x, the red
    # texture's edges must clamp to its own edge texels, never blend in white.
    def setup(app):
        white = kiln.Texture()
        white.upload(solid((255, 255, 255, 255), (16, 16)))
        white.release()
        app.red = kiln.Texture()
        app.red.upload(solid((255, 0, 0, 255), (3, 5)))
        app.reused = app.red._slot.size

    pixels, app = render(lambda app: app.red.draw(0, 0, 40, 24), setup)
    assert app.reused == (16, 16)
    block = pixels[:24, :40].astype(int)
    assert block[..., 0].min() == 255 and block[..., 1:3].max() == 0


@pytest.mark.gpu
def test_allocate_on_a_reused_image_starts_transparent():
    def setup(app):
        white = kiln.Texture()
        white.upload(solid((255, 255, 255, 255), (8, 8)))
        white.release()
        app.blank = kiln.Texture(8, 8)

    pixels, _ = render(lambda app: app.blank.draw(0, 0), setup)
    assert pixels[:8, :8, :3].max() == 0


@pytest.mark.gpu
def test_the_pool_drops_its_oldest_images_beyond_its_budget_and_warns_once(monkeypatch):
    # 16x16 RGBA8 images are 1 KB; a 2.5 KB budget keeps two free ones.
    monkeypatch.setattr(renderer_module, "_POOL_BYTES", 2560)
    monkeypatch.setattr(renderer_module, "_POOL_CHURN_WARNING", 2)

    def draw(app):
        r = _state.renderer
        textures = [kiln.Texture(8, 8) for _ in range(6)]
        for t in textures:
            t.draw(0, 0)
        slots = [t._slot for t in textures]
        with pytest.warns(RuntimeWarning, match="faster than they can be reused"):
            for t in textures:
                t.release()
        app.result = (r.textures.dropped, len(r.textures._lru))
        app.kept = [s in r.textures._lru for s in slots]
        # Dropped slots took their pipelines with them.
        app.tex_pipelines = len([k for k in r.pipelines.keys() if k[0] == TEX])

    _, app = render(draw)
    assert app.result == (4, 2)
    assert app.kept == [False] * 4 + [True] * 2
    assert app.tex_pipelines == 2


def _images(r):
    return sum(type(o).__name__ == "Image" for o in r.ctx.gc())


@pytest.mark.gpu
def test_the_pool_keeps_a_few_free_exact_size_images_oldest_dropped_first(monkeypatch):
    monkeypatch.setattr(renderer_module, "_POOL_EXACT_FREE", 4)

    def draw(app):
        r = _state.renderer
        if kiln.clock.frame == 0:
            # Repeating textures (and Fbos) get images of exactly their size: 10 distinct ones.
            textures = []
            for i in range(10):
                t = kiln.Texture()
                t.wrap = kiln.TextureWrap.REPEAT
                t.upload(solid((255, 0, 0, 255), (17 + i, 17)))
                t.draw(0, 0)
                textures.append(t)
            app.slots = [t._slot for t in textures]
            app.images = _images(r)
            for t in textures:
                t.release()  # flushes its draws, then goes back to the pool
            return
        app.kept = [s in r.textures._lru for s in app.slots]
        app.free = len(r.textures._exact)
        app.freed = app.images - _images(r)
        app.tex_pipelines = len([k for k in r.pipelines.keys() if k[0] == TEX])

    _, app = render(draw, frames=2)
    assert app.kept == [False] * 6 + [True] * 4  # the newest four
    assert app.free == 4
    assert app.tex_pipelines == 4  # the dropped images took their pipelines with them
    assert app.freed == 6


@pytest.mark.gpu
def test_fbos_of_a_new_size_every_frame_warn_once_early_and_fixed_sizes_dont():
    def churn(app):
        rng = app.rng
        fbo = kiln.Fbo(rng.randrange(20, 120), rng.randrange(20, 120))
        with fbo:
            kiln.clear(255, 0, 0, 255)
        fbo.draw(0, 0)

    def setup(app):
        app.rng = random.Random(1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render(churn, setup, frames=120)
    churned = [str(w.message) for w in caught if "a fixed size" in str(w.message)]
    assert len(churned) == 1, churned
    assert "Fbo" in churned[0] and "exact size" in churned[0]

    sizes = [(20 + 3 * i, 30) for i in range(renderer_module._POOL_EXACT_FREE)]

    def cycle(app):
        fbo = kiln.Fbo(*sizes[kiln.clock.frame % len(sizes)])
        with fbo:
            kiln.clear(255, 0, 0, 255)
        fbo.draw(0, 0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render(cycle, frames=120)
    assert not [w for w in caught if "a fixed size" in str(w.message)]


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.gpu_heavy
def test_3000_frames_of_random_size_fbos_and_repeating_textures_stay_bounded():
    # No gc.collect(): each frame's Fbo and Texture go back to the pool by refcount.
    samples = {}

    def setup(app):
        app.rng = random.Random(1)
        app.data = solid((200, 200, 200, 255), (128, 128))

    def draw(app):
        rng = app.rng
        w, h = rng.randrange(20, 120), rng.randrange(20, 120)
        fbo = kiln.Fbo(w, h)
        with fbo:
            kiln.clear(0, 0, 0, 0)
            kiln.circle(w / 2, h / 2, min(w, h) / 3)
        fbo.draw(10, 10)
        texture = kiln.Texture()
        texture.wrap = kiln.TextureWrap.REPEAT
        texture.upload(app.data[: rng.randrange(8, 128), : rng.randrange(8, 128)])
        texture.draw(0, 0, 40, 40)
        n = kiln.clock.frame
        if n in (1000, 2999):
            r = _state.renderer
            samples[n] = (
                r.pipelines.builds,
                len(r.pipelines),
                len(r.textures._exact),
                len(r.ctx.gc()),
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the churn warning, tested above
        render(draw, setup, size=(160, 120), frames=3000)
    cap = renderer_module._POOL_EXACT_FREE
    (b0, p0, f0, o0), (b1, p1, f1, o1) = samples[1000], samples[2999]
    # A new size builds the Fbo's circle pipeline, its TEX pipeline and the texture's
    # TEX pipeline: at most three a frame, fewer when a free image of the size is reused.
    assert (b1 - b0) / 1999 <= 3.0
    # The pool, the pipeline cache and zengl's objects stay bounded by the cap.
    assert f0 == f1 == cap
    assert abs(p1 - p0) <= 8 and p1 <= 3 * cap + 16
    assert abs(o1 - o0) <= 16 and o1 <= 4 * cap + 48


def test_size_classes_round_up_by_at_most_a_quarter():
    assert [_size_class(n) for n in (1, 16, 17, 20, 21, 390, 560, 1920, 4000)] == [
        16,
        16,
        20,
        20,
        24,
        448,
        640,
        2048,
        4096,
    ]
    for n in range(17, 5000):
        assert n <= _size_class(n) < 1.25 * n + 4


def test_size_classes_stop_at_the_largest_texture_side():
    # A class above 16384 texels (the GL 4.1 minimum) would not fit: the side stays as given.
    assert [_size_class(n) for n in (15000, 16384, 16385, 20000)] == [16384, 16384, 16385, 20000]


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["release", "drop"])
@pytest.mark.slow
@pytest.mark.gpu_heavy
def test_texture_churn_memory_stays_bounded_over_1000_frames(mode):
    # Before pooling, each frame built a pipeline (and with no other textured
    # draw alive, compiled the program), which kept ~2-50 KB per frame.
    marks = {}

    def draw(app):
        texture = kiln.Texture()
        texture.upload(solid((kiln.clock.frame % 256, 0, 0, 255), (16, 16)))
        texture.draw(0, 0)
        if mode == "release":
            texture.release()
        else:
            del texture
        frame = kiln.clock.frame
        if frame in (100, 1099):
            gc.collect()
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            marks[frame] = (tracemalloc.get_traced_memory()[0], peak, _gpu_counts())

    tracemalloc.start()
    try:
        render(draw, frames=1100)
    finally:
        tracemalloc.stop()
    (py0, rss0, gpu0), (py1, rss1, gpu1) = marks[100], marks[1099]
    assert gpu0 == gpu1
    assert py1 - py0 < 256 * 1024  # Python-side allocations (zengl objects included)
    rss_unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS
    assert (rss1 - rss0) * rss_unit < 16 * 1024 * 1024


@pytest.mark.gpu
def test_window_growth_rebuilds_texture_pipelines_lazily(tmp_path):
    path = save_png(tmp_path, CHECKER)
    sizes = []

    class Grow(kiln.App):
        def setup(self):
            self.image = kiln.Image(path)

        def update(self):
            if kiln.clock.frame == 1:
                _state.renderer.resize((300, 300), (300, 300))  # outgrows the target

        def draw(self):
            kiln.background(0)
            self.image.draw(0, 0)
            sizes.append(_state.renderer.target.size)

    pixels = render_frames(Grow(), frames=3, size=(64, 64))
    assert sizes[0] != sizes[2]
    assert np.array_equal(pixels[:4, :4], CHECKER)


@pytest.mark.gpu
def test_no_warning_when_drawing_a_loaded_image(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render(lambda app: app.image.draw(0, 0), setup)
