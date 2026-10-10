"""Pixels and screen: numpy round trips, filters, wrap, mipmaps, grab_screen and save_screen."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

PLATE = Path(__file__).parent.parent / "docs" / "assets" / "images" / "haeckel-discomedusae.jpg"


class Sketch(kiln.App):
    """Runs ``fn`` inside draw on a black background; ``setup_fn`` runs in setup."""

    def __init__(self, fn, setup_fn=None):
        self.fn, self.setup_fn = fn, setup_fn

    def setup(self):
        if self.setup_fn:
            self.setup_fn(self)

    def draw(self):
        kiln.background(0)
        self.fn(self)


def render(fn, setup=None, size=(64, 64), **kwargs):
    app = Sketch(fn, setup)
    return render_frames(app, size=size, **kwargs), app


def checker(n=4, cell=1):
    """A black and white checker of n x n cells, opaque RGBA."""
    y, x = np.mgrid[0 : n * cell, 0 : n * cell]
    v = (((x // cell) + (y // cell)) % 2 * 255).astype(np.uint8)
    return np.stack([v, v, v, np.full_like(v, 255)], axis=-1)


def rgba_pixels(rng, h=5, w=7):
    return rng.integers(0, 256, (h, w, 4), dtype=np.uint8)


# --- numpy -> texture -> readback --------------------------------------------


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_uint8_pixels_read_back_as_rgba(channels):
    rng = np.random.default_rng(channels)
    data = rng.integers(0, 256, (5, 7, channels), dtype=np.uint8)

    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(data)
        app.read = app.texture.read_to_pixels()

    _, app = render(lambda app: None, setup)
    expected = np.empty((5, 7, 4), np.uint8)
    expected[..., :3] = data[..., :1] if channels <= 2 else data[..., :3]
    expected[..., 3] = data[..., 1] if channels == 2 else (data[..., 3] if channels == 4 else 255)
    assert app.read.dtype == np.uint8 and app.read.shape == (5, 7, 4)
    assert np.array_equal(app.read, expected)


@pytest.mark.parametrize("fmt", [kiln.TextureFormat.RGBA16F, kiln.TextureFormat.RGBA32F])
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_float_pixels_read_back_exactly_even_beyond_one(fmt, channels):
    data = np.random.default_rng(1).uniform(-2.0, 3.0, (6, 5, channels)).astype(np.float32)

    def setup(app):
        app.texture = kiln.Texture(format=fmt)
        app.texture.load_data(data)
        app.read = app.texture.read_to_pixels()

    _, app = render(lambda app: None, setup)
    assert app.read.dtype == np.float32
    rgb = np.broadcast_to(data[..., :1], (6, 5, 3)) if channels == 1 else data[..., :3]
    assert np.array_equal(app.read[..., :3], rgb)
    if channels == 4:
        assert np.array_equal(app.read[..., 3], data[..., 3])
    if channels < 4:
        assert np.all(app.read[..., 3] == 1.0)


def test_float_pixels_in_a_uint8_texture_are_scaled_and_clipped():
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(np.array([[[0.0, 0.5, 2.0]]], np.float32))
        app.read = app.texture.read_to_pixels()

    _, app = render(lambda app: None, setup)
    assert app.read[0, 0].tolist() == [0, 128, 255, 255]


def test_read_to_pixels_returns_only_the_textures_corner_of_a_pooled_image():
    data = rgba_pixels(np.random.default_rng(3), 5, 7)

    def setup(app):
        junk = kiln.Texture()
        junk.load_data(np.full((16, 16, 4), 99, np.uint8))
        junk.release()  # the next texture reuses its larger image
        app.texture = kiln.Texture()
        app.texture.load_data(data)
        app.size = app.texture._slot.size
        app.read = app.texture.read_to_pixels()

    _, app = render(lambda app: None, setup)
    assert app.size != (7, 5)
    assert app.read.shape == (5, 7, 4) and np.array_equal(app.read, data)


def test_read_to_pixels_of_an_unallocated_texture_warns_and_is_empty():
    def setup(app):
        with pytest.warns(RuntimeWarning, match="not allocated"):
            app.read = kiln.Texture().read_to_pixels()

    render(lambda app: None, setup)
    # (the assertion above ran inside setup)


# --- Image pixels --------------------------------------------------------------


def test_image_pixels_round_trip_and_edit_in_place():
    data = rgba_pixels(np.random.default_rng(4), 6, 6)

    def draw(app):
        image = kiln.Image.from_pixels(data)
        assert np.array_equal(image.get_pixels(), data)
        assert image.get_pixels() is not data  # a copy
        image.get_pixels()[:] = 255  # edit in place...
        image.update()  # ...and show it
        image.draw(0, 0)

    pixels, _ = render(draw)
    assert np.all(pixels[:6, :6] == 255)


def test_set_from_pixels_then_update_then_draw_shows_the_new_pixels_in_the_same_frame():
    def setup(app):
        app.image = kiln.Image.from_pixels(np.full((8, 8, 4), (255, 0, 0, 255), np.uint8))

    def draw(app):
        app.image.draw(0, 0)  # red, drawn first
        app.image.set_from_pixels(np.full((8, 8, 4), (0, 255, 0, 255), np.uint8))
        app.image.draw(16, 0)
        app.image.get_pixels()[:] = (0, 0, 255, 255)
        app.image.update()
        app.image.draw(32, 0)

    pixels, _ = render(draw, setup)
    assert pixels[4, 4, :3].tolist() == [255, 0, 0]  # the earlier draw kept its pixels
    assert pixels[4, 20, :3].tolist() == [0, 255, 0]
    assert pixels[4, 36, :3].tolist() == [0, 0, 255]


def test_float_images_draw_and_can_exceed_one_in_the_texture():
    def draw(app):
        image = kiln.Image.from_pixels(np.full((4, 4, 3), 0.5, np.float32))
        assert image.get_pixels().dtype == np.float32
        image.draw(0, 0)
        assert image.get_texture().format == kiln.TextureFormat.RGBA32F
        assert image.get_texture().read_to_pixels()[0, 0].tolist() == [0.5, 0.5, 0.5, 1.0]

    pixels, _ = render(draw)
    assert pixels[1, 1, :3].tolist() == [128, 128, 128]


def test_set_from_pixels_rejects_bad_input_and_keeps_the_image():
    image = kiln.Image.from_pixels(np.zeros((2, 2, 4), np.uint8))
    with pytest.raises(ValueError):
        image.set_from_pixels(np.zeros((2, 2, 5), np.uint8))
    with pytest.raises(TypeError):
        image.set_from_pixels(np.zeros((2, 2, 4), np.int32))
    assert image.width == 2 and image.get_pixels().shape == (2, 2, 4)
    assert kiln.Image().get_pixels().shape == (0, 0, 4)


def test_save_writes_a_file_that_loads_back(tmp_path):
    data = rgba_pixels(np.random.default_rng(5), 5, 9)
    image = kiln.Image.from_pixels(data)
    assert image.save(tmp_path / "a.png")
    assert np.array_equal(np.asarray(PILImage.open(tmp_path / "a.png")), data)
    gray = kiln.Image.from_pixels(data[..., 0])
    assert gray.save(tmp_path / "gray.png")
    assert PILImage.open(tmp_path / "gray.png").mode == "L"
    floats = kiln.Image.from_pixels(np.full((2, 2, 3), 1.0, np.float32))
    assert floats.save(tmp_path / "f.png")
    assert np.all(np.asarray(PILImage.open(tmp_path / "f.png")) == 255)
    assert image.save(tmp_path / "a.jpg")  # alpha dropped


def test_save_warns_and_returns_false_for_an_empty_image_or_a_bad_path(tmp_path):
    with pytest.warns(RuntimeWarning, match="not loaded"):
        assert kiln.Image().save(tmp_path / "x.png") is False
    image = kiln.Image.from_pixels(np.zeros((2, 2, 4), np.uint8))
    with pytest.warns(RuntimeWarning, match="couldn't write"):
        assert image.save(tmp_path / "x.unknownext") is False


# --- Filters ---------------------------------------------------------------------


def upscaled(filter_, pixel_ratio=1):
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(checker(4))
        if filter_ is not None:
            app.texture.set_texture_min_mag_filter(filter_)

    pixels, app = render(lambda app: app.texture.draw(0, 0, 32, 32), setup)
    return pixels[:32, :32, 0].astype(int), app


def test_nearest_magnifies_a_checker_into_hard_blocks_and_linear_blurs_it():
    nearest, _ = upscaled(kiln.TextureFilter.NEAREST)
    linear, _ = upscaled(kiln.TextureFilter.LINEAR)
    expected = np.kron(checker(4)[..., 0], np.ones((8, 8), np.uint8)).astype(int)
    assert np.array_equal(nearest, expected)
    assert set(np.unique(nearest)) == {0, 255}
    assert len(np.unique(linear)) > 8
    assert np.abs(nearest - linear).max() > 100


def test_filters_take_enum_names_or_ints_and_reject_unknown_ones():
    def setup(app):
        texture = kiln.Texture(4, 4)
        texture.set_texture_min_mag_filter("nearest", "linear")
        assert texture._sampler["min_filter"] == "nearest"
        assert texture._sampler["mag_filter"] == "linear"
        texture.set_texture_min_mag_filter(kiln.TextureFilter.NEAREST)
        assert texture._sampler["mag_filter"] == "nearest"
        texture.set_texture_min_mag_filter(int(kiln.TextureFilter.LINEAR_MIPMAP_LINEAR))
        assert texture._sampler["mag_filter"] == "linear" and texture._mipmaps
        with pytest.raises(ValueError):
            texture.set_texture_min_mag_filter("cubic")
        with pytest.raises(ValueError):
            texture.set_texture_min_mag_filter(0x1234)
        with pytest.raises(ValueError, match="NEAREST or LINEAR"):
            texture.set_texture_min_mag_filter("linear", "linear_mipmap_linear")
        with pytest.raises(ValueError):
            texture.set_texture_wrap("tile")

    render(lambda app: None, setup)


def test_filter_enum_values_are_the_gl_constants():
    assert kiln.TextureFilter.NEAREST == 0x2600 and kiln.TextureFilter.LINEAR == 0x2601
    assert kiln.TextureFilter.LINEAR_MIPMAP_LINEAR == 0x2703
    assert kiln.TextureWrap.CLAMP_TO_EDGE == 0x812F and kiln.TextureWrap.REPEAT == 0x2901
    assert kiln.TextureWrap.MIRRORED_REPEAT == 0x8370


def test_changing_the_filter_keeps_the_pixels_and_goes_through_the_pool():
    data = rgba_pixels(np.random.default_rng(6), 5, 7)

    def setup(app):
        t = app.texture = kiln.Texture()
        t.load_data(data)
        app.first = t._slot
        t.set_texture_min_mag_filter("nearest")
        app.second = t._slot
        t.set_texture_min_mag_filter("linear")  # back: reuses the first image
        app.third = t._slot
        app.read = t.read_to_pixels()
        app.created = _state.renderer.textures.created

    _, app = render(lambda app: app.texture.draw(0, 0), setup)
    assert app.second is not app.first and app.third is app.first
    assert app.created == 2
    assert np.array_equal(app.read, data)


def test_a_filter_change_mid_frame_keeps_earlier_draws():
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(checker(4))

    def draw(app):
        app.texture.set_texture_min_mag_filter("linear")
        app.texture.draw(0, 0, 32, 32)
        app.texture.set_texture_min_mag_filter("nearest")
        app.texture.draw(32, 0, 32, 32)

    pixels, _ = render(draw, setup)
    assert len(np.unique(pixels[:32, :32, 0])) > 8
    assert set(np.unique(pixels[:32, 32:, 0])) == {0, 255}


def test_sampler_changes_on_an_unallocated_texture_apply_at_allocation():
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.set_texture_min_mag_filter("nearest")
        app.texture.load_data(checker(4))

    pixels, _ = render(lambda app: app.texture.draw(0, 0, 32, 32), setup)
    assert set(np.unique(pixels[:32, :32, 0])) == {0, 255}


# --- Wrap ----------------------------------------------------------------------------


def test_repeat_tiles_the_texture():
    tile = np.zeros((4, 4, 4), np.uint8)
    tile[..., 3] = 255
    tile[:2, :2, 0] = 255  # red top-left quarter

    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(tile)
        app.texture.set_texture_min_mag_filter("nearest")
        app.texture.set_texture_wrap(kiln.TextureWrap.REPEAT)

    def draw(app):
        # 4 copies across and down, each 16 points (4 texels at 4x).
        app.texture.draw_subsection(0, 0, 64, 64, 0, 0, 16, 16)

    pixels, app = render(draw, setup)
    assert app.texture._slot.size == (4, 4)  # an exact-size image
    expected = np.tile(np.kron(tile[..., 0], np.ones((4, 4), np.uint8)), (4, 4))
    assert np.array_equal(pixels[..., 0], expected)


def test_mirrored_repeat_flips_every_other_copy():
    tile = np.zeros((2, 2, 4), np.uint8)
    tile[..., 3] = 255
    tile[0, 0, 0] = 255

    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(tile)
        app.texture.set_texture_min_mag_filter("nearest")
        app.texture.set_texture_wrap("mirrored_repeat")

    pixels, _ = render(
        lambda app: app.texture.draw_subsection(0, 0, 8, 8, 0, 0, 4, 4), setup, size=(8, 8)
    )
    row = pixels[..., 0]
    assert row[0, 0] == 255 and row[0, 7] == 255 and row[7, 0] == 255 and row[7, 7] == 255
    assert row[0, 3] == 0 and row[0, 4] == 0


def test_clamped_textures_repeat_their_edge_instead_of_tiling():
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(checker(2))
        app.texture.set_texture_min_mag_filter("nearest")

    pixels, _ = render(
        lambda app: app.texture.draw_subsection(0, 0, 64, 64, 0, 0, 4, 4), setup, size=(64, 64)
    )
    # Only the texture's own 2x2 shows; everything past it is the edge texel.
    assert pixels[0, 0, 0] == 0 and pixels[0, 20, 0] == 255 and pixels[0, 60, 0] == 255


def test_draw_subsection_draws_the_requested_part_of_a_pooled_texture():
    data = rgba_pixels(np.random.default_rng(7), 6, 8)
    data[..., 3] = 255

    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(data)
        app.texture.set_texture_min_mag_filter("nearest")

    pixels, _ = render(lambda app: app.texture.draw_subsection(0, 0, 4, 3, 2, 1), setup)
    assert np.array_equal(pixels[:3, :4], data[1:4, 2:6])


# --- Mipmaps ---------------------------------------------------------------------------


def test_mipmaps_shrink_the_plate_closer_to_a_box_filter_than_plain_linear():
    plate = np.asarray(PILImage.open(PLATE).convert("RGB"))[:, :388]  # 388 x 560
    reference = plate.reshape(140, 4, 97, 4, 3).mean(axis=(1, 3))

    def shrink(mip):
        def setup(app):
            app.texture = kiln.Texture()
            app.texture.load_data(plate)
            if mip:
                app.texture.enable_mipmaps()

        pixels, app = render(
            lambda app: app.texture.draw(0, 0, 97, 140), setup, size=(97, 140)
        )
        return pixels[..., :3].astype(float), app

    plain, _ = shrink(False)
    mipped, app = shrink(True)
    assert app.texture._slot.levels > 1
    plain_error = ((plain - reference) ** 2).mean()
    mip_error = ((mipped - reference) ** 2).mean()
    assert mip_error < 0.6 * plain_error
    # Less shimmer: the mipmapped result is smoother and has lower variance.
    assert mipped.var() <= plain.var()


def test_mipmaps_are_rebuilt_on_every_load_data_and_levels_are_filled():
    def setup(app):
        t = app.texture = kiln.Texture()
        t.enable_mipmaps()
        t.load_data(np.full((8, 8, 4), 255, np.uint8))
        t.load_data(np.full((8, 8, 4), (0, 0, 255, 255), np.uint8))

    pixels, _ = render(lambda app: app.texture.draw(0, 0, 2, 2), setup, size=(2, 2))
    assert pixels[..., :3].reshape(-1, 3).tolist() == [[0, 0, 255]] * 4  # from level 2


def test_enable_generate_and_disable_mipmaps_keep_the_pixels():
    data = rgba_pixels(np.random.default_rng(8), 9, 6)

    def setup(app):
        t = app.texture = kiln.Texture()
        t.load_data(data)
        t.generate_mipmaps()  # turns them on
        app.on = (t._mipmaps, t._sampler["min_filter"], t._slot.levels)
        t.generate_mipmaps()  # again: just rebuilds
        t.set_texture_min_mag_filter("nearest")  # mipmaps stay allocated
        t.disable_mipmaps()
        app.off = (t._mipmaps, t._sampler["min_filter"], t._slot.levels)
        app.read = t.read_to_pixels()

    _, app = render(lambda app: None, setup)
    assert app.on == (True, "linear_mipmap_linear", 4)
    assert app.off == (False, "nearest", 1)
    assert np.array_equal(app.read, data)


def test_mipmapped_nearest_maps_to_nearest_mipmap_nearest():
    texture = kiln.Texture()
    texture.set_texture_min_mag_filter("nearest")
    texture.enable_mipmaps()
    assert texture._sampler["min_filter"] == "nearest_mipmap_nearest"


# --- Screen ----------------------------------------------------------------------------


def scene():
    kiln.set_color(255, 0, 0)
    kiln.draw_rectangle(5, 6, 30, 20)
    kiln.set_color(0, 128, 255)
    kiln.draw_circle(40, 40, 12)


@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_grab_screen_equals_the_render_frames_crop(ratio):
    def draw(app):
        scene()
        app.grab = kiln.Image()
        app.grab.grab_screen(10, 12, 40, 30)
        kiln.set_color(255)

    pixels, app = render(draw, pixel_ratio=ratio)
    k = int(ratio)
    grabbed = app.grab.get_pixels()
    assert grabbed.shape == (30 * k, 40 * k, 4)  # pixels: points times the ratio
    assert np.array_equal(grabbed, pixels[12 * k : 42 * k, 10 * k : 50 * k])


def test_grab_screen_includes_draws_made_so_far_but_not_later_ones():
    def draw(app):
        kiln.set_color(255, 0, 0)
        kiln.draw_rectangle(0, 0, 20, 20)
        app.grab = kiln.Image()
        app.grab.grab_screen(0, 0, 20, 20)
        kiln.set_color(0, 255, 0)
        kiln.draw_rectangle(0, 0, 20, 20)

    pixels, app = render(draw)
    assert app.grab.get_pixels()[10, 10, :3].tolist() == [255, 0, 0]
    assert pixels[10, 10, :3].tolist() == [0, 255, 0]


def test_grab_screen_clips_to_the_window_and_rejects_empty_rectangles():
    def draw(app):
        scene()
        image = kiln.Image()
        image.grab_screen(-10, 54, 30, 30)
        app.shape = image.get_pixels().shape
        for rect in [(100, 100, 10, 10), (0, 0, 0, 5), (0, 0, 5, -3)]:
            with pytest.raises(ValueError):
                image.grab_screen(*rect)

    _, app = render(draw)
    assert app.shape == (10, 20, 4)


def test_a_grab_drawn_back_covers_what_was_grabbed_at_any_pixel_ratio():
    def draw(app):
        scene()
        image = kiln.Image()
        image.grab_screen(0, 0, 32, 32)
        kiln.background(0)
        kiln.set_color(255)
        image.draw(0, 0, 32, 32)
        app.expected = None

    pixels, _ = render(draw, pixel_ratio=2.0)
    fresh, _ = render(lambda app: scene(), pixel_ratio=2.0)
    assert np.abs(pixels[:64, :64].astype(int) - fresh[:64, :64]).max() <= 2


def test_save_screen_writes_a_png_equal_to_read_pixels(tmp_path):
    path = tmp_path / "shot.png"

    def draw(app):
        scene()
        app.saved = kiln.save_screen(path)

    pixels, app = render(draw)
    assert app.saved is True
    assert np.array_equal(np.asarray(PILImage.open(path)), pixels)


def test_save_screen_is_in_pixels_at_a_pixel_ratio_of_2(tmp_path):
    path = tmp_path / "shot2.png"
    pixels, _ = render(lambda app: (scene(), kiln.save_screen(path)), pixel_ratio=2.0)
    saved = np.asarray(PILImage.open(path))
    assert saved.shape == (128, 128, 4) and np.array_equal(saved, pixels)


def test_screen_calls_need_a_running_app():
    with pytest.raises(RuntimeError):
        kiln.save_screen("x.png")
    with pytest.raises(RuntimeError):
        kiln.Image().grab_screen(0, 0, 4, 4)


def test_alternating_filters_every_frame_builds_no_new_pipelines():
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.load_data(checker(4))

    def draw(app):
        app.texture.set_texture_min_mag_filter("nearest" if kiln.get_frame_num() % 2 else "linear")
        app.texture.draw(0, 0, 8, 8)
        app.builds = _state.renderer.pipelines.builds

    builds = []
    app = Sketch(draw, setup)
    render_frames(app, frames=40, size=(16, 16), on_frame=lambda _: builds.append(app.builds))
    assert builds[10] == builds[-1]  # both samplers' pipelines exist by then
