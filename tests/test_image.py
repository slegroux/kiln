"""Image and Texture: loading, drawing, tint, alpha, batching and GPU resource lifetime."""

import gc
import warnings

import numpy as np
import pytest
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln.graphics.renderer import MESH, SDF, TEX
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


class Sketch(kiln.App):
    """Runs ``fn`` inside draw on a black background and keeps the renderer."""

    def __init__(self, fn, setup=None):
        self.fn = fn
        self._setup = setup
        self.renderer = None

    def setup(self):
        if self._setup:
            self._setup(self)

    def draw(self):
        kiln.background(0)
        self.renderer = _state.renderer
        self.fn(self)


def render(fn, setup=None, size=(64, 64), frames=1, **kwargs):
    app = Sketch(fn, setup)
    pixels = render_frames(app, frames=frames, size=size, **kwargs)
    return pixels, app


def save_png(tmp_path, pixels, name="image.png", mode=None):
    path = tmp_path / name
    PILImage.fromarray(pixels, mode).save(path)
    return path


def solid(color, size=(8, 8)):
    return np.full((*size, len(color)), color, np.uint8)


# --- Loading and drawing -------------------------------------------------------


def test_a_checker_png_round_trips_pixel_exact_at_its_own_size(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    pixels, app = render(lambda app: app.image.draw(10, 20), setup)
    assert app.image.width == 4 and app.image.height == 4
    assert np.array_equal(pixels[20:24, 10:14], CHECKER)
    assert pixels[19, 10:14, :3].max() == 0 and pixels[24, 10:14, :3].max() == 0
    assert pixels[20:24, 9, :3].max() == 0 and pixels[20:24, 14, :3].max() == 0


def test_an_image_loaded_before_the_window_uploads_on_its_first_draw_in_each_window(tmp_path):
    image = kiln.Image(save_png(tmp_path, CHECKER))
    assert image.is_allocated() and image.width == 4
    for _ in range(2):  # a new window (and zengl context) each time
        pixels, _ = render(lambda app: image.draw(0, 0))
        assert np.array_equal(pixels[:4, :4], CHECKER)


def test_drawing_with_a_size_scales_the_image(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    pixels, _ = render(lambda app: app.image.draw(8, 8, 16, 16), setup)
    lit = pixels[..., :3].max(axis=2) > 0
    assert lit[8:24, 8:24].all() and not lit[7].any() and not lit[24].any()
    assert not lit[:, 7].any() and not lit[:, 24].any()
    # Each texel covers a 4x4 block. Sampling is bilinear, as in oF: the four
    # pixels around a block's centre sit 1/8 texel off it on each axis, so
    # they are at least (7/8)^2 = 49/64 their own texel (within 61 of 255).
    for ty in range(4):
        for tx in range(4):
            for dy in (1, 2):
                for dx in (1, 2):
                    got = pixels[8 + 4 * ty + dy, 8 + 4 * tx + dx].astype(int)
                    assert np.abs(got - CHECKER[ty, tx]).max() <= 61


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


def test_rect_mode_center_and_the_anchor_move_the_drawn_quad(tmp_path):
    path = save_png(tmp_path, solid((255, 255, 255, 255)))

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.set_rect_mode(kiln.RectMode.CENTER)
        app.image.draw(16, 16)  # covers 12..20
        kiln.set_rect_mode(kiln.RectMode.CORNER)
        app.image.set_anchor_percent(1.0, 1.0)
        app.image.draw(48, 48)  # covers 40..48
        app.image.set_anchor_point(2, 3)
        app.image.draw(10, 50)  # covers x 8..16, y 47..55
        app.image.reset_anchor()

    pixels, _ = render(draw, setup)
    lit = pixels[..., 0] > 128
    assert lit[12:20, 12:20].all() and not lit[11, 12:20].any() and not lit[12:20, 20].any()
    assert lit[40:48, 40:48].all() and not lit[48, 40:48].any() and not lit[40:48, 39].any()
    assert lit[47:55, 8:16].all() and not lit[46, 8:16].any() and not lit[47:55, 16].any()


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
    assert not image.is_allocated() and image.width == 0


def test_drawing_an_image_that_is_not_loaded_warns_and_draws_nothing():
    image = kiln.Image()
    with pytest.warns(RuntimeWarning, match="not loaded"):
        pixels, _ = render(lambda app: image.draw(0, 0))
    assert pixels[..., :3].max() == 0


def test_drawing_an_unallocated_texture_warns_and_draws_nothing():
    texture = kiln.Texture()
    with pytest.warns(RuntimeWarning, match="not allocated"):
        pixels, _ = render(lambda app: texture.draw(0, 0, 10, 10))
    assert pixels[..., :3].max() == 0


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


def test_the_current_colour_tints_the_image(tmp_path):
    path = save_png(tmp_path, solid((255, 255, 255, 255)))

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.set_color(128)
        app.image.draw(0, 0)
        kiln.set_color(255, 0, 0)
        app.image.draw(10, 0)
        kiln.set_color(255)
        app.image.draw(20, 0)

    pixels, _ = render(draw, setup)
    assert all(abs(int(c) - 128) <= 1 for c in pixels[4, 4, :3])
    assert tuple(pixels[4, 14, :3]) == (255, 0, 0)
    assert tuple(pixels[4, 24, :3]) == (255, 255, 255)


def test_alpha_pngs_blend_over_what_is_drawn(tmp_path):
    rgba = solid((255, 0, 0, 128))
    rgba[:, 4:, 3] = 0  # the right half is fully transparent
    path = save_png(tmp_path, rgba)

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.background(0, 0, 255)
        app.image.draw(0, 0)
        kiln.set_color(255, 128)  # the tint's alpha multiplies the image's
        app.image.draw(10, 0)

    pixels, _ = render(draw, setup)
    r, g, b, a = (int(c) for c in pixels[2, 2])
    assert abs(r - 128) <= 1 and g == 0 and abs(b - 127) <= 1 and a == 255
    assert tuple(pixels[2, 6, :3]) == (0, 0, 255)
    r, g, b, _ = (int(c) for c in pixels[2, 12])
    assert abs(r - 64) <= 1 and abs(b - 191) <= 1


def test_blend_mode_disabled_writes_the_tinted_texel_as_is(tmp_path):
    path = save_png(tmp_path, solid((200, 100, 50, 100)))

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.background(0, 0, 255)
        kiln.disable_blend_mode()
        app.image.draw(0, 0)

    pixels, _ = render(draw, setup)
    assert tuple(pixels[2, 2]) == (200, 100, 50, 100)


def test_add_blending_adds_the_image(tmp_path):
    path = save_png(tmp_path, solid((100, 0, 0, 255)))

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.background(50, 0, 0)
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        app.image.draw(0, 0)

    pixels, _ = render(draw, setup)
    assert abs(int(pixels[2, 2, 0]) - 150) <= 1


# --- Texture -------------------------------------------------------------------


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
            texture.load_data(data)
            texture.draw(8 * i, 0)
            out[i] = (texture.width, texture.height, texture.format)

    pixels, _ = render(draw)
    assert tuple(pixels[1, 1, :3]) == (77, 77, 77)
    assert tuple(pixels[1, 9, :3]) == (1, 2, 3)
    assert tuple(pixels[1, 17, :3]) == (4, 5, 6)
    assert tuple(pixels[1, 25, :3]) == (128, 128, 128)
    assert out[0] == (4, 4, kiln.TextureFormat.RGBA8)


def test_texture_load_data_rejects_bad_shapes_and_dtypes():
    errors = []

    def draw(app):
        texture = kiln.Texture()
        for bad, kind in [
            (np.zeros((4, 4, 5), np.uint8), ValueError),
            (np.zeros(4, np.uint8), ValueError),
            (np.zeros((4, 4, 4), np.int32), TypeError),
        ]:
            with pytest.raises(kind):
                texture.load_data(bad)
            errors.append(kind)
        with pytest.raises(ValueError):
            texture.allocate(0, 4)

    render(draw)
    assert len(errors) == 3


def test_loading_new_pixels_mid_frame_keeps_the_earlier_draws():
    def draw(app):
        app.red.draw(0, 0, 4, 4)
        app.red.load_data(solid((0, 255, 0, 255), (2, 2)))  # same size: rewritten in place
        app.red.draw(8, 0, 4, 4)

    pixels, _ = render(draw, two_textures)
    assert tuple(pixels[1, 1, :3]) == (255, 0, 0)
    assert tuple(pixels[1, 9, :3]) == (0, 255, 0)


def test_texture_format_values_are_the_gl_internal_formats():
    assert kiln.TextureFormat.RGBA8 == 0x8058
    assert kiln.TextureFormat.RGBA16F == 0x881A
    assert kiln.TextureFormat.RGBA32F == 0x8814


# --- Segments and draw calls ---------------------------------------------------


def two_textures(app):
    app.red = kiln.Texture()
    app.red.load_data(solid((255, 0, 0, 255), (2, 2)))
    app.blue = kiln.Texture()
    app.blue.load_data(solid((0, 0, 255, 255), (2, 2)))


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
    assert app.segments == [(TEX, kiln.BlendMode.ALPHA, 0)]
    assert np.array_equal(pixels[48:52, 39:43], CHECKER)  # the last draw, i = 999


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


def test_many_sprites_beyond_one_records_row_still_draw_in_one_call(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        kiln.draw_circle(5, 5, 3)
        for i in range(5000):  # 2.4 rows of records: the records image grows
            app.image.draw(i % 60, 20)
        kiln.draw_circle(60, 60, 3)

    pixels, app = render(draw, setup)
    assert app.renderer.draw_calls == 3
    assert np.array_equal(pixels[20:24, 19:23], CHECKER)  # the last draw, i = 4999
    assert pixels[60, 60, 0] > 250 and pixels[5, 5, 0] > 250


def test_images_circles_and_meshes_keep_their_draw_order():
    def draw(app):
        kiln.set_color(255)
        app.red.draw(10, 10, 20, 20)  # 10..30
        kiln.set_color(0, 255, 0)
        kiln.draw_circle(20, 20, 4)  # over the image
        kiln.set_color(255)
        app.blue.draw(18, 18, 4, 4)  # over the circle
        kiln.set_color(255, 255, 0)
        kiln.begin_shape()  # a mesh over all of them
        kiln.vertex(24, 10)
        kiln.vertex(30, 10)
        kiln.vertex(30, 16)
        kiln.end_shape(True)
        kiln.set_color(255)
        app.red.draw(27, 11, 2, 2)  # over the mesh
        app.batches = [s[0] for s in _state.renderer.segments]

    pixels, app = render(draw, two_textures)
    assert app.batches == [TEX, SDF, TEX, MESH, TEX]
    assert tuple(pixels[12, 12, :3]) == (255, 0, 0)  # the image
    assert tuple(pixels[17, 20, :3]) == (0, 255, 0)  # the circle
    assert tuple(pixels[19, 19, :3]) == (0, 0, 255)  # the blue image
    assert tuple(pixels[11, 29, :3]) == (255, 255, 0)  # the mesh
    assert tuple(pixels[12, 28, :3]) == (255, 0, 0)  # the last image


def test_blend_changes_split_texture_segments_and_toggling_back_merges():
    def draw(app):
        app.red.draw(0, 0)
        kiln.disable_blend_mode()
        kiln.enable_alpha_blending()
        app.red.draw(4, 0)  # same key as before: same segment
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        app.red.draw(8, 0)
        app.keys = [(s[0], s[1], s[2]) for s in _state.renderer.segments]

    _, app = render(draw, two_textures)
    assert app.keys == [(TEX, kiln.BlendMode.ALPHA, 0), (TEX, kiln.BlendMode.ADD, 2)]
    assert app.renderer.draw_calls == 2


def test_clear_alpha_flushes_texture_draws_and_counts_its_draw():
    def draw(app):
        app.red.draw(0, 0, 8, 8)
        kiln.clear_alpha()
        app.blue.draw(4, 4, 8, 8)

    pixels, app = render(draw, two_textures)
    assert app.renderer.draw_calls == 3
    assert tuple(pixels[1, 1, :3]) == (255, 0, 0) and tuple(pixels[6, 6, :3]) == (0, 0, 255)


# --- GPU resource lifetime -----------------------------------------------------


def test_pipelines_and_zengl_objects_stay_flat_over_300_frames(tmp_path):
    path = save_png(tmp_path, CHECKER)
    counts = []

    def setup(app):
        app.image = kiln.Image(path)

    def draw(app):
        app.image.draw(0, 0)
        kiln.draw_circle(20, 20, 5)
        kiln.begin_shape()
        for p in [(30, 30), (40, 30), (35, 40)]:
            kiln.vertex(*p)
        kiln.end_shape(True)
        app.image.draw(40, 40)
        r = _state.renderer
        if kiln.get_frame_num() in (2, 299):
            counts.append((len(r.pipelines), r.pipelines.builds, len(r.ctx.gc())))

    render(draw, setup, frames=300)
    assert counts[0] == counts[1]
    assert counts[0][0] == 3  # SDF, MESH and TEX, alpha blending


def test_texture_create_and_release_cycles_leave_nothing_behind():
    counts = []

    def draw(app):
        texture = kiln.Texture()
        texture.load_data(solid((255, 0, 0, 255), (4, 4)))
        texture.draw(0, 0)
        texture.release()  # right after drawing: the draw is kept
        r = _state.renderer
        if kiln.get_frame_num() in (5, 199):
            counts.append((len(r.pipelines), len(r.ctx.gc())))
        app.released = not texture.is_allocated() and texture.width == 0

    pixels, app = render(draw, frames=200)
    assert counts[0] == counts[1]
    assert app.released
    assert tuple(pixels[1, 1, :3]) == (255, 0, 0)


def test_textures_dropped_without_release_are_freed_when_collected():
    counts = []

    def draw(app):
        texture = kiln.Texture()
        texture.load_data(solid((0, 255, 0, 255), (4, 4)))
        texture.draw(0, 0)
        del texture  # the frame's segment keeps it until the frame is drawn
        gc.collect()
        r = _state.renderer
        if kiln.get_frame_num() in (5, 99):
            counts.append((len(r.pipelines), len(r.ctx.gc())))

    pixels, _ = render(draw, frames=100)
    assert counts[0] == counts[1]
    assert tuple(pixels[1, 1, :3]) == (0, 255, 0)


def test_window_growth_rebuilds_texture_pipelines_lazily(tmp_path):
    path = save_png(tmp_path, CHECKER)
    sizes = []

    class Grow(kiln.App):
        def setup(self):
            self.image = kiln.Image(path)

        def update(self):
            if kiln.get_frame_num() == 1:
                _state.renderer.resize((300, 300), (300, 300))  # outgrows the target

        def draw(self):
            kiln.background(0)
            self.image.draw(0, 0)
            sizes.append(_state.renderer.target.size)

    pixels = render_frames(Grow(), frames=3, size=(64, 64))
    assert sizes[0] != sizes[2]
    assert np.array_equal(pixels[:4, :4], CHECKER)


def test_no_warning_when_drawing_a_loaded_image(tmp_path):
    path = save_png(tmp_path, CHECKER)

    def setup(app):
        app.image = kiln.Image(path)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render(lambda app: app.image.draw(0, 0), setup)
