"""Slice 2b-6's call shapes draw what the old calls drew, and the new views round-trip.

The baseline (``data/call_shapes_baseline.npz``) was rendered at 1fd3508, the commit before,
with the calls from before 2b-6: the ellipse functions taking full widths and heights, the two
rounded-rectangle functions, the image and texture subsection draws and the mesh wireframe
draw. Each scene here is the same scene in the new calls, with the sizes halved into radii as
the codemod halves them.
"""

from pathlib import Path

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln.testing import render_frames

BASELINE = Path(__file__).parent / "data" / "call_shapes_baseline.npz"


class Sketch(kiln.App):
    def __init__(self, fn, setup=None):
        self.fn, self._setup = fn, setup

    def setup(self):
        if self._setup:
            self._setup(self)

    def draw(self):
        kiln.background(20)
        self.fn(self)


def render(fn, setup=None):
    return render_frames(Sketch(fn, setup), size=(192, 192))


def ellipses_new(app):
    kiln.fill(240, 120, 40)
    kiln.ellipse(40, 40, 30, 15)
    kiln.ellipse(110.5, 40.25, 20.5, 38.5)
    kiln.stroke(30, 200, 255)
    kiln.stroke(width=3)
    kiln.ellipse(60, 100, 45, 18)
    kiln.fill(None)
    with kiln.transform():
        kiln.translate(150, 110)
        kiln.rotate(0.6)
        kiln.ellipse(0, 0, 25, 10)
    kiln.stroke(None)
    kiln.fill(255, 255, 255, 180)
    xy = np.array([[20.0, 140.0], [60.0, 150.0], [100.0, 140.0]])
    kiln.ellipses(xy, np.array([[16.0, 9.0], [21.0, 13.0], [8.0, 30.0]]) / 2)
    kiln.ellipses(xy + (90, 0), [[5, 2.5]], [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)])


def rounded_new(app):
    kiln.fill(240, 120, 40)
    kiln.rect(10, 10, 80, 50, radius=12)
    kiln.stroke(30, 200, 255)
    kiln.stroke(width=4)
    kiln.rect(100, 10, 70, 60, radius=40)
    kiln.rect(10, 80, 90, 60, radius=(0, 10, 20, 30))
    kiln.rect_mode("center")
    kiln.fill(None)
    kiln.rect(140, 120, 60, 50, radius=(25, 2, 8, -3))
    kiln.rect(140, 160, 30, 20)
    kiln.rect_mode("corner")


def make_image(app):
    yy, xx = np.mgrid[0:32, 0:48]
    px = np.stack([xx * 5, yy * 7, (xx + yy) * 3, np.full_like(xx, 255)], -1).astype(np.uint8)
    app.img = kiln.Image.from_pixels(px)
    app.tex = kiln.Texture()
    app.tex.upload(px)
    app.tex.wrap = "repeat"
    app.mesh = kiln.Mesh(
        vertices=[(20, 20), (150, 30), (90, 160), (30, 120)], indices=[0, 1, 2, 0, 2, 3]
    )


def subsection_new(app):
    app.img.draw(10, 10, 60, 40, source=(5, 4, 30, 20))
    app.img.draw(80, 10, 40, 30, source=(8, 2))
    app.tex.draw(10, 90, 120, 80, source=(0, 0, 96, 64))
    kiln.tint(255, 128, 128)
    app.tex.draw(140, 90, 40, 40, source=(10, 10, 20, 20))
    kiln.tint(255)
    kiln.stroke(width=3)
    kiln.tint(250, 250, 90)
    app.mesh.draw(wireframe=True)


@pytest.mark.gpu
def test_ellipse_radii_draw_what_the_old_full_sizes_drew():
    assert np.array_equal(render(ellipses_new), np.load(BASELINE)["ellipses"])


@pytest.mark.gpu
def test_rect_radius_draws_what_the_old_rounded_rects_drew():
    assert np.array_equal(render(rounded_new), np.load(BASELINE)["rounded"])


@pytest.mark.gpu
def test_draw_source_and_wireframe_draw_what_the_old_variants_drew():
    pixels = render(subsection_new, make_image)
    assert np.array_equal(pixels, np.load(BASELINE)["subsection"])


@pytest.mark.gpu
def test_ellipse_with_equal_radii_is_a_circle():
    def draw(app):
        kiln.fill(200, 90, 30)
        kiln.ellipse(48, 48, 30, 30)

    def circle(app):
        kiln.fill(200, 90, 30)
        kiln.circle(48, 48, 30)

    assert np.abs(render(draw).astype(int) - render(circle).astype(int)).max() <= 1


@pytest.mark.gpu
def test_rect_radius_rejects_other_than_one_or_four_radii():
    def draw(app):
        with raises_bad_type(ValueError, match="takes one radius or 4", param="radius"):
            kiln.rect(0, 0, 10, 10, radius=(1, 2))
        app.ok = True

    app = Sketch(draw)
    render_frames(app, size=(16, 16))
    assert app.ok


@pytest.mark.gpu
def test_rect_radius_rejects_corners_that_are_not_numbers():
    def draw(app):
        with raises_bad_type(TypeError, match="corners must be numbers", param="radius"):
            kiln.rect(0, 0, 10, 10, radius=(1, 2, "3", 4))
        kiln.rect(0, 0, 10, 10, radius=(np.float32(1), 2, np.int64(3), 4))  # numpy is fine
        app.ok = True

    app = Sketch(draw)
    render_frames(app, size=(16, 16))
    assert app.ok


@pytest.mark.gpu
def test_a_scalar_zero_radius_draws_the_rounded_kind_with_square_corners():
    def zero(app):
        kiln.fill(200, 90, 30)
        kiln.rect(20.5, 30.25, 90, 60, radius=0)

    def corners(app):
        kiln.fill(200, 90, 30)
        kiln.rect(20.5, 30.25, 90, 60, radius=(0, 0, 0, 0))

    def sharp(app):
        kiln.fill(200, 90, 30)
        kiln.rect(20.5, 30.25, 90, 60)

    a = render(zero)
    assert np.array_equal(a, render(corners))
    assert np.abs(a.astype(int) - render(sharp).astype(int)).max() <= 2


@pytest.mark.gpu
def test_mesh_edits_in_place_are_drawn_at_the_next_draw():
    # Mesh.draw reads mesh.vertices/colors at every draw (no GPU copy is kept), so an
    # in-place edit of the array a property returns shows at the next draw.
    def setup(app):
        app.mesh = kiln.Mesh(
            vertices=[(10, 10), (60, 10), (10, 60)],
            colors=[(255, 0, 0)] * 3,
            mode=kiln.PrimitiveMode.TRIANGLES,
        )
        app.frame = 0

    def draw(app):
        if app.frame == 1:
            app.mesh.vertices[:, 0] += 100  # move it right, in place
            app.mesh.colors[:, :3] = (0, 0, 255)
        app.mesh.draw()
        app.frame += 1

    first = render_frames(Sketch(draw, setup), size=(192, 192), frames=1)
    second = render_frames(Sketch(draw, setup), size=(192, 192), frames=2)
    assert np.array_equal(first[20, 20, :3], [255, 0, 0])
    assert np.array_equal(second[20, 20, :3], [20, 20, 20])  # the background
    assert np.array_equal(second[20, 120, :3], [0, 0, 255])


@pytest.mark.gpu
def test_texture_filter_and_wrap_name_the_property_for_a_bad_sequence():
    def setup(app):
        t = kiln.Texture(4, 4)
        for bad in (("nearest",), ("nearest", "linear", "linear")):
            with raises_bad_type(
                ValueError, match=r"texture.filter takes one value or a \(min", param="value"
            ):
                t.filter = bad
            with raises_bad_type(
                ValueError, match=r"texture.wrap takes one value or a \(s, t\)", param="value"
            ):
                t.wrap = bad
        app.ok = True

    app = Sketch(lambda app: None, setup)
    render_frames(app, size=(8, 8))
    assert app.ok


@pytest.mark.gpu
def test_texture_settings_are_read_write_properties():
    seen = {}

    def setup(app):
        t = kiln.Texture(4, 4)
        assert t.filter == (kiln.TextureFilter.LINEAR, kiln.TextureFilter.LINEAR)
        t.filter = "nearest"
        seen["one"] = t.filter
        t.filter = ("linear", "nearest")
        seen["pair"] = t.filter
        t.wrap = "repeat"
        seen["wrap"] = t.wrap
        t.wrap = ("clamp_to_edge", "mirrored_repeat")
        seen["wrap2"] = t.wrap
        t.mipmaps = True
        seen["mip"] = (t.mipmaps, t.filter[0])
        t.mipmaps = False
        seen["nomip"] = (t.mipmaps, t.filter[0])
        with pytest.raises(ValueError, match="NEAREST or LINEAR"):
            t.filter = ("linear", "linear_mipmap_linear")

    render_frames(Sketch(lambda app: None, setup), size=(8, 8))
    f, w = kiln.TextureFilter, kiln.TextureWrap
    assert seen == {
        "one": (f.NEAREST, f.NEAREST),
        "pair": (f.LINEAR, f.NEAREST),
        "wrap": (w.REPEAT, w.REPEAT),
        "wrap2": (w.CLAMP_TO_EDGE, w.MIRRORED_REPEAT),
        "mip": (True, f.LINEAR_MIPMAP_LINEAR),
        "nomip": (False, f.LINEAR),
    }


def test_anchors_are_properties_and_setting_one_clears_the_other():
    t = kiln.Texture()
    assert t.anchor is None and t.anchor_point is None
    t.anchor = (0.5, 0.25)
    assert t.anchor == (0.5, 0.25) and t.anchor_point is None
    t.anchor_point = (3, 4)
    assert t.anchor_point == (3.0, 4.0) and t.anchor is None
    t.anchor = None
    assert t.anchor is None and t.anchor_point is None
    img = kiln.Image()
    img.anchor = (1, 1)
    assert img.anchor == (1.0, 1.0) and img.texture.anchor == (1.0, 1.0)
    img.anchor_point = None
    assert img.anchor is None


def test_none_on_either_anchor_removes_the_anchor_whichever_kind_is_set():
    # ``None`` resets the anchor on either property, so copying the other kind's None
    # back drops the anchor (documented on Texture.anchor).
    t = kiln.Texture()
    t.anchor_point = (3, 4)
    t.anchor = t.anchor  # reads None while the anchor is in points
    assert t.anchor_point is None and t.anchor is None
    t.anchor = (0.5, 0.5)
    t.anchor_point = None
    assert t.anchor is None
    t.anchor_point = (3, 4)
    t.anchor, t.anchor_point = t.anchor, t.anchor_point  # copying both keeps it
    assert t.anchor_point == (3.0, 4.0)


def test_image_pixels_round_trip():
    img = kiln.Image()
    assert img.pixels.shape == (0, 0, 4)
    px = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    img.pixels = px
    assert np.array_equal(img.pixels, px) and img.pixels is not px
    with pytest.raises(ValueError, match="Image.pixels needs"):
        img.pixels = np.zeros((2, 3, 5), np.uint8)


def test_mesh_data_are_read_write_properties():
    mesh = kiln.Mesh()
    mesh.vertices = [(0, 0), (1, 0), (0, 1)]
    mesh.colors = [(255, 0, 0)] * 3
    mesh.tex_coords = [(0, 0), (1, 0), (0, 1)]
    mesh.normals = [(0, 0, 1)] * 3
    mesh.indices = [[0, 1, 2]]
    assert mesh.vertices.shape == (3, 3) and mesh.vertices[1, 0] == 1
    assert mesh.colors[0].tolist() == [255, 0, 0, 255]
    assert mesh.tex_coords.shape == (3, 2) and mesh.normals.shape == (3, 3)
    assert mesh.indices.tolist() == [0, 1, 2]
    mesh.vertices[0, 0] = 5  # the mesh's own data
    assert mesh.vertices[0, 0] == 5


def test_mesh_attributes_are_a_checked_mapping():
    mesh = kiln.Mesh(vertices=[(0, 0), (1, 0), (0, 1)], attributes={"age": [1.0, 2.0, 3.0]})
    mesh.attributes["id"] = np.array([1, 2, 3], np.uint32)
    assert "age" in mesh.attributes and "nope" not in mesh.attributes
    assert list(mesh.attributes) == ["age", "id"] and len(mesh.attributes) == 2
    assert mesh.attributes["age"].dtype == np.float32
    assert mesh.attributes["id"].dtype == np.uint32
    with pytest.raises(ValueError):
        mesh.attributes["position"] = [1.0, 2.0, 3.0]
    with pytest.raises(KeyError):
        mesh.attributes["nope"]
    del mesh.attributes["id"]
    assert list(mesh.attributes) == ["age"]
    # == compares names and values (no numpy ambiguity); each read is a new view
    assert mesh.attributes == {"age": np.array([1.0, 2.0, 3.0], np.float32)}
    assert mesh.attributes != {"age": np.array([1.0, 2.0, 4.0], np.float32)}
    assert mesh.attributes != {"other": np.array([1.0, 2.0, 3.0], np.float32)}
    assert mesh.attributes == mesh.attributes and mesh.attributes is not mesh.attributes
    assert mesh.attributes != [1.0]


def test_grid_patterns_are_keyed_by_track():
    grid = kiln.gui.parameter.GridParameter("beat", ("kick", "hat"), steps=4)
    grid.patterns["kick"] = "x. |X."
    assert grid.patterns["kick"] == "x.X." and grid.patterns[0] == "x.X."
    assert grid.patterns["hat"] == "...."
    assert list(grid.patterns) == ["kick", "hat"] and len(grid.patterns) == 2
    with pytest.raises(KeyError, match="no track"):
        grid.patterns["tom"]
    with pytest.raises(KeyError, match="no track"):
        grid.patterns["tom"] = "x..."
    # a mutable mapping over the fixed tracks
    assert "kick" in grid.patterns and 1 in grid.patterns
    assert "tom" not in grid.patterns and 2 not in grid.patterns and 0.5 not in grid.patterns
    assert dict(grid.patterns) == {"kick": "x.X.", "hat": "...."}
    assert grid.patterns.get("tom") is None and grid.patterns.get("hat") == "...."
    assert list(grid.patterns.keys()) == ["kick", "hat"]
    assert list(grid.patterns.items()) == [("kick", "x.X."), ("hat", "....")]
    grid.patterns.update(hat="xxxx")
    assert grid.patterns["hat"] == "xxxx" and grid.patterns == {"kick": "x.X.", "hat": "xxxx"}
    with pytest.raises(TypeError, match="fixed"):
        del grid.patterns["kick"]
    assert grid.patterns["kick"] == "x.X."


def test_random_takes_no_argument_one_or_two():
    kiln.random_seed(3)
    values = [kiln.random() for _ in range(200)]
    assert all(0 <= v < 1 for v in values) and max(values) > 0.9
    kiln.random_seed(3)
    assert kiln.random() == values[0]
    assert 2 <= kiln.random(2, 3) < 3


GONE = [  # (owner, space-separated old names)
    (kiln, "draw_ellipse draw_ellipses draw_rect_rounded"),  # rename_api: keep
    (kiln, "draw_rect_rounded_corners"),  # rename_api: keep
    (kiln.math, "deg_to_rad rad_to_deg random_uniform"),  # rename_api: keep
    (kiln.Image, "draw_subsection get_pixels set_from_pixels"),  # rename_api: keep
    (kiln.Image, "set_anchor_percent set_anchor_point reset_anchor"),  # rename_api: keep
    (kiln.Texture, "set_texture_min_mag_filter set_texture_wrap"),  # rename_api: keep
    (kiln.Texture, "enable_mipmaps disable_mipmaps draw_subsection"),  # rename_api: keep
    (kiln.Shader, "set_uniform set_uniform_texture load_material_file"),  # rename_api: keep
    (kiln.Mesh, "draw_wireframe get_vertices set_vertices get_colors"),  # rename_api: keep
    (kiln.Mesh, "get_attribute set_attribute has_attribute"),  # rename_api: keep
    (kiln.Mesh, "get_attribute_names set_colors get_indices set_indices"),  # rename_api: keep
    (kiln.Mesh, "get_normals set_normals get_tex_coords set_tex_coords"),  # rename_api: keep
    (kiln, "deg_to_rad rad_to_deg random_uniform"),  # rename_api: keep
    (kiln.Vbo, "draw_instanced draw_elements_instanced"),  # rename_api: keep
    (kiln.Vbo, "get_attribute_names has_attribute"),  # rename_api: keep
    (kiln.gui.parameter.GridParameter, "pattern set_pattern"),  # rename_api: keep
]


@pytest.mark.parametrize(("owner", "names"), GONE)
def test_the_old_call_shapes_are_gone(owner, names):
    for name in names.split():
        assert not hasattr(owner, name), name
