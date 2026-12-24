"""Realistic light: the room, materials, and what stays as it was without an environment."""

from functools import partial
from os import PathLike

import numpy as np
import pytest
from _sketch import DrawSketch, render

import kiln
from kiln.graphics import realistic

W, H = 160, 120
gpu = pytest.mark.gpu
render = partial(render, size=(W, H), sketch=DrawSketch)


def scene(draw, environment: str | PathLike | None = "studio", light=None):
    """The frame ``draw`` makes in a camera block 200 away, as floats without alpha."""

    def sketch():
        kiln.environment(environment)
        if light is None:
            kiln.light(None)
        else:
            kiln.light(*light)
        with kiln.Camera(position=(0, 0, 200)):
            draw()

    return render(sketch)[..., :3].astype(float)


def sphere(metal=0.0, rough=0.5, color=200):
    def draw():
        kiln.fill(color)
        kiln.material(metal, rough)
        kiln.sphere(60, 64)

    return draw


def write_hdr(path, light):
    """Saves ``(h, w, 3)`` light as an unpacked .hdr picture."""
    top = np.maximum(light.max(-1), 1e-9)
    exponent = np.ceil(np.log2(top)).astype(int)
    rgb = np.clip(light / np.exp2(exponent)[..., None] * 256, 0, 255).astype(np.uint8)
    e = np.where(light.max(-1) > 0, exponent + 128, 0).astype(np.uint8)
    h, w = light.shape[:2]
    head = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode()
    path.write_bytes(head + np.dstack([rgb, e]).tobytes())
    return path


# --- the room ------------------------------------------------------------------------


def test_every_blur_of_an_even_room_is_that_room():
    even = np.full((64, 128, 3), 0.7)
    assert realistic._blurred(even) == pytest.approx(0.7)


def test_a_blur_spreads_a_lamp_wider_the_rougher_the_surface():
    lamp = np.zeros((64, 128, 3))
    lamp[30:34, 62:66] = 100.0
    layers = realistic._blurred(lamp).reshape(7, 64, 128, 3)[:6, ..., 0]
    peaks = layers.max((1, 2))
    lit = [(layer > layer.max() / 2).sum() for layer in layers]
    assert (np.diff(peaks) < 0).all() and (np.diff(lit) > 0).all()


def test_an_hdr_picture_reads_back_packed_or_not(tmp_path):
    light = np.zeros((2, 8, 3), np.float32)
    light[0, :4] = (8.0, 0.5, 0.0)
    light[1, 7] = (0.25, 0.25, 0.25)
    plain = write_hdr(tmp_path / "plain.hdr", light)
    assert realistic.read_hdr(plain) == pytest.approx(light, rel=0.02)

    head, pixels = plain.read_bytes().rsplit(b"\n", 1)[0], realistic_bytes(light)
    packed = tmp_path / "packed.hdr"
    rows = b""
    for row in pixels:
        rows += b"\x02\x02\x00\x08"
        for channel in row.T:  # four of the first value as a run, the rest as they are
            assert len(set(channel[:4])) == 1
            rows += bytes([128 + 4, channel[0], 4, *channel[4:]])
    packed.write_bytes(head[: head.index(b"+X 8") + 4] + b"\n" + rows)
    assert realistic.read_hdr(packed) == pytest.approx(light, rel=0.02)


def realistic_bytes(light):
    top = np.maximum(light.max(-1), 1e-9)
    exponent = np.ceil(np.log2(top)).astype(int)
    rgb = np.clip(light / np.exp2(exponent)[..., None] * 256, 0, 255).astype(np.uint8)
    return np.dstack([rgb, np.where(light.max(-1) > 0, exponent + 128, 0).astype(np.uint8)])


@pytest.mark.parametrize("content", [b"", b"not a picture", b"#?RADIANCE\n\n-Y 9 +X 9\nshort"])
def test_a_broken_picture_names_itself(tmp_path, content):
    path = tmp_path / "broken.hdr"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="broken.hdr"):
        realistic.read_hdr(path)


# --- shapes under it ------------------------------------------------------------------


@gpu
def test_polished_metal_has_a_smaller_and_brighter_highlight_than_rough_metal():
    toward_viewer = (0, 0, -1)
    polished = scene(sphere(1, 0.15), light=toward_viewer) - scene(sphere(1, 0.15))
    rough = scene(sphere(1, 0.6), light=toward_viewer) - scene(sphere(1, 0.6))
    assert polished.max() > rough.max() + 20
    wide = [(np.sum(p[..., 0] > p.max() / 2)) for p in (polished, rough)]
    assert wide[0] * 3 < wide[1]


@gpu
def test_the_room_lights_a_shape_with_no_light_and_from_its_own_side(tmp_path):
    room = np.full((64, 128, 3), 0.01)
    # +x is a quarter past the middle: half the picture is one side of the room.
    room[:, 32:96] = (4.0, 0.2, 0.2)
    path = write_hdr(tmp_path / "red_right.hdr", room)
    frame = scene(sphere(rough=1.0), environment=path)
    left, right = frame[60, 55], frame[60, 105]
    assert right[0] > left[0] + 60
    assert right[0] > right[1] + 60  # and it is red


@gpu
def test_what_is_up_in_the_room_lights_the_top(tmp_path):
    room = np.full((64, 128, 3), 0.01)
    room[:20] = 4.0
    frame = scene(sphere(rough=1.0), environment=write_hdr(tmp_path / "sky.hdr", room))
    assert frame[35, 80, 0] > frame[85, 80, 0] + 60


@gpu
def test_metal_tints_what_it_mirrors_and_black_paint_does_not():
    def brightest(metal, color):
        frame = scene(sphere(metal, 0.1, color))
        return frame.reshape(-1, 3)[frame.sum(-1).argmax()]

    gold, paint = brightest(1, (255, 150, 30)), brightest(0, 0)
    assert gold[0] - gold[2] > 60
    assert paint[2] > paint[0]  # the brightest it mirrors is the cool lamp, still cool


@gpu
def test_a_mesh_and_a_bulk_call_are_lit_as_the_single_shape():
    def one():
        kiln.fill(200, 90, 40)
        kiln.material(1, 0.3)
        kiln.box(70)

    def many():
        kiln.fill(200, 90, 40)
        kiln.material(1, 0.3)
        kiln.boxes([[0, 0, 0]], 70)

    corners = 35.0 * np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    front = kiln.Mesh(vertices=corners, indices=[0, 1, 2, 0, 2, 3])

    def mesh():
        kiln.tint(200, 90, 40)
        kiln.material(1, 0.3)
        front.draw()

    light = (0.2, -0.3, -1)
    single = scene(one, light=light)
    assert np.array_equal(single, scene(many, light=light))
    assert np.abs(single - scene(mesh, light=light))[40:80, 60:100].max() <= 2


@gpu
def test_without_an_environment_a_material_changes_nothing():
    light = (0.3, -1, -0.5)
    plain = scene(lambda: kiln.sphere(60), environment=None, light=light)
    made = scene(sphere(1, 0.1, 255), environment=None, light=light)
    default = scene(sphere(color=255), environment=None, light=light)
    assert np.array_equal(made, default)
    assert plain.any()


@gpu
def test_the_environment_and_the_material_are_part_of_the_style():
    seen = []

    def draw():
        with kiln.style():
            kiln.environment("studio")
            kiln.material(metal=2, rough=-1)
            seen.append(kiln.current_style())
        seen.append(kiln.current_style())
        with pytest.raises(ValueError, match="finite"):
            kiln.material(rough=float("nan"))
        with pytest.raises(OSError):
            kiln.environment("missing.hdr")
        kiln.style(environment="studio", surface=seen[0].surface)
        seen.append(kiln.current_style())

    render(draw)
    inside, after, again = seen
    assert (inside.environment, inside.surface) == ("studio", (1.0, 0.0))
    assert (after.environment, after.surface) == (None, (0.0, 0.5))
    assert (again.environment, again.surface) == ("studio", (1.0, 0.0))
