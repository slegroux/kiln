"""kiln.Model and its glTF reader: triangles, placement, materials, pictures and bad files."""

import base64
import io
import json
import struct

import numpy as np
import pytest
from PIL import Image as PILImage

import kiln
import kiln.testing
from kiln import _state
from kiln.graphics import gltf

gpu = pytest.mark.gpu

SQUARE = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
FACING = np.array([[0, 0, 1]] * 4, np.float32)
UVS = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
TWO = np.array([0, 1, 2, 0, 2, 3], np.uint16)


class Maker:
    """Builds a small glTF file in memory."""

    def __init__(self):
        self.data = b""
        self.json = {
            "asset": {"version": "2.0"},
            "accessors": [],
            "bufferViews": [],
            "meshes": [],
            "nodes": [],
            "materials": [],
        }

    def view(self, data):
        self.data += b"\0" * (-len(self.data) % 4)
        self.json["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(data)}
        )
        self.data += data
        return len(self.json["bufferViews"]) - 1

    def array(self, values, **more):
        kinds = {"f4": 5126, "u2": 5123, "u1": 5121, "u4": 5125}
        width = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[
            1 if values.ndim == 1 else values.shape[1]
        ]
        self.json["accessors"].append(
            {
                "bufferView": self.view(values.tobytes()),
                "componentType": kinds[values.dtype.str[1:]],
                "count": len(values),
                "type": width,
                **more,
            }
        )
        return len(self.json["accessors"]) - 1

    def square(self, material=None, normals=True, **node):
        attributes = {"POSITION": self.array(SQUARE), "TEXCOORD_0": self.array(UVS)}
        if normals:
            attributes["NORMAL"] = self.array(FACING)
        primitive = {"attributes": attributes, "indices": self.array(TWO)}
        if material is not None:
            self.json["materials"].append(material)
            primitive["material"] = len(self.json["materials"]) - 1
        self.json["meshes"].append({"primitives": [primitive]})
        self.json["nodes"].append({"mesh": len(self.json["meshes"]) - 1, **node})
        return self

    def picture(self, pixels):
        """Adds a picture and returns the use of it a material holds."""
        out = io.BytesIO()
        PILImage.fromarray(np.asarray(pixels, np.uint8)).save(out, "PNG")
        images = self.json.setdefault("images", [])
        images.append({"bufferView": self.view(out.getvalue()), "mimeType": "image/png"})
        self.json.setdefault("textures", []).append({"source": len(images) - 1})
        return {"index": len(images) - 1}

    def glb(self, path):
        self.json["buffers"] = [{"byteLength": len(self.data)}]
        text = json.dumps(self.json).encode()
        text += b" " * (-len(text) % 4)
        data = self.data + b"\0" * (-len(self.data) % 4)
        body = struct.pack("<I4s", len(text), b"JSON") + text
        body += struct.pack("<I4s", len(data), b"BIN\0") + data
        path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
        return path


# --- the reader -----------------------------------------------------------------------


def test_a_square_with_its_material(tmp_path):
    look = {"baseColorFactor": [1, 0.5, 0, 0.3], "metallicFactor": 0.25, "roughnessFactor": 0.75}
    path = Maker().square({"pbrMetallicRoughness": look}).glb(tmp_path / "a.glb")
    (part,) = gltf.read(path)
    np.testing.assert_allclose(part.vertices, SQUARE)
    np.testing.assert_allclose(part.normals, FACING)
    np.testing.assert_allclose(part.tex_coords, UVS)
    np.testing.assert_array_equal(part.indices, TWO)
    # Colours are light in the file and as screens store them in Kiln; an opaque one is solid.
    assert part.color == pytest.approx((1, 0.5 ** (1 / 2.2), 0, 1))
    assert (part.metal, part.rough) == (0.25, 0.75)
    assert part.picture is part.rough_picture is part.bump_picture is None


def test_a_gltf_file_with_its_data_beside_it_or_inside(tmp_path):
    maker = Maker().square()
    (tmp_path / "my data.bin").write_bytes(maker.data)
    inside = "data:application/octet-stream;base64," + base64.b64encode(maker.data).decode()
    for uri in ("my%20data.bin", inside):
        maker.json["buffers"] = [{"byteLength": len(maker.data), "uri": uri}]
        path = tmp_path / "a.gltf"
        path.write_text(json.dumps(maker.json))
        np.testing.assert_allclose(gltf.read(path)[0].vertices, SQUARE)


def test_nodes_place_turn_and_mirror_their_meshes(tmp_path):
    half = np.sqrt(0.5)
    maker = Maker().square(rotation=[0, half, 0, half], scale=[2, 1, 1])  # x goes to -z
    maker.json["nodes"].append({"children": [0], "translation": [10, 0, 0], "name": "arm"})
    maker.json.update(scenes=[{"nodes": [1]}], scene=0)
    path = maker.glb(tmp_path / "a.glb")
    (part,) = gltf.read(path)
    expected = np.stack([10 + SQUARE[:, 2], SQUARE[:, 1], -2 * SQUARE[:, 0]], 1)
    np.testing.assert_allclose(part.vertices, expected, atol=1e-6)
    np.testing.assert_allclose(part.normals, [[1, 0, 0]] * 4, atol=1e-6)
    # By name, the same thing at the origin.
    np.testing.assert_allclose(gltf.read(path, "arm")[0].vertices, expected - [10, 0, 0], atol=1e-6)
    # A mirrored node keeps its triangles facing the way their normals do.
    (part,) = gltf.read(Maker().square(scale=[-1, 1, 1]).glb(path))
    a, b, c = part.vertices[part.indices[:3]]
    assert np.cross(b - a, c - a) @ part.normals[0] > 0


def test_a_mesh_without_normals_gets_flat_ones(tmp_path):
    (part,) = gltf.read(Maker().square(normals=False).glb(tmp_path / "a.glb"))
    assert len(part.vertices) == 6
    np.testing.assert_allclose(part.normals, [[0, 0, 1]] * 6)


@pytest.mark.parametrize("mode, order", [(5, [0, 1, 3, 2]), (6, [0, 1, 2, 3])])
def test_strips_and_fans_become_triangles_facing_the_same_way(tmp_path, mode, order):
    maker = Maker().square()
    primitive = maker.json["meshes"][0]["primitives"][0]
    primitive.update(mode=mode, indices=maker.array(np.array(order, np.uint16)))
    (part,) = gltf.read(maker.glb(tmp_path / "a.glb"))
    corners = part.vertices[part.indices].reshape(-1, 3, 3)
    assert len(corners) == 2
    assert (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2] > 0).all()


def test_parts_of_one_material_are_joined_and_colours_read(tmp_path):
    maker = Maker().square({}).square({}, translation=[5, 0, 0])
    first, second = (m["primitives"][0] for m in maker.json["meshes"])
    second["material"] = 0
    first["attributes"]["COLOR_0"] = maker.array(
        np.array([[255, 0, 0, 255]] * 4, np.uint8), normalized=True
    )
    (part,) = gltf.read(maker.glb(tmp_path / "a.glb"))
    assert len(part.vertices) == 8
    assert part.indices.max() == 7
    colors = np.sort(part.colors[:, 1])
    np.testing.assert_allclose(colors, [0] * 4 + [255] * 4)


def test_files_kiln_cannot_read_say_why(tmp_path):
    path = tmp_path / "a.glb"
    with pytest.raises(FileNotFoundError):
        gltf.read(path)
    with pytest.raises(ValueError, match=r"\.glb or \.gltf"):
        gltf.read(tmp_path / "a.obj")
    path.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="not a glTF model"):
        gltf.read(path)
    whole = Maker().square(name="king").glb(path).read_bytes()
    with pytest.raises(ValueError, match="no node 'queen'; its names are king"):
        gltf.read(path, "queen")
    path.write_bytes(whole[:-20])
    with pytest.raises(ValueError, match="cut short"):
        gltf.read(path)
    maker = Maker().square()
    maker.json["extensionsRequired"] = ["KHR_draco_mesh_compression"]
    with pytest.raises(ValueError, match="KHR_draco_mesh_compression"):
        gltf.read(maker.glb(path))
    maker = Maker().square()
    maker.json["accessors"][0]["count"] = 4000
    with pytest.raises(ValueError, match="cut short"):
        gltf.read(maker.glb(path))
    maker = Maker().square()
    maker.json["nodes"][0]["children"] = [0]
    maker.json["scenes"] = [{"nodes": [0]}]
    with pytest.raises(ValueError, match="hang from each other"):
        gltf.read(maker.glb(path))
    with pytest.raises(ValueError, match="no triangles"):
        gltf.read(Maker().glb(path))


# --- drawing --------------------------------------------------------------------------


def frame(path, environment=None, before=lambda: None, light: tuple | None = (0, 0, -1)):
    """The model filling the middle of a small frame."""

    class Sketch(kiln.App):
        def setup(self):
            self.camera = kiln.Camera(position=(0, 0, 4), fov=40, near=0.1, far=100)
            self.model = kiln.Model(path)

        def draw(self):
            kiln.background(0)
            kiln.environment(environment)
            if light is None:
                kiln.light(None)
            else:
                kiln.light(*light)
            before()
            with self.camera:
                self.model.draw()

    return kiln.testing.render_frames(Sketch(), frames=2, size=(80, 80))[..., :3].astype(int)


@gpu
def test_a_model_shows_its_colour_and_picture_the_right_way_up(tmp_path):
    maker = Maker()
    picture = np.zeros((32, 32, 3), np.uint8)
    picture[:16, :16] = (255, 0, 0)  # top left
    picture[16:, 16:] = (0, 255, 0)  # bottom right
    look = {"baseColorTexture": maker.picture(picture)}
    path = maker.square({"pbrMetallicRoughness": look}).glb(tmp_path / "a.glb")
    seen = frame(path, light=None)
    assert seen[28, 28, 0] > 200 and seen[28, 28, 1] < 30
    assert seen[52, 52, 1] > 200 and seen[52, 52, 0] < 30
    assert seen[28, 52].max() < 30
    tinted = frame(path, before=lambda: kiln.tint(128), light=None)
    assert tinted[28, 28, 0] == pytest.approx(seen[28, 28, 0] * 128 / 255, abs=6)


@gpu
def test_a_models_own_material_counts_under_an_environment_not_the_styles(tmp_path):
    def of(metal, rough):
        look = {"metallicFactor": metal, "roughnessFactor": rough}
        path = tmp_path / f"{metal}{rough}.glb"
        return Maker().square({"pbrMetallicRoughness": look}).glb(path)

    matt, metal = frame(of(0, 1), "studio"), frame(of(1, 0.2), "studio")
    assert np.abs(matt - metal).mean() > 5
    set_metal = frame(of(0, 1), "studio", before=lambda: kiln.material(1, 0.2))
    np.testing.assert_array_equal(matt, set_metal)


@gpu
def test_roughness_and_metal_pictures_vary_the_surface(tmp_path):
    def of(name, green=None, **factors):
        maker = Maker()
        look = {"metallicFactor": 1, **factors}
        if green is not None:
            pixels = np.full((16, 16, 3), 255, np.uint8)
            pixels[..., 1] = green
            look["metallicRoughnessTexture"] = maker.picture(pixels)
        return maker.square({"pbrMetallicRoughness": look}).glb(tmp_path / name)

    mapped = frame(of("a.glb", 51, roughnessFactor=1), "studio")
    plain = frame(of("b.glb", roughnessFactor=0.2), "studio")
    rough = frame(of("c.glb", roughnessFactor=1), "studio")
    assert np.abs(mapped - plain).max() <= 2
    assert np.abs(mapped - rough).mean() > 2


@gpu
def test_a_bump_map_leans_the_surface_towards_the_light(tmp_path):
    def of(name, x, y):
        maker = Maker()
        pixels = np.zeros((16, 16, 3), np.uint8)
        pixels[:] = np.round((np.array([x, y, np.sqrt(1 - x * x - y * y)]) * 0.5 + 0.5) * 255)
        look = {"metallicFactor": 0, "roughnessFactor": 1}
        material = {"pbrMetallicRoughness": look, "normalTexture": maker.picture(pixels)}
        return maker.square(material).glb(tmp_path / name)

    flat = of("flat.glb", 0, 0)
    for x, y, light in [(0.6, 0, (-1, 0, -1)), (0, 0.6, (0, -1, -1))]:  # from +x, then from +y
        level = frame(flat, "studio", light=light)[40, 40].mean()
        towards = frame(of("to.glb", x, y), "studio", light=light)[40, 40].mean()
        away = frame(of("from.glb", -x, -y), "studio", light=light)[40, 40].mean()
        assert towards > level + 3 > away + 6


@gpu
def test_a_model_draws_only_inside_a_camera_and_not_once_released(tmp_path):
    path = Maker().square().glb(tmp_path / "a.glb")
    seen = []

    class Sketch(kiln.App):
        def setup(self):
            self.camera, self.model = kiln.Camera(), kiln.Model(path)

        def draw(self):
            with pytest.raises(RuntimeError, match="with camera"):
                self.model.draw()
            self.model.release()
            with self.camera, pytest.raises(RuntimeError, match="released"):
                self.model.draw()
            seen.append(self.model.vertices.shape)

    kiln.testing.render_frames(Sketch(), frames=1, size=(32, 32))
    assert seen[0] == (4, 3)


# --- many copies ----------------------------------------------------------------------

PLACES = np.array([[-1.2, 0.4, 0], [0.3, -0.8, 0.5], [1.1, 0.7, -0.6]])
ANGLES = [0.4, 1.3, -2.0]
AXES = np.array([[0, 0, 1], [1, 0, 0], [1, 2, 3]]) / np.sqrt([[1], [1], [14]])
TURNS = np.concatenate(
    [np.cos(np.array(ANGLES) / 2)[:, None], AXES * np.sin(np.array(ANGLES) / 2)[:, None]], 1
)


def placed(draw, calls=None):
    """What ``draw`` draws under a tilted transform and a side light.

    ``calls`` is a list the frame's number of draw calls is added to.
    """

    class Sketch(kiln.App):
        def setup(self):
            self.camera = kiln.Camera(position=(0, 0, 6), fov=40, near=0.1, far=100)

        def draw(self):
            kiln.background(0)
            kiln.light(0.4, -0.5, -1)
            with self.camera:
                kiln.rotate(0.3, axis=(0, 1, 0))
                kiln.scale(0.9, 1.1, 1.0)
                draw()

        def exit(self):
            if calls is not None:
                calls.append(_state.renderer.draw_calls)

    return kiln.testing.render_frames(Sketch(), frames=2, size=(120, 120))[..., :3].astype(int)


def one_by_one(draw):
    for place, angle, axis in zip(PLACES, ANGLES, AXES, strict=True):
        with kiln.transform():
            kiln.translate(*place)
            kiln.rotate(angle, axis=tuple(axis))
            draw()


@gpu
def test_turned_boxes_match_transform_calls():
    def each():
        one_by_one(lambda: kiln.box(1, 0.5, 0.3))

    many = placed(lambda: kiln.boxes(PLACES, [[1, 0.5, 0.3]], turn=TURNS))
    assert many.max() > 100
    assert np.abs(many - placed(each)).max() <= 1
    # A quaternion's length does not matter; one for all of them is allowed.
    longer = placed(lambda: kiln.boxes(PLACES, [[1, 0.5, 0.3]], turn=3 * TURNS))
    assert np.abs(many - longer).max() <= 1
    still = placed(lambda: kiln.boxes(PLACES, 0.5))
    assert np.abs(still - placed(lambda: kiln.boxes(PLACES, 0.5, turn=(1, 0, 0, 0)))).max() <= 1


@gpu
def test_copies_of_a_model_match_transform_calls_in_one_draw_call(tmp_path):
    path = Maker().square(scale=[0.4, 0.3, 1]).glb(tmp_path / "a.glb")
    models, calls = [], []

    def model():
        if not models:
            models.append(kiln.Model(path))
        return models[0]

    many = placed(lambda: model().draw(PLACES, turn=TURNS), calls)
    models.clear()
    singly = placed(lambda: one_by_one(model().draw), calls)
    models.clear()
    assert many.max() > 100
    assert np.abs(many - singly).max() <= 1
    assert calls[1] - calls[0] == 2  # one draw call, not three
    placed(lambda: model().draw(np.empty((0, 3))))  # none is allowed


@gpu
@pytest.mark.parametrize(
    "turn, why", [(np.ones((2, 4)), "shape"), (np.ones(3), "shape"), ((0, 0, 0, 0), "zeros")]
)
def test_a_turn_that_is_not_a_quaternion_each_raises(turn, why):
    def draw():
        with pytest.raises(ValueError, match=why):
            kiln.boxes(PLACES, 1, turn=turn)

    placed(draw)
