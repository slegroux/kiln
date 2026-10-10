"""Mesh and Vbo attributes: normals, vec3 positions and named attributes reach raw shaders."""

import struct
import warnings

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.testing import render_frames

gpu = pytest.mark.gpu

LIGHT = np.array([-0.4, -0.5, 0.75]) / np.linalg.norm([-0.4, -0.5, 0.75])

NORMAL_VERT = """
in vec3 position;
in vec3 normal;
uniform mat4 modelViewProjectionMatrix;
out vec3 v_normal;
void main() {
    v_normal = normal;
    gl_Position = modelViewProjectionMatrix * vec4(position.xy, 0.0, 1.0);
}
"""
NORMAL_FRAG = """
in vec3 v_normal;
uniform vec3 light;
out vec4 c;
void main() {
    float d = max(dot(normalize(v_normal), light), 0.0);
    c = vec4(vec3(d), 1.0);
}
"""


class Sketch(kiln.App):
    def __init__(self, fn, setup=None):
        self.fn = fn
        self._setup = setup

    def setup(self):
        if self._setup:
            self._setup(self)

    def draw(self):
        kiln.background(0)
        self.renderer = _state.renderer
        self.fn(self)


def render(fn, setup=None, size=(64, 64), frames=1):
    app = Sketch(fn, setup)
    return render_frames(app, frames=frames, size=size), app


def heightfield(cells=8, size=64):
    """A (cells + 1)^2 grid over size x size with z = h(x, y), its normals and triangles."""
    t = np.linspace(0, size, cells + 1)
    x, y = np.meshgrid(t, t)  # y rows, x columns
    z = 6 * np.sin(x / 9) * np.cos(y / 7)
    dzdx = 6 / 9 * np.cos(x / 9) * np.cos(y / 7)
    dzdy = -6 / 7 * np.sin(x / 9) * np.sin(y / 7)
    normals = np.stack((-dzdx, -dzdy, np.ones_like(z)), -1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    vertices = np.stack((x, y, z), -1).reshape(-1, 3)
    k = cells + 1
    a = (np.arange(cells)[:, None] * k + np.arange(cells)[None, :]).ravel()  # row j, column i
    b, c, d = a + 1, a + k + 1, a + k
    indices = np.stack((a, b, c, a, c, d), 1).ravel()
    return vertices, normals.reshape(-1, 3), indices


def shaded_reference(cells=8, size=64):
    """numpy: each pixel centre's interpolated normal (as the GPU does), normalised, dot light."""
    _, normals, _ = heightfield(cells, size)
    k = cells + 1
    n = normals.reshape(k, k, 3)
    step = size / cells
    p = (np.arange(size) + 0.5) / step
    py, px = np.meshgrid(p, p, indexing="ij")
    j, i = np.floor(py).astype(int), np.floor(px).astype(int)
    v, u = (py - j)[..., None], (px - i)[..., None]
    na, nb, nc, nd = n[j, i], n[j, i + 1], n[j + 1, i + 1], n[j + 1, i]
    upper = (1 - u) * na + (u - v) * nb + v * nc  # triangle a b c: u >= v
    lower = (1 - v) * na + u * nc + (v - u) * nd  # triangle a c d: v >= u
    normal = np.where(u >= v, upper, lower)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.rint(np.clip(normal @ LIGHT, 0, 1) * 255).astype(int)


# --- The gate: normals reach a raw shader -----------------------------------------------


@gpu
@pytest.mark.parametrize("source", ["mesh", "vbo"])
def test_per_vertex_normals_shade_by_dot_normal_light_as_numpy_does(source):
    vertices, normals, indices = heightfield()

    def setup(app):
        app.shader = kiln.Shader(vertex=NORMAL_VERT, fragment=NORMAL_FRAG)
        app.shader["light"] = LIGHT
        if source == "mesh":
            app.geometry = kiln.Mesh(vertices=vertices, normals=normals, indices=indices)
        else:
            app.geometry = kiln.Vbo(vertices=vertices, normals=normals, indices=indices)

    def draw(app):
        with app.shader:
            app.geometry.draw()

    pixels, _ = render(draw, setup)
    expected = shaded_reference()
    assert np.abs(pixels[..., 0].astype(int) - expected).max() <= 1
    assert expected.min() < 150 < expected.max()  # the light really varies over the surface


@gpu
def test_without_normals_the_shader_reads_the_constant_0_0_1():
    vertices, _, indices = heightfield()

    def setup(app):
        app.shader = kiln.Shader(vertex=NORMAL_VERT, fragment=NORMAL_FRAG)
        app.shader["light"] = LIGHT
        app.vbo = kiln.Vbo(vertices=vertices, indices=indices)

    def draw(app):
        with app.shader:
            app.vbo.draw()

    pixels, _ = render(draw, setup)
    assert np.abs(pixels[..., 0].astype(int) - round(LIGHT[2] * 255)).max() <= 1


# --- Named attributes ---------------------------------------------------------------------

POINTS_VERT = """
in vec4 position;
in float age;
in vec2 drift;
in vec3 tint;
in int id;
uniform mat4 modelViewProjectionMatrix;
uniform int which;
out vec3 v;
void main() {
    v = which == 0 ? vec3(age, drift.y, tint.z) : vec3(float(id) / 255.0, position.z, drift.x);
    gl_Position = modelViewProjectionMatrix * vec4(position.xy, 0.0, 1.0);
    gl_PointSize = 1.0;
}
"""
POINTS_FRAG = "in vec3 v;\nout vec4 c;\nvoid main() { c = vec4(v, 1.0); }"


def point_grid(n=16):
    """n * n points at the centres of every other pixel, and random attributes for them."""
    ij = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2)
    rng = np.random.default_rng(12)
    xyz = np.column_stack((2 * ij[:, 1] + 0.5, 2 * ij[:, 0] + 0.5, rng.uniform(0, 1, n * n)))
    attributes = {
        "age": rng.uniform(0, 1, n * n),  # (n,): one component
        "drift": rng.uniform(0, 1, (n * n, 2)),
        "tint": rng.uniform(0, 1, (n * n, 3)),
        "id": rng.integers(0, 256, n * n),  # int64 -> int32, read as `in int`
    }
    return ij, xyz, attributes


@gpu
@pytest.mark.parametrize("source", ["mesh", "vbo", "set_attribute_data"])
def test_named_attributes_reach_the_shader_by_name_with_their_components_and_dtypes(source):
    ij, xyz, attributes = point_grid()

    def setup(app):
        app.shader = kiln.Shader(vertex=POINTS_VERT, fragment=POINTS_FRAG)
        points = kiln.PrimitiveMode.POINTS
        if source == "mesh":
            app.geometry = kiln.Mesh(vertices=xyz, mode=points)
            for name, data in attributes.items():
                app.geometry.set_attribute(name, data)
        elif source == "vbo":
            app.geometry = kiln.Vbo(vertices=xyz, attributes=attributes, mode=points)
        else:
            app.geometry = kiln.Vbo(vertices=xyz, mode=points)
            for name, data in attributes.items():
                app.geometry.set_attribute_data(name, data)

    frames = []

    def draw(app):
        app.shader["which"] = app.frame
        with app.shader:
            app.geometry.draw()

    def run(which):
        def fn(app):
            app.frame = which
            draw(app)

        pixels, _ = render(fn, setup)
        frames.append(pixels[2 * ij[:, 0], 2 * ij[:, 1], :3].astype(int))

    run(0)
    run(1)
    a = attributes
    want0 = np.column_stack((a["age"], a["drift"][:, 1], a["tint"][:, 2]))
    want1 = np.column_stack((a["id"] / 255, xyz[:, 2], a["drift"][:, 0]))
    assert np.abs(frames[0] - np.rint(want0 * 255)).max() <= 1
    assert np.abs(frames[1] - np.rint(want1 * 255)).max() <= 1  # z reaches the shader too


@gpu
def test_vbo_of_a_mesh_carries_its_normals_and_attributes_and_built_in_drawing_ignores_them():
    vertices, normals, indices = heightfield()
    ages = np.linspace(0, 1, len(vertices))

    def setup(app):
        app.mesh = kiln.Mesh(vertices=vertices, normals=normals, indices=indices)
        app.mesh.set_attribute("age", ages)
        app.vbo = kiln.Vbo(app.mesh)
        app.plain = kiln.Vbo(vertices=vertices, indices=indices)

    seen = {}

    def draw(app):
        seen["normals"] = app.vbo.has_normals()
        seen["age"] = app.vbo.has_attribute("age")
        seen["names"] = app.vbo.get_attribute_names()
        kiln.set_color(200, 120, 40)
        app.vbo.draw()

    def draw_plain(app):
        kiln.set_color(200, 120, 40)
        app.plain.draw()

    with_attributes, _ = render(draw, setup)
    plain, _ = render(draw_plain, setup)
    assert seen == {"normals": True, "age": True, "names": ["age"]}
    assert np.array_equal(with_attributes, plain)


@gpu
def test_an_attribute_the_shader_doesnt_read_warns_once():
    vertices, normals, indices = heightfield()

    def setup(app):
        app.shader = kiln.Shader(vertex=NORMAL_VERT, fragment=NORMAL_FRAG)
        app.shader["light"] = LIGHT
        app.mesh = kiln.Mesh(vertices=vertices, normals=normals, indices=indices)
        app.mesh.set_attribute("age", np.zeros(len(vertices)))

    def draw(app):
        with app.shader:
            app.mesh.draw()
            app.mesh.draw()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render(draw, setup, frames=3)
    about_age = [w for w in caught if "age" in str(w.message)]
    assert len(about_age) == 1
    assert "doesn't read" in str(about_age[0].message)


@gpu
def test_a_declared_attribute_the_vbo_lacks_or_mistypes_raises_at_the_draw():
    _, xyz, attributes = point_grid(4)
    errors = []

    def setup(app):
        app.shader = kiln.Shader(vertex=POINTS_VERT, fragment=POINTS_FRAG)
        partial = {k: v for k, v in attributes.items() if k != "tint"}
        app.missing = kiln.Vbo(vertices=xyz, attributes=partial, mode=kiln.PrimitiveMode.POINTS)
        wrong = {**attributes, "drift": attributes["tint"]}  # 3 components for a vec2
        app.wrong = kiln.Vbo(vertices=xyz, attributes=wrong, mode=kiln.PrimitiveMode.POINTS)
        floats = {**attributes, "id": attributes["id"].astype(np.float32)}  # floats for an int
        app.floats = kiln.Vbo(vertices=xyz, attributes=floats, mode=kiln.PrimitiveMode.POINTS)
        app.short = kiln.Vbo(
            vertices=xyz,
            attributes={**attributes, "age": attributes["age"][:-1]},
            mode=kiln.PrimitiveMode.POINTS,
        )

    def draw(app):
        with app.shader:
            for vbo in (app.missing, app.wrong, app.floats, app.short):
                with pytest.raises(ValueError) as caught:
                    vbo.draw()
                errors.append(str(caught.value))

    render(draw, setup)
    assert "in vec3 tint" in errors[0] and "set_attribute" in errors[0]
    assert "the Vbo has no tint" in errors[0]
    assert "drift" in errors[1] and "vec2" in errors[1] and "3 components" in errors[1]
    assert "id" in errors[2] and "int" in errors[2] and "float" in errors[2]
    assert "15 age values for 16 vertices" in errors[3]


UPDATE_VERT = """
in vec4 position;
in vec3 normal;
in float age;
uniform mat4 modelViewProjectionMatrix;
out vec3 v;
void main() {
    v = vec3(age, normal.z, 0.0);
    gl_Position = modelViewProjectionMatrix * vec4(position.xy, 0.0, 1.0);
    gl_PointSize = 1.0;
}
"""


@gpu
def test_normals_and_attributes_update_in_place_and_can_be_replaced():
    _, xyz, _ = point_grid(4)  # 16 points on every other pixel of the top-left 8x8
    seen = {}

    def setup(app):
        app.shader = kiln.Shader(vertex=UPDATE_VERT, fragment=POINTS_FRAG)
        app.vbo = kiln.Vbo(vertices=xyz, mode=kiln.PrimitiveMode.POINTS)
        app.vbo.set_normal_data(np.tile((0.0, 0.0, 0.2), (16, 1)))
        app.vbo.set_attribute("age", np.full(16, 0.1))
        app.vbo.set_attribute("spare", np.zeros((16, 2), np.int32))

    def draw(app):
        seen["before"] = app.vbo.uploads
        app.vbo.update_attribute_data("age", [0.9, 0.9], offset=2)
        app.vbo.update_normal_data([(0.0, 0.0, 0.6)], offset=5)
        with pytest.raises(ValueError, match="holds 1f values, not 2f"):
            app.vbo.update_attribute_data("age", np.zeros((1, 2)))
        with pytest.raises(ValueError, match="has no nope"):
            app.vbo.update_attribute_data("nope", [1.0])
        with pytest.raises(ValueError, match=r"\[15, 17\) is outside the Vbo's 16 age"):
            app.vbo.update_attribute_data("age", [1.0, 1.0], offset=15)
        seen["uploads"] = app.vbo.uploads
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "spare" isn't read
            with app.shader:
                app.vbo.draw()

    pixels, _ = render(draw, setup)
    values = pixels[1:8:2, 1:8:2, :2].reshape(16, 2).astype(int)  # rows of the 4 x 4 grid
    pixels = pixels[0:8:2, 0:8:2, :2].reshape(16, 2).astype(int)
    age = np.full(16, 0.1)
    age[2:4] = 0.9
    normal_z = np.full(16, 0.2)
    normal_z[5] = 0.6
    assert values.max() == 0  # nothing between the points
    assert np.abs(pixels - np.rint(np.column_stack((age, normal_z)) * 255)).max() <= 1
    assert seen["uploads"] == seen["before"] + 2  # each update is one write

    # Replacing an attribute with another type keeps the rest, and the shader then refuses it.
    errors = []

    def replace(app):
        app.vbo.set_attribute("age", np.ones((16, 2)))
        assert app.vbo.has_normals() and app.vbo.get_attribute_names() == ["age", "spare"]
        with app.shader, pytest.raises(ValueError, match="has 2 components") as caught:
            app.vbo.draw()
        errors.append(caught)

    render(replace, setup)
    assert errors


@gpu
def test_attribute_errors_name_the_mesh_when_a_mesh_is_drawn():
    _, xyz, attributes = point_grid(4)
    errors = []

    def setup(app):
        app.shader = kiln.Shader(vertex=POINTS_VERT, fragment=POINTS_FRAG)
        points = kiln.PrimitiveMode.POINTS
        partial = {k: v for k, v in attributes.items() if k != "tint"}
        app.missing = kiln.Mesh(vertices=xyz, attributes=partial, mode=points)
        wrong = {**attributes, "drift": attributes["tint"]}
        app.wrong = kiln.Mesh(vertices=xyz, attributes=wrong, mode=points)

    def draw(app):
        with app.shader:
            for mesh in (app.missing, app.wrong):
                with pytest.raises(ValueError) as caught:
                    mesh.draw()
                errors.append(str(caught.value))

    render(draw, setup)
    assert "the Mesh has no tint" in errors[0] and "Vbo" not in errors[0]
    assert "the Mesh's drift has 3 components" in errors[1]


# --- Locations (no GL) ---------------------------------------------------------------------


def test_named_inputs_take_locations_from_4_in_declaration_order():
    vertex = """
    in vec4 position;
    in float age;
    layout(location = 9) in vec2 drift;
    in vec3 tint;
    in vec4 normal_map;
    in vec3 normal;
    void main() { gl_Position = position + vec4(age, drift, tint.x + normal_map.x + normal.x); }
    """
    shader = kiln.Shader(vertex=vertex, fragment=POINTS_FRAG.replace("in vec3 v;", "vec3 v;"))
    program = shader._program
    assert program.attributes == {
        "position": 0,
        "age": 4,
        "drift": 9,
        "tint": 5,
        "normal_map": 6,
        "normal": 2,
    }
    source = program.vertex_source
    assert "layout(location = 4) in float age;" in source
    assert "layout(location = 5) in vec3 tint;" in source


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        ("layout(location = 2) in float age;", "location 4 or above"),
        ("in mat4 pose;", "float, vec2, vec3, vec4"),
        ("in float gl_thing;", "gl_"),
        (
            "layout(location = 4) in float age;\nlayout(location = 4) in float other;",
            "location 4 is taken",
        ),
        ("\n".join(f"in float a{i};" for i in range(13)), "at most 12"),
        ("in float w[2];", r"line 2: .*w\[2\].*array"),
        ("in vec2[3] w;", r"line 2: .*array"),
        ("layout(location = 5) in highp float w [4];", r"line 2: .*array"),
    ],
)
def test_named_inputs_that_cant_be_bound_raise_on_their_line(declaration, message):
    vertex = f"in vec4 position;\n{declaration}\nvoid main() {{ gl_Position = position; }}"
    with pytest.raises(kiln.ShaderError, match=message):
        kiln.Shader(vertex=vertex, fragment=POINTS_FRAG.replace("in vec3 v;", "vec3 v;"))


# --- Mesh and Vbo data (no GL) -----------------------------------------------------------


def test_mesh_normals_and_attributes_have_builders_setters_and_getters():
    mesh = kiln.Mesh(vertices=[(0, 0), (1, 0), (0, 1)], normals=[(0, 0, 1)] * 3)
    assert mesh.has_normals() and mesh.get_normals().shape == (3, 3)
    mesh.add_vertex(1, 1)
    mesh.add_normal(0, 1, 0)
    mesh.add_normals([(1, 0, 0)])
    assert mesh.get_normals().dtype == np.float32 and len(mesh.get_normals()) == 5
    mesh.set_normals(np.ones((4, 3)))
    assert mesh.get_normals().tolist() == [[1, 1, 1]] * 4
    mesh.set_attribute("age", [0.0, 0.5, 1.0, 0.25])
    mesh.set_attribute("id", np.arange(4, dtype=np.uint8))
    mesh.set_attribute("pose", np.zeros((4, 4)))
    assert mesh.has_attribute("age") and not mesh.has_attribute("nope")
    assert mesh.get_attribute_names() == ["age", "id", "pose"]
    assert mesh.get_attribute("age").dtype == np.float32
    assert mesh.get_attribute("id").dtype == np.uint32
    assert mesh.get_attribute("pose").shape == (4, 4)
    mesh.clear()
    assert not mesh.has_normals() and mesh.get_attribute_names() == []
    assert kiln.Mesh(attributes={"age": [1.0]}).has_attribute("age")


@pytest.mark.parametrize(
    ("name", "data", "error", "message"),
    [
        ("normal", [1.0], ValueError, "set_normals"),
        ("color", [1.0], ValueError, "set_colors"),
        ("2fast", [1.0], ValueError, "GLSL name"),
        ("gl_age", [1.0], ValueError, "gl_"),
        ("kiln_age", [1.0], ValueError, "kiln_"),
        ("age", np.zeros((2, 5)), ValueError, "1 to 4 components"),
        ("age", np.zeros((2, 2, 2)), ValueError, "1 to 4 components"),
        ("age", [True, False], TypeError, "bool"),
        ("age", ["a", "b"], TypeError, "numbers"),
        ("age", [2**40], ValueError, "int32"),
    ],
)
def test_bad_attributes_are_refused_before_anything_changes(name, data, error, message):
    mesh = kiln.Mesh(vertices=[(0, 0), (1, 0)])
    with pytest.raises(error, match=message):
        mesh.set_attribute(name, data)
    assert mesh.get_attribute_names() == []
    with pytest.raises(error, match=message):
        kiln.Vbo(attributes={name: data})


def test_vbo_set_mesh_keeps_its_attribute_formats_when_it_fails():
    vbo = kiln.Vbo()
    mesh = kiln.Mesh(vertices=[(0, 0), (1, 0)], attributes={"age": [1.0, 2.0]})
    with pytest.raises(RuntimeError, match="running App"):
        vbo.set_mesh(mesh)  # no App: it fails after reading the mesh's attributes
    assert vbo._formats == {}


def test_normals_need_three_components():
    with pytest.raises(ValueError, match=r"normals needs an \(n, 3\) array"):
        kiln.Mesh(normals=[(0, 1)])


# --- Loading .obj and .ply ---------------------------------------------------------------

OBJ = """# a unit quad, two ways of writing faces
o quad
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0.5
vt 0 1
vt 1 1
vt 1 0
vt 0 0
vn 0 0 1
usemtl none
s off
f 1/1/1 2/2/1 3/3/1 4/4/1
f -4//-1 -2//-1 -1//-1
"""


def test_obj_loads_positions_uv_normals_and_triangulated_faces(tmp_path):
    path = tmp_path / "quad.obj"
    path.write_text(OBJ)
    mesh = kiln.Mesh()
    assert mesh.load(path) is True
    vertices = mesh.get_vertices()
    # Corners with uv and without (the second face) are separate vertices.
    assert len(vertices) == 7 and mesh.get_num_indices() == 9
    triangles = vertices[mesh.get_indices()].reshape(-1, 3, 3)
    assert triangles[1].tolist() == [[0, 0, 0], [1, 1, 0], [0, 1, 0.5]]  # fan of the quad
    assert triangles[2].tolist() == [[0, 0, 0], [1, 1, 0], [0, 1, 0.5]]  # negative indices
    uv = mesh.get_tex_coords()
    assert uv[:4].tolist() == [[0, 0], [1, 0], [1, 1], [0, 1]]  # v flipped: 0 at the top
    assert mesh.get_normals().tolist() == [[0, 0, 1]] * 7
    assert mesh.mode == kiln.PrimitiveMode.TRIANGLES


PLY_VERTICES = [
    (0, 0, 0, 0, 0, 1, 255, 0, 0, 0.0, 1.0),
    (1, 0, 0, 0, 0, 1, 0, 255, 0, 1.0, 1.0),
    (1, 1, 0, 0, 0, 1, 0, 0, 255, 1.0, 0.0),
    (0, 1, 0.5, 0, 1, 0, 255, 255, 255, 0.0, 0.0),
]
PLY_HEADER = """ply
format {format} 1.0
comment made by test_mesh_attributes
element vertex 4
property float x
property float y
property float z
property float nx
property float ny
property float nz
property uchar red
property uchar green
property uchar blue
property float s
property float t
element face 2
property list uchar int vertex_indices
end_header
"""


def write_ply(path, format):
    header = PLY_HEADER.format(format=format).encode()
    faces = [(0, 1, 2, 3), (0, 2, 3)]
    if format == "ascii":
        rows = [" ".join(str(v) for v in vertex) for vertex in PLY_VERTICES]
        rows += [" ".join(str(i) for i in (len(f), *f)) for f in faces]
        path.write_bytes(header + ("\n".join(rows) + "\n").encode())
        return
    endian = "<" if format == "binary_little_endian" else ">"
    body = b"".join(struct.pack(endian + "6f3B2f", *vertex) for vertex in PLY_VERTICES)
    body += b"".join(struct.pack(f"{endian}B{len(f)}i", len(f), *f) for f in faces)
    path.write_bytes(header + body)


@pytest.mark.parametrize("format", ["ascii", "binary_little_endian"])
def test_ply_loads_positions_normals_colors_uv_and_faces(tmp_path, format):
    path = tmp_path / "quad.ply"
    write_ply(path, format)
    mesh = kiln.Mesh()
    assert mesh.load(str(path)) is True
    assert np.allclose(mesh.get_vertices(), [v[:3] for v in PLY_VERTICES])
    assert np.allclose(mesh.get_normals(), [v[3:6] for v in PLY_VERTICES])
    assert mesh.get_colors()[:, :3].tolist() == [list(v[6:9]) for v in PLY_VERTICES]
    assert mesh.get_colors()[:, 3].tolist() == [255] * 4
    assert np.allclose(mesh.get_tex_coords(), [(v[9], 1 - v[10]) for v in PLY_VERTICES])
    assert mesh.get_indices().tolist() == [0, 1, 2, 0, 2, 3, 0, 2, 3]


def test_unreadable_mesh_files_warn_and_leave_the_mesh_as_it_was(tmp_path):
    big = tmp_path / "big.ply"
    write_ply(big, "binary_big_endian")
    other = tmp_path / "mesh.stl"
    other.write_text("solid nothing")
    broken = tmp_path / "broken.obj"
    broken.write_text("v 0 0 0\nf 1 2 3\n")
    mesh = kiln.Mesh(vertices=[(1, 2)])
    for path, message in (
        (big, "binary_big_endian"),
        (other, ".obj or .ply"),
        (broken, "index 2"),
        (tmp_path / "missing.obj", "No such file"),
    ):
        with pytest.warns(RuntimeWarning, match=message):
            assert mesh.load(path) is False
    assert mesh.get_vertices().tolist() == [[1, 2, 0]]


def load_text(tmp_path, name, text):
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    mesh = kiln.Mesh()
    assert mesh.load(path) is True
    return mesh


def test_obj_without_faces_is_a_point_cloud(tmp_path):
    mesh = load_text(tmp_path, "cloud.obj", "v 0 0 0\nv 1 0 0\nv 0 1 2\nvn 0 0 1\n")
    assert mesh.get_vertices().tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 2]]
    assert not mesh.has_indices()
    assert mesh.mode == kiln.PrimitiveMode.POINTS  # drawn as points, not as stray triangles


def test_ply_without_faces_is_a_point_cloud(tmp_path):
    header = (
        "ply\nformat ascii 1.0\nelement vertex 3\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    mesh = load_text(tmp_path, "cloud.ply", header + "0 0 0\n1 0 0\n0 1 2\n")
    assert len(mesh.get_vertices()) == 3
    assert mesh.mode == kiln.PrimitiveMode.POINTS


def test_obj_corners_without_uv_read_zeros_unflipped(tmp_path):
    mesh = load_text(tmp_path, "uv.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.25 0.25\nf 1/1 2 3\n")
    assert mesh.get_tex_coords().tolist() == [[0.25, 0.75], [0, 0], [0, 0]]


def test_obj_inline_comments_are_ignored(tmp_path):
    text = "v 0 0 0 # origin\nv 1 0 0#x\nv 0 1 0\nvt 0 1 # top\nf 1/1 2/1 3/1 # a triangle\n"
    mesh = load_text(tmp_path, "comments.obj", text)
    assert mesh.get_vertices().tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert mesh.get_indices().tolist() == [0, 1, 2]


@pytest.mark.parametrize("kind", ["float", "float32", "double", "float64"])
def test_ply_float_colours_are_0_to_1(tmp_path, kind):
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"property {kind} red\nproperty {kind} green\nproperty {kind} blue\nend_header\n"
    )
    code = "d" if kind in ("double", "float64") else "f"
    body = struct.pack("<3f", 1, 2, 3) + struct.pack(f"<3{code}", 1.0, 0.5, 0.0)
    mesh = load_text(tmp_path, "colours.ply", header.encode() + body)
    assert np.allclose(mesh.get_colors(), [(255, 127.5, 0, 255)])


TRUNCATED_PLY_HEADER = (
    "ply\nformat {format} 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
    "property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
)


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("two_coordinates.obj", "v 0 0\nv 1 0\nv 0 1\nf 1 2 3\n"),
        ("short_vn.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 1\nf 1//1 2//1 3//1\n"),
        ("bare_vt.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt\nf 1/1 2/1 3/1\n"),
        (
            "ascii_faces.ply",
            TRUNCATED_PLY_HEADER.format(format="ascii") + "0 0 0\n1 0 0\n0 1 0\n3 0 1",
        ),
        (
            "ascii_vertices.ply",
            TRUNCATED_PLY_HEADER.format(format="ascii") + "0 0 0\n1 0",
        ),
        (
            "binary_faces.ply",
            TRUNCATED_PLY_HEADER.format(format="binary_little_endian").encode()
            + struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
            + struct.pack("<Bi", 3, 0),
        ),
        (
            "binary_vertices.ply",
            TRUNCATED_PLY_HEADER.format(format="binary_little_endian").encode()
            + struct.pack("<5f", 0, 0, 0, 1, 0),
        ),
        ("no_count.ply", "ply\nformat ascii 1.0\nelement vertex\nend_header\n"),
        ("short_property.ply", "ply\nformat ascii 1.0\nelement vertex 1\nproperty x\nend_header\n"),
        (
            "unknown_type.ply",
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty foo x\nend_header\n1\n",
        ),
        ("garbage.obj", bytes(range(256)) * 4),
        ("garbage.ply", bytes(range(256)) * 4),
        ("garbage_header.ply", b"ply\n" + bytes(range(256)) + b"\nend_header\n" + bytes(64)),
    ],
)
def test_malformed_mesh_files_return_false_with_a_warning(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    mesh = kiln.Mesh(vertices=[(1, 2)])
    with pytest.warns(RuntimeWarning, match="Mesh.load"):
        assert mesh.load(path) is False
    assert mesh.get_vertices().tolist() == [[1, 2, 0]]
