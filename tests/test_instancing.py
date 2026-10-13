"""Instanced drawing: per-instance attributes, one draw call, stand-ins, rewrites without stalls."""

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

N = 4096
SIZE = (512, 512)

# A dreamfauna-shaped workload: 12 floats per creature, in six named attributes.
CREATURE_INPUTS = """
{kw} vec2 center;
{kw} float size;
{kw} float angle;
{kw} vec4 tint;
{kw} float phase;
{kw} vec3 shape;
"""
CREATURE_BODY = """
in vec4 position;                     // the creature's outline, in its own units
uniform mat4 modelViewProjectionMatrix;
out vec4 v_color;
void main() {
    int id = ID;
    vec2 p = position.xy * vec2(shape.x, 1.0);
    p.y += shape.y * sin(phase + p.x * 3.0);
    float c = cos(angle), s = sin(angle);
    p = mat2(c, s, -s, c) * p * size + center;
    float shade = 0.6 + 0.4 * fract(float(id) * 0.618034) * shape.z;
    v_color = vec4(tint.rgb * shade, tint.a);
    gl_Position = modelViewProjectionMatrix * vec4(p, 0.0, 1.0);
}
"""
COLOR_FRAG = "in vec4 v_color;\nout vec4 fragColor;\nvoid main() { fragColor = v_color; }"
INSTANCED_VERT = CREATURE_INPUTS.format(kw="in") + CREATURE_BODY.replace("ID", "gl_InstanceID")
UNIFORM_VERT = (
    CREATURE_INPUTS.format(kw="uniform")
    + "uniform int instance;\n"
    + CREATURE_BODY.replace("ID", "instance")
)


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


def creature_outline():
    """A fish-like outline, 9 vertices, as indexed triangles (a fan from its centre)."""
    t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    rim = np.column_stack((np.cos(t) * (1 + 0.4 * np.cos(t)), 0.5 * np.sin(t)))
    vertices = np.vstack(([0.0, 0.0], rim))
    indices = np.array([(0, 1 + i, 1 + (i + 1) % 8) for i in range(8)]).ravel()
    return vertices, indices


def creatures(n=N, seed=4):
    """Per-instance data: 12 floats each, in a 64 x 64 grid of cells over 512 x 512."""
    rng = np.random.default_rng(seed)
    cell = np.arange(n)
    return {
        "center": np.column_stack(((cell % 64) * 8 + 4, (cell // 64) * 8 + 4)).astype(float),
        "size": rng.uniform(2.0, 3.6, n),
        "angle": rng.uniform(0, 2 * np.pi, n),
        "tint": np.column_stack((rng.uniform(0.2, 1, (n, 3)), np.ones(n))),
        "phase": rng.uniform(0, 2 * np.pi, n),
        "shape": np.column_stack((rng.uniform(0.7, 1.3, n), rng.uniform(0, 0.3, n), np.ones(n))),
    }


def test_4096_instances_with_12_floats_each_draw_in_one_call_as_4096_single_draws_do():
    vertices, indices = creature_outline()
    data = creatures()
    assert sum(1 if a.ndim == 1 else a.shape[1] for a in data.values()) == 12

    def setup(app):
        app.instanced = kiln.Shader(vertex=INSTANCED_VERT, fragment=COLOR_FRAG)
        app.single = kiln.Shader(vertex=UNIFORM_VERT, fragment=COLOR_FRAG)
        app.vbo = kiln.Vbo(vertices=vertices, indices=indices, instance_attributes=data)
        app.shape = kiln.Vbo(vertices=vertices, indices=indices)

    def instanced(app):
        with app.instanced:
            app.vbo.draw()  # every instance: as many as the per-instance data has

    def reference(app):
        with app.single:
            for i in range(N):
                for name, values in data.items():
                    app.single[name] = values[i]
                app.single["instance"] = i
                app.shape.draw()

    expected, _ = render(reference, setup, size=SIZE)
    pixels, app = render(instanced, setup, size=SIZE)
    assert app.renderer.draw_calls == 1
    diff = np.abs(pixels.astype(int) - expected.astype(int))
    assert diff.max() <= 1
    # Every creature shows, in its own 8 x 8 cell.
    lit = expected[..., :3].max(axis=2) > 40
    assert lit.reshape(64, 8, 64, 8).any(axis=(1, 3)).all()


INSTANCE_ONLY_VERT = """
in vec2 position;
in vec2 offset;
in vec4 color;
in vec3 normal;
in vec2 texcoord;
uniform mat4 modelViewProjectionMatrix;
out vec4 v;
void main() {
    v = vec4(color.r, normal.z * 0.5, texcoord.x + 0.5, 1.0);
    gl_Position = modelViewProjectionMatrix * vec4(position + offset, 0.0, 1.0);
    gl_PointSize = 1.0;
}
"""
V_FRAG = "in vec4 v;\nout vec4 c;\nvoid main() { c = v; }"


def grid_offsets(n, width=64):
    i = np.arange(n)
    return np.column_stack((i % width, i // width)).astype(float)


def test_built_in_inputs_the_vbo_lacks_read_their_constants_in_every_instance():
    n = 64 * 60  # past any one-element stand-in

    def setup(app):
        app.shader = kiln.Shader(vertex=INSTANCE_ONLY_VERT, fragment=V_FRAG)
        app.vbo = kiln.Vbo(
            vertices=[(0.5, 0.5)],
            mode=kiln.PrimitiveMode.POINTS,
            instance_attributes={"offset": grid_offsets(n)},
        )

    def draw(app):
        with app.shader:
            app.vbo.draw()

    pixels, app = render(draw, setup)
    # White colour, normal (0, 0, 1), texcoord (0, 0), in every instance.
    assert np.abs(pixels[:60, :, :3].astype(int) - (255, 128, 128)).max() <= 1
    assert app.renderer.draw_calls == 1


def test_draw_instanced_aliases_ranges_and_explicit_counts():
    # A square inside one pixel; its first triangle alone covers the pixel's centre.
    vertices = [(0.1, 0.1), (0.95, 0.1), (0.1, 0.95), (0.95, 0.95)]

    def setup(app):
        app.shader = kiln.Shader(vertex=INSTANCE_ONLY_VERT, fragment=V_FRAG)
        app.vbo = kiln.Vbo(vertices=vertices, indices=[0, 1, 2, 1, 3, 2])
        app.vbo.upload_attribute("offset", grid_offsets(64 * 8), divisor=1)

    lit = {}

    def run(call):
        def draw(app):
            with app.shader:
                call(app.vbo)

        pixels, _ = render(draw, setup)
        lit[call] = pixels[..., 0] > 128

    calls = [
        lambda v: v.draw(instances=100),
        lambda v: v.draw(kiln.PrimitiveMode.TRIANGLES, 0, 6, instances=100),
        lambda v: v.draw_elements(instances=100),
        lambda v: v.draw_elements(kiln.PrimitiveMode.TRIANGLES, 6, instances=100),
        lambda v: v.draw(first=0, count=3, instances=64 * 8),  # half of each square
    ]
    for call in calls:
        run(call)
    first = lit[calls[0]]
    assert first.sum() == 100 and first[0, :64].all() and first[1, :36].all()
    for call in calls[1:4]:
        assert np.array_equal(lit[call], first)
    assert lit[calls[4]][:8].sum() == 64 * 8  # the first triangle of each: still every pixel


def test_instance_counts_and_divisors_are_checked_at_the_call():
    def setup(app):
        app.shader = kiln.Shader(vertex=INSTANCE_ONLY_VERT, fragment=V_FRAG)
        app.vbo = kiln.Vbo(
            vertices=[(0.5, 0.5)],
            mode=kiln.PrimitiveMode.POINTS,
            instance_attributes={"offset": grid_offsets(10)},
        )

    def draw(app):
        vbo = app.vbo
        assert vbo.instance_count == 10
        with pytest.raises(ValueError, match="divisor"):
            vbo.upload_attribute("offset", grid_offsets(10), divisor=2)
        with pytest.raises(RuntimeError, match="raw shader"):
            vbo.draw(instances=3)  # Kiln's own drawing doesn't instance
        vbo.draw()  # built in: one copy, the per-instance data ignored
        with app.shader:
            with pytest.raises(ValueError, match="11 instances but its offset has 10"):
                vbo.draw(instances=11)
            with pytest.raises(ValueError, match="instances must be 0 or more"):
                vbo.draw(instances=-1)
            with raises_bad_type(
                TypeError, match="instances must be an integer", param="instances"
            ):
                vbo.draw(instances=2.5)
            vbo.draw(instances=0)  # nothing
            vbo.upload_attribute("spare", np.zeros(9), divisor=1)  # unread: it warns once
            with pytest.raises(ValueError, match="attributes differ: offset 10, spare 9"):
                vbo.draw()
            vbo.draw(instances=9)

    with pytest.warns(RuntimeWarning, match="spare"):
        render(draw, setup)


def test_a_rewrite_after_a_same_frame_draw_neither_flushes_nor_changes_the_earlier_draw():
    n = 64 * 4
    flushes = []

    def setup(app):
        app.shader = kiln.Shader(vertex=INSTANCE_ONLY_VERT, fragment=V_FRAG)
        app.vbo = kiln.Vbo(
            vertices=[(0.5, 0.5)],
            mode=kiln.PrimitiveMode.POINTS,
            instance_attributes={"offset": grid_offsets(n)},
        )
        r = _state.renderer
        real = r.flush

        def counted():
            flushes.append(_state.frame_num)
            real()

        r.flush = counted

    seen = []

    def draw(app):
        r = app.renderer
        if _state.frame_num == 3:
            seen.append((r.pipelines.builds, r.vbos.created, len(r.ctx.gc())))
        with app.shader:
            for row in range(8):  # eight rewrites of the whole data, each after a draw
                app.vbo.upload_attribute("offset", grid_offsets(n) + (0, 4 * row), divisor=1)
                app.vbo.draw()
            # A whole-range update counts as a rewrite too.
            app.vbo.write_attribute("offset", grid_offsets(n) + (0, 40))
            app.vbo.draw()
        if _state.frame_num == 9:
            seen.append((r.pipelines.builds, r.vbos.created, len(r.ctx.gc())))

    pixels, app = render(draw, setup, frames=10)
    lit = pixels[..., 0] > 128
    rows = [lit[4 * row : 4 * row + 4].all() for row in range(8)] + [lit[40:44].all()]
    assert all(rows) and lit.sum() == 9 * n  # every draw kept its own data
    assert app.renderer.draw_calls == 9
    assert flushes == []  # never a mid-frame render for a rewrite
    assert seen[0] == seen[1]  # no pipelines, buffers or GL objects made after warm-up


def test_draws_in_update_and_draw_share_a_frame_so_a_rewrite_in_draw_takes_a_new_generation():
    n = 64
    flushes, generations = [], []

    class Both(kiln.App):
        def setup(self):
            self.shader = kiln.Shader(vertex=INSTANCE_ONLY_VERT, fragment=V_FRAG)
            self.vbo = kiln.Vbo(
                vertices=[(0.5, 0.5)],
                mode=kiln.PrimitiveMode.POINTS,
                instance_attributes={"offset": grid_offsets(n)},
            )
            r = _state.renderer
            real = r.flush

            def counted():
                flushes.append(_state.frame_num)
                real()

            r.flush = counted

        def update(self):
            with self.shader:
                self.vbo.upload_attribute("offset", grid_offsets(n) + (0, 10), divisor=1)
                self.vbo.draw()  # row 10, rendered at the next frame start

        def draw(self):
            with self.shader:
                # update's draw read the current generation, so this one can't be it.
                self.vbo.upload_attribute("offset", grid_offsets(n) + (0, 20), divisor=1)
                generations.append(self.vbo._storage.current.get("@offset", 0))
                self.vbo.draw()  # row 20

    pixels = render_frames(Both(), frames=4, size=(64, 64))
    lit = pixels[..., 0] > 128
    # With the automatic background on, the frame's clear covers update's draws, but
    # they were rendered at the frame start (one flush a frame, no other).
    assert lit[20].all() and lit.sum() == n
    assert all(g >= 1 for g in generations), generations
    assert flushes == list(range(4)), flushes  # only begin_frame's, for update's draws


def test_a_partial_update_after_a_same_frame_draw_still_keeps_the_earlier_draw():
    n = 64

    def setup(app):
        app.shader = kiln.Shader(vertex=INSTANCE_ONLY_VERT, fragment=V_FRAG)
        app.vbo = kiln.Vbo(
            vertices=[(0.5, 0.5)],
            mode=kiln.PrimitiveMode.POINTS,
            instance_attributes={"offset": grid_offsets(n)},
        )

    def draw(app):
        with app.shader:
            with kiln.transform():
                kiln.translate(0, 20)
                app.vbo.draw()  # row 20
            app.vbo.write_attribute("offset", grid_offsets(32) + (0, 10))
            app.vbo.draw()  # the first half on row 10, the rest still on row 0

    pixels, _ = render(draw, setup)
    lit = pixels[..., 0] > 128
    assert lit[20].sum() == 64 and lit[10, :32].all() and lit[0, 32:].all()
    assert lit.sum() == 128


def test_per_instance_data_can_grow_and_shrink_between_draws():
    def setup(app):
        app.shader = kiln.Shader(vertex=INSTANCE_ONLY_VERT, fragment=V_FRAG)
        app.vbo = kiln.Vbo(
            vertices=[(0.5, 0.5)],
            mode=kiln.PrimitiveMode.POINTS,
            instance_attributes={"offset": grid_offsets(10)},
        )

    counts = []

    def draw(app):
        with app.shader:
            for n in (10, 64 * 30, 64 * 50, 7):  # past the storage's capacity, then small again
                app.vbo.upload_attribute("offset", grid_offsets(n), divisor=1)
                counts.append(app.vbo.instance_count)
                app.vbo.draw()

    pixels, _ = render(draw, setup)
    assert counts == [10, 64 * 30, 64 * 50, 7]
    assert (pixels[..., 0] > 128).sum() == 64 * 50
