"""Vbo: GPU-resident geometry that matches Mesh, uploads only when told to, and frees cheaply."""

import gc
import math
import time

import numpy as np
import pytest
from _sketch import render
from conftest import raises_bad_type

import kiln
from kiln import _state

gpu = pytest.mark.gpu

TRI = [(8, 8), (40, 8), (8, 40)]
TRI2 = [(24, 24), (56, 24), (24, 56)]
SIX = TRI + TRI2


def checker():
    px = np.zeros((4, 4, 4), np.uint8)
    px[..., 3] = 255
    px[::2, ::2] = (255, 0, 0, 255)
    px[1::2, 1::2] = (0, 0, 255, 255)
    px[::2, 1::2] = (0, 255, 0, 255)
    px[1::2, ::2] = (255, 255, 0, 255)
    return px


def make_texture(app):
    app.texture = kiln.Texture()
    app.texture.upload(checker())
    app.texture.filter = (kiln.TextureFilter.NEAREST, kiln.TextureFilter.NEAREST)


@pytest.fixture
def buffer_writes(monkeypatch):
    """Records every real zengl.Buffer.write as (buffer, bytes), whoever makes it."""
    import zengl

    log = []
    real = zengl.Buffer.write

    def spy(self, data, offset=0):
        log.append((self, memoryview(data).nbytes))
        return real(self, data, offset)

    monkeypatch.setattr(zengl.Buffer, "write", spy)
    return log


def vbo_writes(log, vbo):
    """The (buffer, nbytes) writes in ``log`` that went into ``vbo``'s GPU buffers."""
    ids = {id(b) for b in vbo._storage.buffers.values()}
    return [w for w in log if id(w[0]) in ids]


def colored_mesh():
    rng = np.random.default_rng(3)
    return kiln.Mesh(
        vertices=SIX,
        colors=rng.integers(0, 256, (6, 4)),
        tex_coords=[(0, 0), (1, 0), (0, 1), (0, 0), (1, 0), (0, 1)],
    )


# --- No GL ---------------------------------------------------------------------------


def test_usage_values_are_their_lower_case_names():
    assert kiln.BufferUsage.STATIC == "static"
    assert kiln.BufferUsage.DYNAMIC == "dynamic"
    assert kiln.BufferUsage.STREAM == "stream"


def test_an_empty_vbo_builds_without_a_window_but_uploading_needs_one():
    vbo = kiln.Vbo()
    assert vbo.vertex_count == 0 and not vbo.has_indices() and vbo.uploads == 0
    with pytest.raises(RuntimeError, match="App"):
        vbo.upload_vertices(TRI)


def test_bad_arrays_are_rejected_before_any_gpu_work():
    with pytest.raises(ValueError, match="vertices"):
        kiln.Vbo(vertices=np.zeros((3, 5)))
    with pytest.raises(TypeError, match="integers"):
        kiln.Vbo(indices=[0.5, 1.5])


@pytest.mark.kiln_messages
@pytest.mark.parametrize("bad", [99, -1, 3.5, "x"])
def test_an_invalid_mode_raises_at_the_call_and_never_reaches_the_renderer(bad):
    with raises_bad_type(ValueError, match="is not a PrimitiveMode", param="mode"):
        kiln.Vbo(mode=bad)
    vbo = kiln.Vbo()
    with raises_bad_type(ValueError, match="is not a PrimitiveMode", param="mode"):
        vbo.mode = bad
    assert vbo.mode == kiln.PrimitiveMode.TRIANGLES
    vbo.mode = kiln.PrimitiveMode.LINES
    assert vbo.mode is kiln.PrimitiveMode.LINES


@pytest.mark.kiln_messages
@gpu
def test_draw_with_an_invalid_mode_raises_at_the_call_not_at_end_of_frame():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRI, indices=[0, 1, 2])

    def draw(app):
        for bad in (99, -1):
            with raises_bad_type(ValueError, match="is not a PrimitiveMode", param="mode"):
                app.vbo.draw(mode=bad)
            with raises_bad_type(ValueError, match="is not a PrimitiveMode", param="mode"):
                app.vbo.draw_elements(mode=bad)
        assert not _state.renderer.vbo_draws  # nothing was recorded
        app.vbo.draw()

    render(draw, setup)


@pytest.mark.kiln_messages
@gpu
def test_non_integer_ranges_raise_a_clear_type_error():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=SIX, indices=[0, 1, 2])

    def draw(app):
        vbo = app.vbo
        for bad in (1.5, float("nan"), True, "1"):
            with raises_bad_type(TypeError, match="first", param="first"):
                vbo.draw(first=bad)
            with raises_bad_type(TypeError, match="count", param="count"):
                vbo.draw(count=bad)
            with raises_bad_type(TypeError, match="offset", param="offset"):
                vbo.draw_elements(offset=bad)
            with raises_bad_type(TypeError, match="offset", param="offset"):
                vbo.write_vertices(TRI, offset=bad)
        vbo.draw(first=np.int64(0), count=np.int32(3))  # numpy integers are fine

    render(draw, setup)


# --- Pixels equal Mesh ----------------------------------------------------------------


@gpu
def test_a_vbo_draws_the_same_pixels_as_the_mesh_it_came_from():
    mesh = colored_mesh()

    def with_mesh(app):
        mesh.draw()

    def with_vbo(app):
        app.vbo.draw()

    def setup(app):
        app.vbo = kiln.Vbo(mesh)

    a = render(with_mesh).astype(int)
    b = render(with_vbo, setup).astype(int)
    assert a[..., :3].max() > 100
    assert np.abs(a - b).max() <= 1


@gpu
def test_set_mesh_and_the_of_setters_agree_with_the_constructor():
    mesh = colored_mesh()

    def draw(app):
        app.vbo.draw()

    def via_set_mesh(app):
        app.vbo = kiln.Vbo()
        app.vbo.upload_mesh(mesh, kiln.BufferUsage.DYNAMIC)

    def via_setters(app):
        app.vbo = kiln.Vbo()
        app.vbo.upload_vertices(mesh.vertices)
        app.vbo.upload_colors(mesh.colors)
        app.vbo.upload_tex_coords(mesh.tex_coords)

    def via_keywords(app):
        app.vbo = kiln.Vbo(vertices=SIX, colors=mesh.colors, tex_coords=mesh.tex_coords)

    reference = render(draw, via_set_mesh)
    assert reference[..., :3].max() > 100
    np.testing.assert_array_equal(render(draw, via_setters), reference)
    np.testing.assert_array_equal(render(draw, via_keywords), reference)


@gpu
def test_the_current_matrix_colour_and_blend_apply_like_mesh():
    mesh = colored_mesh()

    def style(app):
        kiln.translate(20, 5)
        kiln.rotate(math.radians(15))
        kiln.scale(0.8, 1.1)
        kiln.fill(255, 180, 90, 200)
        kiln.blend(kiln.Blend.ADD)
        kiln.rect(0, 0, 64, 20)

    a = render(lambda app: (style(app), mesh.draw())).astype(int)
    b = render(
        lambda app: (style(app), app.vbo.draw()), lambda app: setattr(app, "vbo", kiln.Vbo(mesh))
    ).astype(int)
    assert a[..., :3].max() > 100
    assert np.abs(a - b).max() <= 2


@gpu
def test_a_bound_texture_is_sampled_like_mesh_including_a_partial_uv_corner():
    mesh = colored_mesh()

    def with_mesh(app):
        with app.texture:
            mesh.draw()

    def with_vbo(app):
        with app.texture:
            app.vbo.draw()

    def setup(app):
        make_texture(app)
        app.vbo = kiln.Vbo(mesh)

    a = render(with_mesh, make_texture).astype(int)
    b = render(with_vbo, setup).astype(int)
    assert np.abs(a - b).max() <= 1
    assert len({tuple(p) for p in a.reshape(-1, 4)}) > 6  # really textured


@gpu
def test_a_vbo_draws_inside_an_fbo_like_mesh():
    mesh = colored_mesh()

    def make(use_vbo):
        def draw(app):
            with app.fbo:
                kiln.background(10)
                kiln.scale(0.5, 0.5)
                (app.vbo if use_vbo else mesh).draw()
            app.fbo.draw(0, 0)

        return draw

    def setup(app):
        app.fbo = kiln.Fbo(64, 64)
        app.vbo = kiln.Vbo(mesh)

    a = render(make(False), setup).astype(int)
    b = render(make(True), setup).astype(int)
    assert a[..., :3].max() > 100
    assert np.abs(a - b).max() <= 1


@gpu
def test_a_texture_without_tex_coords_samples_texel_zero_like_mesh():
    mesh = kiln.Mesh(vertices=TRI, colors=[(255, 255, 255, 255)] * 3)

    def with_mesh(app):
        with app.texture:
            mesh.draw()

    def with_vbo(app):
        with app.texture:
            app.vbo.draw()

    def setup(app):
        make_texture(app)
        app.vbo = kiln.Vbo(mesh)

    a = render(with_mesh, make_texture).astype(int)
    b = render(with_vbo, setup).astype(int)
    assert np.abs(a - b).max() <= 1
    assert {tuple(p) for p in b[12:24, 12:24].reshape(-1, 4)} == {(255, 0, 0, 255)}  # texel (0, 0)


@gpu
def test_a_shader_material_applies_to_a_vbo_like_to_a_mesh():
    mesh = colored_mesh()
    src = """
    uniform float u_k;
    vec4 shade(Material m) {
        return vec4(m.color.rgb * u_k, 1.0) + vec4(m.position.x / 200.0, 0, 0, 0);
    }
    """

    def setup(app):
        app.shader = kiln.Shader()
        app.shader.load_material(src)
        app.shader["u_k"] = 0.5
        app.vbo = kiln.Vbo(mesh)

    def with_mesh(app):
        with app.shader:
            mesh.draw()

    def with_vbo(app):
        with app.shader:
            app.vbo.draw()

    a = render(with_mesh, setup).astype(int)
    b = render(with_vbo, setup).astype(int)
    assert a[..., :3].max() > 30
    assert np.abs(a - b).max() <= 1


@gpu
def test_drawing_an_fbo_texture_into_that_fbo_raises_as_for_mesh():
    def setup(app):
        app.fbo = kiln.Fbo(32, 32)
        app.vbo = kiln.Vbo(vertices=TRI, tex_coords=[(0, 0), (1, 0), (0, 1)])

    def draw(app):
        with app.fbo, pytest.raises(ValueError, match="feedback"), app.fbo.texture:
            app.vbo.draw()

    render(draw, setup)


@gpu
def test_draw_order_is_kept_against_shapes_and_meshes():
    def draw(app):
        kiln.fill(255, 0, 0)
        kiln.rect(0, 0, 64, 64)
        kiln.tint(0, 255, 0)
        app.vbo.draw()  # over the red
        kiln.fill(0, 0, 255)
        kiln.circle(12, 12, 6)  # over the green

    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRI)

    px = render(draw, setup)
    assert tuple(px[12, 12, :3]) == (0, 0, 255)
    assert tuple(px[20, 14, :3]) == (0, 255, 0)
    assert tuple(px[55, 55, :3]) == (255, 0, 0)


# --- Ranges, indices, modes -----------------------------------------------------------


@gpu
def test_draw_ranges_pick_vertices_and_indices():
    def draw(app):
        kiln.tint(255)
        app.vbo.draw(first=3, count=3)  # only the second triangle
        kiln.translate(0, 0)

    def setup(app):
        app.vbo = kiln.Vbo(vertices=SIX)

    px = render(draw, setup)[..., 0]
    assert px[50, 28] == 255 and px[12, 12] == 0  # TRI2 yes, TRI no


@gpu
def test_indices_reuse_vertices_and_draw_elements_takes_a_range():
    quad = [(4, 4), (28, 4), (28, 28), (4, 28)]

    def draw(app):
        kiln.fill(255)
        kiln.tint(255)
        app.vbo.draw()
        kiln.translate(32, 32)
        app.vbo.draw_elements(count=3, offset=3)  # the second triangle only

    def setup(app):
        app.vbo = kiln.Vbo(vertices=quad, indices=[0, 1, 2, 0, 2, 3])

    px = render(draw, setup)[..., 0]
    assert px[10, 10] == 255 and px[24, 8] == 255 and px[8, 24] == 255  # the whole quad
    assert px[32 + 24, 32 + 8] == 255 and px[32 + 8, 32 + 24] == 0  # lower-left triangle only


@gpu
def test_a_quad_by_indices_equals_draw_rectangle():
    def a(app):
        kiln.fill(255, 128, 0)
        kiln.rect(10, 10, 30, 20)

    def b(app):
        kiln.tint(255, 128, 0)
        app.vbo.draw()

    def setup(app):
        app.vbo = kiln.Vbo(
            vertices=[(10, 10), (40, 10), (40, 30), (10, 30)], indices=[0, 1, 2, 0, 2, 3]
        )

    diff = np.abs(render(a).astype(int) - render(b, setup).astype(int))
    assert diff[..., :3].max() <= 1


@gpu
@pytest.mark.parametrize(
    "mode,probe",
    [
        (kiln.PrimitiveMode.TRIANGLE_STRIP, (20, 20)),
        (kiln.PrimitiveMode.TRIANGLE_FAN, (20, 20)),
        (kiln.PrimitiveMode.LINES, (10, 32)),
        (kiln.PrimitiveMode.LINE_STRIP, (10, 32)),
        (kiln.PrimitiveMode.LINE_LOOP, (32, 55)),
        (kiln.PrimitiveMode.POINTS, (10, 10)),
    ],
)
def test_every_mode_draws_its_probe(mode, probe):
    pts = [(10, 10), (10, 55), (55, 55), (55, 10)]
    if mode in (kiln.PrimitiveMode.LINES, kiln.PrimitiveMode.LINE_STRIP):
        pts = [(10, 10), (10, 55), (55, 55)]
    if mode == kiln.PrimitiveMode.LINE_LOOP:
        pts = [(10, 10), (10, 55), (55, 55)]

    def draw(app):
        kiln.tint(255)
        kiln.stroke(width=5)
        app.vbo.draw()

    def setup(app):
        app.vbo = kiln.Vbo(vertices=pts, mode=mode)

    x, y = probe
    px = render(draw, setup)[..., 0]
    assert px.max() == 255
    assert px[y - 1 : y + 2, x - 1 : x + 2].max() == 255, mode


@gpu
def test_a_range_past_the_data_or_an_index_out_of_range_raises():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRI)
        app.bad = kiln.Vbo(vertices=TRI, indices=[0, 1, 5])

    def draw(app):
        with pytest.raises(ValueError, match="range"):
            app.vbo.draw(first=1, count=3)
        with pytest.raises(ValueError, match="index"):
            app.bad.draw()
        with pytest.raises(ValueError, match="no indices"):
            app.vbo.draw_elements()

    render(draw, setup)


@gpu
def test_mismatched_colours_raise_at_draw():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=SIX)
        app.vbo.upload_colors(np.full((4, 4), 255))

    def draw(app):
        with pytest.raises(ValueError, match="colors"):
            app.vbo.draw()

    render(draw, setup)


# --- Uploads --------------------------------------------------------------------------


@gpu
def test_a_partial_update_changes_only_that_range_and_uploads_only_those_bytes(buffer_writes):
    def setup(app):
        app.vbo = kiln.Vbo(vertices=SIX)

    def draw(app):
        kiln.fill(255)
        kiln.tint(255)
        vbo = app.vbo
        if kiln.clock.frame == 1:
            before = (vbo.uploads, vbo.uploaded_bytes)
            buffer_writes.clear()
            vbo.write_vertices(np.array([(24, 4), (56, 4), (24, 20)], np.float32), offset=3)
            # The real GPU writes, not the Vbo's own counters: one, of exactly three vertices.
            assert [n for _, n in vbo_writes(buffer_writes, vbo)] == [3 * 12]
            assert vbo.uploads == before[0] + 1
            assert vbo.uploaded_bytes == before[1] + 3 * 12  # three float32x3 vertices
        vbo.draw()

    px = render(draw, setup, frames=2)[..., 0]
    assert px[12, 12] == 255  # the first triangle is untouched
    assert px[10, 28] == 255 and px[50, 28] == 0  # the second moved up


@gpu
def test_updating_colours_uvs_and_indices_by_range():
    def setup(app):
        app.vbo = kiln.Vbo(
            vertices=[(0, 0), (64, 0), (64, 64), (0, 64)],
            colors=np.full((4, 4), 255),
            indices=[0, 1, 2, 0, 2, 3],
        )

    def draw(app):
        if kiln.clock.frame == 1:
            app.vbo.write_colors([(255, 0, 0, 255)], offset=3)
            app.vbo.write_indices([0, 2, 1], offset=0)  # a flipped first triangle: still drawn
        app.vbo.draw()

    px = render(draw, setup, frames=2).astype(int)
    assert px[62, 1, 0] > 240 and px[62, 1, 1] < 25  # the red vertex's corner
    assert px[1, 62, 1] > 240  # the far corner stays white


@gpu
def test_updates_outside_the_data_raise():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=SIX, indices=[0, 1, 2])

    def draw(app):
        with pytest.raises(ValueError, match="range"):
            app.vbo.write_vertices(np.zeros((2, 3)), offset=5)
        with pytest.raises(ValueError, match="range"):
            app.vbo.write_indices([0, 1], offset=2)
        with pytest.raises(ValueError, match="colors"):
            app.vbo.write_colors([(1, 2, 3, 4)])  # no colours were set

    render(draw, setup)


@gpu
def test_an_update_after_a_draw_in_the_same_frame_keeps_the_earlier_draw():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRI)

    def draw(app):
        kiln.fill(255, 0, 0)
        kiln.tint(255, 0, 0)
        app.vbo.draw()
        app.vbo.write_vertices(np.array(TRI2[:1], np.float32) + np.array([20, 0.0]), offset=0)
        kiln.tint(0, 255, 0)
        app.vbo.draw()

    px = render(draw, setup)
    assert tuple(px[12, 12, :3]) == (255, 0, 0)  # the first draw has the old vertex
    assert px[:, :, 1].max() == 255


@gpu
def test_growing_and_replacing_data_keeps_the_other_attributes():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRI, colors=[(255, 0, 0, 255)] * 3)
        app.vbo.upload_vertices(np.array(SIX * 20, np.float32))  # grows past its capacity
        app.vbo.upload_colors(np.tile([(0, 255, 0, 255)], (len(SIX) * 20, 1)))

    def draw(app):
        app.vbo.draw()

    px = render(draw, setup)
    assert tuple(px[12, 12, :3]) == (0, 255, 0)


@pytest.mark.gpu_timing
@gpu
def test_100_draws_a_frame_of_a_static_vbo_upload_nothing_and_stay_flat(buffer_writes):
    n = 60
    gx, gy = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    xy = np.stack((gx.ravel() * 6.0, gy.ravel() * 5.0), 1)
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    tris = np.stack((a, b, c, a, c, d), -1).reshape(-1)
    rng = np.random.default_rng(1)
    cost, uploads, real_writes = [], [], []

    def setup(app):
        app.vbo = kiln.Vbo(vertices=xy, colors=rng.integers(0, 256, (len(xy), 3)), indices=tris)
        buffer_writes.clear()  # the fill is the one upload; count what happens after it

    def draw(app):
        t = time.perf_counter()
        for i in range(100):
            with kiln.transform():
                kiln.translate(i * 0.1, 0)
                app.vbo.draw()
        cost.append(time.perf_counter() - t)
        uploads.append((app.vbo.uploads, app.vbo.uploaded_bytes))
        real_writes.append(len(vbo_writes(buffer_writes, app.vbo)))

    render(draw, setup, size=(400, 300), frames=40)
    assert len(tris) // 3 == 2 * n * n
    assert len(set(uploads)) == 1  # drawing uploads nothing, frame after frame
    # The counters above are the Vbo's own word; the buffers' real writes are the truth.
    assert real_writes == [0] * 40
    # Flat: the last frames cost what the first did (the work is in the GPU, not per frame).
    assert np.median(cost[25:]) < 1.5 * np.median(cost[5:15]) + 0.002
    assert np.median(cost[5:]) < 0.012  # 100 draw calls' submission, well within a frame


# --- Lifetime -------------------------------------------------------------------------


@gpu
def test_release_makes_it_empty_and_a_released_vbo_can_be_set_again():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRI)
        app.vbo.release()
        assert app.vbo.vertex_count == 0
        app.vbo.release()  # twice is fine
        app.vbo.upload_vertices(TRI)

    def draw(app):
        kiln.tint(255)
        app.vbo.draw()

    assert render(draw, setup)[12, 12, 0] == 255


@gpu
def test_release_right_after_a_draw_keeps_the_drawing():
    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRI)

    def draw(app):
        kiln.fill(255)
        kiln.tint(255)
        app.vbo.draw()
        app.vbo.release()

    assert render(draw, setup)[12, 12, 0] == 255


@gpu
def test_a_vbo_made_in_a_closed_window_is_unusable_not_a_crash():
    holder = {}

    def setup(app):
        holder["vbo"] = kiln.Vbo(vertices=TRI)

    render(lambda app: None, setup)
    vbo = holder["vbo"]

    def draw(app):
        with pytest.raises(RuntimeError, match="closed"):
            vbo.draw()
        # The messages name the methods that exist, not "update_vertice_data".
        with pytest.raises(RuntimeError, match=r"Vbo\.write_vertices\(\)"):
            vbo.write_vertices(TRI)
        with pytest.raises(RuntimeError, match=r"Vbo\.write_colors\(\)"):
            vbo.write_colors([(1, 2, 3, 4)] * 3)
        with pytest.raises(RuntimeError, match=r"Vbo\.write_tex_coords\(\)"):
            vbo.write_tex_coords([(0, 0)] * 3)
        with pytest.raises(RuntimeError, match=r"Vbo\.write_indices\(\)"):
            vbo.write_indices([0, 1, 2])

    render(draw)
    vbo.release()  # quiet: the window took the buffers with it
    holder.clear()


@gpu
@pytest.mark.slow
def test_500_frames_of_vbos_created_and_dropped_build_nothing_new():
    sizes = [30, 200, 5000, 40]
    counts = {}

    def setup(app):
        app.tex = kiln.Texture()
        app.tex.upload(checker())

    def draw(app):
        n = kiln.clock.frame
        count = sizes[n % len(sizes)] * 3
        rng = np.random.default_rng(n)
        xy = rng.random((count, 2)) * 60
        vbo = kiln.Vbo(vertices=xy, colors=rng.integers(0, 256, (count, 4)))
        if n % 2:
            vbo.upload_indices(np.arange(count)[::-1])
        with app.tex:
            vbo.draw()
        vbo.draw(mode=kiln.PrimitiveMode.POINTS)
        if n % 3 == 0:
            vbo.release()
        del vbo
        if n in (20, 499):
            r = _state.renderer
            counts[n] = (r.pipelines.builds, r.vbos.created, len(r.ctx.gc()))

    gc.disable()  # reference counting alone must free every Vbo
    try:
        render(draw, setup, frames=500)
    finally:
        gc.enable()
    first, last = counts.values()
    assert first == last


@gpu
def test_a_failed_upload_attribute_leaves_the_formats_as_they_were(monkeypatch):
    vbo = kiln.Vbo()
    seen = {}

    def setup(app):
        vbo.upload_vertices(TRI)
        before = dict(vbo._formats)

        def boom(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(vbo, "_fill", boom)
        with pytest.raises(KeyboardInterrupt):
            vbo.upload_attribute("weight", [1.0, 2.0, 3.0])
        seen["same"] = vbo._formats == before

    render(lambda app: None, setup)
    assert seen["same"]
