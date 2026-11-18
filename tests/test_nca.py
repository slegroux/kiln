"""Neural cellular automata: the rule in numpy, and the shaders that run it equal to it."""

import numpy as np
import pytest

import kiln
from kiln.graphics.nca import _literal, _step_source
from kiln.testing import render_frames

LAP, SX, SY = kiln.NCAModel.LAPLACIAN, kiln.NCAModel.SOBEL_X, kiln.NCAModel.SOBEL_Y


def noise(width, height, channels, seed=0):
    return (
        np.random.default_rng(seed).uniform(-0.5, 0.5, (height, width, channels)).astype(np.float32)
    )


def one_channel(kernel, **kw):
    """A one-channel model that feeds only the filter's output (input 1 of y) forward."""
    w = np.zeros((4, 1))
    w[1, 0] = 1.0
    return kiln.NCAModel(np.array([kernel]), w, np.zeros(1), **kw)


def lone_one():
    state = np.zeros((5, 7, 1), dtype=np.float32)
    state[2, 3, 0] = 1.0
    return state


def test_a_model_has_the_parameter_counts_of_the_paper():
    for (lap, x, y), count in {
        (2, 1, 1): 68,
        (2, 2, 2): 150,
        (4, 2, 2): 264,
        (4, 4, 4): 588,
    }.items():
        model = kiln.NCAModel.random(lap, x, y)
        assert model.parameters == count and model.channels == lap + x + y


def test_a_model_is_checked_when_it_is_made():
    with pytest.raises(ValueError, match=r"shape \(C, 3, 3\)"):
        kiln.NCAModel(np.zeros((2, 3)), np.zeros((8, 2)), np.zeros(2))
    with pytest.raises(ValueError, match=r"at least one channel"):
        kiln.NCAModel(np.zeros((0, 3, 3)), np.zeros((0, 0)), np.zeros(0))
    with pytest.raises(ValueError, match=r"w of shape \(16, 4\)"):
        kiln.NCAModel(np.array([LAP] * 4), np.zeros((4, 4)), np.zeros(4))
    base = kiln.NCAModel.random(2, 1, 1)
    nan_w = base.w.copy()
    nan_w[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        kiln.NCAModel(base.kernels, nan_w, base.b)
    for clip in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="clip is above 0 and finite"):
            kiln.NCAModel(base.kernels, np.zeros((16, 4)), np.zeros(4), clip=clip)
    with pytest.raises(ValueError, match="at least one channel"):
        kiln.NCAModel.random(0, 0, 0)
    with pytest.raises(ValueError, match="0 or more"):
        kiln.NCAModel.random(-1, 2, 1)


def test_a_model_is_saved_and_loaded_as_it_was(tmp_path):
    model = kiln.NCAModel.random(2, 2, 2, seed=3)
    model.save(tmp_path / "m.npz")
    back = kiln.NCAModel.load(tmp_path / "m.npz")
    assert np.array_equal(back.kernels, model.kernels)
    assert np.array_equal(back.w, model.w) and np.array_equal(back.b, model.b)
    assert back.clip == model.clip == 1.5
    kiln.NCAModel(model.kernels, model.w, model.b, clip=None).save(tmp_path / "n.npz")
    assert kiln.NCAModel.load(tmp_path / "n.npz").clip is None
    np.savez(tmp_path / "other.npz", x=np.zeros(3))
    with pytest.raises(ValueError, match="not a saved model"):
        kiln.NCAModel.load(tmp_path / "other.npz")


def test_a_model_is_saved_to_exactly_the_path_it_is_loaded_from(tmp_path):
    model = kiln.NCAModel.random(1, 1, 1, seed=1)
    model.save(tmp_path / "rule")  # no suffix: np.savez alone would have written rule.npz
    assert (tmp_path / "rule").is_file()
    assert np.array_equal(kiln.NCAModel.load(tmp_path / "rule").w, model.w)


def test_the_filter_tables_and_a_models_arrays_cannot_be_edited():
    """The tables are shared by every model and the shader holds a model's numbers: no editing."""
    for table in (LAP, SX, SY):
        with pytest.raises(ValueError, match="read-only"):
            table[1, 1] = 0.0
    model = kiln.NCAModel.random(2, 1, 1)
    for array in (model.kernels, model.w, model.b):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1.0
    assert kiln.NCAModel.random(2, 1, 1).kernels[0, 1, 1] == -12.0


def test_the_reference_step_takes_any_array_like():
    model = one_channel(LAP, clip=None)
    assert np.allclose(model.reference_step(lone_one().tolist()), model.reference_step(lone_one()))


def test_a_grid_of_no_cells_is_refused_before_anything_is_made():
    with pytest.raises(ValueError, match="at least 1 x 1"):
        kiln.NCA(0, 8, kiln.NCAModel.random())
    with pytest.raises(ValueError, match="at least 1 x 1"):
        kiln.NCA(8, -1, kiln.NCAModel.random())


def test_a_grid_made_before_the_app_runs_says_so():
    with pytest.raises(RuntimeError):
        kiln.NCA(8, 8, kiln.NCAModel.random())


def test_the_rule_on_one_cell_is_the_hand_worked_one():
    """The Laplacian is not scaled: a lone 1 becomes 1 - 12, gives 2 to its edge neighbours and 1
    to its corners."""
    out = one_channel(LAP, clip=None).reference_step(lone_one())
    assert out[2, 3, 0] == pytest.approx(1.0 - 12.0)
    assert out[2, 4, 0] == pytest.approx(2.0) and out[1, 3, 0] == pytest.approx(2.0)
    assert out[1, 2, 0] == pytest.approx(1.0) and out[3, 4, 0] == pytest.approx(1.0)
    assert out[0, 0, 0] == 0.0


def test_the_state_is_clamped_after_the_step():
    out = one_channel(LAP).reference_step(lone_one())  # clip 1.5
    assert out[2, 3, 0] == -1.5
    assert out[2, 4, 0] == pytest.approx(1.5) and out[1, 2, 0] == pytest.approx(1.0)


def test_sobel_x_and_y_point_where_they_should():
    """Pinned by hand, not by the kernel tables: x is right minus left, y the next row minus
    the last."""
    x = one_channel(SX, clip=None).reference_step(lone_one())
    assert x[2, 2, 0] == pytest.approx(2.0) and x[2, 4, 0] == pytest.approx(-2.0)
    assert x[1, 2, 0] == pytest.approx(1.0) and x[3, 4, 0] == pytest.approx(-1.0)
    assert x[2, 3, 0] == pytest.approx(1.0)
    y = one_channel(SY, clip=None).reference_step(lone_one())
    assert y[1, 3, 0] == pytest.approx(2.0) and y[3, 3, 0] == pytest.approx(-2.0)
    assert y[1, 2, 0] == pytest.approx(1.0) and y[3, 4, 0] == pytest.approx(-1.0)


def test_the_grid_is_a_torus_so_moving_a_pattern_moves_its_next_step():
    model = kiln.NCAModel.random(2, 1, 1, scale=0.03, seed=5)
    state = noise(16, 12, 4, seed=1)
    shifted = np.roll(state, (3, -5), (0, 1))
    expected = np.roll(model.reference_step(state), (3, -5), (0, 1))
    assert np.allclose(model.reference_step(shifted), expected, atol=1e-6)


def test_a_step_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match=r"\(height, width, 4\)"):
        kiln.NCAModel.random(2, 1, 1).reference_step(np.zeros((8, 8, 3)))


def test_the_shader_source_holds_the_numbers_and_only_float_literals_in_float_arrays():
    import re

    model = kiln.NCAModel.random(2, 1, 1, seed=2)
    source = _step_source(model)
    assert "68 numbers" in source and "uniform sampler2D s0;" in source and "texelFetch" in source
    assert _literal(model.w[0, 0]) in source
    assert _literal(0) == "0.0" and _literal(1.5) == "1.5" and _literal(1e-7) == "1e-07"
    for items in re.findall(
        r"float\[\d+\]\(([^)]*)\)", source
    ):  # strict compilers refuse a bare integer
        assert all(any(ch in item for ch in ".e") for item in items.split(", ")), items[:80]


def run_steps(model, steps, size=(32, 24), seed=7, before=None):
    """The grid after ``steps`` steps on the GPU, and after the same on the CPU."""
    width, height = size
    got = {}

    class Probe(kiln.App):
        def setup(self):
            self.nca = kiln.NCA(width, height, model, seed=seed)

        def draw(self):
            if before:
                before()
            self.nca.step()
            got["state"] = self.nca.read()
            got["steps"] = self.nca.steps

    render_frames(Probe(), frames=steps, size=(64, 64), fps=60.0)
    state = np.random.default_rng(seed).uniform(-0.5, 0.5, (height, width, model.channels))
    state = state.astype(np.float32)
    for _ in range(steps):
        state = model.reference_step(state)
    return got["state"], state, got["steps"]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("shape", "size"),
    [
        ((2, 1, 1), (32, 24)),
        ((2, 2, 2), (32, 24)),
        ((4, 4, 4), (32, 24)),
        ((1, 1, 1), (32, 24)),
        ((2, 2, 1), (32, 24)),
        ((2, 1, 1), (31, 23)),
    ],
)
def test_the_shaders_do_what_the_numpy_rule_does_for_ten_steps(shape, size):
    """C of 3, 4, 5, 6 and 12 (so a group of four channels is not always full), and an odd grid.

    The rule amplifies rounding (a float32 sum in another order): 1e-5 after 10 steps, 1e-3
    after 40, so the steps are few.
    """
    model = kiln.NCAModel.random(*shape, scale=0.03, seed=11)
    gpu, ref, steps = run_steps(model, 10, size=size)
    assert steps == 10
    assert np.isfinite(ref).all() and np.abs(ref).max() <= 1.5
    assert np.abs(gpu - ref).max() < 1e-4, np.abs(gpu - ref).max()


@pytest.mark.gpu
def test_a_step_does_not_depend_on_the_drawing_style_the_app_had_set():
    """An app may have set a centred rect, no fill or a stroke: the step draws its own way."""
    model = kiln.NCAModel.random(2, 1, 1, scale=0.03, seed=11)
    seen = {}

    def hostile():
        kiln.rect_mode(kiln.RectMode.CENTER)
        kiln.fill(None)
        kiln.style(stroke="red", stroke_width=5)
        seen["mode"] = kiln.current_style().rect_mode

    gpu, ref, _ = run_steps(model, 1, before=hostile)
    assert np.abs(gpu - ref).max() < 1e-4
    assert seen["mode"] == kiln.RectMode.CENTER


@pytest.mark.gpu
def test_reset_starts_again_from_the_same_noise_and_step_takes_a_count():
    model = kiln.NCAModel.random(2, 1, 1, scale=0.03, seed=1)
    got = {}

    class Probe(kiln.App):
        def setup(self):
            nca = kiln.NCA(16, 12, model, seed=3)
            start = nca.read()
            nca.step(5)
            got["steps"] = nca.steps
            got["moved"] = not np.array_equal(nca.read(), start)
            nca.reset(3)
            got["again"] = np.array_equal(nca.read(), start)
            got["steps_after_reset"] = nca.steps
            with pytest.raises(ValueError, match="n is 0 or more"):
                nca.step(-1)

        def draw(self):
            pass

    render_frames(Probe(), frames=1, size=(64, 64))
    assert got == {"steps": 5, "moved": True, "again": True, "steps_after_reset": 0}


@pytest.mark.gpu
def test_draw_shows_the_first_three_channels_with_a_half_added():
    """A rule that changes nothing, drawn 1:1 at the window's size: the state plus a half."""
    model = kiln.NCAModel(np.array([LAP] * 4), np.zeros((16, 4)), np.zeros(4))
    got = {}

    class Probe(kiln.App):
        def setup(self):
            self.nca = kiln.NCA(32, 32, model, seed=4)
            got["state"] = self.nca.read()

        def draw(self):
            self.nca.draw(0, 0, 32, 32)

    frame = render_frames(Probe(), frames=1, size=(32, 32))
    expected = np.clip(got["state"][..., :3] + 0.5, 0.0, 1.0) * 255
    assert np.abs(frame[..., :3].astype(float) - expected).max() <= 2.0


@pytest.mark.gpu
def test_several_steps_in_one_call_equal_the_reference():
    model = kiln.NCAModel.random(2, 1, 1, scale=0.03, seed=11)
    got = {}

    class Probe(kiln.App):
        def setup(self):
            nca = kiln.NCA(32, 24, model, seed=7)
            nca.step(3)
            got["steps"], got["state"] = nca.steps, nca.read()

        def draw(self):
            pass

    render_frames(Probe(), frames=1, size=(64, 64))
    state = noise(32, 24, 4, seed=7)
    for _ in range(3):
        state = model.reference_step(state)
    assert got["steps"] == 3 and np.abs(got["state"] - state).max() < 1e-4


@pytest.mark.gpu
def test_the_state_images_repeat_at_their_edges_and_keep_doing_so_after_steps():
    """The grid is a torus: a shader of your own samples it with repeat, on both ping-pong sets."""
    got = []

    class Probe(kiln.App):
        def setup(self):
            self.nca = kiln.NCA(16, 16, kiln.NCAModel.random(2, 1, 1))

        def draw(self):
            got.append([t.wrap for t in self.nca.textures])
            self.nca.step()

    render_frames(Probe(), frames=3, size=(64, 64))
    assert len(got) == 3 and all(w == [(kiln.TextureWrap.REPEAT,) * 2] for w in got)


@pytest.mark.gpu
def test_draw_does_not_depend_on_the_fill_and_stroke_the_app_had_set():
    model = kiln.NCAModel(np.array([LAP] * 4), np.zeros((16, 4)), np.zeros(4))
    got = {}

    class Probe(kiln.App):
        def setup(self):
            self.nca = kiln.NCA(32, 32, model, seed=4)
            got["state"] = self.nca.read()

        def draw(self):
            kiln.fill(None)
            kiln.style(stroke="red", stroke_width=6)
            self.nca.draw(4, 4, 24, 24)

    frame = render_frames(Probe(), frames=1, size=(32, 32))
    inside = frame[4:28, 4:28, :3].astype(float)
    assert len(np.unique(inside)) > 50, "the cells are drawn, not left blank by the app's fill"
    rows = np.concatenate([frame[:4, :, :3], frame[28:, :, :3]]).reshape(-1, 3)
    assert (rows == rows[0]).all(), (
        "no ring of cell colours outside the rectangle: the stroke is not drawn"
    )


@pytest.mark.gpu
@pytest.mark.perf
def test_one_step_of_the_largest_published_size_on_a_cloud_sized_grid_is_cheap():
    """The 588-number size on 256 x 144 cells, a 1 x 1 readback waiting for the GPU: about 1 ms."""
    import time

    from kiln.graphics import _state

    model = kiln.NCAModel.random(4, 4, 4, scale=0.03)
    ms = []

    class Probe(kiln.App):
        def setup(self):
            self.nca = kiln.NCA(256, 144, model)

        def draw(self):
            t = time.perf_counter()
            self.nca.step()
            self.nca.draw(0, 0, 8, 8)
            _state.renderer.read_region(0, 0, 1, 1)
            ms.append((time.perf_counter() - t) * 1e3)

    render_frames(Probe(), frames=160, size=(64, 64), fps=0)
    median = float(np.median(ms[40:]))
    assert median < 5.0, f"a step took {median:.2f} ms"  # the margin is for a busier machine
