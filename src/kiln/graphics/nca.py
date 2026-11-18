"""Neural cellular automata: a grid of cells that a small learned rule updates, all at once,
over and over.

``kiln.NCA`` runs the micro NCA of Mordvintsev and Niklasson ("μNCA: Texture Generation with
Ultra-Compact Neural Cellular Automata", arXiv 2111.13545) as shaders, and ``kiln.NCAModel`` is
the rule it runs: a few hundred numbers. From uniform noise the grid grows a pattern and keeps
moving, and the grid is a torus, so what it makes tiles and scrolls without a seam.

One step, for every cell, with ``s`` its ``C`` channels::

    p = [filter_c(s_c) for each channel c]      one 3x3 filter per channel (a Laplacian, a Sobel)
    z = [s, p]                                  the cell, and what its neighbours do to it
    y = [z, |z|]                                (the absolute values are the rule's non-linearity)
    s' = clamp(s + y W + b, -clip, clip)        W is 4C x C, b is C: 4C^2 + C numbers (68 for C = 4)

A cell sees only its eight neighbours, so every pattern is made by local rules, with no cell
knowing where it is. Each channel keeps one number per cell in a float grid; the first three
read as a colour when drawn (``NCA.draw`` adds a half: the grid holds numbers from -1.5 to 1.5).
A step is ``ceil(C / 4)`` passes of a small float grid, each pass writing four channels, and costs
about a millisecond for the largest published model on a 256 x 144 grid.

Where the numbers come from: Kiln trains nothing and ships no trained model. A model is a
trained rule, an ``.npz`` that ``NCAModel.load`` reads, or the arrays of a rule you wrote by hand
or took from a paper; ``NCAModel.random`` makes small random ones, which test the machinery and
make no texture.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kiln.graphics import rect, style
from kiln.graphics._style import Blend, RectMode
from kiln.graphics.fbo import Fbo
from kiln.graphics.shader import Shader
from kiln.graphics.texture import Texture, TextureFormat, TextureWrap

# 3x3 kernels, rows top to bottom (increasing index), columns left to right: the value at
# (row + dy, column + dx) is weighted by KERNEL[dy + 1][dx + 1]. Unscaled, as the published rules.
_LAPLACIAN = np.array(((1.0, 2.0, 1.0), (2.0, -12.0, 2.0), (1.0, 2.0, 1.0)), dtype=np.float32)
_SOBEL_X = np.array(((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0)), dtype=np.float32)
_SOBEL_Y = np.array(((-1.0, -2.0, -1.0), (0.0, 0.0, 0.0), (1.0, 2.0, 1.0)), dtype=np.float32)
for _kernel in (_LAPLACIAN, _SOBEL_X, _SOBEL_Y):
    _kernel.setflags(write=False)  # shared by every model: nobody edits them by accident

_SHOW = """// A cell grid's first three channels as a colour, a half added (they run -1.5 to 1.5).
// Interpolated by hand from whole cells (a float32 image may not filter), and across the torus's
// seam, so the picture tiles.
uniform sampler2D grid;
uniform vec2 size;
vec3 cell(ivec2 c) {
    return texelFetch(grid, ivec2(mod(vec2(c) + size, size)), 0).rgb;
}
vec4 shade(Material m) {
    vec2 p = m.uv * size - 0.5;
    vec2 f = fract(p);
    ivec2 i = ivec2(floor(p));
    vec3 top = mix(cell(i), cell(i + ivec2(1, 0)), f.x);
    vec3 bottom = mix(cell(i + ivec2(0, 1)), cell(i + ivec2(1, 1)), f.x);
    return vec4(clamp(mix(top, bottom, f.y) + 0.5, 0.0, 1.0), 1.0);
}
"""


class NCAModel:
    """A rule for ``NCA``: a 3x3 filter for each channel, and the weights that turn what a cell sees
    into its change.

        model = kiln.NCAModel.load("rule.npz")
        nca = kiln.NCA(128, 128, model)

    ``w`` (4C x C) and ``b`` (C) are the rule: row ``i`` of ``w`` is input ``i`` of
    ``y = [s, p, |s|, |p|]`` (the cell's channels, the filters' outputs, then the absolute value
    of each), column ``j`` the channel it feeds. After every step each channel is clamped to
    ``[-clip, clip]``. A model of ``C`` channels has ``4C^2 + C`` numbers: 68 for 4 channels, 588
    for 12.

    ``NCAModel.LAPLACIAN``, ``SOBEL_X`` and ``SOBEL_Y`` are the three filters the published models
    use (not scaled, as they were trained), to build ``kernels`` with. The model is checked when
    it is made, and its arrays are copied to float32 and made read-only (the shader holds the
    numbers: a later edit would not reach it).

    Args:
        kernels: One 3x3 filter for each channel, shape (C, 3, 3), applied to that channel alone.
        w: The weights, shape (4C, C).
        b: The biases, shape (C,).
        clip: The bound every channel is clamped to after a step, 1.5 for the published models;
            ``None`` for no clamp.

    Attributes:
        kernels: As above, float32.
        w: As above, float32.
        b: As above, float32.
        clip: As above.
        channels: C, the number of channels.
        parameters: The count of numbers in ``w`` and ``b``.

    Raises:
        ValueError: There is no channel, ``kernels`` is not (C, 3, 3), ``w`` is not (4C, C),
            ``b`` is not (C,), a number is not finite, or ``clip`` is not above 0.

    See also: ``NCA``.
    """

    LAPLACIAN: ClassVar[NDArray[np.float32]] = _LAPLACIAN
    SOBEL_X: ClassVar[NDArray[np.float32]] = _SOBEL_X
    SOBEL_Y: ClassVar[NDArray[np.float32]] = _SOBEL_Y

    def __init__(
        self, kernels: ArrayLike, w: ArrayLike, b: ArrayLike, clip: float | None = 1.5
    ) -> None:
        self.kernels = np.array(kernels, dtype=np.float32)
        self.w = np.array(w, dtype=np.float32)
        self.b = np.array(b, dtype=np.float32)
        if self.kernels.ndim != 3 or self.kernels.shape[1:] != (3, 3) or self.kernels.shape[0] < 1:
            raise ValueError(
                f"NCAModel: kernels is one 3x3 filter for each of at least one channel, shape "
                f"(C, 3, 3), not {self.kernels.shape}"
            )
        c = self.kernels.shape[0]
        if self.w.shape != (4 * c, c) or self.b.shape != (c,):
            raise ValueError(
                f"NCAModel: a model of {c} channels has w of shape ({4 * c}, {c}) and b of shape "
                f"({c},), not {self.w.shape} and {self.b.shape}"
            )
        if not (
            np.isfinite(self.w).all()
            and np.isfinite(self.b).all()
            and np.isfinite(self.kernels).all()
        ):
            raise ValueError("NCAModel: kernels, w and b must be finite numbers")
        if clip is not None and not 0.0 < clip < math.inf:
            raise ValueError(
                f"NCAModel: clip is above 0 and finite (or None for no clamp), not {clip!r}"
            )
        for array in (self.kernels, self.w, self.b):
            array.setflags(
                write=False
            )  # the shader holds these numbers: a later edit would not reach it
        self.clip = None if clip is None else float(clip)

    @property
    def channels(self) -> int:
        """The number of channels, C."""
        return int(self.kernels.shape[0])

    @property
    def parameters(self) -> int:
        """How many numbers the rule holds, ``4C^2 + C``."""
        return int(self.w.size + self.b.size)

    def save(self, path: str | Path) -> None:
        """Writes the model as an ``.npz`` that ``NCAModel.load`` reads.

        Args:
            path: The file to write, exactly as given (``load`` takes the same path).
        """
        with open(path, "wb") as f:  # exactly this path, whatever its suffix
            np.savez(
                f,
                kernels=self.kernels,
                w=self.w,
                b=self.b,
                clip=np.float32(np.inf if self.clip is None else self.clip),
            )

    @classmethod
    def load(cls, path: str | Path) -> NCAModel:
        """Reads a model written by ``NCAModel.save``.

        Args:
            path: The ``.npz`` file.

        Returns:
            The model.

        Raises:
            ValueError: The file lacks ``kernels``, ``w``, ``b`` or ``clip``, or holds an
                invalid model.
        """
        with np.load(path) as f:
            missing = {"kernels", "w", "b", "clip"} - set(f.files)
            if missing:
                raise ValueError(
                    f"NCAModel.load: {path} is not a saved model, it lacks {sorted(missing)}"
                )
            clip = float(f["clip"])
            return cls(f["kernels"], f["w"], f["b"], None if math.isinf(clip) else clip)

    @classmethod
    def random(
        cls,
        laplacian: int = 2,
        sobel_x: int = 1,
        sobel_y: int = 1,
        scale: float = 0.1,
        seed: int = 0,
    ) -> NCAModel:
        """Small random weights, with that many channels of each filter (in that order): to test
        the machinery.

        They make no texture: a rule that makes one is learned.

        Args:
            laplacian: How many channels see a Laplacian.
            sobel_x: How many channels see a Sobel x.
            sobel_y: How many channels see a Sobel y.
            scale: The standard deviation of the weights.
            seed: The random seed.

        Returns:
            A model of ``laplacian + sobel_x + sobel_y`` channels, clamped to 1.5.

        Raises:
            ValueError: A count is negative or there is no channel.
        """
        if min(laplacian, sobel_x, sobel_y) < 0:
            raise ValueError(
                f"NCAModel.random: the counts of channels are 0 or more, "
                f"not {(laplacian, sobel_x, sobel_y)}"
            )
        rng = np.random.default_rng(seed)
        c = laplacian + sobel_x + sobel_y
        kernels = [_LAPLACIAN] * laplacian + [_SOBEL_X] * sobel_x + [_SOBEL_Y] * sobel_y
        if not kernels:
            raise ValueError("NCAModel.random: a model needs at least one channel")
        return cls(np.array(kernels), rng.normal(0.0, scale, (4 * c, c)), rng.normal(0.0, 0.01, c))

    def reference_step(self, state: ArrayLike) -> NDArray[np.float32]:
        """One step of the rule in numpy, on a torus: what the shaders compute, to test them and
        to run a tiny grid on the CPU.

        Args:
            state: The grid, any array-like of numbers, shape (height, width, C).

        Returns:
            The grid after one step, float32, same shape.

        Raises:
            ValueError: ``state`` is not (height, width, C).
        """
        state = np.asarray(state, dtype=np.float32)
        if state.ndim != 3 or state.shape[2] != self.channels:
            raise ValueError(
                f"NCAModel.reference_step: state is (height, width, {self.channels}), "
                f"not {state.shape}"
            )
        perception = np.empty_like(state)
        for ch in range(self.channels):
            acc = np.zeros(state.shape[:2], dtype=np.float32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    acc += self.kernels[ch, dy + 1, dx + 1] * np.roll(
                        state[..., ch], (-dy, -dx), (0, 1)
                    )
            perception[..., ch] = acc
        z = np.concatenate([state, perception], axis=-1)
        y = np.concatenate([z, np.abs(z)], axis=-1)
        out = (state + y @ self.w + self.b).astype(np.float32)
        return out if self.clip is None else np.clip(out, -self.clip, self.clip)


def _literal(value: float) -> str:
    """A GLSL float literal: always with a point or an exponent (a bare ``0``, which strict
    compilers refuse in a ``float[]``, is ``0.0``)."""
    text = f"{float(value):.9g}"
    return text if any(ch in text for ch in ".e") else text + ".0"


def _step_source(model: NCAModel) -> str:
    """The step's fragment shader for ``model``, with its numbers as constants."""
    c = model.channels
    groups = (c + 3) // 4

    def vec(values) -> str:
        return ", ".join(_literal(v) for v in values)

    clip = 1e30 if model.clip is None else model.clip
    samplers = "\n".join(f"uniform sampler2D s{g};" for g in range(groups))
    fetch = "\n".join(
        f"        vec4 v{g} = texelFetch(s{g}, q, 0);\n"
        + "\n".join(
            f"        n[t * C + {4 * g + k}] = v{g}[{k}];" for k in range(4) if 4 * g + k < c
        )
        for g in range(groups)
    )
    return f"""// One pass of a cellular automaton step: channels pass_i * 4 to pass_i * 4 + 3.
// Generated by kiln.NCA: {c} channels, {model.parameters} numbers.
{samplers}
uniform vec2 size;     // the grid, in cells
uniform int pass_i;    // which four channels this pass writes

const int C = {c};
const float W[{4 * c * c}] = float[{4 * c * c}]({vec(model.w.ravel())});
const float B[{c}] = float[{c}]({vec(model.b)});
// K: channel * 9 + (dy + 1) * 3 + (dx + 1)
const float K[{9 * c}] = float[{9 * c}]({vec(model.kernels.ravel())});
const float CLIP = {_literal(clip)};

vec4 shade(Material m) {{
    vec2 cell = floor(m.uv * size);
    float n[{9 * c}];  // the 3x3 neighbourhood: n[tap * C + channel]
    for (int t = 0; t < 9; t++) {{
        // the torus: whole cells, no filtering
        vec2 at = cell + vec2(float(t % 3 - 1), float(t / 3 - 1)) + size;
        ivec2 q = ivec2(mod(at, size));
{fetch}
    }}
    float z[{2 * c}];
    for (int ch = 0; ch < C; ch++) {{
        float acc = 0.0;
        for (int t = 0; t < 9; t++) {{
            acc += K[ch * 9 + t] * n[t * C + ch];
        }}
        z[ch] = n[4 * C + ch];
        z[C + ch] = acc;
    }}
    vec4 out_v = vec4(0.0);
    for (int k = 0; k < 4; k++) {{
        int j = pass_i * 4 + k;
        if (j < C) {{
            float v = n[4 * C + j] + B[j];
            for (int i = 0; i < 2 * C; i++) {{
                v += z[i] * W[i * C + j] + abs(z[i]) * W[(2 * C + i) * C + j];
            }}
            out_v[k] = clamp(v, -CLIP, CLIP);
        }}
    }}
    return out_v;
}}
"""


class NCA:
    """A grid of cells that a rule (``NCAModel``) updates: make it in ``setup``, call ``step`` once
    a frame, ``draw`` it.

        def setup(self):
            self.nca = kiln.NCA(128, 128, kiln.NCAModel.load("rule.npz"))

        def draw(self):
            self.nca.step()
            self.nca.draw(0, 0, 512, 512)

    The grid starts as uniform noise in [-0.5, 0.5] (``seed`` picks which) and is a torus: the
    cells at one edge are the neighbours of those at the opposite edge. The state lives in float
    images of ``width`` x ``height`` cells, four channels to an image: ``textures[g]`` holds
    channels 4g to 4g + 3 (the last image's unused channels stay 0), and ``texture`` is the first.
    Their numbers run from -1.5 to 1.5 (see ``NCAModel.clip``), so a shader that shows them adds a
    half, as ``draw`` does. To show a channel as a pattern, sample ``texture`` in your own
    ``Shader``.

    ``step`` and ``draw`` do not depend on the drawing style the app has set (a centred rect, no
    fill, a stroke): they draw in their own and leave the app's as it was. Call them outside a
    ``with shader:`` block of your own. Nothing is cleared or drawn to
    the window. A step takes about a millisecond on the GPU for the 588-number published model on
    256 x 144 cells and a fraction of that for the 68-number ones; the time grows with the cells
    and with the square of the channels.

    Args:
        width: The grid's width in cells, 1 or more.
        height: The grid's height in cells, 1 or more.
        model: The rule.
        seed: Which uniform noise the grid starts from.

    Attributes:
        width: As above.
        height: As above.
        model: As above.
        steps: How many steps have run since the grid was made or last reset.
        textures: The state, one float image of four channels per group of four; the order changes
            after each step, so read it each frame, do not keep it.
        texture: The first four channels, as a texture to sample.

    Raises:
        ValueError: ``width`` or ``height`` is below 1.
        RuntimeError: Made before the app is running (make it in ``setup``).

    See also: ``NCAModel``, ``Shader``, ``Fbo``.
    """

    def __init__(self, width: int, height: int, model: NCAModel, seed: int = 0) -> None:
        if width < 1 or height < 1:
            raise ValueError(f"NCA: the grid is at least 1 x 1 cells, not {width} x {height}")
        self.width, self.height, self.model = int(width), int(height), model
        groups = (model.channels + 3) // 4
        self._grids = [Fbo(self.width, self.height, TextureFormat.RGBA32F) for _ in range(groups)]
        self._spare = [Fbo(self.width, self.height, TextureFormat.RGBA32F) for _ in range(groups)]
        for fbo in (*self._grids, *self._spare):
            fbo.texture.wrap = TextureWrap.REPEAT  # for the user's own shader: the grid is a torus
        self._step_shader = Shader(_step_source(model))
        self._show_shader = Shader(_SHOW)
        self.steps = 0
        self.reset(seed)

    @property
    def textures(self) -> list[Texture]:
        """The state's float images, four channels each."""
        return [fbo.texture for fbo in self._grids]

    @property
    def texture(self) -> Texture:
        """The first four channels as a texture."""
        return self._grids[0].texture

    def reset(self, seed: int = 0) -> None:
        """Back to uniform noise in [-0.5, 0.5].

        Args:
            seed: Which noise; the same seed gives the same grid.
        """
        c, groups = self.model.channels, len(self._grids)
        state = np.zeros(
            (self.height, self.width, groups * 4), dtype=np.float32
        )  # the unused channels stay 0
        state[..., :c] = (
            np.random.default_rng(seed)
            .uniform(-0.5, 0.5, (self.height, self.width, c))
            .astype(np.float32)
        )
        for g, fbo in enumerate(self._grids):
            fbo.texture.upload(np.ascontiguousarray(state[..., 4 * g : 4 * g + 4]))
        self.steps = 0

    def step(self, n: int = 1) -> None:
        """Runs the rule ``n`` times over the whole grid.

        Args:
            n: How many steps, 0 or more.

        Raises:
            ValueError: ``n`` is negative.
        """
        if n < 0:
            raise ValueError(f"NCA.step: n is 0 or more, not {n}")
        shader = self._step_shader
        for _ in range(n):
            for g, grid in enumerate(self._grids):
                shader[f"s{g}"] = grid
            shader["size"] = (float(self.width), float(self.height))
            for g, target in enumerate(self._spare):
                shader["pass_i"] = g
                with (
                    target,
                    style(
                        fill="white", stroke=None, rect_mode=RectMode.CORNER, blend=Blend.REPLACE
                    ),
                ):
                    with shader:
                        rect(0, 0, self.width, self.height)
            self._grids, self._spare = self._spare, self._grids
            self.steps += 1

    def draw(self, x: float, y: float, w: float, h: float) -> None:
        """Draws the first three channels as an opaque colour (a half added), scaled to the
        rectangle, interpolated between cells (across the torus's seam too).

        Args:
            x: The left edge, in points.
            y: The top edge.
            w: The width.
            h: The height.
        """
        self._show_shader["grid"] = self._grids[0]
        self._show_shader["size"] = (float(self.width), float(self.height))
        # Blend.REPLACE reads the cells as stored: otherwise channel 3, which is alpha,
        # un-premultiplies the rest
        with (
            style(fill="white", stroke=None, rect_mode=RectMode.CORNER, blend=Blend.REPLACE),
            self._show_shader,
        ):
            rect(x, y, w, h)

    def read(self) -> NDArray[np.float32]:
        """The state as an array, shape (height, width, C): for tests, stills and a CPU look at
        the grid.

        Returns:
            Float32 numbers, top row first.
        """
        return np.concatenate([fbo.read() for fbo in self._grids], axis=-1)[
            ..., : self.model.channels
        ]
