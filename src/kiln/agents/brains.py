"""Brains: a small neural network for every agent, all run in one batched pass.

Every agent has its own weights, read from its genes (``Genome.weights``), so brains are
not trained but evolved: the agents whose brains do well have children, whose brains are
their parents', mutated. One ``forward`` runs every agent's network at once, as a few
batched matrix products over the whole population, with no loop over agents::

    brains = agents.Brains(layers=(16, 12, 2))
    genome = agents.Genome(pop, {}, weight_count=brains.weight_count)
    genome.randomize(rng)
    inputs = agents.rays(pop, 8, np.pi, 120, kinds=("food", "hunter"))  # (n, 16), 0 to 1
    outputs = brains.forward(genome.weights, inputs)                    # (n, 2)
    pop.vel[:] = agents.drive(pop, outputs, dt, max_speed=90, max_turn=4)

A gene ``g`` in [0, 1] is the weight ``2 g - 1``, in [-1, 1], so the genes mutate and
cross like any others and stay in their range. Networks of a fixed shape whose weights
evolve by a genetic algorithm, with no gradient, follow David Montana and Lawrence
Davis, *Training Feedforward Neural Networks Using Genetic Algorithms* (1989).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from kiln._modes import Mode
from kiln.agents._vec import _per_agent
from kiln.agents.population import Population


class Activation(Mode):
    """What a layer of a ``Brains`` does to its sums.

    Attributes:
        TANH: ``tanh``, in (-1, 1). The default.
        RELU: ``max(0, x)``.
        SIGMOID: ``1 / (1 + exp(-x))``, in (0, 1), worked out as ``(1 + tanh(x / 2)) / 2``
            so large sums don't overflow.
        LINEAR: The sums as they are.

    See also: ``Brains``, ``drive``.
    """

    TANH = "tanh"
    RELU = "relu"
    SIGMOID = "sigmoid"
    LINEAR = "linear"


def _activate(x: np.ndarray, how: Activation) -> np.ndarray:
    """Applies an activation to ``x``, in place where it can; returns the result."""
    if how is Activation.TANH:
        return np.tanh(x, out=x)
    if how is Activation.RELU:
        return np.maximum(x, 0.0, out=x)
    if how is Activation.SIGMOID:
        x *= 0.5
        np.tanh(x, out=x)
        x += 1.0
        x *= 0.5
        return x
    return x


class Brains:
    """The shape of a small neural network that every agent of a population runs.

    The network is fully connected: each layer's outputs are the activation of a
    weighted sum of the layer before, plus a bias. ``Brains`` holds only the shape; the
    weights are per agent, an (n, weight_count) array of genes in [0, 1] (usually
    ``Genome.weights``), each gene ``g`` standing for the weight ``2 g - 1``. For each
    layer of ``a`` inputs and ``b`` outputs, an agent's genes hold the ``a * b`` weights
    (input by input, so the weights from input ``i`` are genes ``i * b`` to
    ``i * b + b - 1``) and then the ``b`` biases.

    What a brain and its world cost, for 5,000 agents on an Apple M3 Pro with numpy only,
    at a load average of 2 to 3.5 (``uv run python bench/agents.py`` times the ecosystem
    step and the brains; the rays were timed apart):

    | Step | 5,000 agents | Gate |
    |---|---|---|
    | one ecosystem step (sense, steer up a field, move, eat, die, breed) | about 1.4 ms | 4 ms |
    | one brain pass, 16 -> 16 -> 4, float64 | about 0.75 ms | 1 ms |
    | the same in float32 (``dtype=np.float32``, the genes cast once) | about 0.45 ms | 0.6 ms |
    | ``rays``: 4,000 seers, 8 rays x 2 kinds, a 1024 x 1024 world, reach 60 | about 9 ms | |
    | the same at reach 140 | about 32 ms | |

    The ecosystem step steers up a 256 x 256 field, then ``take``, ``metabolize``, ``die``,
    ``reproduce`` and the field's ``step``; the rays see 800 food and 200 hunters, radii 9
    and 16. The step and the brain pass fit in a 16.7 ms frame many times over. The rays are the
    expensive part, and their cost grows with the reach, since a longer ray has more of the
    world to search: for 4,000 seers they fit in a frame at reach 60 and take about two at
    reach 140. For thousands of seers, keep the reach short or the rays few.

    Args:
        layers: The number of values in each layer, inputs first and outputs last, such
            as ``(16, 12, 2)``: 16 inputs, a hidden layer of 12, 2 outputs. At least two.
        activation: The activation of the hidden layers, an ``Activation``.
        output: The activation of the output layer. ``TANH``, the default, gives outputs
            in (-1, 1), as ``drive`` wants.

    Attributes:
        layers: The layer sizes, a tuple.
        activation: The hidden layers' ``Activation``.
        output: The output layer's ``Activation``.

    Raises:
        ValueError: If there are fewer than two layers, a size is below 1, or an
            activation is not an ``Activation``.

    See also: ``Activation``, ``rays``, ``drive``.
    """

    def __init__(
        self,
        layers: Sequence[int] = (16, 16, 4),
        activation: Activation | str = Activation.TANH,
        *,
        output: Activation | str = Activation.TANH,
    ):
        layers = tuple(int(size) for size in layers)
        if len(layers) < 2 or min(layers) < 1:
            raise ValueError(f"layers needs two or more sizes of 1 or more, got {layers}")
        self.layers = layers
        self.activation = Activation(activation)
        self.output = Activation(output)
        self._blocks = []  # each layer's (start, weights end, biases end) in the genes
        start = 0
        for a, b in zip(layers, layers[1:], strict=False):
            self._blocks.append((start, start + a * b, start + a * b + b))
            start += a * b + b
        self._count = start

    def __repr__(self) -> str:
        shape = " -> ".join(str(size) for size in self.layers)
        return (
            f"<Brains {shape}, {self.activation.value}, output {self.output.value}, "
            f"{self._count} weights each>"
        )

    @property
    def weight_count(self) -> int:
        """The number of genes each agent's network needs: its weights and biases."""
        return self._count

    def forward(
        self, weights: ArrayLike, inputs: ArrayLike, *, dtype: DTypeLike = np.float64
    ) -> np.ndarray:
        """Runs every agent's network on its inputs, all at once.

        Each layer is one batched matrix product over the agents. The weights are read
        as ``2 g - 1`` from the genes without making a copy of them: the sum
        ``x . (2 g - 1)`` is worked out as ``2 (x . g) - sum(x)``.

        ``dtype=np.float32`` runs the network in single precision, about twice as fast
        for thousands of agents, to within about 1e-5 of float64. Genes of another
        dtype are copied to it on every call, so for the speed cast them once a
        generation, when they change, and pass the copy::

            w32 = genome.weights.astype(np.float32)  # after each next_generation
            outputs = brains.forward(w32, inputs, dtype=np.float32)

        Args:
            weights: (n, weight_count) genes in [0, 1], one row per agent, such as
                ``genome.weights``.
            inputs: (n, layers[0]) inputs, one row per agent.
            dtype: The precision to run in: ``np.float64`` (the default) or
                ``np.float32``.

        Returns:
            (n, layers[-1]) outputs, a new array of ``dtype``.

        Raises:
            ValueError: If the shapes don't fit the network or each other, or ``dtype``
                is neither float64 nor float32.
        """
        dtype = np.dtype(dtype)
        if dtype not in (np.float64, np.float32):
            raise ValueError(f"dtype must be np.float64 or np.float32, got {dtype}")
        genes = np.asarray(weights, dtype)
        x = np.asarray(inputs, dtype)
        if x.ndim != 2 or x.shape[1] != self.layers[0]:
            raise ValueError(f"inputs needs shape (n, {self.layers[0]}), got {x.shape}")
        n = len(x)
        if genes.shape != (n, self._count):
            raise ValueError(
                f"weights needs shape ({n}, {self._count}) for {n} agents' inputs, "
                f"got {genes.shape}"
            )
        last = len(self._blocks) - 1
        for layer, (start, mid, end) in enumerate(self._blocks):
            a, b = self.layers[layer], self.layers[layer + 1]
            w = genes[:, start:mid].reshape(n, a, b)
            s = np.matmul(x[:, None, :], w).reshape(n, b)
            s *= 2.0
            s -= x.sum(axis=1, keepdims=True)
            s += genes[:, mid:end] * 2.0
            s -= 1.0
            x = _activate(s, self.output if layer == last else self.activation)
        return x


def drive(
    pop: Population,
    outputs: ArrayLike,
    dt: float,
    *,
    max_speed: ArrayLike,
    max_turn: float,
) -> np.ndarray:
    """New velocities from two outputs per agent: one turns it, the other sets its speed.

    The first output, in [-1, 1], turns each agent's heading (the way its velocity
    points) by up to ``max_turn`` radians per second, positive toward +y. The second,
    in [-1, 1], sets its speed from 0 (at -1) to ``max_speed`` (at 1). Outputs past
    [-1, 1] are clipped. Set them with ``pop.vel[:] = drive(...)``.

    The heading lives in the velocity: there is no separate heading field. An agent
    told to stop keeps a crawl of a millionth of ``max_speed``, so its velocity still
    holds its heading for the next step; but one whose velocity is zeroed (by a wall,
    or by your code) loses its heading and turns from +x again.

    Args:
        pop: A 2D population.
        outputs: (n, 2) or wider: the turn and the speed, as from ``Brains.forward``
            with a ``TANH`` output. Columns after the first two are ignored.
        dt: The step length in seconds, 0 or more.
        max_speed: The top speed, 0 or more: one for all, or (n,).
        max_turn: The fastest turn, in radians per second, 0 or more.

    Returns:
        (n, 2) velocities.

    Raises:
        ValueError: If the population is not 2D, ``outputs`` is not (n, 2) or wider, or
            ``dt``, ``max_speed`` or ``max_turn`` is negative, not finite or (for
            ``max_speed``) neither one number nor one per agent.
    """
    if pop.dim != 2:
        raise ValueError(f"drive steers in 2D, not {pop.dim}D")
    out = np.asarray(outputs, np.float64)
    n = len(pop)
    if out.ndim != 2 or out.shape[0] != n or out.shape[1] < 2:
        raise ValueError(f"outputs needs shape ({n}, 2) or wider, got {out.shape}")
    if not 0 <= dt < np.inf:
        raise ValueError(f"dt must be finite and 0 or more, got {dt!r}")
    if not 0 <= max_turn < np.inf:
        raise ValueError(f"max_turn must be finite and 0 or more, got {max_turn!r}")
    top = _per_agent("max_speed", max_speed, n)
    out = np.clip(out[:, :2], -1.0, 1.0)
    angle = np.arctan2(pop.vel[:, 1], pop.vel[:, 0]) + out[:, 0] * (float(max_turn) * dt)
    speed = np.maximum(top * (out[:, 1] + 1.0) * 0.5, top * 1e-6)
    return np.column_stack([np.cos(angle), np.sin(angle)]) * speed[..., None]
