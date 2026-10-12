"""Fields: values on a grid over the world, which agents sense, eat and leave behind.

A ``Field`` holds one amount per cell (food, pheromone, heat) over the world rectangle
from ``(0, 0)`` to ``extent``. Agents ``deposit`` into it, ``sample`` it, follow its
``gradient`` and ``take`` from it; once per simulation step, ``step(dt)`` spreads it
(diffusion), fades it (decay) and grows it back toward ``cap``::

    food = agents.Field((256, 144), extent=(1280, 720), regrow=0.05, cap=1.0)
    trail = agents.Field((256, 144), extent=(1280, 720), diffuse=40.0, decay=0.5)
    for dt in kiln.fixed_steps(60):
        pop.energy += food.take(pop.pos, 0.5 * dt)
        trail.deposit(pop.pos, 2.0 * dt)
        food.step(dt)
        trail.step(dt)

A ``FlowField`` holds one vector per cell; ``agents.follow`` steers agents along it.

Both grids are 2D and wrap around their edges, like a torus: the cell past the right
edge is the first cell on the left. Diffusion spreads across the edges, and a position
outside the world samples, deposits and takes where it lands once wrapped, so a world
whose positions wrap (``pop.pos %= extent``) and its fields agree. The maths is numpy
on the CPU; only ``Field.draw`` needs a window.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from kiln.math import signed_noise


class _Grid:
    """A 2D grid of cells over the world rectangle from (0, 0) to ``extent``, wrapping."""

    def __init__(self, shape: tuple[int, int], extent: tuple[float, float]):
        shape = tuple(int(s) for s in shape)
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError(f"shape must be two cell counts of 1 or more, got {shape}")
        size = np.asarray(extent, np.float64)
        if size.shape != (2,) or not (np.isfinite(size).all() and (size > 0).all()):
            raise ValueError(f"extent must be a finite width and height above 0, got {extent}")
        self.shape: tuple[int, int] = shape
        self.extent: tuple[float, float] = (float(size[0]), float(size[1]))
        self._cell = size / shape

    @property
    def cell(self) -> tuple[float, float]:
        """The width and height of one cell, in world units."""
        return float(self._cell[0]), float(self._cell[1])

    def _points(self, pos: ArrayLike) -> np.ndarray:
        pos = np.asarray(pos, np.float64)
        if pos.ndim != 2 or pos.shape[1] != 2:
            raise ValueError(f"positions must be (n, 2), got shape {pos.shape}")
        return pos

    def _cells(self, pos: np.ndarray) -> np.ndarray:
        """The flat index of the cell each position lies in, wrapped."""
        nx, ny = self.shape
        i = np.floor(pos[:, 0] / self._cell[0]).astype(np.intp) % nx
        j = np.floor(pos[:, 1] / self._cell[1]).astype(np.intp) % ny
        return i * ny + j

    def _corners(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The four cells around each position and their bilinear weights, both (4, n).

        Cell centres sit at ``(i + 0.5) * cell``; a position on a centre has all its
        weight on that cell. Flat indices, wrapped.
        """
        nx, ny = self.shape
        u = pos[:, 0] / self._cell[0] - 0.5
        v = pos[:, 1] / self._cell[1] - 0.5
        i0, j0 = np.floor(u), np.floor(v)
        fx, fy = u - i0, v - j0
        i0 = i0.astype(np.intp) % nx
        j0 = j0.astype(np.intp) % ny
        i1 = (i0 + 1) % nx
        j1 = (j0 + 1) % ny
        index = np.stack([i0 * ny + j0, i1 * ny + j0, i0 * ny + j1, i1 * ny + j1])
        weight = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        return index, weight


def _amounts(amount: ArrayLike, n: int, what: str) -> np.ndarray:
    amount = np.asarray(amount, np.float64)
    if (amount < 0).any():
        raise ValueError(f"{what} amounts must be 0 or more, got {amount!r}")
    return np.broadcast_to(amount, (n,))


class Field(_Grid):
    """Amounts on a grid over the world: food, pheromone, heat. Agents sense and change it.

    ``values[i, j]`` is the amount in the cell whose centre is at ``((i + 0.5) *
    cell[0], (j + 0.5) * cell[1])``, so ``values.sum()`` is the total in the world.
    The grid wraps around its edges (see ``kiln.agents.fields``).

    ``step(dt)`` changes it over time, in this order:

    - **diffuse** spreads it like heat: the 5-point Laplacian (``np.roll``), with as
      many substeps as keep it stable, so any ``dt`` is safe. It moves amounts between
      cells and never changes the total.
    - **decay** fades every cell by ``exp(-decay * dt)``: the total halves every
      ``ln 2 / decay`` seconds.
    - **regrow** moves every cell toward ``cap`` by ``1 - exp(-regrow * dt)`` of the
      gap, so an eaten patch grows back, fast at first and slower as it fills.

    The rates are plain attributes, which a sketch can change at any time.

    Args:
        shape: The number of cells across and down, ``(nx, ny)``.
        extent: The world's width and height, in world units.
        diffuse: How fast it spreads, in world units squared per second: a spot spreads
            over about ``sqrt(4 * diffuse * t)`` units in ``t`` seconds. 0 for none.
        decay: How fast it fades, per second. 0 for never.
        regrow: How fast it grows back toward ``cap``, per second. 0 for never; needs
            a ``cap``.
        cap: The most a cell holds. A deposit past it is lost, and regrowth stops
            there. None for no limit.

    Attributes:
        shape: ``(nx, ny)``, the number of cells across and down.
        extent: ``(width, height)`` of the world in world units.
        diffuse: The diffusion rate, world units squared per second.
        decay: The decay rate, per second.
        regrow: The regrowth rate toward ``cap``, per second.
        cap: The most a cell holds, or None.

    Raises:
        ValueError: If the shape or extent is not a 2D grid over a world of some size, a
            rate is negative, ``cap`` is not above 0, or ``regrow`` has no ``cap``.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        extent: tuple[float, float],
        *,
        diffuse: float = 0.0,
        decay: float = 0.0,
        regrow: float = 0.0,
        cap: float | None = None,
    ):
        super().__init__(shape, extent)
        for name, rate in (("diffuse", diffuse), ("decay", decay), ("regrow", regrow)):
            if not rate >= 0:
                raise ValueError(f"{name} must be 0 or more, got {rate!r}")
        if cap is not None and not cap > 0:
            raise ValueError(f"cap must be above 0 or None, got {cap!r}")
        if regrow and cap is None:
            raise ValueError("regrow grows a field back toward its cap: give it a cap")
        self.diffuse = float(diffuse)
        self.decay = float(decay)
        self.regrow = float(regrow)
        self.cap = None if cap is None else float(cap)
        self._values = np.zeros(self.shape)
        self._image = None

    @property
    def values(self) -> np.ndarray:
        """The amount in each cell, an (nx, ny) float64 array: edit it in place."""
        return self._values

    def __repr__(self) -> str:
        nx, ny = self.shape
        w, h = self.extent
        return f"<Field {nx}x{ny} over {w:g}x{h:g}, total {self._values.sum():g}>"

    def deposit(self, pos: ArrayLike, amount: ArrayLike) -> None:
        """Adds amounts at positions, each split between the four nearest cells.

        The split is bilinear, so an agent moving smoothly leaves a smooth trail, and the
        cells gain exactly ``amount`` in all (less what a ``cap`` cuts off).

        Args:
            pos: (n, 2) positions in world units.
            amount: The amount each position adds: one for all, or (n,). 0 or more.

        Raises:
            ValueError: If the positions are not (n, 2) or an amount is negative.
        """
        pos = self._points(pos)
        index, weight = self._corners(pos)
        added = weight * _amounts(amount, len(pos), "deposit")
        flat = self._values.reshape(-1)
        flat += np.bincount(index.ravel(), added.ravel(), flat.size)
        if self.cap is not None:
            np.minimum(flat, self.cap, out=flat)

    def sample(self, pos: ArrayLike) -> np.ndarray:
        """The field at each position, interpolated bilinearly between cell centres.

        Args:
            pos: (n, 2) positions in world units.

        Returns:
            (n,) values.

        Raises:
            ValueError: If the positions are not (n, 2).
        """
        index, weight = self._corners(self._points(pos))
        return np.einsum("ij,ij->j", self._values.reshape(-1)[index], weight)

    def gradient(self, pos: ArrayLike) -> np.ndarray:
        """The slope of the field at each position: which way it rises, and how steeply.

        Central differences between neighbouring cells, interpolated bilinearly, in amount
        per world unit. ``agents.seek`` toward ``pos + gradient`` climbs toward more food.

        Args:
            pos: (n, 2) positions in world units.

        Returns:
            (n, 2) slopes along x and y.

        Raises:
            ValueError: If the positions are not (n, 2).
        """
        index, weight = self._corners(self._points(pos))
        v = self._values
        out = np.empty((len(weight[0]), 2))
        for axis in (0, 1):
            slope = (np.roll(v, -1, axis) - np.roll(v, 1, axis)) / (2 * self._cell[axis])
            out[:, axis] = np.einsum("ij,ij->j", slope.reshape(-1)[index], weight)
        return out

    def take(self, pos: ArrayLike, amount: ArrayLike) -> np.ndarray:
        """Removes up to ``amount`` at each position, from the cell it lies in.

        Agents never get more than is there. When the agents in a cell ask for more than
        it holds, they share what it holds in proportion to what each asked for, and the
        cell is left empty::

            pop.energy += food.take(pop.pos, bite * dt)

        Args:
            pos: (n, 2) positions in world units.
            amount: How much each agent tries to take: one for all, or (n,). 0 or more.

        Returns:
            (n,) what each agent got: at most its ``amount``, and at most what its cell
            held.

        Raises:
            ValueError: If the positions are not (n, 2) or an amount is negative.
        """
        pos = self._points(pos)
        asked = _amounts(amount, len(pos), "take")
        cell = self._cells(pos)
        flat = self._values.reshape(-1)
        wanted = np.bincount(cell, asked, flat.size)
        held = np.maximum(flat, 0.0)
        short = wanted > held
        share = np.where(short, held / np.where(short, wanted, 1.0), 1.0)
        got = np.minimum(asked * share[cell], held[cell])
        flat[:] = np.where(short, 0.0, flat - wanted)
        return got

    def step(self, dt: float) -> None:
        """Advances the field by ``dt`` seconds: diffuse, then decay, then regrow.

        Args:
            dt: The step length in seconds, 0 or more.

        Raises:
            ValueError: If ``dt`` is negative.
        """
        if not dt >= 0:
            raise ValueError(f"dt must be 0 or more, got {dt!r}")
        v = self._values
        if self.diffuse > 0 and dt > 0:
            rate = self.diffuse * dt / self._cell**2  # per axis, per step
            # Explicit steps are stable while the rates add up to 1/2; at 1/4 the centre
            # keeps half its weight, so a checkerboard dies out instead of flickering.
            substeps = max(1, math.ceil(rate.sum() / 0.25))
            rx, ry = rate / substeps
            for _ in range(substeps):
                lap_x = np.roll(v, 1, 0) + np.roll(v, -1, 0) - 2 * v
                lap_y = np.roll(v, 1, 1) + np.roll(v, -1, 1) - 2 * v
                v += rx * lap_x + ry * lap_y
        if self.decay > 0:
            v *= math.exp(-self.decay * dt)
        if self.regrow > 0:
            v += (self.cap - v) * -math.expm1(-self.regrow * dt)

    def draw(
        self,
        x: float = 0.0,
        y: float = 0.0,
        w: float | None = None,
        h: float | None = None,
        *,
        scale: float | None = None,
    ) -> None:
        """Draws the field as a picture, one pixel per cell, in the current colour.

        Each cell is as opaque as its amount is to ``scale``: empty cells are clear and
        cells at ``scale`` or more are the full colour, so a field draws over the scene
        like a stain. The pixels are smoothed when drawn larger than the grid. It uploads
        the cells to a texture at every call; draw it once per frame.

        Args:
            x: Left edge, in points.
            y: Top edge, in points.
            w: Drawn width; defaults to the world's width.
            h: Drawn height; defaults to the world's height.
            scale: The amount drawn fully opaque; defaults to ``cap``, or to the field's
                largest value when it has no cap.

        Raises:
            RuntimeError: If no App is running.
        """
        from kiln.graphics.image import Image

        if scale is None:
            scale = self.cap if self.cap is not None else float(self._values.max())
        pixels = np.empty((self.shape[1], self.shape[0], 2), np.uint8)
        pixels[..., 0] = 255
        level = self._values.T * (255.0 / scale) if scale > 0 else np.zeros(pixels.shape[:2])
        np.rint(np.clip(level, 0, 255), out=level)
        pixels[..., 1] = level
        if self._image is None:
            self._image = Image()
        self._image.set_from_pixels(pixels)
        self._image.draw(
            x, y, self.extent[0] if w is None else w, self.extent[1] if h is None else h
        )


class FlowField(_Grid):
    """A direction on a grid over the world, for ``agents.follow`` to steer agents along.

    ``vectors[i, j]`` is the flow in the cell whose centre is at ``((i + 0.5) *
    cell[0], (j + 0.5) * cell[1])``. Fill it with ``from_noise`` or by hand
    (``flow.vectors[..., 0] = 1`` for a wind blowing right). Between cell centres it is
    interpolated bilinearly, and the grid wraps around its edges.

    Args:
        shape: The number of cells across and down, ``(nx, ny)``.
        extent: The world's width and height, in world units.

    Attributes:
        shape: ``(nx, ny)``, the number of cells across and down.
        extent: ``(width, height)`` of the world in world units.

    Raises:
        ValueError: If the shape or extent is not a 2D grid over a world of some size.
    """

    def __init__(self, shape: tuple[int, int], extent: tuple[float, float]):
        super().__init__(shape, extent)
        self._vectors = np.zeros((*self.shape, 2))

    @property
    def vectors(self) -> np.ndarray:
        """The flow in each cell, an (nx, ny, 2) float64 array: edit it in place."""
        return self._vectors

    def __repr__(self) -> str:
        nx, ny = self.shape
        w, h = self.extent
        return f"<FlowField {nx}x{ny} over {w:g}x{h:g}>"

    def from_noise(self, scale: float, t: float = 0.0) -> None:
        """Fills the field with unit vectors that turn smoothly across it, from noise.

        Each cell's angle is ``2 * pi * signed_noise(x * scale, y * scale, t)`` at its
        centre, in radians: ``scale`` sets the size of the swirls (``0.01`` turns over
        about a hundred world units), and moving ``t`` slowly animates them. The same
        arguments give the same field.

        Args:
            scale: Noise frequency per world unit.
            t: The time coordinate of the noise.
        """
        nx, ny = self.shape
        x = (np.arange(nx) + 0.5)[:, None] * self._cell[0]
        y = (np.arange(ny) + 0.5)[None, :] * self._cell[1]
        x, y = np.broadcast_arrays(x * scale, y * scale)
        angle = 2 * np.pi * signed_noise(x, y, np.full(x.shape, float(t)))
        self._vectors[..., 0] = np.cos(angle)
        self._vectors[..., 1] = np.sin(angle)

    def sample(self, pos: ArrayLike) -> np.ndarray:
        """The flow at each position, interpolated bilinearly between cell centres.

        Args:
            pos: (n, 2) positions in world units.

        Returns:
            (n, 2) flow vectors.

        Raises:
            ValueError: If the positions are not (n, 2).
        """
        index, weight = self._corners(self._points(pos))
        return np.einsum("ijk,ij->jk", self._vectors.reshape(-1, 2)[index], weight)
