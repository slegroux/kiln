"""Fields: values on a grid over the world, which agents sense, eat and leave behind.

A ``Field`` holds one amount per cell (food, pheromone, heat) over the world rectangle
from ``(0, 0)`` to ``extent``. Agents ``deposit`` into it, ``sample`` it, follow its
``gradient`` and ``take`` from it; once per simulation step, ``step(dt)`` spreads it
(diffusion), fades it (decay) and grows it back toward ``cap``::

    food = agents.Field((256, 144), extent=(1280, 720), regrowth=0.05, cap=1.0)
    trail = agents.Field((256, 144), extent=(1280, 720), diffusion=40.0, decay=0.5)
    for dt in kiln.clock.fixed_steps(60):
        pop.energy += food.take(pop.pos, 0.5 * dt)
        trail.deposit(pop.pos, 2.0 * dt)
        food.step(dt)
        trail.step(dt)

A ``FlowField`` holds one vector per cell; ``agents.follow`` steers agents along it.
It can be a ``current`` that turns over time. Agents ``stir`` and ``drag`` wakes into it,
which its ``step(dt)`` spreads and fades, and it carries a field stepped with it,
``smoke.step(dt, flow=wind)``.

Both grids are 2D. What happens at their edges is their ``edge``, a ``FieldEdge``:

- ``FieldEdge.WRAP``, the default, wraps them like a torus: the cell past the right
  edge is the first cell on the left. Diffusion spreads across the edges, and a position
  outside the world samples, deposits and takes where it lands once wrapped, so a world
  whose positions wrap (``pop.pos %= extent``) and its fields agree.
- ``FieldEdge.CLOSED`` walls them in: nothing diffuses out through an edge, and a
  position outside the world is moved to the nearest point inside it.

``pop.sense`` doesn't wrap, whatever the edge: in a wrapping world, agents on either
side of the seam share the field there but don't sense each other.

The maths is numpy on the CPU, and depositing and carrying a field on a flow are compiled
with numba at their first use; only ``Field.draw`` needs a window.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from kiln._modes import Mode
from kiln.math import signed_noise


class FieldEdge(Mode):
    """What a ``Field`` or ``FlowField`` does at the edges of its world.

    Attributes:
        WRAP: The edges wrap round, like a torus: what leaves on the right comes back on
            the left, and positions outside the world wrap back into it. The default.
        CLOSED: The edges are walls: nothing diffuses out through them (each edge cell's
            missing neighbour is the cell itself), and positions outside the world are
            moved to the nearest point inside it.

    See also: ``Field``, ``FlowField``, ``Fluid``.
    """

    WRAP = "wrap"
    CLOSED = "closed"


class _Grid:
    """A 2D grid of cells over the world rectangle from (0, 0) to ``extent``."""

    def __init__(self, shape: tuple[int, int], extent: tuple[float, float], edge: FieldEdge | str):
        counts = tuple(int(s) for s in shape)
        if len(counts) != 2 or min(counts) < 1:
            raise ValueError(f"shape must be two cell counts of 1 or more, got {counts}")
        size = np.asarray(extent, np.float64)
        if size.shape != (2,) or not (np.isfinite(size).all() and (size > 0).all()):
            raise ValueError(f"extent must be a finite width and height above 0, got {extent}")
        self.shape: tuple[int, int] = (counts[0], counts[1])
        self.extent: tuple[float, float] = (float(size[0]), float(size[1]))
        self._cell = size / self.shape
        self.edge = edge

    @property
    def cell(self) -> tuple[float, float]:
        """The width and height of one cell, in world units."""
        return float(self._cell[0]), float(self._cell[1])

    @property
    def edge(self) -> FieldEdge:
        """What happens at the edges of the world: ``FieldEdge.WRAP`` or ``CLOSED``."""
        return self._edge

    @edge.setter
    def edge(self, edge: FieldEdge | str) -> None:
        self._edge = FieldEdge(edge)

    def _points(self, pos: ArrayLike) -> np.ndarray:
        pos = np.asarray(pos, np.float64)
        if pos.ndim != 2 or pos.shape[1] != 2:
            raise ValueError(f"positions must be (n, 2), got shape {pos.shape}")
        if not np.isfinite(pos).all():
            raise ValueError("positions must be finite to find their cells")
        return pos

    def _cells(self, pos: np.ndarray) -> np.ndarray:
        """The flat index of the cell each position lies in, wrapped or clamped."""
        nx, ny = self.shape
        i = np.floor(pos[:, 0] / self._cell[0]).astype(np.intp)
        j = np.floor(pos[:, 1] / self._cell[1]).astype(np.intp)
        if self._edge is FieldEdge.WRAP:
            i %= nx
            j %= ny
        else:
            np.clip(i, 0, nx - 1, out=i)
            np.clip(j, 0, ny - 1, out=j)
        return i * ny + j

    def _corners(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The four cells around each position and their bilinear weights, both (4, n).

        Cell centres sit at ``(i + 0.5) * cell``; a position on a centre has all its
        weight on that cell. Flat indices, wrapped; with closed edges, a position past the
        outermost cell centres takes the edge cells' values.
        """
        nx, ny = self.shape
        u = pos[:, 0] / self._cell[0] - 0.5
        v = pos[:, 1] / self._cell[1] - 0.5
        if self._edge is FieldEdge.WRAP:
            i0, j0 = np.floor(u), np.floor(v)
            fx, fy = u - i0, v - j0
            i0 = i0.astype(np.intp) % nx
            j0 = j0.astype(np.intp) % ny
            i1 = (i0 + 1) % nx
            j1 = (j0 + 1) % ny
        else:
            u = np.clip(u, 0, nx - 1)
            v = np.clip(v, 0, ny - 1)
            i0 = np.clip(np.floor(u), 0, max(nx - 2, 0))
            j0 = np.clip(np.floor(v), 0, max(ny - 2, 0))
            fx, fy = u - i0, v - j0
            i0 = i0.astype(np.intp)
            j0 = j0.astype(np.intp)
            i1 = np.minimum(i0 + 1, nx - 1)
            j1 = np.minimum(j0 + 1, ny - 1)
        index = np.stack([i0 * ny + j0, i1 * ny + j0, i0 * ny + j1, i1 * ny + j1])
        weight = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        return index, weight

    def _sides(self, v: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
        """Each cell's neighbours before and after it along ``axis``, across the edges.

        Wrapped, or with closed edges the edge cell itself in place of the missing one.
        """
        if self._edge is FieldEdge.WRAP:
            return np.roll(v, 1, axis), np.roll(v, -1, axis)
        n = v.shape[axis]
        before = np.take(v, np.maximum(np.arange(n) - 1, 0), axis)
        after = np.take(v, np.minimum(np.arange(n) + 1, n - 1), axis)
        return before, after

    def _spread(self, v: np.ndarray, diffusion: float, dt: float) -> None:
        """Spreads ``v`` in place like heat over ``dt`` seconds; ``v`` may hold more per cell."""
        rate = diffusion * dt / self._cell**2  # per axis, per step
        # Explicit steps are stable while the rates add up to 1/2; at 1/4 the centre
        # keeps half its weight, so a checkerboard dies out instead of flickering.
        substeps = max(1, math.ceil(rate.sum() / 0.25))
        rx, ry = rate / substeps
        for _ in range(substeps):
            before_x, after_x = self._sides(v, 0)
            before_y, after_y = self._sides(v, 1)
            lap_x = before_x + after_x - 2 * v
            lap_y = before_y + after_y - 2 * v
            v += rx * lap_x + ry * lap_y


def _check_dt(dt: float) -> None:
    if not 0 <= dt < math.inf:
        raise ValueError(f"dt must be 0 or more and finite, got {dt!r}")


def _per_point(value: ArrayLike, n: int, what: str) -> np.ndarray:
    """``value`` as (n, 2): one ``(x, y)`` for all ``n`` points, or one each."""
    value = np.asarray(value, np.float64)
    if value.shape not in ((2,), (n, 2)):
        raise ValueError(f"{what} must be (2,) or (n, 2) for {n} positions, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{what} must be finite")
    return np.broadcast_to(value, (n, 2))


def _amounts(amount: ArrayLike, shape: tuple[int, ...], what: str, hint: str = "") -> np.ndarray:
    amount = np.asarray(amount, np.float64)
    if not (np.isfinite(amount).all() and (amount >= 0).all()):  # NaN fails both
        raise ValueError(f"{what} amounts must be finite and 0 or more, got {amount!r}")
    try:
        return np.broadcast_to(amount, shape)
    except ValueError:
        raise ValueError(
            f"{what} amounts must broadcast to {shape}, got shape {amount.shape}"
            + (f" ({hint}, not (n,))" if hint and amount.shape == (shape[0],) else "")
        ) from None


class Field(_Grid):
    """Amounts on a grid over the world: food, pheromone, heat. Agents sense and change it.

    ``values[i, j]`` is the amount in the cell whose centre is at ``((i + 0.5) *
    cell[0], (j + 0.5) * cell[1])``, so ``values.sum()`` is the total in the world.
    The grid wraps around its edges, or is walled in with ``edge=FieldEdge.CLOSED``
    (see ``kiln.agents.fields``). ``pop.sense`` doesn't wrap, even when the field does.

    **Channels.** A field with ``channels=3`` holds three amounts per cell, ``values[i,
    j]`` an array of three: red, green and blue paint, or three species' scents. Every
    method works on each channel on its own, the same way: ``deposit`` and ``take`` take
    an amount per channel, ``sample`` gives one, and the rates and ``cap`` apply to each.
    ``draw`` shows three channels as colour::

        paint = agents.Field((320, 100), extent=(2560, 800), channels=3, decay=0.1)
        paint.deposit(fish.pos, np.array([0.9, 0.4, 0.1]) * dt)  # orange, for all fish
        paint.step(dt, flow=water)

    ``step(dt)`` changes it over time, in this order:

    - **advection**, with ``step(dt, flow=flow)``, carries it on a ``FlowField``: each
      cell takes what was ``dt`` seconds upstream of it, read bilinearly
      (semi-Lagrangian). It is stable for any ``dt`` and blurs a little at each step. In
      a flow that neither piles up nor thins out, the total stays about the same; where
      the flow runs out through a closed edge, some is lost there, and nothing comes in
      through one.
    - **diffusion** spreads it like heat: the 5-point Laplacian, with as many substeps as
      keep it stable, so any ``dt`` is safe. It moves amounts between cells and never
      changes the total, whatever the edge.
    - **decay** fades every cell by ``exp(-decay * dt)``: the total halves every
      ``ln 2 / decay`` seconds.
    - **regrowth** moves every cell toward its ``cap`` by ``1 - exp(-regrowth * dt)`` of
      the gap, so an eaten patch grows back, fast at first and slower as it fills.

    Decay and regrowth together are solved exactly, so one step of ``dt`` gives the same
    field as ten steps of ``dt / 10``; a cell left alone settles at ``cap * regrowth /
    (regrowth + decay)``.

    ``cap`` can be one number for every cell or one per cell, an (nx, ny) array: a
    fertility map, on which barren cells (cap 0) hold nothing for long. A deposit there
    is cut to the cell's cap, and regrowth relaxes each cell toward its own cap, from
    above as well as from below, so food left on barren ground fades at the ``regrowth``
    rate rather than at once.

    **Cost.** Diffusion takes ``ceil(diffusion * dt * (1 / cell[0]**2 + 1 / cell[1]**2) /
    0.25)`` substeps, each one pass over the grid (about 0.2 ms at 256 x 256). At 60
    steps a second over square cells, one substep covers ``diffusion`` up to about
    ``7.5 * cell[0]**2``; past that, the cost grows in proportion to ``diffusion``, so a
    fast spread is cheaper on a coarser grid. Advection is one compiled pass over the grid
    (about 0.2 ms at 160 x 100); the first step with a flow compiles it, in about half a
    second, or loads it from numba's cache.

    The rates and ``cap`` are properties that a sketch can change at any time; they are
    checked as they are set.

    Args:
        shape: The number of cells across and down, ``(nx, ny)``.
        extent: The world's width and height, in world units.
        diffusion: How fast it spreads, in world units squared per second: a spot spreads
            over about ``sqrt(4 * diffusion * t)`` units in ``t`` seconds. 0 for none.
        decay: How fast it fades, per second. 0 for never.
        regrowth: How fast it grows back toward ``cap``, per second. 0 for never; needs
            a ``cap``.
        cap: The most a cell holds: one number above 0, or an (nx, ny) array of
            numbers 0 or more, one per cell. A deposit past it is lost, and regrowth
            stops there. None for no limit. With channels, the most each channel holds.
        edge: What happens at the edges of the world: ``FieldEdge.WRAP`` (the default)
            or ``FieldEdge.CLOSED``.
        channels: How many amounts each cell holds: 1, the default, or more (3 for
            colour).

    Attributes:
        shape: ``(nx, ny)``, the number of cells across and down.
        extent: ``(width, height)`` of the world in world units.

    Raises:
        ValueError: If the shape or extent is not a 2D grid over a world of some size, a
            rate is negative or not finite, ``cap`` is not a number above 0 or an
            (nx, ny) array of finite numbers 0 or more, ``regrowth`` has no ``cap``,
            ``edge`` is not a ``FieldEdge``, or ``channels`` is less than 1.

    See also: ``FlowField``, ``Fluid``, ``FieldEdge``.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        extent: tuple[float, float],
        *,
        diffusion: float = 0.0,
        decay: float = 0.0,
        regrowth: float = 0.0,
        cap: float | ArrayLike | None = None,
        edge: FieldEdge | str = FieldEdge.WRAP,
        channels: int = 1,
    ):
        super().__init__(shape, extent, edge)
        if isinstance(channels, bool) or int(channels) != channels or channels < 1:
            raise ValueError(f"channels must be a whole number, 1 or more, got {channels!r}")
        self._channels = int(channels)
        self.diffusion = diffusion
        self.decay = decay
        self.cap = cap
        self.regrowth = regrowth
        self._values = np.zeros(self.shape if channels == 1 else (*self.shape, self._channels))
        self._spare: np.ndarray | None = None  # what a step with a flow carries from
        self._image = None  # the Image it draws, made at the first draw
        self._pixels: np.ndarray | None = None

    @staticmethod
    def _rate(name: str, rate: float) -> float:
        rate = float(rate)
        if not 0 <= rate < math.inf:
            raise ValueError(f"{name} must be finite and 0 or more, got {rate!r}")
        return rate

    @property
    def diffusion(self) -> float:
        """How fast it spreads, in world units squared per second; 0 for none."""
        return self._diffuse

    @diffusion.setter
    def diffusion(self, rate: float) -> None:
        self._diffuse = self._rate("diffusion", rate)

    @property
    def decay(self) -> float:
        """How fast it fades, per second; 0 for never."""
        return self._decay

    @decay.setter
    def decay(self, rate: float) -> None:
        self._decay = self._rate("decay", rate)

    @property
    def regrowth(self) -> float:
        """How fast it grows back toward ``cap``, per second; 0 for never. Needs a cap."""
        return self._regrow

    @regrowth.setter
    def regrowth(self, rate: float) -> None:
        rate = self._rate("regrowth", rate)
        if rate and self._cap is None:
            raise ValueError("regrowth grows a field back toward its cap: give it a cap")
        self._regrow = rate

    @property
    def cap(self) -> float | np.ndarray | None:
        """The most a cell holds, or None for no limit. Regrowth needs one.

        One number for every cell, or one per cell: an (nx, ny) float64 array, a
        read-only copy of the one given. To change a per-cell cap, assign a new array
        (``food.cap = fertility``), which is checked again.
        """
        return self._cap

    @cap.setter
    def cap(self, cap: float | ArrayLike | None) -> None:
        if cap is None:
            if getattr(self, "_regrow", 0.0):
                raise ValueError(
                    "regrowth grows a field back toward its cap: set regrowth to 0 first"
                )
            self._cap = None
            return
        if np.ndim(cap) == 0:
            cap = float(np.asarray(cap))
            if not 0 < cap < math.inf:
                raise ValueError(f"cap must be finite and above 0, or None, got {cap!r}")
            self._cap = cap
            return
        cap = np.array(cap, np.float64)
        if cap.shape != self.shape:
            raise ValueError(
                f"a cap per cell needs the field's shape {self.shape}, got {cap.shape}"
            )
        if not (np.isfinite(cap).all() and (cap >= 0).all()):  # NaN fails both
            raise ValueError("a cap per cell must be finite and 0 or more in every cell")
        cap.flags.writeable = False
        self._cap = cap

    @property
    def values(self) -> np.ndarray:
        """The amount in each cell, an (nx, ny) float64 array: edit it in place.

        With channels, (nx, ny, channels).
        """
        return self._values

    @property
    def channels(self) -> int:
        """How many amounts each cell holds: 1, or 3 for colour."""
        return self._channels

    def __repr__(self) -> str:
        nx, ny = self.shape
        w, h = self.extent
        c = "" if self._channels == 1 else f"x{self._channels}"
        return f"<Field {nx}x{ny}{c} over {w:g}x{h:g}, total {self._values.sum():g}>"

    def _flat(self) -> np.ndarray:
        """The values as (cells, channels), a view: row ``i * ny + j`` is cell ``(i, j)``."""
        return self._values.reshape(self.shape[0] * self.shape[1], self._channels)

    def _asked(self, amount: ArrayLike, n: int, what: str) -> np.ndarray:
        """An amount per position and channel, (n, channels)."""
        if self._channels == 1:
            return _amounts(amount, (n,), what)[:, None]
        return _amounts(amount, (n, self._channels), what, hint="one per position is (n, 1)")

    def _out(self, got: np.ndarray) -> np.ndarray:
        """(n, channels, ...) per position, without the channel axis for one channel."""
        return got[:, 0] if self._channels == 1 else got

    def deposit(self, pos: ArrayLike, amount: ArrayLike) -> None:
        """Adds amounts at positions, each split between the four nearest cells.

        The split is bilinear, so an agent moving smoothly leaves a smooth trail, and the
        cells gain exactly ``amount`` in all, less what a ``cap`` cuts off: a cell that
        a deposit takes past its cap is set to its cap. Cells the deposit doesn't reach
        are left as they are, even above their cap.

        Inside an ``Agent``'s ``step``, with the field passed to ``run``,
        ``trail.deposit(self.pos, amount)`` is this agent's deposit: one point, and a number
        (for a field of channels, one number for every channel, or an array of one per
        channel). It is
        recorded, and ``run`` adds every agent's after all of them have stepped, in agent
        order, so the field is what this call on the recorded points and amounts would give,
        on any number of cores. Every read in a step sees the field as it was when ``run``
        began, a read after a deposit too: an agent's own deposit, and its neighbours', show
        from the next run. A step may deposit on several lines, added in the order of the
        source, inside an ``if`` too, but not inside a loop.

        Args:
            pos: (n, 2) positions in world units.
            amount: The amount each position adds: one for all, or (n,). Finite, 0 or
                more. With channels, anything that broadcasts to (n, channels): one
                per channel, ``(channels,)``, or one per position and channel. A 1-D
                amount is per channel, so per-agent amounts are ``(n, 1)`` or
                ``(n, channels)``, never ``(n,)``.

        Raises:
            ValueError: If the positions are not (n, 2) or not finite, or an amount is
                negative, not finite or of another shape.
        """
        pos = self._points(pos)
        self._splat(pos, self._asked(amount, len(pos), "deposit"))

    def _splat(self, pos: np.ndarray, amounts: np.ndarray) -> None:
        """Adds checked ``amounts`` (n, channels) at checked positions (n, 2), in order:
        ``deposit``, and what a class's step deposited (``Agent.run``), whose amounts are 0
        for an agent that didn't reach the deposit."""
        from kiln.agents import _splat  # numba loads here, not when kiln.agents does

        nx, ny = self.shape
        width, height = self._cell
        wrap = self._edge is FieldEdge.WRAP
        cap = np.empty(0) if self._cap is None else np.asarray(self._cap, np.float64).reshape(-1)
        _splat.splat(self._flat(), pos, amounts, nx, ny, width, height, wrap, cap)

    def sample(self, pos: ArrayLike) -> np.ndarray:
        """The field at each position, interpolated bilinearly between cell centres.

        Inside an ``Agent``'s ``step``, with the field passed to ``run``,
        ``food.sample(self.pos)`` is the field at one point, compiled: a number, or for a
        field of channels an array of one per channel.

        Args:
            pos: (n, 2) positions in world units.

        Returns:
            (n,) values; with channels, (n, channels).

        Raises:
            ValueError: If the positions are not (n, 2) or not finite.
        """
        index, weight = self._corners(self._points(pos))
        return self._out(np.einsum("ijk,ij->jk", self._flat()[index], weight))

    def gradient(self, pos: ArrayLike) -> np.ndarray:
        """The slope of the field at each position: which way it rises, and how steeply.

        Central differences between neighbouring cells, interpolated bilinearly, in amount
        per world unit. ``agents.seek`` toward ``pos + gradient`` climbs toward more food.
        Across the edges, the neighbours are those of the diffusion: wrapped, or with
        closed edges the edge cell itself, so the slope there is half the one-sided one.

        Inside an ``Agent``'s ``step``, with the field passed to ``run``, ``gx, gy =
        food.gradient(self.pos)`` is the slope at one point, compiled; for a field of
        channels, ``food.gradient(self.pos)[k]`` is channel ``k``'s ``(gx, gy)``.

        Args:
            pos: (n, 2) positions in world units.

        Returns:
            (n, 2) slopes along x and y; with channels, (n, channels, 2).

        Raises:
            ValueError: If the positions are not (n, 2) or not finite.
        """
        index, weight = self._corners(self._points(pos))
        out = np.empty((len(weight[0]), self._channels, 2))
        for axis in (0, 1):
            before, after = self._sides(self._values, axis)
            slope = (after - before) / (2 * self._cell[axis])
            slope = slope.reshape(len(self._flat()), self._channels)
            out[..., axis] = np.einsum("ijk,ij->jk", slope[index], weight)
        return self._out(out)

    def take(self, pos: ArrayLike, amount: ArrayLike) -> np.ndarray:
        """Removes up to ``amount`` at each position, from the cell it lies in.

        Agents never get more than is there. When the agents in a cell ask for more than
        it holds, they share what it holds in proportion to what each asked for, and the
        cell is left empty; a cell holding 0 or less gives nothing and is left as it is.
        The field loses exactly what the agents got::

            pop.energy += food.take(pop.pos, bite * dt)

        Inside an ``Agent``'s ``step``, with the field passed to ``run``, ``got =
        food.take(self.pos, bite)`` is what this agent gets: a number (for a field of
        channels, an array of one per channel), the same as this call would give it if it were
        made once with every agent's point and ask at the moment each reached its take, on
        any number of cores. ``run`` stops each agent's step at the take, shares the cells
        out, and runs the rest of the step with the grant; the cells lose what was taken
        once every agent has finished its step, before the step's deposits are added, so
        every read in the step, after the take too, sees the field as ``run`` found it. A
        step takes once from a field, on a line of its own at its top level (``got =
        food.take(...)``, ``self.energy += 2.0 * food.take(...)``), not in an ``if`` or a
        loop: to take only sometimes, ask for 0. Takes from several fields go on consecutive
        lines, each shared out as its own ``take`` would. An agent whose step returns before
        the take asks nothing. A run that raises takes nothing from the field, and the agents
        keep what their steps did, grants included.

        Args:
            pos: (n, 2) positions in world units.
            amount: How much each agent tries to take: one for all, or (n,). Finite, 0 or
                more. With channels, anything that broadcasts to (n, channels), as for
                ``deposit``: per-agent amounts are ``(n, 1)`` or ``(n, channels)``. Each
                channel is shared out on its own.

        Returns:
            (n,) what each agent got: at most its ``amount``, and at most what its cell
            held. With channels, (n, channels).

        Raises:
            ValueError: If the positions are not (n, 2) or not finite, or an amount is
                negative, not finite or of another shape.
        """
        pos = self._points(pos)
        got, left = self._share(pos, self._asked(amount, len(pos), "take"))
        self._flat()[:] = left
        return self._out(got)

    def _share(self, pos: np.ndarray, asked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What ``take`` gives checked positions (n, 2) asking ``asked`` (n, channels), and
        what it leaves in each cell, (cells, channels), without changing the field: ``take``,
        and a class's step that takes (``Agent.run``, which leaves the cells once the whole
        step has run; an agent that didn't reach the take asks 0, which changes nothing)."""
        cell = self._cells(pos)
        flat = self._flat()
        got = np.empty(asked.shape)
        left = np.empty(flat.shape)
        for k in range(self._channels):
            column = flat[:, k]
            wanted = np.bincount(cell, asked[:, k], len(column))
            held = np.maximum(column, 0.0)
            short = wanted > held
            share = np.where(short, held / np.where(short, wanted, 1.0), 1.0)
            got[:, k] = np.minimum(asked[:, k] * share[cell], held[cell])
            left[:, k] = np.where(short, column - held, column - wanted)
        return got, left

    def step(self, dt: float, *, flow: FlowField | None = None) -> None:
        """Advances the field by ``dt`` seconds: advection, diffusion, decay, regrowth.

        A large field (6,400 cells times channels or more) is advected on all cores.
        Kiln's own parallel kernels take turns, so a step may run on a worker thread
        beside an ``Agent`` step; your own ``numba.njit(parallel=True)`` code on another
        thread can still abort the process on macOS.

        Args:
            dt: The step length in seconds, 0 or more and finite.
            flow: A ``FlowField`` that carries the field: smoke in the wind, paint in the
                water. Its ``vectors`` plus its wakes, in world units per second, as they
                are when ``step`` is called. It is read in world units at the field's cell
                centres, so its grid may differ from the field's; over another extent,
                a centre outside the flow's world reads it wrapped or clamped by the
                flow's own edge. None, the default, for a field that stays where it is.

        Raises:
            ValueError: If ``dt`` is negative or not finite, or with a flow, if the flow is
                not finite everywhere or ``dt`` times its fastest speed is not finite.
            TypeError: If ``flow`` is not a ``FlowField``.
        """
        _check_dt(dt)
        v = self._values
        carried = False
        if flow is not None:
            if not isinstance(flow, FlowField):
                raise TypeError(f"flow must be a FlowField or None, got {type(flow).__name__}")
            if dt > 0:
                # With no regrowth, decay is a plain fade and rides along in the pass.
                carried = not self._regrow
                self._carry(flow, dt, math.exp(-self._decay * dt) if carried else 1.0)
        if self._diffuse > 0 and dt > 0:
            self._spread(v, self._diffuse, dt)
        # dv/dt = regrowth * (cap - v) - decay * v, solved exactly: v relaxes toward
        # cap * regrowth / (regrowth + decay) at the rate regrowth + decay.
        # A cap per cell gives each cell its own settling point.
        relax = self._regrow + self._decay
        if relax > 0 and not carried:
            keep = math.exp(-relax * dt)
            if self._regrow:
                assert self._cap is not None  # regrowth needs a cap (see the setter)
                cap = self._cap
                if isinstance(cap, np.ndarray) and self._channels > 1:
                    cap = cap[..., None]  # a cap per cell, for every channel
                settle = cap * (self._regrow / relax)
                v -= settle
                v *= keep
                v += settle
            else:
                v *= keep

    def _carry(self, flow: FlowField, dt: float, keep: float) -> None:
        """Advects the values ``dt`` seconds on ``flow``, times ``keep``."""
        from kiln.agents import _advect  # numba loads here, not when kiln.agents does

        velocity = flow._total()
        if not np.isfinite(velocity).all():
            raise ValueError("a flow must be finite everywhere to carry a field")
        if not math.isfinite(dt * float(np.abs(velocity).max(initial=0.0))):
            raise ValueError(f"dt must be finite to carry a field, got {dt!r}")
        if self._spare is None:
            self._spare = np.empty_like(self._values)
        np.copyto(self._spare, self._values)
        nx, ny = self.shape
        args = (
            self._spare.reshape(nx, ny, -1),
            self._values.reshape(nx, ny, -1),
            velocity,
            flow.cell,
            flow.edge is FieldEdge.WRAP,
            self.cell,
            self._edge is FieldEdge.WRAP,
            float(dt),
            keep,
        )
        if (
            nx * ny * self._channels >= 6400
        ):  # large: all cores (a parallel launch costs ~250 us), one at a time
            from kiln.agents._cores import _ALL_CORES

            with _ALL_CORES:
                _advect.advect_parallel(*args)
        else:
            _advect.advect(*args)

    def draw(
        self,
        x: float = 0.0,
        y: float = 0.0,
        w: float | None = None,
        h: float | None = None,
        *,
        scale: float | None = None,
    ) -> None:
        """Draws the field as a picture, one pixel per cell, in the tint colour (``kiln.tint``).

        Each cell is as opaque as its amount is to ``scale``: empty cells are clear and
        cells at ``scale`` or more are the full colour, so a field draws over the scene
        like a stain. Cell ``(i, j)`` lands ``i`` cells right and ``j`` cells down from
        the top-left corner. The pixels are smoothed when drawn larger than the grid.

        A field with three channels is light: red, green and blue, each channel
        ``1 - exp(-amount / scale)`` of full, so paint piled up saturates toward white
        instead of clipping, and faint paint fades out smoothly. It is added to what is
        under it (``Blend.ADD``, whatever the blend mode; the blend mode is as it was
        afterwards), so empty cells leave the scene as it is. ``kiln.tint`` dims it.

        It uploads the cells, as 8-bit pixels, at every call. The picture takes turns
        between several GPU images (see ``Texture.upload``), so an upload doesn't wait for
        the GPU to finish the last frames' draws of the field.

        It draws as ``Image.draw`` does: ``(x, y)`` is the top-left corner, or the
        centre after ``rect_mode(RectMode.CENTER)``, and the current transform
        applies.

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width; defaults to the world's width.
            h: Drawn height; defaults to the world's height.
            scale: The amount drawn fully opaque; defaults to ``cap`` (the largest, for
                a cap per cell), or to the field's largest value when it has no cap.
                For colour, the amount that shows at ``1 - 1 / e`` (63%) of full light,
                finite and above 0; defaults to 1.

        Raises:
            ValueError: If the field has channels other than one or three, or a colour
                ``scale`` is not finite and above 0.
            RuntimeError: If no sketch is running.
        """
        from kiln.graphics.image import Image

        if self._channels not in (1, 3):
            raise ValueError(
                f"a field draws one channel, or three as colour; this one has {self._channels}"
            )
        nx, ny = self.shape
        if self._pixels is None:
            self._pixels = np.full((ny, nx, 2 if self._channels == 1 else 4), 255, np.uint8)
        pixels = self._pixels
        if self._channels == 1:
            if scale is None:
                scale = float(np.max(self._cap if self._cap is not None else self._values))
            level = self._values.T * (255.0 / scale) if scale > 0 else np.zeros((ny, nx))
            np.rint(np.clip(level, 0, 255), out=level)
            pixels[..., 1] = level
        else:
            scale = 1.0 if scale is None else float(scale)
            if not 0 < scale < math.inf:
                raise ValueError(
                    f"a colour field's scale must be finite and above 0, got {scale!r}"
                )
            amount = np.maximum(self._values.transpose(1, 0, 2), 0.0)
            light = -np.expm1(amount * (-1.0 / scale))
            pixels[..., :3] = np.rint(light * 255.0)  # rounded: faint paint fades, not cut
        if self._image is None:
            self._image = Image()
        image = self._image
        image.pixels = pixels
        size = (self.extent[0] if w is None else w, self.extent[1] if h is None else h)
        if self._channels == 1:
            image.draw(x, y, *size)
            return
        from kiln.graphics import Blend, style

        with style(blend=Blend.ADD):  # light: added to the scene
            image.draw(x, y, *size)


class FlowField(_Grid):
    """A direction on a grid over the world, for ``agents.follow`` to steer agents along.

    ``vectors[i, j]`` is the flow in the cell whose centre is at ``((i + 0.5) *
    cell[0], (j + 0.5) * cell[1])``. Fill it with ``fill_noise`` or by hand
    (``flow.vectors[..., 0] = 1`` for a wind blowing right). Between cell centres it is
    interpolated bilinearly. The grid wraps around its edges, or with
    ``edge=FieldEdge.CLOSED`` a position outside the world samples the nearest point
    inside it.

    **Currents.** ``current()`` makes it a slow current of eddies that turns over time,
    and runs along closed edges instead of into them; each ``step`` moves it on.

    **Wakes.** Agents moving through the flow stir it: ``stir`` adds velocity at some
    points, and ``drag`` pulls the flow round swimmers toward their own velocity. The
    wakes are kept apart from ``vectors`` and added to them wherever the flow is read
    (``sample``, ``follow``, a ``Field`` it carries). Once per simulation step,
    ``step(dt)`` spreads them to the cells round them (``wake_diffusion``) and fades
    them (``wake_decay``)::

        water = agents.FlowField((80, 25), extent=(2560, 800), edge="closed")
        water.current()
        for dt in kiln.clock.fixed_steps(60):
            water.drag(fish.pos, fish.vel, dt)  # the school drags the water along
            fish.vel += agents.follow(fish, water, 40.0) * dt
            water.step(dt)

    It is a stirred field, not a fluid solver: nothing keeps the flow from piling up or
    thinning out, so a wake spreads and fades rather than swirling back.

    Args:
        shape: The number of cells across and down, ``(nx, ny)``.
        extent: The world's width and height, in world units.
        edge: What happens at the edges of the world: ``FieldEdge.WRAP`` (the default)
            or ``FieldEdge.CLOSED``.
        wake_diffusion: How fast the wakes spread, in world units squared per second, as
            ``Field.diffusion``; defaults to ``0.75`` cell areas a second, which spreads a
            wake by about a cell either way in its first second.
        wake_decay: How fast the wakes fade, per second: a wake falls to ``1 / e`` in
            ``1 / wake_decay`` seconds. 0 for never.

    Attributes:
        shape: ``(nx, ny)``, the number of cells across and down.
        extent: ``(width, height)`` of the world in world units.

    Raises:
        ValueError: If the shape or extent is not a 2D grid over a world of some size,
            ``edge`` is not a ``FieldEdge``, or a wake rate is negative or not finite.

    See also: ``Field``, ``Fluid``, ``follow``.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        extent: tuple[float, float],
        *,
        edge: FieldEdge | str = FieldEdge.WRAP,
        wake_diffusion: float | None = None,
        wake_decay: float = 0.7,
    ):
        super().__init__(shape, extent, edge)
        self.wake_diffusion = wake_diffusion
        self.wake_decay = wake_decay
        self._vectors = np.zeros((*self.shape, 2))
        self._wakes: np.ndarray | None = None  # made by the first stir
        self._current: tuple[float, ...] | None = None  # set by current()
        self._t = 0.0  # the flow's clock, in seconds

    @property
    def vectors(self) -> np.ndarray:
        """The flow in each cell, an (nx, ny, 2) float64 array: edit it in place.

        The wakes are not in it: ``sample`` reads ``vectors`` plus the wakes. With a
        ``current``, each ``step`` rewrites them.
        """
        return self._vectors

    @property
    def wake_diffusion(self) -> float:
        """How fast the wakes spread, in world units squared per second; 0 for none.

        Setting None gives the default, ``0.75`` cell areas a second.
        """
        return self._wake_diffusion

    @wake_diffusion.setter
    def wake_diffusion(self, rate: float | None) -> None:
        default = 0.75 * float(self._cell[0] * self._cell[1])
        self._wake_diffusion = Field._rate("wake_diffusion", default if rate is None else rate)

    @property
    def wake_decay(self) -> float:
        """How fast the wakes fade, per second; 0 for never."""
        return self._wake_decay

    @wake_decay.setter
    def wake_decay(self, rate: float) -> None:
        self._wake_decay = Field._rate("wake_decay", rate)

    def _total(self) -> np.ndarray:
        """The flow as everything reads it: ``vectors`` plus the wakes, (nx, ny, 2)."""
        return self._vectors if self._wakes is None else self._vectors + self._wakes

    def stir(self, pos: ArrayLike, dv: ArrayLike) -> None:
        """Adds velocity to the flow at positions: a push, a jet, a burst.

        Each push is split bilinearly between the four nearest cells, as
        ``Field.deposit`` splits an amount, and goes into the wakes, which ``step``
        spreads and fades. On a cell centre, ``sample`` there reads it back whole.

        Args:
            pos: (n, 2) positions in world units.
            dv: The velocity each position adds, in world units per second: one
                ``(dx, dy)`` for all, or (n, 2).

        Raises:
            ValueError: If the positions are not (n, 2) or not finite, or ``dv`` is not
                finite or doesn't match them.
        """
        pos = self._points(pos)
        dv = _per_point(dv, len(pos), "dv")
        index, weight = self._corners(pos)
        if self._wakes is None:
            self._wakes = np.zeros_like(self._vectors)
        flat = self._wakes.reshape(-1, 2)
        for axis in (0, 1):
            flat[:, axis] += np.bincount(index.ravel(), (weight * dv[:, axis]).ravel(), len(flat))

    def drag(self, pos: ArrayLike, vel: ArrayLike, dt: float, rate: float = 1.6) -> None:
        """Swimmers at ``pos`` moving at ``vel`` drag the flow round them along.

        Over ``dt`` seconds, the flow round each swimmer moves ``1 - exp(-rate * dt)`` of
        the way toward its velocity, into the wakes, split between the four nearest cells
        as ``stir`` splits a push: a fast swimmer leaves a wake behind it, and one going
        with a uniform flow leaves none. Each cell is pulled by its own difference from the
        swimmer's velocity, so in a flow that varies across the swimmer, even one going
        with the flow at its own spot smooths it toward its velocity. Where the swimmers'
        shares in a cell add up to more than one swimmer's, the cell is pulled toward their
        mean instead, so a crowd pulls it no harder than one swimmer on its centre does,
        and the flow never overshoots, for any number of swimmers and any ``dt``.

        Args:
            pos: (n, 2) positions in world units.
            vel: (n, 2) velocities, in world units per second, or one ``(vx, vy)`` for all:
                where the swimmers go over the ground. For agents that also ``drift``, a
                swimmer going with the flow leaves no wake only if its drift is included;
                passing the velocity it swims with alone drags the water the way it swims.
            dt: The step length in seconds, 0 or more and finite.
            rate: How fast the flow round a swimmer takes its velocity, per second.

        Raises:
            ValueError: If the positions are not (n, 2) or not finite, ``vel`` is not
                finite or doesn't match them, or ``dt`` or ``rate`` is negative or not finite.
        """
        _check_dt(dt)
        rate = Field._rate("rate", rate)
        pos = self._points(pos)
        vel = _per_point(vel, len(pos), "vel")
        index, weight = self._corners(pos)
        cells = len(self._vectors.reshape(-1, 2))
        total = np.bincount(index.ravel(), weight.ravel(), cells)
        pulled = total > 0
        if self._wakes is None:
            self._wakes = np.zeros_like(self._vectors)
        flat = self._wakes.reshape(-1, 2)
        here = self._total().reshape(-1, 2)
        pull = -math.expm1(-rate * dt)
        for axis in (0, 1):
            asked = np.bincount(index.ravel(), (weight * vel[:, axis]).ravel(), cells)
            # Each cell is pulled toward the swimmers' mean velocity by its own difference;
            # a crowd pulls no harder than one swimmer on the cell's centre, a lone
            # swimmer by its bilinear share.
            gap = (asked[pulled] - total[pulled] * here[pulled, axis]) / np.maximum(
                total[pulled], 1.0
            )
            flat[pulled, axis] += pull * gap

    def current(
        self,
        scale: float | None = 480.0,
        speed: float = 4.5,
        cap: float = 16.0,
        wall: float = 320.0,
        drift: float = 5.0,
        drift_period: float = 240.0,
    ) -> None:
        """Makes the flow a slow current that turns over time: water, or wind.

        From now on, every ``step`` writes the current at the flow's time into
        ``vectors`` (and this call writes it at once), before it spreads and fades the
        wakes. The current is the curl of a stream function, two octaves of
        ``kiln.signed_noise`` that drift slowly through time, so it swirls in eddies
        about ``scale`` wide and never piles up or thins out. A slow sideways drift
        reverses every ``drift_period`` seconds, and a soft cap, ``v / sqrt(1 + (|v| /
        cap)**2)``, keeps the noise's fast spots a current rather than a torrent.

        With ``FieldEdge.CLOSED``, the stream function fades to 0 within ``wall`` of each
        edge, so the current turns along the walls instead of running into them, and
        the drift turns into two slow gyres. With ``FieldEdge.WRAP``, nothing fades: the
        stream function tiles across the edges, so the current is seamless, and the
        drift is a uniform push sideways.

        The defaults are tuned for a world in points a thousand or more wide (they were
        set in one of 2560 x 800): on average the current runs at about 5 world units a
        second. In a smaller closed world, give ``wall`` about a quarter of its size, or
        the fade from the walls leaves little current in the middle. Hand-written
        ``vectors`` are overwritten at each step; the wakes are kept. ``current(None)``
        stops it: ``vectors`` keep the current as it was last written, and steps leave
        them alone.

        **Cost.** A step evaluates the noise on every cell corner, so it grows with the
        number of cells: about 0.7 ms at 128 x 128 cells closed, and about 1.3 ms wrapped,
        where four copies of the noise are blended and a grid of 2,500 corners or more
        (about 49 x 49 cells) uses all cores. The kernel compiles at the first call of
        ``current()``: a second or two cold, about 0.25 s from numba's cache. Kiln's own
        parallel kernels take turns, so a current may be stepped on a worker thread beside
        an ``Agent`` step; your own ``numba.njit(parallel=True)`` code on another thread
        can still abort the process on macOS.

        Args:
            scale: The size of the eddies, in world units, above 0; None stops the
                current.
            speed: How fast the current typically runs, in world units per second, 0
                or more.
            cap: The speed the fastest spots are softly held under, above 0.
            wall: How far from a closed edge the current turns along it, in world
                units, 0 or more. Unused with ``FieldEdge.WRAP``.
            drift: The sideways drift's top speed, in world units per second.
            drift_period: The seconds it takes the drift to go one way and back,
                above 0.

        Raises:
            ValueError: If a setting is out of its range or not finite (``cap`` may
                be ``inf``, for no cap), or ``scale`` is None and another setting is
                given.
        """
        if scale is None:
            if (speed, cap, wall, drift, drift_period) != (4.5, 16.0, 320.0, 5.0, 240.0):
                raise ValueError("current(None) stops the current; it takes no other settings")
            self._current = None
            return
        settings = (scale, speed, cap, wall, drift, drift_period)
        scale, speed, cap, wall, drift, drift_period = (float(v) for v in settings)
        if not (0 < scale < math.inf and 0 < drift_period < math.inf and 0 < cap):
            raise ValueError(
                "scale and drift_period must be finite and above 0, and cap above 0, got "
                f"scale={scale!r}, drift_period={drift_period!r}, cap={cap!r}"
            )
        Field._rate("speed", speed)
        Field._rate("wall", wall)
        if not math.isfinite(drift):
            raise ValueError(f"drift must be finite, got {drift!r}")
        self._current = (scale, speed, cap, wall, drift, drift_period)
        self._flow_now()

    def _flow_now(self) -> None:
        """Writes the current at the flow's time into ``vectors`` (``_current``, compiled)."""
        from kiln.agents import _current  # numba loads here, not when kiln.agents does

        assert self._current is not None
        scale, speed, cap, wall, drift, period = self._current
        nx, ny = self.shape
        t = self._t
        # The stream function on the cells' corners, so the curl at each centre takes
        # what flows in through one side out through the other.
        push = drift * math.sin(2 * math.pi * t / period)
        wrap = self._edge is FieldEdge.WRAP
        psi = np.empty((nx + 1, ny + 1))
        args = (psi, self._cell, np.asarray(self.extent), t, scale, speed, wall, push, wrap)
        if wrap and psi.size >= 2500:  # all cores, one launch at a time in the process
            from kiln.agents._cores import _ALL_CORES

            with _ALL_CORES:
                _current.stream_parallel(*args)
        else:
            _current.stream(*args)
        _current.curl(self._vectors, psi, self._cell, cap, push, wrap)

    def step(self, dt: float, t: float | None = None) -> None:
        """Advances the flow by ``dt`` seconds: the current, then the wakes.

        The flow's own clock moves on by ``dt``, or to ``t`` when it is given (such as
        ``kiln.clock.time``). With a ``current``, ``vectors`` become the current at
        that time; otherwise they stay as they are. Then the wakes spread, by
        ``Field``'s diffusion at ``wake_diffusion``, and fade, by ``exp(-wake_decay *
        dt)``, so a wake left alone falls to ``1 / e`` in ``1 / wake_decay`` seconds.

        Args:
            dt: The step length in seconds, 0 or more and finite.
            t: The time to step to, in seconds; None, the default, for the flow's own
                clock: the sum of its steps, from 0 or from the last ``t`` given.

        Raises:
            ValueError: If ``dt`` is negative or not finite, or ``t`` is not finite.
        """
        _check_dt(dt)
        if t is None:
            self._t += dt
        elif math.isfinite(t):
            self._t = float(t)
        else:
            raise ValueError(f"t must be finite, got {t!r}")
        if self._current is not None:
            self._flow_now()
        w = self._wakes
        if w is None or dt == 0:
            return
        if self._wake_diffusion > 0:
            self._spread(w, self._wake_diffusion, dt)
        w *= math.exp(-self._wake_decay * dt)

    def __repr__(self) -> str:
        nx, ny = self.shape
        w, h = self.extent
        return f"<FlowField {nx}x{ny} over {w:g}x{h:g}>"

    def fill_noise(self, scale: float, t: float = 0.0) -> None:
        """Fills the field, in place, with unit vectors that turn smoothly across it.

        Each cell's angle is ``2 * pi * signed_noise(x * scale, y * scale, t)`` at its
        centre, in radians: ``scale`` sets the size of the swirls (``0.01`` turns over
        about a hundred world units), and moving ``t`` slowly animates them. The same
        arguments give the same field. With a ``current``, the next ``step`` rewrites
        them: stop it with ``current(None)`` first.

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
        """The flow at each position, ``vectors`` plus the wakes, interpolated bilinearly.

        Args:
            pos: (n, 2) positions in world units.

        Returns:
            (n, 2) flow vectors.

        Raises:
            ValueError: If the positions are not (n, 2) or not finite.
        """
        index, weight = self._corners(self._points(pos))
        flow = np.einsum("ijk,ij->jk", self._vectors.reshape(-1, 2)[index], weight)
        if self._wakes is not None:
            flow += np.einsum("ijk,ij->jk", self._wakes.reshape(-1, 2)[index], weight)
        return flow
