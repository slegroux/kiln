"""Fluid: a flow that is an incompressible fluid, so wakes curl into eddies that persist.

A ``FlowField`` is a stirred field: nothing keeps it from piling up or thinning out. A
``Fluid`` is a ``FlowField`` that is also solved, once per ``step``: what agents ``stir``
and ``drag`` into it is carried by the flow itself, kept from piling up (the flow stays
divergence-free), spread by viscosity and curled into vortices that outlast the swimmer
that shed them::

    water = agents.Fluid((128, 80), (1280, 800))
    water.current()
    ink = agents.Field((256, 160), (1280, 800), channels=3, decay=0.17)
    for dt in kiln.clock.fixed_steps(60):
        water.drag(fish.pos, fish.vel, dt)
        fish.vel += agents.follow(fish, water, 40.0) * dt
        water.step(dt)
        ink.step(dt, flow=water)  # paint is an ordinary Field the fluid carries

The maths is numpy's FFT and a few compiled stencil kernels (``_fluid``, numba, compiled
at the first step).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents.fields import Field, FieldEdge, FlowField, _check_dt


class Fluid(FlowField):
    """A ``FlowField`` that is solved as an incompressible fluid, with wrapping or closed edges.

    Everything that takes a flow takes a ``Fluid``: ``follow``, ``drift``, an agent class
    that senses it, and ``Field.step(flow=water)``, which carries paint (or smoke, or
    heat) on it. ``stir`` and ``drag`` work as on a ``FlowField``, and so do ``sample``,
    ``vectors`` and ``current``. What differs is ``step``.

    **Two parts.** The flow is the sum of the prescribed part, ``vectors`` (a ``current``,
    or what you write into it), and the solved part, which holds the wakes. A ``Fluid``
    keeps the solved part on a staggered grid of its own; ``sample``, ``follow`` and a
    ``Field`` read it at the cell centres, as they read a ``FlowField``'s wakes. The
    solved part is carried by the whole flow, current included, so eddies drift with the
    current, but the pressure only acts on the solved part: the current is written by
    you, not solved. (The current is a stream function's curl, so it is divergence-free
    but for the soft cap on its speed; it needs no pressure of its own.)

    **A step** (``step(dt)``) does, to the solved part:

    1. take in what ``stir`` and ``drag`` added since the last step, and the confinement
       force below;
    2. advect it by the flow (limited MacCormack, stable for any ``dt``, sharp without
       overshooting);
    3. spread it by viscosity and fade it by ``wake_decay``;
    4. project it: remove the divergence, so the velocity does not pile up or thin out.
       Wrapping, the projection is an exact FFT solve of the grid's own pressure equation,
       so the velocity is divergence-free to round-off. Closed, it is a multigrid solve,
       iterated to a residual of ``1e-4`` of the divergence (three V-cycles at 128 x 128),
       so the divergence left is about that fraction of what it was.

    Between steps the solved part is what ``stir`` and ``drag`` have added: a push is
    read back whole at its cell until the step, which may turn part of it into pressure
    (a push into a wall of water spreads sideways).

    **Edges.** With ``FieldEdge.WRAP``, the default, the grid wraps around its edges, like
    a torus. With ``FieldEdge.CLOSED`` the edges are walls: no water goes through them, and
    it slips along them freely (free-slip: no friction from the wall, so no boundary layer
    to resolve, and a ``current`` that runs along the walls keeps running). Viscosity acts
    on the water with that wall condition, as an implicit step, stable for any ``dt``. The
    edge is chosen when the ``Fluid`` is made. Backtraces that cross a wall are taken at
    the wall, as a ``FlowField`` samples its closed edge. The multigrid coarsens by 2
    while both counts are even, down to about 16 x 16 cells, then solves exactly; counts
    that are not even converge slower (they still stop at the residual, within 40 cycles),
    and cells much taller than wide, or wider than tall, slow it too.

    **Units.** ``wake_diffusion`` is the viscosity here: they are one number. ``wake_decay``
    is a friction: the solved part loses ``1 - exp(-wake_decay * dt)`` of its velocity
    each step, evenly everywhere, which also drains the uniform drift that
    ``stir`` and ``drag`` can add to a torus (a ``Fluid`` doesn't push back on a net push
    otherwise). The default, ``0.08`` a second, is og's "viscosity" of its aquatic look,
    which was a friction too.

    Args:
        shape: The number of cells across and down, ``(nx, ny)``, each 2 or more.
        extent: The world's width and height, in world units.
        edge: ``FieldEdge.WRAP`` (the default) or ``FieldEdge.CLOSED``.
        viscosity: How fast the velocity spreads, as a kinematic viscosity in world units
            squared per second (``Field.diffusion``'s unit); 0 for none. It is stable for
            any ``dt``: exact wrapping (spectral), implicit closed. Defaults to ``0.75`` cell
            areas a second, as ``wake_diffusion`` does on a ``FlowField``, which keeps
            the smallest vortices from fraying into the grid.
        vorticity: How strongly the swirl that advection smooths out is put back
            (vorticity confinement), 0 or more, in 1 / s: each step adds ``vorticity *
            cell * w * dt`` of velocity, along the lines of the vortices, where ``w`` is the
            curl. 0 for none. The default, ``0.28``, is og's aquatic look. Confinement adds
            energy, which viscosity and friction must balance: with the default viscosity
            a vortex still fades (to a fifth in a minute with no friction), but with
            ``viscosity=0`` and ``wake_decay=0`` it grows without bound.
        wake_decay: The friction on the solved part, per second; 0 for none.

    Attributes:
        shape: ``(nx, ny)``, the number of cells across and down.
        extent: ``(width, height)`` of the world in world units.

    Raises:
        ValueError: If the shape or extent is not a 2D grid of 2 or more cells over a world
            of some size, ``edge`` is not a ``FieldEdge``, or ``viscosity``, ``vorticity`` or
            ``wake_decay`` is negative or not finite.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        extent: tuple[float, float],
        *,
        edge: FieldEdge | str = FieldEdge.WRAP,
        viscosity: float | None = None,
        vorticity: float = 0.28,
        wake_decay: float = 0.08,
    ):
        super().__init__(shape, extent, edge=edge, wake_decay=wake_decay)
        nx, ny = self.shape
        if min(nx, ny) < 2:
            raise ValueError(f"a fluid needs 2 or more cells each way, got {self.shape}")
        self.viscosity = viscosity
        self.vorticity = vorticity
        self._wakes = np.zeros_like(self._vectors)  # the solved part, at the cell centres
        self._synced = np.zeros_like(self._vectors)  # what the solver last wrote there
        self._wrap = self._edge is FieldEdge.WRAP
        # x-velocity on the left face of each cell, y-velocity on its top face; closed, the
        # far wall's faces too, which stay 0.
        self._u = np.zeros((nx, ny) if self._wrap else (nx + 1, ny))
        self._v = np.zeros((nx, ny) if self._wrap else (nx, ny + 1))
        self._scratch: tuple[np.ndarray, ...] | None = None  # made by the first step
        self._cycles = 0  # the V-cycles the last closed projection took
        self._levels: list[dict] = []
        self._damp: tuple[tuple[float, ...], np.ndarray] | None = None
        cw, ch = self.cell
        if not self._wrap:
            self._levels = self._multigrid()
            return
        theta_x = (2 * np.pi / nx) * np.arange(nx)[:, None]
        theta_y = (2 * np.pi / ny) * np.arange(ny // 2 + 1)[None, :]
        # The grid's own divergence, gradient and Laplacian (their product) in Fourier space.
        self._div_x = (np.exp(1j * theta_x) - 1) / cw
        self._div_y = (np.exp(1j * theta_y) - 1) / ch
        self._grad_x = (1 - np.exp(-1j * theta_x)) / cw
        self._grad_y = (1 - np.exp(-1j * theta_y)) / ch
        self._lap = (2 * np.cos(theta_x) - 2) / cw**2 + (2 * np.cos(theta_y) - 2) / ch**2
        with np.errstate(divide="ignore"):
            self._inv_lap = np.where(self._lap == 0, 0.0, 1.0 / self._lap)

    @property
    def edge(self) -> FieldEdge:
        """The edges of the world: ``FieldEdge.WRAP`` or ``CLOSED``, chosen when it is made."""
        return self._edge

    @edge.setter
    def edge(self, edge: FieldEdge | str) -> None:
        edge = FieldEdge(edge)
        if getattr(self, "_edge", edge) is not edge:
            raise ValueError("a Fluid's edge is chosen when it is made, and can't change after")
        self._edge = edge

    def _multigrid(self) -> list[dict]:
        """The grids of the closed pressure solve, finest first, and an exact solve of the
        coarsest when it is small enough to hold as a matrix."""
        nx, ny = self.shape
        cw, ch = self.cell
        levels = []
        wx, wy = 1.0 / cw**2, 1.0 / ch**2
        while True:
            levels.append(
                {
                    "p": np.zeros((nx, ny)),
                    "b": np.zeros((nx, ny)),
                    "r": np.zeros((nx, ny)),
                    "wx": wx,
                    "wy": wy,
                    "exact": None,
                }
            )
            if nx * ny <= 256 or nx % 2 or ny % 2:
                break
            nx, ny, wx, wy = nx // 2, ny // 2, wx / 4, wy / 4
        coarse = levels[-1]
        if nx * ny <= 1024:  # the pressure equation as a matrix: its pseudo-inverse is exact
            n = nx * ny
            matrix = np.zeros((n, n))
            for i in range(nx):
                for j in range(ny):
                    for di, dj, w in ((-1, 0, wx), (1, 0, wx), (0, -1, wy), (0, 1, wy)):
                        if 0 <= i + di < nx and 0 <= j + dj < ny:
                            matrix[i * ny + j, (i + di) * ny + j + dj] += w
                            matrix[i * ny + j, i * ny + j] -= w
            values, vectors = np.linalg.eigh(matrix)
            keep = np.abs(values) > 1e-9 * np.abs(values).max()  # all but the constant
            coarse["exact"] = (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
        return levels

    def _vcycle(self, level: int) -> None:
        from kiln.agents import _fluid

        grid = self._levels[level]
        p, b, r, wx, wy = grid["p"], grid["b"], grid["r"], grid["wx"], grid["wy"]
        if level == len(self._levels) - 1:
            if grid["exact"] is not None:
                p[:] = (grid["exact"] @ b.ravel()).reshape(p.shape)
                return
            for _ in range(40):  # too big and odd to coarsen further: smooth it
                _fluid.smooth(p, b, wx, wy, 0)
                _fluid.smooth(p, b, wx, wy, 1)
            return
        for _ in range(2):
            _fluid.smooth(p, b, wx, wy, 0)
            _fluid.smooth(p, b, wx, wy, 1)
        _fluid.residual(p, b, wx, wy, r)
        coarse = self._levels[level + 1]
        _fluid.restrict(r, coarse["b"])
        coarse["p"].fill(0.0)
        self._vcycle(level + 1)
        _fluid.prolong_add(p, coarse["p"])
        for _ in range(2):
            _fluid.smooth(p, b, wx, wy, 0)
            _fluid.smooth(p, b, wx, wy, 1)

    def _project_closed(self) -> None:
        """Removes the divergence from the faces: V-cycles on the pressure until its
        residual is ``1e-4`` of the divergence (at most 40)."""
        from kiln.agents import _fluid

        cw, ch = self.cell
        top = self._levels[0]
        p, b, r = top["p"], top["b"], top["r"]
        _fluid.divergence(self._u, self._v, b, 1.0 / cw, 1.0 / ch)
        start = math.sqrt(_fluid.norm2(b))
        p.fill(0.0)
        self._cycles = 0
        while start > 0 and self._cycles < 40:
            self._vcycle(0)
            self._cycles += 1
            _fluid.residual(p, b, top["wx"], top["wy"], r)
            if math.sqrt(_fluid.norm2(r)) <= 1e-4 * start:
                break
        _fluid.subtract_gradient(self._u, self._v, p, 1.0 / cw, 1.0 / ch)

    @property
    def viscosity(self) -> float:
        """How fast the velocity spreads, in world units squared per second; 0 for none.

        The same number as ``wake_diffusion``. Setting None gives the default, ``0.75``
        cell areas a second.
        """
        return self.wake_diffusion

    @viscosity.setter
    def viscosity(self, rate: float | None) -> None:
        default = 0.75 * float(self._cell[0] * self._cell[1])
        self._wake_diffusion = Field._rate("viscosity", default if rate is None else rate)

    @property
    def vorticity(self) -> float:
        """How strongly swirl is put back each step, in 1 / s; 0 for none."""
        return self._vorticity

    @vorticity.setter
    def vorticity(self, strength: float) -> None:
        self._vorticity = Field._rate("vorticity", strength)

    def curl(self, pos: ArrayLike) -> np.ndarray:
        """The swirl of the flow at each position: ``dv/dx - du/dy`` of ``vectors`` plus the wakes.

        It is twice the angular velocity of the water there, in radians per second, and
        positive where the flow turns from +x toward +y (clockwise on screen, where y
        points down). It is found at the cell centres by central differences, and
        interpolated bilinearly between them, so a rigid rotation reads exactly: ``2 *
        omega`` anywhere away from the edges. It is the value to bend light by (caustics),
        or to colour a swirl. Each call finds the curl on the whole grid, so pass all the
        positions at once, not one call per agent.

        Args:
            pos: (n, 2) positions in world units.

        Returns:
            (n,) float64 curls, in 1 / s.

        Raises:
            ValueError: If the positions are not (n, 2) or not finite.
        """
        from kiln.agents import _fluid  # numba loads here, not when kiln.agents does

        pos = self._points(pos)
        index, weight = self._corners(pos)
        cw, ch = self.cell
        field = np.empty(self.shape)
        _fluid.curl(np.ascontiguousarray(self._total()), field, cw, ch, self._wrap)
        return np.einsum("ij,ij->j", field.ravel()[index], weight)

    def step(self, dt: float, t: float | None = None) -> None:
        """Advances the flow by ``dt`` seconds: the current, then the fluid.

        The flow's own clock moves on and the current is rewritten, as a ``FlowField``'s
        ``step`` does. Then the solved part takes in the wakes added by ``stir`` and
        ``drag``, is carried by the flow, spread by the viscosity, faded by ``wake_decay``
        and projected to be divergence-free (see the class). The first call compiles the
        kernels, which takes a second or two (0.2 s with numba's cache).

        Args:
            dt: The step length in seconds, 0 or more, and finite.
            t: The time to step to, in seconds; None, the default, for the flow's own
                clock.

        Raises:
            ValueError: If ``dt`` is negative or not finite, ``t`` is not finite, the flow
                is not finite everywhere, or it is so fast that a step carries it past
                what a float can hold. Nothing is changed then.
        """
        _check_dt(dt)
        if t is not None and not math.isfinite(t):
            raise ValueError(f"t must be finite, got {t!r}")
        flow = self._wakes if self._current is not None else self._total()  # else rewritten
        if not np.isfinite(flow).all():
            raise ValueError("a flow must be finite everywhere to step a fluid")
        if not math.isfinite(dt * float(np.abs(flow).max(initial=0.0)) / min(self.cell)):
            raise ValueError(f"dt must be finite and the flow slow enough to carry, got {dt!r}")
        self._t = self._t + dt if t is None else float(t)
        if self._current is not None:
            self._flow_now()
        if dt > 0:
            self._solve(float(dt))

    def _solve(self, dt: float) -> None:
        from kiln.agents import _fluid  # numba loads here, not when kiln.agents does

        wakes = self._wakes
        assert wakes is not None  # made by __init__
        nx, ny = self.shape
        cw, ch = self.cell
        wrap = self._wrap
        u, v = self._u, self._v
        if self._scratch is None:
            self._scratch = (
                np.empty_like(u),
                np.empty_like(v),
                np.empty_like(u),
                np.empty_like(v),
                np.empty((nx, ny)),
                np.empty((nx, ny, 2)),
            )
        fwd_u, fwd_v, new_u, new_v, swirl, force = self._scratch
        added = wakes - self._synced  # what stir and drag put there
        if added.any():
            _fluid.faces(added, u, v, 1.0, wrap)
        if self._vorticity > 0:
            _fluid.centre(u, v, force)
            _fluid.curl(force, swirl, cw, ch, wrap)
            _fluid.confine(swirl, force, cw, ch, self._vorticity * math.sqrt(cw * ch) * dt, wrap)
            _fluid.faces(force, u, v, 1.0, wrap)
        # The whole flow on the faces: the solved part, and the current from the centres.
        vec = self._vectors
        if wrap:
            flow_u = u + 0.5 * (vec[..., 0] + np.roll(vec[..., 0], 1, 0))
            flow_v = v + 0.5 * (vec[..., 1] + np.roll(vec[..., 1], 1, 1))
        else:  # a wall has no flow through it
            flow_u, flow_v = u.copy(), v.copy()
            flow_u[1:-1] += 0.5 * (vec[:-1, :, 0] + vec[1:, :, 0])
            flow_v[:, 1:-1] += 0.5 * (vec[:, :-1, 1] + vec[:, 1:, 1])
        _fluid.advect(u, fwd_u, new_u, flow_u, flow_v, 0.0, 0.5, dt / cw, dt / ch, wrap)
        _fluid.advect(v, fwd_v, new_v, flow_u, flow_v, 0.5, 0.0, dt / cw, dt / ch, wrap)
        if wrap:
            # Spread, fade and project in Fourier space, where all three are one multiply.
            spectrum_u, spectrum_v = np.fft.rfft2(new_u), np.fft.rfft2(new_v)
            key = (dt, self._wake_diffusion, self._wake_decay)
            if self._damp is None or self._damp[0] != key:
                self._damp = (
                    key,
                    np.exp((self._wake_diffusion * self._lap - self._wake_decay) * dt),
                )
            damp = self._damp[1]
            spectrum_u *= damp
            spectrum_v *= damp
            pressure = (self._div_x * spectrum_u + self._div_y * spectrum_v) * self._inv_lap
            spectrum_u -= self._grad_x * pressure
            spectrum_v -= self._grad_y * pressure
            u[:] = np.fft.irfft2(spectrum_u, s=(nx, ny))
            v[:] = np.fft.irfft2(spectrum_v, s=(nx, ny))
        else:
            new_u[0] = new_u[-1] = 0.0
            new_v[:, 0] = new_v[:, -1] = 0.0
            if self._wake_diffusion > 0:
                rx = self._wake_diffusion * dt / cw**2
                ry = self._wake_diffusion * dt / ch**2
                _fluid.diffuse(new_u, rx, ry, True)
                _fluid.diffuse(new_v, rx, ry, False)
            fade = math.exp(-self._wake_decay * dt)
            np.multiply(new_u, fade, out=u)
            np.multiply(new_v, fade, out=v)
            self._project_closed()
        _fluid.centre(u, v, wakes)
        np.copyto(self._synced, wakes)

    def _divergence(self) -> np.ndarray:
        """The solver's own divergence of the faces, per cell, in 1 / s (for the tests)."""
        cw, ch = self.cell
        u, v = self._u, self._v
        if not self._wrap:
            return (u[1:] - u[:-1]) / cw + (v[:, 1:] - v[:, :-1]) / ch
        return (np.roll(u, -1, 0) - u) / cw + (np.roll(v, -1, 1) - v) / ch

    def __repr__(self) -> str:
        nx, ny = self.shape
        w, h = self.extent
        return f"<Fluid {nx}x{ny} over {w:g}x{h:g}>"
